#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""相机调参工具：滑条实时预览调 USB 三台 + 海康工业相机，结果自动回填 sentry_xbh.yaml。

调什么
------
  USB 三台（left / right / back）：usb_exposure / usb_gamma / usb_gain /
      usb_brightness / usb_contrast / usb_saturation 各一条滑条，拖动即实时生效
  海康工业相机（hikrobot）：exposure_ms / gain 两条滑条，同样是实时生效
  分辨率 / 帧率（image_width / image_height / usb_frame_rate）不出滑条，
  需要改时按 i 直接输入数值即可

YOLO 装甲板识别（按 y 开关，默认关）
----------------------------------
  用 yaml 的 xbh_yolo11_model_path（assets/best.onnx）走 cv2.dnn 推理，
  预处理 / 解析 / NMS / 传统视觉判色与 tasks/auto_aim/yolos/xbh_yolo11_pose.cpp
  和 tasks/auto_aim/armor_color.cpp 保持一致；开关打开后在当前画面上叠画
  检测框、4 个关键点（带 0~3 序号，模型输出顺序为左灯条上端中点 / 左灯条下端中点 /
  右灯条上端中点 / 右灯条下端中点，映射后 0~3 为左上 / 右上 / 右下 / 左下）、
  置信度与判色（红/蓝 + B/R 分数）。关键点均为灯条端部中点，直接对应 PnP 物点。
  识别相关滑条（分数门限按当前相机来源取 main_/usb_xbh_score_threshold）：
      xbh_score_threshold / xbh_nms_threshold / xbh_kpt_visibility_threshold /
      xbh_color_min_brightness / xbh_color_min_saturation / xbh_color_stride /
      xbh_color_shrink（正=内缩，负=外扩，范围 -100~100；判色取样区为四角点连线四边形）

写回策略
--------
  USB：每台最终值全部写进 usb_camera_params.<角色>（9 个键都写全），
       顶层 image_width / usb_exposure 等全局键保持不动，只作默认值
  工业相机：exposure_ms / gain 直接改写顶层同名键（保留行尾注释）
  YOLO：上面 7 组识别滑条的最终值改写顶层同名键（score 门限写 main_/usb_ 两个键，
        保留行尾注释；模型路径 / 输入尺寸 / kpt 映射等结构参数不从本脚本改写）

用法
----
    taskset -c 0-3 python3 train/tune_cameras.py                     # 调参，按 s 保存（不退出，可反复保存），q 退出
    python3 train/tune_cameras.py --dry-run           # 只调不写盘
    python3 train/tune_cameras.py --probe             # 不开窗，逐个相机试开+读帧+打印参数
    python3 train/tune_cameras.py --no-hik            # 不加载海康工业相机（无 MVS SDK 时用）
    python3 train/tune_cameras.py --config configs/sentry_xbh.yaml

按键
----
    1 / 2 / 3   切到 left / right / back         4   切到海康工业相机
    y           开关 YOLO 装甲板识别（首次开启时加载 onnx 模型）
    i           直接输入数值（终端里敲 key=value，回车取消）
    s           保存到 yaml，然后继续调（可反复保存）
    q / ESC     退出（退出时若有未保存修改会提示）
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sentry_xbh.yaml"

ROLES = ("left", "right", "back")
HIK = "hikrobot"
HIK_LABEL = "hikrobot（工业相机）"
CAMERA_KEYS = {ord("1"): "left", ord("2"): "right", ord("3"): "back", ord("4"): HIK}
WINDOW = "tune_cameras"
HUD_FONT_SCALE = 0.55

# 每个 USB 角色写回 usb_camera_params.<角色> 的键，必须与 io/usbcamera/usbcamera.cpp 读取的键一致
USB_KEYS = (
    "image_width",
    "image_height",
    "usb_frame_rate",
    "usb_exposure",
    "usb_gamma",
    "usb_gain",
    "usb_brightness",
    "usb_contrast",
    "usb_saturation",
)
USB_NUMERIC_GLOBAL = ("image_width", "image_height", "usb_frame_rate", "usb_exposure",
                      "usb_gamma", "usb_gain", "usb_brightness", "usb_contrast", "usb_saturation")


# --------------------------------------------------------------------------- #
# 参数定义
# --------------------------------------------------------------------------- #
class Param:
    """一个可调参数：key = yaml 键名，prop = cv2 属性（USB）或 MVS 属性名（工业相机）。"""

    def __init__(self, key, prop, lo, hi, step, cn=""):
        self.key = key
        self.prop = prop      # USB: cv2.CAP_PROP_*；工业相机: MVS 属性名字符串
        self.cn = cn          # 中文名称，用于 HUD 参数行与滑条标题
        self.lo = lo
        self.hi = hi
        self.step = step

    @property
    def integer(self) -> bool:
        return float(self.step).is_integer()

    def pos_of(self, value) -> int:
        pos = int(round((float(value) - self.lo) / self.step))
        return int(np.clip(pos, 0, int(round((self.hi - self.lo) / self.step))))

    def value_of(self, pos: int):
        value = self.lo + pos * self.step
        return int(round(value)) if self.integer else round(value, 2)

    def fmt(self, value) -> str:
        return f"{value:{'d' if self.integer else '.2f'}}"

    def label(self, key: str | None = None) -> str:
        """显示名称：中文(键名)；key 可传入实际 yaml 键（如 main_/usb_ 分数门限）。"""
        name = self.key if key is None else key
        return f"{self.cn}({name})" if self.cn else name


USB_PARAMS = [
    Param("usb_exposure", cv2.CAP_PROP_EXPOSURE, 1, 2000, 1, "曝光时间"),
    Param("usb_gamma", cv2.CAP_PROP_GAMMA, 1, 400, 1, "伽马"),
    Param("usb_gain", cv2.CAP_PROP_GAIN, 0, 255, 1, "增益"),
    Param("usb_brightness", cv2.CAP_PROP_BRIGHTNESS, -128, 127, 1, "亮度"),
    Param("usb_contrast", cv2.CAP_PROP_CONTRAST, 0, 255, 1, "对比度"),
    Param("usb_saturation", cv2.CAP_PROP_SATURATION, 0, 255, 1, "饱和度"),
]

HIK_PARAMS = [
    Param("exposure_ms", "ExposureTime", 0.1, 50.0, 0.1, "曝光时间"),
    Param("gain", "Gain", 0.0, 30.0, 0.1, "增益"),
]

# YOLO 模型结构参数默认值（与 tasks/auto_aim/yolos/xbh_yolo11_pose.cpp 一致；yaml 缺键时兜底）
YOLO_DEFAULTS = {
    "xbh_yolo11_model_path": "assets/best.onnx",
    "xbh_input_width": 736,
    "xbh_input_height": 544,
    "xbh_class_num": 1,
    "xbh_kpt_num": 4,
    "xbh_kpt_values": 3,
    "xbh_kpt_indices": [0, 2, 3, 1],
    # 实测装甲板尺寸（mm，与 Solver PnP 物点一致；缺键时回退 40 / 125）
    "xbh_lightbar_height_mm": 40.0,
    "xbh_armor_width_mm": 125.0,
    "xbh_big_armor_ratio": 100.0,
    "xbh_armor_color": "blue",
    "xbh_kpt_visibility_threshold": 0.0,
    "main_xbh_score_threshold": 0.7,
    "usb_xbh_score_threshold": 0.7,
    "xbh_nms_threshold": 0.3,
    "xbh_color_min_brightness": 90,
    "xbh_color_min_saturation": 0.30,
    "xbh_color_stride": 1,
    "xbh_color_shrink": 1,
    # ROI 裁剪（与 xbh_yolo11_pose.cpp 一致）：use_roi=False 时忽略 roi
    "use_roi": False,
    "roi": {"x": 0, "y": 0, "width": -1, "height": -1},
}

# 可用滑条调、并按 s 写回 yaml 的识别参数（score 门限按相机来源拆成 main_/usb_ 两个键）
YOLO_TUNABLE_KEYS = (
    "main_xbh_score_threshold",
    "usb_xbh_score_threshold",
    "xbh_nms_threshold",
    "xbh_kpt_visibility_threshold",
    "xbh_color_min_brightness",
    "xbh_color_min_saturation",
    "xbh_color_stride",
    "xbh_color_shrink",
)

# (滑条名, 中文名, yaml 键模板, lo, hi, step)；{source} 按当前相机来源替换成 main / usb
YOLO_SLIDERS = (
    ("xbh_score_threshold", "分数门限", "{source}_xbh_score_threshold", 0.0, 1.0, 0.01),
    ("xbh_nms_threshold", "NMS阈值", "xbh_nms_threshold", 0.0, 1.0, 0.01),
    ("xbh_kpt_visibility_threshold", "关键点可见度阈值", "xbh_kpt_visibility_threshold", 0.0, 1.0, 0.02),
    ("xbh_color_min_brightness", "判色最低亮度", "xbh_color_min_brightness", 0, 255, 1),
    ("xbh_color_min_saturation", "判色最低饱和度", "xbh_color_min_saturation", 0.0, 1.0, 0.02),
    ("xbh_color_stride", "判色抽样步长", "xbh_color_stride", 1, 8, 1),
    ("xbh_color_shrink", "判色边框内缩/外扩", "xbh_color_shrink", -100, 100, 1),
)
# 滑条 Param 的 prop 字段在 YOLO 滑条里复用为 yaml 键模板（非 cv2 属性）
YOLO_PARAMS = [Param(name, key_tpl, lo, hi, step, cn)
               for name, cn, key_tpl, lo, hi, step in YOLO_SLIDERS]
# 判色参数旁的 0/1 预览开关：参数 key -> (开关 id, 滑条标题)，仅在界面生效、不写回 yaml
VIS_SWITCHES = {
    "xbh_color_min_brightness": ("brightness", "亮度筛选效果(0=关 1=开)"),
    "xbh_color_min_saturation": ("saturation", "饱和度筛选效果(0=关 1=开)"),
    "xbh_color_shrink": ("shrink", "边框内缩/外扩效果(0=关 1=开)"),
}


# --------------------------------------------------------------------------- #
# yaml 读取 / 写回（只改 usb_camera_params 段与 exposure_ms / gain 两行，其余原样保留）
# --------------------------------------------------------------------------- #
def _to_number(value):
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int_list(value, default):
    """解析形如 [0, 2, 3, 1] 的整数列表（yaml 真列表 / 兜底解析得到的字符串都兼容）。"""
    if isinstance(value, (list, tuple)):
        try:
            return [int(v) for v in value]
        except (TypeError, ValueError):
            return list(default)
    if isinstance(value, str):
        text = value.strip().strip("[]()")
        try:
            items = [int(float(v)) for v in re.split(r"[,\s]+", text) if v]
            return items or list(default)
        except ValueError:
            return list(default)
    return list(default)


def _fmt_number(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}".rstrip("0").rstrip(".") if value != int(value) else f"{int(value)}"
    return str(int(value)) if isinstance(value, int) else str(value)


class Config:
    """sentry_xbh.yaml 的读取快照 + 原地回写。"""

    def __init__(self, path: Path):
        self.path = path
        self.text = path.read_text(encoding="utf-8")
        data = self._load()
        self.usb_cameras = {str(k): str(v) for k, v in (data.get("usb_cameras") or {}).items()
                            if v is not None}
        self.global_usb = {}
        for key in USB_NUMERIC_GLOBAL:
            value = _to_number(data.get(key))
            if value is None:
                raise SystemExit(f"错误：{path} 缺少全局键 {key}")
            self.global_usb[key] = value
        overrides = data.get("usb_camera_params") or {}
        self.usb_params = {}
        for role in ROLES:
            base = dict(self.global_usb)
            role_values = overrides.get(role) or {}
            for key in USB_KEYS:
                value = _to_number(role_values.get(key))
                if value is not None:
                    base[key] = value
            self.usb_params[role] = base
        self.hik = {
            "exposure_ms": _to_number(data.get("exposure_ms")) or 25.0,
            "gain": _to_number(data.get("gain")) or 0.0,
        }
        self.yolo = self._parse_yolo(data)

    @staticmethod
    def _parse_yolo(data: dict) -> dict:
        """读 yaml 里的 YOLO 相关键，缺键 / 类型不符时用 YOLO_DEFAULTS 兜底。"""
        cfg = {}
        for key, default in YOLO_DEFAULTS.items():
            raw = data.get(key, default)
            if isinstance(default, list):
                cfg[key] = _to_int_list(raw, default)
            elif isinstance(default, bool):
                cfg[key] = bool(raw)
            elif isinstance(default, int):
                number = _to_number(raw)
                cfg[key] = default if number is None else int(number)
            elif isinstance(default, float):
                number = _to_number(raw)
                cfg[key] = default if number is None else float(number)
            elif isinstance(default, dict):
                raw_map = raw if isinstance(raw, dict) else {}
                cfg[key] = {}
                for sub_key, sub_default in default.items():
                    number = _to_number(raw_map.get(sub_key))
                    if number is None:
                        cfg[key][sub_key] = sub_default
                    elif isinstance(sub_default, int):
                        cfg[key][sub_key] = int(number)
                    else:
                        cfg[key][sub_key] = float(number)
            else:
                cfg[key] = default if raw is None else str(raw)
        return cfg

    def model_path(self) -> Path:
        """按 xbh_yolo11_model_path 解析模型路径（相对项目根 / 配置目录依次尝试）。"""
        rel = str(self.yolo["xbh_yolo11_model_path"])
        path = Path(rel)
        if not path.is_absolute():
            candidates = [PROJECT_ROOT / rel, self.path.parent / rel, PROJECT_ROOT / "train" / rel]
            path = next((p for p in candidates if p.exists()), candidates[0])
        return path

    # ---------------------------- 读 ---------------------------- #
    def _load(self) -> dict:
        try:
            import yaml  # 可选依赖

            return yaml.safe_load(self.text) or {}
        except Exception:
            return _fallback_parse(self.text)

    # ---------------------------- 写 ---------------------------- #
    def save(self, usb_values: dict, hik_values: dict, yolo_values: dict) -> None:
        text = _replace_top_block(self.text, "usb_camera_params", _usb_params_block(usb_values))
        text = _replace_scalar(text, "exposure_ms", _fmt_number(hik_values["exposure_ms"]))
        text = _replace_scalar(text, "gain", _fmt_number(hik_values["gain"]))
        for key in YOLO_TUNABLE_KEYS:
            if key in yolo_values:
                text = _replace_scalar(text, key, _fmt_number(yolo_values[key]))
        self.path.write_text(text, encoding="utf-8")
        self.text = text


def _fallback_parse(text: str) -> dict:
    """没有 PyYAML 时的最小解析：只取顶层标量 + usb_cameras / usb_camera_params 两级映射。"""
    data, nested, section, role = {}, {}, None, None
    for line in text.splitlines():
        if re.match(r"^[A-Za-z_]+\s*:", line):
            key, _, rest = line.partition(":")
            section, role = key.strip(), None
            value = rest.split("#")[0].strip()
            if value:
                number = _to_number(value.strip("'\""))
                data[key.strip()] = number if number is not None else value.strip("'\"")
                section = None
            else:
                nested[section] = {}
            continue
        if section in ("usb_cameras", "usb_camera_params") and line.startswith(" "):
            stripped = line.split("#")[0].rstrip()
            if not stripped.strip():
                continue
            indent = len(line) - len(line.lstrip())
            key, _, rest = stripped.partition(":")
            if indent <= 2:
                role = key.strip()
                nested[section][role] = {}
                inner = rest.strip()
                if inner.startswith("{") and inner.endswith("}"):
                    for item in inner.strip("{}").split(","):
                        k2, _, v2 = item.partition(":")
                        if k2.strip():
                            nested[section][role][k2.strip()] = _to_number(v2)
            elif role:
                number = _to_number(rest.strip())
                nested[section][role][key.strip()] = number if number is not None else rest.strip()
    data.update(nested)
    return data


def _find_top_block(lines: list, key: str):
    """定位顶层 key: 块，返回 (start, stop)：块 = 标题行 + 其后的缩进行/空行（尾部空行不计入）。"""
    header = re.compile(rf"^{re.escape(key)}\s*:")
    for i, line in enumerate(lines):
        if not header.match(line):
            continue
        j = i + 1
        while j < len(lines) and (lines[j].strip() == "" or lines[j].startswith((" ", "\t"))):
            j += 1
        while j > i + 1 and lines[j - 1].strip() == "":
            j -= 1
        return i, j
    return None


def _replace_top_block(text: str, key: str, block: list) -> str:
    lines = text.splitlines()
    span = _find_top_block(lines, key)
    if span is None:
        if lines and lines[-1].strip() != "":
            lines.append("")
        lines.extend(block)
    else:
        lines[span[0]:span[1]] = block
    return "\n".join(lines) + "\n"


def _replace_scalar(text: str, key: str, value: str) -> str:
    """替换顶层 key 的标量值，保留行尾注释与缩进。"""
    pattern = re.compile(rf"^({re.escape(key)}\s*:\s*)([^#\n]*?)(\s*(#.*)?)$", re.MULTILINE)
    new_text, count = pattern.subn(lambda m: f"{m.group(1)}{value}{m.group(3)}", text, count=1)
    return new_text if count else text


def _usb_params_block(usb_values: dict) -> list:
    block = ["usb_camera_params:"]
    for role in ROLES:
        block.append(f"  {role}:")
        for key in USB_KEYS:
            block.append(f"    {key}: {_fmt_number(usb_values[role][key])}")
    return block


# --------------------------------------------------------------------------- #
# 相机封装
# --------------------------------------------------------------------------- #
class UsbCamera:
    """USB 相机（UVC）：打开 / 应用参数 / 读帧。"""

    def __init__(self, path: str):
        self.path = path
        self.cap = None

    def open(self, params: dict) -> str:
        """返回空字符串表示成功，否则返回错误说明。"""
        self.cap = cv2.VideoCapture(self.path, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            return f"打开失败：{self.path}（确认相机已插好、未被其它程序占用）"
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        self.apply(params)
        return ""

    def apply(self, params: dict) -> None:
        if self.cap is None:
            return
        for param in USB_PARAMS:
            self.cap.set(param.prop, float(params[param.key]))
        # 分辨率 / 帧率只在切换相机或按 i 改过时重设，避免每帧都触发协商
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(params["image_width"]))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(params["image_height"]))
        self.cap.set(cv2.CAP_PROP_FPS, float(params["usb_frame_rate"]))

    def apply_one(self, param: Param, value) -> None:
        if self.cap is not None:
            self.cap.set(param.prop, float(value))

    def read(self):
        if self.cap is None:
            return None
        ok, frame = self.cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class HikCamera:
    """海康工业相机：复用 train/get_picture.py 里的 ctypes 封装。"""

    def __init__(self):
        self.cam = None
        self.module = None

    def open(self, params: dict) -> str:
        try:
            if str(SCRIPT_DIR) not in sys.path:
                sys.path.insert(0, str(SCRIPT_DIR))
            import get_picture as gp
        except Exception as exc:  # cv2 以外的依赖问题
            return f"无法导入 get_picture.py：{exc}"
        self.module = gp
        try:
            self.cam = gp.HikRobotCamera(
                float(params["exposure_ms"]), float(params["gain"]),
                gp.FRAME_RATE, gp.default_sdk_lib())
            self.cam.open(device_index=0)
        except Exception as exc:  # MVS SDK / 设备占用 / 未连接
            self.cam = None
            return f"打开海康相机失败：{exc}"
        return ""

    def apply_one(self, param: Param, value) -> None:
        if self.cam is None:
            return
        try:
            if param.key == "exposure_ms":
                self.cam._set_float("ExposureTime", float(value) * 1e3)  # ms -> us
            else:
                self.cam._set_float("Gain", float(value))
        except Exception:
            pass

    def read(self):
        if self.cam is None:
            return None
        try:
            return self.cam.read()
        except Exception:
            return None

    def release(self) -> None:
        if self.cam is not None:
            try:
                self.cam.close()
            except Exception:
                pass
            self.cam = None


# --------------------------------------------------------------------------- #
# YOLO 识别（cv2.dnn 复刻 xbh_yolo11_pose.cpp + armor_color.cpp）
# --------------------------------------------------------------------------- #
def brightness_mask(bgr: np.ndarray, min_brightness: int) -> np.ndarray:
    """亮度筛选掩码：像素最大通道 max(B,G,R) >= 最低亮度。"""
    return bgr.max(axis=2) >= int(min_brightness)


def saturation_mask(bgr: np.ndarray, min_saturation: float) -> np.ndarray:
    """饱和度筛选掩码：像素饱和度 (max-min)/max >= 最低饱和度。"""
    max_c = bgr.max(axis=2).astype(np.float32)
    min_c = bgr.min(axis=2).astype(np.float32)
    sat = np.divide(max_c - min_c, max_c, out=np.zeros_like(max_c), where=max_c > 0)
    return sat >= float(min_saturation)


def tint_mask(canvas: np.ndarray, mask: np.ndarray, color, alpha: float = 0.55) -> None:
    """把 mask 为 True 的像素向 color 混色（其余像素不变），用于判色筛选预览。"""
    if mask.size == 0 or not bool(mask.any()):
        return
    target = np.asarray(color, dtype=np.float32)
    pixels = canvas[mask].astype(np.float32)
    canvas[mask] = np.clip(pixels * (1.0 - alpha) + target * alpha + 0.5, 0, 255).astype(np.uint8)


# shrink 参数允许范围（正=内缩，负=外扩，与 C++ kColorShrinkMin / kColorShrinkMax 一致）
COLOR_SHRINK_MIN = -100
COLOR_SHRINK_MAX = 100


def clamp_color_shrink(shrink) -> int:
    """把判色四边形内缩/外扩参数钳制到 [-100, 100]。"""
    return max(COLOR_SHRINK_MIN, min(COLOR_SHRINK_MAX, int(shrink)))


def offset_quad(quad, shrink) -> list:
    """四个角点连线四边形各边沿法线等距偏移 shrink 像素（正=内缩，负=外扩）。

    返回偏移后的顶点列表；输入非法 / 边退化 / 偏移后面积翻转或塌缩时返回 []。
    算法与 tasks/auto_aim/armor_color.cpp 的 offset_quad 完全一致。
    """
    if len(quad) != 4:
        return []
    s = clamp_color_shrink(shrink)
    pts = [(float(p[0]), float(p[1])) for p in quad]
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
        return []

    area2 = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area2 += x1 * y2 - x2 * y1
    if abs(area2) <= 1e-9:
        return []
    if s == 0:
        return pts

    sign = 1.0 if area2 > 0.0 else -1.0
    lines = []
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            return []
        ux, uy = dx / length, dy / length
        # 图像坐标系 y 向下：绕向为正时内法线为 (-uy, ux)
        nx, ny = -uy * sign, ux * sign
        lines.append((nx, ny, nx * x1 + ny * y1 + s))

    out = []
    for i in range(4):
        n1x, n1y, c1 = lines[(i - 1) % 4]
        n2x, n2y, c2 = lines[i]
        det = n1x * n2y - n1y * n2x
        if abs(det) <= 1e-9:
            return []
        x = (c1 * n2y - n1y * c2) / det
        y = (n1x * c2 - c1 * n2x) / det
        if not (math.isfinite(x) and math.isfinite(y)):
            return []
        out.append((x, y))

    area2_out = 0.0
    for i in range(4):
        x1, y1 = out[i]
        x2, y2 = out[(i + 1) % 4]
        area2_out += x1 * y2 - x2 * y1
    if abs(area2_out) <= 1e-9 or (area2_out > 0.0) != (area2 > 0.0):
        return []

    # 偏移后每条边必须与原边同向（内缩过度时边会反向/塌缩，面积绕向却可能仍为正）
    for i in range(4):
        j = (i + 1) % 4
        ex, ey = out[j][0] - out[i][0], out[j][1] - out[i][1]
        ox, oy = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
        if ex * ox + ey * oy <= 1e-9:
            return []
    return out


def point_in_polygon(x: float, y: float, poly) -> bool:
    """点是否在多边形内（含边界），像素按整数网格坐标判定，与 C++ point_in_polygon 一致。"""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        cross = (xj - xi) * (y - yi) - (yj - yi) * (x - xi)
        dot = (x - xi) * (x - xj) + (y - yi) * (y - yj)
        if abs(cross) <= 1e-9 and dot <= 1e-9:
            return True
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def points_in_polygon(xs: np.ndarray, ys: np.ndarray, poly) -> np.ndarray:
    """points_in_polygon 的向量化版本（同式同阈值，供判色掩码批量判定）。"""
    n = len(poly)
    if n < 3:
        return np.zeros(xs.shape, dtype=bool)
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    inside = np.zeros(xs.shape, dtype=bool)
    on_edge = np.zeros(xs.shape, dtype=bool)
    for i in range(n):
        j = (i - 1) % n
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        cross = (xj - xi) * (y - yi) - (yj - yi) * (x - xi)
        dot = (x - xi) * (x - xj) + (y - yi) * (y - yj)
        on_edge |= (np.abs(cross) <= 1e-9) & (dot <= 1e-9)
        cond = (yi > y) != (yj > y)
        x_cross = np.zeros_like(x)
        np.divide((xj - xi) * (y - yi), (yj - yi), out=x_cross, where=cond)
        x_cross = x_cross + xi
        inside ^= cond & (x < x_cross)
    return inside | on_edge


def polygon_bounding_rect(poly) -> tuple:
    """多边形整数格点扫描外接矩形 (x, y, w, h)，含 ceil(max) 格点（与 C++ 一致）。"""
    xs = [float(p[0]) for p in poly]
    ys = [float(p[1]) for p in poly]
    x0, y0 = math.floor(min(xs)), math.floor(min(ys))
    x1, y1 = math.ceil(max(xs)), math.ceil(max(ys))
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def draw_shrink_boxes(canvas: np.ndarray, detections: list, shrink: int, scale: float) -> None:
    """画出四角点连线四边形按 shrink 等距内缩/外扩后的橙色判色取样轮廓。"""
    for det in detections:
        poly = offset_quad(det["points"], shrink)
        if len(poly) < 3:
            continue
        pts = np.array(
            [[int(round(x * scale)), int(round(y * scale))] for x, y in poly],
            dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], True, (0, 165, 255), 1)


class ArmorColorClassifier:
    """复刻 tasks/auto_aim/armor_color.cpp：在判色四边形内按红蓝通道差分打分判色。"""

    def __init__(self, min_brightness, min_saturation, stride, shrink):
        self.min_brightness = int(min_brightness)
        self.min_saturation = float(min_saturation)
        self.stride = max(1, int(stride))
        self.shrink = clamp_color_shrink(shrink)

    def score(self, bgr: np.ndarray, quad) -> tuple:
        """返回 (red, blue, samples)：仅统计取样四边形内亮度 / 饱和度达标的发光像素。"""
        poly = offset_quad(quad, self.shrink)
        if len(poly) < 3:
            return 0.0, 0.0, 0
        bx, by, bw, bh = polygon_bounding_rect(poly)
        img_h, img_w = bgr.shape[:2]
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(img_w - 1, bx + bw - 1), min(img_h - 1, by + bh - 1)
        if x1 < x0 or y1 < y0:
            return 0.0, 0.0, 0
        xs = np.arange(x0, x1 + 1, self.stride, dtype=np.float64)
        ys = np.arange(y0, y1 + 1, self.stride, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        mask = points_in_polygon(gx, gy, poly)
        patch = bgr[y0:y1 + 1:self.stride, x0:x1 + 1:self.stride]
        mask &= (brightness_mask(patch, self.min_brightness)
                 & saturation_mask(patch, self.min_saturation))
        pixels = patch[mask].astype(np.int32)
        samples = int(pixels.shape[0])
        if samples == 0:
            return 0.0, 0.0, 0
        b, g, r = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        blue = float(np.maximum(0, b - np.maximum(r, g)).sum())
        red = float(np.maximum(0, r - np.maximum(b, g)).sum())
        return red, blue, samples

    def judge(self, bgr: np.ndarray, quad, fallback: str) -> tuple:
        """返回 (color, red, blue)；四边形无效 / 无发光像素 / 总分为 0 时回退 fallback。"""
        red, blue, samples = self.score(bgr, quad)
        if samples == 0 or (red + blue) <= 0.0:
            return fallback, red, blue
        return ("red" if red > blue else "blue"), red, blue


def _dist(p, q) -> float:
    return float(np.hypot(p[0] - q[0], p[1] - q[1]))


def _valid_quad(points: list, img_w: int, img_h: int) -> bool:
    """四点退化学检查（与 xbh_yolo11_pose.cpp 的 valid_quad 一致；点序为灯条端部中点）。"""
    if len(points) != 4:
        return False
    for x, y in points:
        if not (np.isfinite(x) and np.isfinite(y)):
            return False
        if x < -img_w or x > 2.0 * img_w or y < -img_h or y > 2.0 * img_h:
            return False
    min_len = 1.0
    lightbar_left = _dist(points[0], points[3])
    lightbar_right = _dist(points[1], points[2])
    armor_top = _dist(points[0], points[1])
    armor_bottom = _dist(points[3], points[2])
    return min(lightbar_left, lightbar_right) > min_len and min(armor_top, armor_bottom) > min_len


def _armor_ratio(points: list) -> float:
    """与 Armor 神经网络构造函数一致：max(中心距) / max(灯条高度)；真值≈width_mm/height_mm。"""
    max_width = max(_dist(points[0], points[3]), _dist(points[1], points[2]))
    max_length = max(_dist(points[0], points[1]), _dist(points[3], points[2]))
    if max_width <= 0.0:
        return 0.0
    return max_length / max_width


class XbhYoloPose:
    """XBH YOLO11-POSE 的 Python 版：letterbox → cv2.dnn 推理 → 解析/NMS → 判色。"""

    def __init__(self, model_path: Path, static_cfg: dict, tunable: dict):
        self.model_path = model_path
        self.static = static_cfg        # 模型结构参数（输入尺寸 / kpt 映射 / 兜底颜色等）
        self.tunable = tunable          # 滑条可调参数（session.yolo_values，原地更新即生效）
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, frame: np.ndarray, score_threshold: float) -> list:
        """返回检测列表：{box:(l,t,w,h), conf, color, red, blue, ratio, points:[(x,y)*4]}。

        box / points 坐标始终还原到传入 frame 的原图坐标系；yaml use_roi=true 时先裁剪
        roi 再推理（与 xbh_yolo11_pose.cpp 一致）。
        """
        img_h, img_w = frame.shape[:2]
        in_w = int(self.static["xbh_input_width"])
        in_h = int(self.static["xbh_input_height"])
        class_num = int(self.static["xbh_class_num"])
        kpt_num = int(self.static["xbh_kpt_num"])
        kpt_indices = [int(v) for v in self.static["xbh_kpt_indices"]]
        if len(kpt_indices) != 4:
            return []

        # ROI 裁剪：与 C++ 一致，roi 宽/高 <=0 或 -1 表示到图像边界，裁剪区域与图像求交
        src = frame
        off_x = off_y = 0
        if bool(self.static.get("use_roi", False)):
            roi = self.static.get("roi") or {}
            rx = int(roi.get("x", 0))
            ry = int(roi.get("y", 0))
            rw = int(roi.get("width", -1))
            rh = int(roi.get("height", -1))
            if rw == -1:
                rw = img_w
            if rh == -1:
                rh = img_h
            x0, y0 = max(0, rx), max(0, ry)
            x1, y1 = min(img_w, rx + rw), min(img_h, ry + rh)
            if rw <= 0 or rh <= 0 or x1 <= x0 or y1 <= y0:
                return []
            src = frame[y0:y1, x0:x1]
            off_x, off_y = x0, y0
        src_h, src_w = src.shape[:2]

        # letterbox：保持比例居中填充 114 灰（与 xbh_yolo11_pose.cpp 一致）
        scale = min(in_w / max(1, src_w), in_h / max(1, src_h))
        w = min(in_w, max(1, int(round(src_w * scale))))
        h = min(in_h, max(1, int(round(src_h * scale))))
        pad_x = (in_w - w) // 2
        pad_y = (in_h - h) // 2
        letterbox = np.full((in_h, in_w, 3), 114, np.uint8)
        letterbox[pad_y:pad_y + h, pad_x:pad_x + w] = cv2.resize(src, (w, h),
                                                                interpolation=cv2.INTER_LINEAR)

        blob = cv2.dnn.blobFromImage(letterbox, scalefactor=1.0 / 255.0, size=(in_w, in_h),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        output = self.net.forward()
        if output.ndim < 2:
            return []
        # 取最后两维 [channels, anchors]：cv2.dnn 输出形如 [1, channels, anchors]，
        # 若写成 output[output.ndim - 2:] 会从第 0 轴切片，batch=1 时得到空数组、检测恒为空
        out = output.reshape(output.shape[-2], output.shape[-1])

        # 维度对齐成 [anchors, channels]
        expected = 4 + class_num + kpt_num * int(self.static["xbh_kpt_values"])
        if out.shape[1] == expected and out.shape[0] != expected:
            pred = out
        elif out.shape[0] == expected and out.shape[1] != expected:
            pred = out.T
        elif out.shape[0] <= out.shape[1]:
            pred = out.T
        else:
            pred = out
        kpt_offset = 4 + class_num
        kpt_channels = pred.shape[1] - kpt_offset
        if kpt_num <= 0 or kpt_channels <= 0 or kpt_channels % kpt_num != 0:
            return []
        kpt_values = kpt_channels // kpt_num

        # 逐 anchor 预筛：类别分数取最大
        cls_scores = pred[:, 4:4 + class_num]
        if cls_scores.size == 0:
            return []
        scores = cls_scores.max(axis=1)
        rows = np.nonzero(scores >= float(score_threshold))[0]
        if rows.size == 0:
            return []

        vis_threshold = float(self.tunable.get("xbh_kpt_visibility_threshold", 0.0))
        boxes, confidences, candidates = [], [], []
        for r in rows:
            row = pred[r]
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            left = int((cx - 0.5 * bw - pad_x) / scale)
            top = int((cy - 0.5 * bh - pad_y) / scale)
            box_w = int(bw / scale)
            box_h = int(bh / scale)
            if box_w <= 0 or box_h <= 0:
                continue
            points = []
            valid = True
            for i in range(4):
                kidx = kpt_indices[i]
                if kidx < 0 or kidx >= kpt_num:
                    valid = False
                    break
                base = kpt_offset + kidx * kpt_values
                kx = float(row[base])
                ky = float(row[base + 1])
                kv = float(row[base + 2]) if kpt_values >= 3 else 1.0
                if kv < vis_threshold:
                    valid = False
                    break
                points.append(((kx - pad_x) / scale, (ky - pad_y) / scale))
            if not valid or not _valid_quad(points, src_w, src_h):
                continue
            conf = float(scores[r])
            boxes.append([left, top, box_w, box_h])
            confidences.append(conf)
            candidates.append({"box": (left, top, box_w, box_h), "conf": conf, "points": points})
        if not candidates:
            return []

        # 单类 NMS
        nms_threshold = float(self.tunable.get("xbh_nms_threshold", 0.3))
        keep = cv2.dnn.NMSBoxes(boxes, confidences, float(score_threshold), nms_threshold)
        if len(keep) == 0:
            return []

        # 判色（每帧按当前滑条值重建分类器）+ 组装
        classifier = ArmorColorClassifier(
            self.tunable.get("xbh_color_min_brightness", 90),
            self.tunable.get("xbh_color_min_saturation", 0.30),
            self.tunable.get("xbh_color_stride", 1),
            self.tunable.get("xbh_color_shrink", 1),
        )
        fallback = str(self.static.get("xbh_armor_color", "blue"))
        armors = []
        for i in np.array(keep).flatten().tolist():
            cand = candidates[int(i)]
            # 判色取样区 = 四个关键点连线四边形（ROI 局部坐标，与 C++ 一致）
            color, red, blue = classifier.judge(src, cand["points"], fallback)
            ratio = _armor_ratio(cand["points"])
            if not np.isfinite(ratio) or ratio <= 0.0:
                continue
            # 输出前把框与关键点还原到原图坐标系
            bx, by, bw, bh = cand["box"]
            cand["box"] = (bx + off_x, by + off_y, bw, bh)
            cand["points"] = [(px + off_x, py + off_y) for px, py in cand["points"]]
            cand.update({"color": color, "red": red, "blue": blue, "ratio": ratio})
            armors.append(cand)
        return armors

    @staticmethod
    def draw(canvas: np.ndarray, detections: list, scale: float) -> None:
        """把检测框 / 关键点 / 置信度与判色画到画布上（坐标按画布缩放比换算）。"""
        for det in detections:
            left, top, box_w, box_h = det["box"]
            x0, y0 = int(round(left * scale)), int(round(top * scale))
            x1, y1 = int(round((left + box_w) * scale)), int(round((top + box_h) * scale))
            color_name = det["color"]
            bgr = (0, 0, 255) if color_name == "red" else (255, 0, 0)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), bgr, 1)
            for i, (px, py) in enumerate(det["points"]):
                pt = (int(round(px * scale)), int(round(py * scale)))
                cv2.circle(canvas, pt, 3, (0, 255, 255), -1)
                cv2.putText(canvas, str(i), (pt[0] + 3, pt[1] - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
            label = (f"{det['conf']:.2f} {color_name} ratio={det['ratio']:.2f} "
                     f"B{det['blue']:.0f} R{det['red']:.0f}")
            ty = max(12, y0 - 4)
            cv2.putText(canvas, label, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(canvas, label, (x0, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1)


# --------------------------------------------------------------------------- #
# HUD 文本渲染（cv2.putText 只支持 ASCII，中文需借助 Pillow + 系统 CJK 字体）
# --------------------------------------------------------------------------- #
class CanvasTextRenderer:
    """在 BGR 画布上绘制带黑描边的文字，支持中文。

    优先用 Pillow + 系统中文字体渲染（支持中文）；缺少 Pillow 或中文字体时
    回退 cv2.putText（此时 supports_cjk=False，调用方可退回英文键名）。
    已渲染文本按内容/颜色缓存贴图，参数值不变时无需重复渲染。
    """

    FONT_CANDIDATES = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
    )
    FONT_GLOBS = (
        "/usr/share/fonts/**/*CJK*",
        "/usr/share/fonts/**/*wqy*",
        "C:/Windows/Fonts/*hei*",
        "C:/Windows/Fonts/*song*",
    )

    def __init__(self):
        self._pil = None
        self._probe = None
        self._font_path = self._find_font()
        if self._font_path:
            try:
                from PIL import Image, ImageDraw, ImageFont
                self._pil = (Image, ImageDraw, ImageFont)
                self._probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
                # 旧版 Pillow 不支持 anchor / stroke_width 时直接关闭中文渲染，避免逐帧报错
                font = ImageFont.truetype(self._font_path,
                                          max(8, int(round(HUD_FONT_SCALE * 33))))
                self._probe.textbbox((0, 0), "中", font=font, anchor="ls", stroke_width=2)
            except Exception:
                self._pil = None
                self._probe = None
        self.supports_cjk = self._pil is not None
        self._font_cache = {}
        self._mask_cache = {}

    @classmethod
    def _find_font(cls) -> str | None:
        for candidate in cls.FONT_CANDIDATES:
            if os.path.isfile(candidate):
                return candidate
        for pattern in cls.FONT_GLOBS:
            try:
                matches = sorted(glob.glob(pattern, recursive=True))
            except OSError:
                continue
            if matches:
                return matches[0]
        return None

    def _font(self, font_scale: float):
        size = max(8, int(round(font_scale * 33)))
        font = self._font_cache.get(size)
        if font is None:
            _, _, ImageFont = self._pil
            try:
                font = ImageFont.truetype(self._font_path, size)
            except Exception:
                return None
            self._font_cache[size] = font
        return font

    @staticmethod
    def _stroke(thickness: int) -> int:
        return max(1, int(thickness) + 1)

    def measure(self, text: str, font_scale: float) -> int:
        """文本像素宽度（用于 HUD 参数行自动折行）。"""
        if self.supports_cjk:
            font = self._font(font_scale)
            if font is not None:
                bbox = self._probe.textbbox((0, 0), text, font=font, anchor="ls",
                                            stroke_width=self._stroke(1))
                return int(bbox[2] - bbox[0])
        return int(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0][0])

    def _mask(self, text: str, font_scale: float, color, thickness: int):
        """渲染单行文字 RGBA 贴图并缓存，返回 (rgba, 相对基线左上偏移 dx, dy)。"""
        key = (text, font_scale, tuple(color), int(thickness))
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        font = self._font(font_scale)
        if font is None:
            return None
        Image, ImageDraw, _ = self._pil
        stroke = self._stroke(thickness)
        bbox = self._probe.textbbox((0, 0), text, font=font, anchor="ls", stroke_width=stroke)
        w, h = max(1, int(bbox[2] - bbox[0])), max(1, int(bbox[3] - bbox[1]))
        patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(patch)
        b, g, r = (int(c) for c in color)
        draw.text((-bbox[0], -bbox[1]), text, font=font, anchor="ls",
                  fill=(r, g, b, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        result = (np.asarray(patch, dtype=np.uint8), int(bbox[0]), int(bbox[1]))
        if len(self._mask_cache) >= 512:
            self._mask_cache.clear()
        self._mask_cache[key] = result
        return result

    def draw(self, canvas: np.ndarray, text: str, org, font_scale: float,
             color, thickness: int = 1) -> None:
        """在 canvas 的 org（基线左端）画带黑描边的 text；不支持中文时回退 cv2.putText。"""
        if not text:
            return
        mask = self._mask(text, font_scale, color, thickness) if self.supports_cjk else None
        if mask is None:
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        (0, 0, 0), thickness + 2)
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                        color, thickness)
            return
        rgba, dx, dy = mask
        h, w = rgba.shape[:2]
        x0, y0 = int(org[0]) + dx, int(org[1]) + dy
        ch, cw = canvas.shape[:2]
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(cw, x0 + w), min(ch, y0 + h)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        sub = rgba[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]
        alpha = sub[..., 3:4].astype(np.float32) / 255.0
        bgr = sub[..., 2::-1].astype(np.float32)
        dst = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
        canvas[cy0:cy1, cx0:cx1] = np.clip(dst * (1.0 - alpha) + bgr * alpha + 0.5,
                                           0, 255).astype(np.uint8)


def pack_text_lines(renderer: CanvasTextRenderer, items: list, max_width: int,
                    font_scale: float, sep: str = "   ") -> list:
    """按渲染宽度把若干条参数文本折成多行，保证不超过 max_width（至少每行一条）。"""
    sep_w = renderer.measure(sep, font_scale)
    lines, current, width = [], [], 0
    for item in items:
        item_w = renderer.measure(item, font_scale)
        if current and width + sep_w + item_w > max_width:
            lines.append(sep.join(current))
            current, width = [], 0
        width = item_w if not current else width + sep_w + item_w
        current.append(item)
    if current:
        lines.append(sep.join(current))
    return lines


# --------------------------------------------------------------------------- #
# 调参会话
# --------------------------------------------------------------------------- #
class Session:
    def __init__(self, cfg: Config, enable_hik: bool, start: str):
        self.cfg = cfg
        self.enable_hik = enable_hik
        self.usb_values = {role: dict(cfg.usb_params[role]) for role in ROLES}
        self.hik_values = dict(cfg.hik)
        self.usb = UsbCamera("")
        self.hik = HikCamera()
        self.current = start if (start in ROLES or (start == HIK and enable_hik)) else "left"
        self.message = ""
        self.last_pos = {}
        self._window_ready = False
        # 是否有未保存的改动，以及短暂显示在画面上的提示（如“已写回 yaml”）
        self.dirty = False
        self.notice_text = ""
        self.notice_until = 0.0
        # YOLO 识别：滑条可调参数（按 yaml 键名存）+ 懒加载模型 + 开关
        self.yolo_values = {key: cfg.yolo[key] for key in YOLO_TUNABLE_KEYS}
        self.yolo = None
        self.yolo_on = False
        # HUD 中文渲染 + 滑条实际标题（中文标题不被后端接受时回退键名）
        self.text_renderer = CanvasTextRenderer()
        self.trackbar_names = {}
        # 判色预览开关（仅界面显示，不参与 dirty / yaml 写回）
        self.visual_toggles = {sid: False for sid, _ in VIS_SWITCHES.values()}
        self.switch_names = {}
        if not self.text_renderer.supports_cjk:
            print("[HUD] 未找到 Pillow 或系统中文字体（如 fonts-noto-cjk），"
                  "画面参数将只显示英文键名；滑条标题仍显示中文")

    def flash(self, text: str, seconds: float = 2.5) -> None:
        """在画面左上角短暂显示一条提示。"""
        self.notice_text = text
        self.notice_until = time.time() + seconds

    # ---------------------------- 当前相机 ---------------------------- #
    def params(self):
        return HIK_PARAMS if self.current == HIK else USB_PARAMS

    def values(self) -> dict:
        return self.hik_values if self.current == HIK else self.usb_values[self.current]

    def title(self) -> str:
        if self.current == HIK:
            return HIK_LABEL
        path = self.cfg.usb_cameras.get(self.current, "(未在 usb_cameras 中绑定)")
        return f"{self.current}  <-  {path}"

    def hud_label(self, param: Param, key: str | None = None) -> str:
        """HUD 参数名称：可渲染中文时用 中文(键名)，否则只用键名（避免 putText 乱码）。"""
        if self.text_renderer.supports_cjk:
            return param.label(key)
        return param.key if key is None else key

    # ---------------------------- YOLO 识别 ---------------------------- #
    def yolo_source(self) -> str:
        """主相机（hikrobot）用 main_xbh_score_threshold，USB 相机用 usb_xbh_score_threshold。"""
        return "main" if self.current == HIK else "usb"

    def yolo_value_key(self, param: Param) -> str:
        """把滑条 Param 映射到当前相机来源对应的 yaml 键（{source} 模板替换）。"""
        return param.prop.format(source=self.yolo_source())

    def yolo_score(self) -> float:
        return float(self.yolo_values[f"{self.yolo_source()}_xbh_score_threshold"])

    def _load_yolo(self) -> str:
        """加载 onnx 模型（按 yaml 的 xbh_yolo11_model_path，依次尝试项目根 / 配置目录）。"""
        cfg = self.cfg.yolo
        path = self.cfg.model_path()
        if not path.exists():
            return f"YOLO 模型不存在：{path}"
        try:
            self.yolo = XbhYoloPose(path, self.cfg.yolo, self.yolo_values)
        except Exception as exc:  # onnx 损坏 / OpenCV 不支持该算子
            self.yolo = None
            return f"YOLO 加载失败：{exc}"
        print(f"[YOLO] 已加载 {path}  输入 {cfg['xbh_input_width']}x{cfg['xbh_input_height']}"
              f"  score 门限 {self.yolo_score():.2f}")
        return ""

    def toggle_yolo(self) -> None:
        if self.yolo_on:
            self.yolo_on = False
            print("[YOLO] 已关闭")
            return
        if self.yolo is None:
            err = self._load_yolo()
            if err:
                self.message = err
                print(f"[YOLO] !! {err}")
                return
        self.yolo_on = True
        print("[YOLO] 已开启")

    # ---------------------------- 切换相机 ---------------------------- #
    def switch(self, key: str) -> None:
        if key == HIK and not self.enable_hik:
            self.message = "已用 --no-hik 禁用工业相机"
            return
        self.usb.release()
        self.hik.release()
        self.current = key
        self.message = ""
        if key == HIK:
            self.message = self.hik.open(self.hik_values)
        else:
            path = self.cfg.usb_cameras.get(key)
            if not path:
                self.message = f"usb_cameras.{key} 未绑定，先跑 train/bind_usb_cameras.py"
            else:
                self.usb = UsbCamera(path)
                self.message = self.usb.open(self.usb_values[key])
        self.rebuild_trackbars()
        print(f"[切换] {self.title()}" + (f"  !! {self.message}" if self.message else ""))

    # ---------------------------- 滑条 ---------------------------- #
    def _add_trackbar(self, param: Param, pos: int, max_pos: int,
                      label_key: str | None = None) -> None:
        """创建滑条，标题用 中文(键名)；后端不接受非 ASCII 标题时回退英文键名。"""
        name = param.label(label_key)
        try:
            cv2.createTrackbar(name, WINDOW, pos, max_pos, lambda _v: None)
        except cv2.error:
            name = param.key if label_key is None else label_key
            cv2.createTrackbar(name, WINDOW, pos, max_pos, lambda _v: None)
        self.trackbar_names[param.key] = name

    def _add_switch(self, sid: str, title: str) -> None:
        """在对应参数滑条旁创建 0/1 预览开关（非 ASCII 标题不被接受时回退英文）。"""
        pos = int(self.visual_toggles.get(sid, False))
        name = title
        try:
            cv2.createTrackbar(name, WINDOW, pos, 1, lambda _v: None)
        except cv2.error:
            name = f"preview_{sid}(0=off 1=on)"
            cv2.createTrackbar(name, WINDOW, pos, 1, lambda _v: None)
        self.switch_names[sid] = name

    def rebuild_trackbars(self) -> None:
        if self._window_ready:  # 窗口还没建时 destroyWindow 会刷一条 GTK 报错，这里跳过
            cv2.destroyWindow(WINDOW)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        self._window_ready = True
        cv2.resizeWindow(WINDOW, 900, 680)
        values = self.values()
        self.last_pos = {}
        self.trackbar_names = {}
        self.switch_names = {}
        for param in self.params():
            pos = param.pos_of(values[param.key])
            self.last_pos[param.key] = pos
            self._add_trackbar(param, pos, int(round((param.hi - param.lo) / param.step)))
        # YOLO 识别滑条（score 门限按当前相机来源取对应 yaml 键）；三个判色参数后紧跟 0/1 预览开关
        for param in YOLO_PARAMS:
            key = self.yolo_value_key(param)
            pos = param.pos_of(self.yolo_values[key])
            self.last_pos[key] = pos
            self._add_trackbar(param, pos, int(round((param.hi - param.lo) / param.step)),
                               label_key=key)
            if param.key in VIS_SWITCHES:
                self._add_switch(*VIS_SWITCHES[param.key])

    def poll_trackbars(self) -> None:
        values = self.values()
        for param in self.params():
            name = self.trackbar_names.get(param.key, param.label())
            pos = cv2.getTrackbarPos(name, WINDOW)
            if pos < 0 or pos == self.last_pos.get(param.key):
                continue
            self.last_pos[param.key] = pos
            value = param.value_of(pos)
            values[param.key] = value
            self.apply_one(param, value)
            self.dirty = True
        for param in YOLO_PARAMS:
            key = self.yolo_value_key(param)
            name = self.trackbar_names.get(param.key, param.label(key))
            pos = cv2.getTrackbarPos(name, WINDOW)
            if pos < 0 or pos == self.last_pos.get(key):
                continue
            self.last_pos[key] = pos
            self.yolo_values[key] = param.value_of(pos)
            self.dirty = True
        for sid, name in self.switch_names.items():
            pos = cv2.getTrackbarPos(name, WINDOW)
            if pos >= 0:
                self.visual_toggles[sid] = bool(pos)

    def apply_one(self, param: Param, value) -> None:
        if self.current == HIK:
            self.hik.apply_one(param, value)
        else:
            self.usb.apply_one(param, value)

    # ---------------------------- 数值输入 ---------------------------- #
    def prompt_values(self) -> None:
        values = self.values()
        print(f"\n[{self.current}] 当前参数：")
        for key, value in values.items():
            print(f"  {key:<16}= {value}")
        print("提示：可用键 -> " + "  ".join(f"{p.key}" for p in self.params()))
        line = input("输入 key=value（空格或逗号分隔，直接回车取消）: ").strip()
        if not line or line.lower() in ("q", "quit"):
            return

        changed = []
        for item in re.split(r"[\s,]+", line):
            if not item:
                continue
            key, _, raw = item.partition("=")
            key, raw = key.strip(), raw.strip()
            if key not in values:
                print(f"  忽略未知键 {key}")
                continue
            number = _to_number(raw)
            if number is None:
                print(f"  忽略非法数值 {raw}")
                continue
            values[key] = number
            changed.append(key)

        for key in changed:
            param = next((p for p in self.params() if p.key == key), None)
            if param is not None:
                self.apply_one(param, values[key])
        if any(k in changed for k in ("image_width", "image_height", "usb_frame_rate")):
            self.usb.apply(values)  # 分辨率 / 帧率变更后重新协商
        if changed:
            print("  已应用: " + ", ".join(f"{k}={values[k]}" for k in changed))
            self.dirty = True
            self.rebuild_trackbars()

    # ---------------------------- 绘制 ---------------------------- #
    def draw_color_preview(self, canvas: np.ndarray) -> None:
        """判色筛选预览：整幅画面中通过亮度/饱和度门限的像素分别染绿/染黄，其余不变。"""
        if self.visual_toggles.get("brightness"):
            tint_mask(canvas, brightness_mask(canvas, self.yolo_values["xbh_color_min_brightness"]),
                      (0, 255, 0))
        if self.visual_toggles.get("saturation"):
            tint_mask(canvas, saturation_mask(canvas, self.yolo_values["xbh_color_min_saturation"]),
                      (0, 255, 255))

    def render(self) -> np.ndarray:
        frame = self.hik.read() if self.current == HIK else self.usb.read()
        detections = []
        scale = 1.0
        if frame is None:
            canvas = np.zeros((420, 900, 3), np.uint8)
            cv2.putText(canvas, "NO IMAGE", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
            if self.message:
                self.text_renderer.draw(canvas, self.message[:80], (30, 210),
                                        HUD_FONT_SCALE, (0, 220, 255), 1)
        else:
            scale = min(1.0, 900 / max(1, frame.shape[1]))
            if scale >= 1.0:
                canvas = frame.copy()
            else:
                canvas = cv2.resize(frame, dsize=None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
            canvas = np.ascontiguousarray(canvas)
            if self.yolo_on and self.yolo is not None:
                try:
                    detections = self.yolo.detect(frame, self.yolo_score())
                except Exception as exc:  # 模型输入尺寸不符等，关闭识别并提示
                    self.yolo_on = False
                    detections = []
                    self.message = f"YOLO 推理失败：{exc}"
                    print(f"[YOLO] !! {self.message}")
            # 判色筛选预览叠在画面上（不依赖 YOLO），再画检测框 / 关键点 / 内缩框
            self.draw_color_preview(canvas)
            if detections:
                XbhYoloPose.draw(canvas, detections, scale)
                if self.visual_toggles.get("shrink"):
                    draw_shrink_boxes(canvas, detections,
                                      int(self.yolo_values["xbh_color_shrink"]), scale)

        h, w = canvas.shape[:2]
        lines = [
            (f"[{self.current}] {self.title()}", (0, 255, 255)),
            ("1=left 2=right 3=back 4=hikrobot   y=YOLO识别   i=输入数值   s=保存(不退出)   q/ESC=退出",
             (0, 255, 0)),
            (f"YOLO 识别: {'ON' if self.yolo_on else 'OFF'}（按 y 切换）",
             (0, 255, 0) if self.yolo_on else (150, 150, 150)),
        ]
        values = self.values()
        # 参数行显示 中文(键名)=值，按画布宽度自动折行
        camera_items = [f"{self.hud_label(p)}={p.fmt(values[p.key])}" for p in self.params()]
        lines.extend((text, (200, 200, 200))
                     for text in pack_text_lines(self.text_renderer, camera_items,
                                                 w - 16, HUD_FONT_SCALE))
        yolo_items = [f"{self.hud_label(p, self.yolo_value_key(p))}="
                      f"{p.fmt(self.yolo_values[self.yolo_value_key(p)])}" for p in YOLO_PARAMS]
        lines.extend((text, (180, 200, 255))
                     for text in pack_text_lines(self.text_renderer, yolo_items,
                                                 w - 16, HUD_FONT_SCALE))
        if self.visual_toggles.get("brightness"):
            lines.append(("绿=通过亮度筛选的像素（其余保持原样）", (0, 255, 0)))
        if self.visual_toggles.get("saturation"):
            lines.append(("黄=通过饱和度筛选的像素（其余保持原样）", (0, 255, 255)))
        if self.visual_toggles.get("shrink"):
            if detections:
                shrink = clamp_color_shrink(self.yolo_values["xbh_color_shrink"])
                if shrink >= 0:
                    shrink_text = f"内缩 {shrink}px"
                else:
                    shrink_text = f"外扩 {-shrink}px"
                lines.append((f"橙框=角点四边形{shrink_text}后的判色取样区",
                              (0, 165, 255)))
            else:
                lines.append(("边框内缩/外扩预览：需按 y 开启 YOLO 识别并检出装甲板后显示橙框",
                              (0, 165, 255)))
        if self.dirty:
            lines.append(("● 有未保存修改（按 s 写回，按 q 退出）", (0, 200, 255)))
        if self.notice_text and time.time() < self.notice_until:
            lines.append((self.notice_text, (0, 255, 0)))
        if self.message:
            lines.append((f"!! {self.message}", (0, 0, 255)))

        y = 24
        for text, color in lines:
            self.text_renderer.draw(canvas, text, (8, y), HUD_FONT_SCALE, color, 1)
            y += 22
        if h < y:  # 画面太矮时补一块底板，保证文字不压到内容外
            pad = np.zeros((y - h + 4, w, 3), np.uint8)
            canvas = np.vstack([canvas, pad])
        return canvas

    def release(self) -> None:
        self.usb.release()
        self.hik.release()


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def probe(cfg: Config, enable_hik: bool) -> int:
    """不开窗的自检：逐个相机打开、应用当前参数、读一帧并打印驱动实际生效值。"""
    failures = 0
    for role in ROLES:
        path = cfg.usb_cameras.get(role)
        print(f"\n=== {role} ===")
        if not path:
            print("  usb_cameras 中未绑定，跳过")
            failures += 1
            continue
        cam = UsbCamera(path)
        err = cam.open(cfg.usb_params[role])
        print(f"  {path}\n  {'OK' if not err else err}")
        frame = cam.read()
        print(f"  帧: {'无' if frame is None else f'{frame.shape[1]}x{frame.shape[0]}'}")
        req = (int(cfg.usb_params[role]["image_width"]), int(cfg.usb_params[role]["image_height"]))
        if frame is not None and (frame.shape[1], frame.shape[0]) != req:
            print(f"  注意：实际分辨率与 yaml 请求的 {req[0]}x{req[1]} 不一致（相机可能不支持该尺寸）")
        if cam.cap is not None:
            for param in USB_PARAMS:
                print(f"    {param.key:<16} 设定 {param.fmt(cfg.usb_params[role][param.key]):>8}"
                      f"   实际 {cam.cap.get(param.prop):.1f}")
        if err:
            failures += 1
        cam.release()

    if enable_hik:
        print(f"\n=== {HIK} ===")
        hik = HikCamera()
        err = hik.open(cfg.hik)
        print(f"  {'OK' if not err else err}")
        frame = hik.read()
        print(f"  帧: {'无' if frame is None else f'{frame.shape[1]}x{frame.shape[0]}'}")
        if err:
            failures += 1
        hik.release()
    print()
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="USB / 工业相机调参并回填 sentry_xbh.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="yaml 配置文件路径")
    parser.add_argument("--dry-run", action="store_true", help="只调参，不写回 yaml")
    parser.add_argument("--probe", action="store_true", help="不开窗自检：逐个相机打开读帧并打印参数")
    parser.add_argument("--no-hik", action="store_true", help="不加载海康工业相机")
    parser.add_argument("--start", default="left", choices=list(ROLES) + [HIK],
                        help="启动时先调哪台相机（默认 left）")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    if not config_path.exists():
        print(f"错误：找不到配置文件 {config_path}", file=sys.stderr)
        return 1

    cfg = Config(config_path)
    enable_hik = not args.no_hik
    print(f"配置文件: {config_path}")

    if args.probe:
        return probe(cfg, enable_hik)

    session = Session(cfg, enable_hik, args.start)
    try:
        session.switch(session.current)
        while True:
            session.poll_trackbars()
            cv2.imshow(WINDOW, session.render())
            key = cv2.waitKey(20) & 0xFF

            if key in (27, ord("q")):
                if session.dirty:
                    print("已退出：有未保存修改，yaml 未更新（下次调完记得按 s）")
                else:
                    print("已退出：参数已保存")
                return 0
            if key in CAMERA_KEYS:
                session.switch(CAMERA_KEYS[key])
            elif key == ord("y"):
                session.toggle_yolo()
            elif key == ord("i"):
                session.prompt_values()
            elif key == ord("s"):
                # 保存后留在界面继续调，可反复按 s 覆盖写回
                if args.dry_run:
                    print("--dry-run：未写回 yaml")
                    for role in ROLES:
                        print(f"  {role}: " + ", ".join(
                            f"{k}={_fmt_number(session.usb_values[role][k])}" for k in USB_KEYS))
                    print("  hik: " + ", ".join(
                        f"{k}={_fmt_number(v)}" for k, v in session.hik_values.items()))
                    print("  yolo: " + ", ".join(
                        f"{k}={_fmt_number(session.yolo_values[k])}" for k in YOLO_TUNABLE_KEYS))
                    session.flash("--dry-run：未写回 yaml")
                else:
                    cfg.save(session.usb_values, session.hik_values, session.yolo_values)
                    session.dirty = False
                    print(f"已写回 {config_path}  —— 可继续调整，按 s 再次保存，按 q 退出")
                    session.flash(f"已写回 {config_path.name}，可继续调")
    except cv2.error as exc:
        print(f"OpenCV 窗口错误：{exc}\n（需要图形界面，纯 SSH 请用 --probe 或 VNC 连接）",
              file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n用户中断，未写回 yaml")
        return 0
    finally:
        session.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    sys.exit(main())
