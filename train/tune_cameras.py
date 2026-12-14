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

写回策略
--------
  USB：每台最终值全部写进 usb_camera_params.<角色>（9 个键都写全），
       顶层 image_width / usb_exposure 等全局键保持不动，只作默认值
  工业相机：exposure_ms / gain 直接改写顶层同名键（保留行尾注释）

用法
----
    python3 train/tune_cameras.py                     # 调参，按 s 保存（不退出，可反复保存），q 退出
    python3 train/tune_cameras.py --dry-run           # 只调不写盘
    python3 train/tune_cameras.py --probe             # 不开窗，逐个相机试开+读帧+打印参数
    python3 train/tune_cameras.py --no-hik            # 不加载海康工业相机（无 MVS SDK 时用）
    python3 train/tune_cameras.py --config configs/sentry_xbh.yaml

按键
----
    1 / 2 / 3   切到 left / right / back         4   切到海康工业相机
    i           直接输入数值（终端里敲 key=value，回车取消）
    s           保存到 yaml，然后继续调（可反复保存）
    q / ESC     退出（退出时若有未保存修改会提示）
"""

from __future__ import annotations

import argparse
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

    def __init__(self, key, prop, lo, hi, step):
        self.key = key
        self.prop = prop      # USB: cv2.CAP_PROP_*；工业相机: MVS 属性名字符串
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


USB_PARAMS = [
    Param("usb_exposure", cv2.CAP_PROP_EXPOSURE, 1, 2000, 1),
    Param("usb_gamma", cv2.CAP_PROP_GAMMA, 1, 400, 1),
    Param("usb_gain", cv2.CAP_PROP_GAIN, 0, 255, 1),
    Param("usb_brightness", cv2.CAP_PROP_BRIGHTNESS, -128, 127, 1),
    Param("usb_contrast", cv2.CAP_PROP_CONTRAST, 0, 255, 1),
    Param("usb_saturation", cv2.CAP_PROP_SATURATION, 0, 255, 1),
]

HIK_PARAMS = [
    Param("exposure_ms", "ExposureTime", 0.1, 50.0, 0.1),
    Param("gain", "Gain", 0.0, 30.0, 0.1),
]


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

    # ---------------------------- 读 ---------------------------- #
    def _load(self) -> dict:
        try:
            import yaml  # 可选依赖

            return yaml.safe_load(self.text) or {}
        except Exception:
            return _fallback_parse(self.text)

    # ---------------------------- 写 ---------------------------- #
    def save(self, usb_values: dict, hik_values: dict) -> None:
        text = _replace_top_block(self.text, "usb_camera_params", _usb_params_block(usb_values))
        text = _replace_scalar(text, "exposure_ms", _fmt_number(hik_values["exposure_ms"]))
        text = _replace_scalar(text, "gain", _fmt_number(hik_values["gain"]))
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
    def rebuild_trackbars(self) -> None:
        if self._window_ready:  # 窗口还没建时 destroyWindow 会刷一条 GTK 报错，这里跳过
            cv2.destroyWindow(WINDOW)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        self._window_ready = True
        cv2.resizeWindow(WINDOW, 900, 420)
        values = self.values()
        self.last_pos = {}
        for param in self.params():
            pos = param.pos_of(values[param.key])
            self.last_pos[param.key] = pos
            cv2.createTrackbar(param.key, WINDOW, pos,
                               int(round((param.hi - param.lo) / param.step)), lambda _v: None)

    def poll_trackbars(self) -> None:
        values = self.values()
        for param in self.params():
            pos = cv2.getTrackbarPos(param.key, WINDOW)
            if pos < 0 or pos == self.last_pos.get(param.key):
                continue
            self.last_pos[param.key] = pos
            value = param.value_of(pos)
            values[param.key] = value
            self.apply_one(param, value)
            self.dirty = True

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
    def render(self) -> np.ndarray:
        frame = self.hik.read() if self.current == HIK else self.usb.read()
        if frame is None:
            canvas = np.zeros((420, 900, 3), np.uint8)
            cv2.putText(canvas, "NO IMAGE", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
            if self.message:
                cv2.putText(canvas, self.message[:80], (30, 210),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
        else:
            scale = min(1.0, 900 / max(1, frame.shape[1]))
            canvas = frame if scale >= 1.0 else cv2.resize(frame, dsize=None, fx=scale, fy=scale,
                                                           interpolation=cv2.INTER_AREA)
            canvas = np.ascontiguousarray(canvas)

        h, w = canvas.shape[:2]
        lines = [
            (f"[{self.current}] {self.title()}", (0, 255, 255)),
            ("1=left 2=right 3=back 4=hikrobot   i=输入数值   s=保存(不退出)   q/ESC=退出",
             (0, 255, 0)),
        ]
        values = self.values()
        pairs = [f"{p.key}={p.fmt(values[p.key])}" for p in self.params()]
        for i in range(0, len(pairs), 3):
            lines.append(("   ".join(pairs[i:i + 3]), (200, 200, 200)))
        if self.dirty:
            lines.append(("● 有未保存修改（按 s 写回，按 q 退出）", (0, 200, 255)))
        if self.notice_text and time.time() < self.notice_until:
            lines.append((self.notice_text, (0, 255, 0)))
        if self.message:
            lines.append((f"!! {self.message}", (0, 0, 255)))

        y = 24
        for text, color in lines:
            cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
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
                    session.flash("--dry-run：未写回 yaml")
                else:
                    cfg.save(session.usb_values, session.hik_values)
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
