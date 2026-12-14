#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""USB 摄像头绑定工具：把 left / right / back 三个角色的设备路径写进 sentry_xbh.yaml。

背景
----
本队三台 USB 相机是同型号 UVC（2ce3:c670 Alcorlink），对主机暴露的 VID / PID / 序列号
完全相同，因此 /dev/videoN 的编号会随插拔顺序、启动顺序漂移，程序靠编号区分左右后并不可靠。
真正稳定的标识只有 udev 生成的链接：

    /dev/v4l/by-id/...    相机带唯一序列号时才有区分度（与插哪个 USB 口无关）
    /dev/v4l/by-path/...  以 USB 物理端口为键，永远指向同一个口上的相机
                          （插拔 / 重启 / 枚举顺序变化都不影响，只有把相机换到别的口才需重跑本脚本）

本脚本先判断 by-id 是否唯一：唯一就用 by-id（端口无关），否则退化为 by-path（端口绑定）。

流程
----
1. 枚举所有 video4linux 采集节点（index0），取出每个节点的 by-path / by-id 链接；
2. 逐个打开预览，按 l / r / b 把当前画面标成 left / right / back；
3. 结束后自动改写 configs/sentry_xbh.yaml 的 usb_cameras 段（只动这一段，其余内容与注释原样保留）。

用法
----
    python3 train/bind_usb_cameras.py                # 预览 + 按键绑定，最后写 yaml
    python3 train/bind_usb_cameras.py --list         # 只打印设备清单，不预览、不写文件
    python3 train/bind_usb_cameras.py --dry-run      # 预览但不写 yaml
    python3 train/bind_usb_cameras.py --config configs/sentry_xbh.yaml
    python3 train/bind_usb_cameras.py --index 2      # 从第 3 台相机开始预览

按键
----
    l / r / b   把当前相机绑定为 left / right / back，并切到下一台
    n / 空格    跳过当前相机
    p           回到上一台
    d           保存并退出
    q / ESC     放弃修改退出
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sentry_xbh.yaml"

ROLES = ("left", "right", "back")
ROLE_KEYS = {ord("l"): "left", ord("r"): "right", ord("b"): "back"}

BY_PATH_DIR = Path("/dev/v4l/by-path")
BY_ID_DIR = Path("/dev/v4l/by-id")
SYSFS_VIDEO_DIR = Path("/sys/class/video4linux")

CAPTURE_SUFFIX = "-video-index0"
WINDOW = "bind_usb_cameras (l/r/b=bind  n=skip  p=prev  d=save  q=quit)"

# yaml 全局键 -> cv2 属性（与 io/usbcamera/usbcamera.cpp 设置的内容保持一致）
PARAM_PROPS = {
    "image_width": cv2.CAP_PROP_FRAME_WIDTH,
    "image_height": cv2.CAP_PROP_FRAME_HEIGHT,
    "usb_frame_rate": cv2.CAP_PROP_FPS,
    "usb_exposure": cv2.CAP_PROP_EXPOSURE,
    "usb_gamma": cv2.CAP_PROP_GAMMA,
    "usb_gain": cv2.CAP_PROP_GAIN,
    "usb_brightness": cv2.CAP_PROP_BRIGHTNESS,
    "usb_contrast": cv2.CAP_PROP_CONTRAST,
    "usb_saturation": cv2.CAP_PROP_SATURATION,
}

NUMERIC_KEYS = ("image_width", "image_height") + tuple(
    k for k in PARAM_PROPS if k.startswith("usb_")
)


# --------------------------------------------------------------------------- #
# 设备枚举
# --------------------------------------------------------------------------- #
class CameraInfo:
    """一个 v4l2 采集节点，以及它在 udev 下的稳定链接。"""

    def __init__(self, node, by_path, by_id):
        self.node = node      # /dev/videoN（真实节点）
        self.by_path = by_path  # list[str]，按 USB 物理口生成的链接
        self.by_id = by_id    # list[str]，按厂商/型号/序列号生成的链接

    def __repr__(self):
        return f"<CameraInfo {self.node} path={self.by_path} id={self.by_id}>"


def _collect_links(link_dir: Path) -> dict:
    """扫描 by-path / by-id 目录，返回 {真实节点: [链接路径...]}（只取 index0 采集节点）。"""
    mapping = {}
    if not link_dir.is_dir():
        return mapping
    for link in sorted(link_dir.iterdir()):
        if not link.name.endswith(CAPTURE_SUFFIX):
            continue
        try:
            node = str(link.resolve())
        except OSError:
            continue
        mapping.setdefault(node, []).append(str(link))
    return mapping


def _sysfs_capture_nodes() -> set:
    """兜底：没有 udev 链接时，用 sysfs 的 index==0 判断哪些 /dev/videoN 是采集节点。"""
    nodes = set()
    if not SYSFS_VIDEO_DIR.is_dir():
        return nodes
    for entry in sorted(SYSFS_VIDEO_DIR.iterdir()):
        try:
            if (entry / "index").read_text().strip() != "0":
                continue
        except OSError:
            continue
        dev = Path("/dev") / entry.name
        if dev.exists():
            nodes.add(str(dev))
    return nodes


def enumerate_cameras() -> list:
    """枚举所有采集节点，按 /dev/videoN 序号排序。"""
    by_path = _collect_links(BY_PATH_DIR)
    by_id = _collect_links(BY_ID_DIR)

    nodes = set(by_path) | set(by_id) | _sysfs_capture_nodes()
    if not nodes:
        return []

    def sort_key(node):
        m = re.search(r"(\d+)$", node)
        return int(m.group(1)) if m else 0

    return [
        CameraInfo(node, by_path.get(node, []), by_id.get(node, []))
        for node in sorted(nodes, key=sort_key)
    ]


def choose_identifier_mode(cameras: list) -> str:
    """by-id 唯一（每台一个互不相同的 by-id 链接）时用它，否则退化为 by-path。"""
    if not cameras:
        return "by-path"
    if not all(len(cam.by_id) == 1 for cam in cameras):
        return "by-path"
    if len({cam.by_id[0] for cam in cameras}) != len(cameras):
        return "by-path"
    return "by-id"


def device_identifier(cam: CameraInfo, mode: str) -> str:
    """返回写进 yaml 的设备路径。"""
    if mode == "by-id" and cam.by_id:
        return cam.by_id[0]
    if cam.by_path:
        return cam.by_path[0]
    return cam.node


def identifier_mode_reason(cameras: list, mode: str) -> str:
    if mode == "by-id":
        return "三相机的 by-id 互不相同（相机带唯一序列号），绑定后与 USB 插口无关"
    return (
        "相机无法用序列号区分（by-id 缺失或重复），改用 by-path：与 USB 物理口绑定，"
        "插拔 / 重启 / 枚举顺序变化都不影响，但换插口后需要重跑本脚本"
    )


# --------------------------------------------------------------------------- #
# yaml 读取 / 写回（只动 usb_cameras 段，保留注释与其它配置原样）
# --------------------------------------------------------------------------- #
def load_config(config_path: Path):
    """返回 (usb_cameras 映射, 全局数值参数)。优先用 PyYAML，缺失时退化为正则。"""
    text = config_path.read_text(encoding="utf-8")
    try:
        import yaml  # 可选依赖

        data = yaml.safe_load(text) or {}
        cameras = data.get("usb_cameras") or {}
        params = {k: data[k] for k in NUMERIC_KEYS if isinstance(data.get(k), (int, float))}
        return {str(k): str(v) for k, v in cameras.items() if v is not None}, params
    except Exception:
        return _regex_parse(text)


def _regex_parse(text: str):
    """无 PyYAML 时的最小解析：usb_cameras 首层映射 + 顶层数值参数。"""
    cameras, params = {}, {}
    in_block = False
    for line in text.splitlines():
        if re.match(r"^usb_cameras\s*:", line):
            in_block = True
            continue
        if in_block:
            m = re.match(r"^\s{1,4}([A-Za-z_]+)\s*:\s*(\S+)\s*(?:#.*)?$", line)
            if m and not line.startswith(("   ", " " * 5)):
                cameras[m.group(1)] = m.group(2).strip("'\"")
                continue
            if line.strip() and not line.startswith((" ", "\t")):
                in_block = False
        m = re.match(r"^(" + "|".join(NUMERIC_KEYS) + r")\s*:\s*(-?\d+(?:\.\d+)?)", line)
        if m:
            params[m.group(1)] = float(m.group(2))
    return cameras, params


def _find_block(text_lines: list):
    """定位顶层 usb_cameras: 块，返回 (start, stop)；块 = 标题行 + 后续缩进/空行。"""
    for i, line in enumerate(text_lines):
        if re.match(r"^usb_cameras\s*:", line):
            j = i + 1
            while j < len(text_lines):
                stripped = text_lines[j].strip()
                if stripped == "" or text_lines[j].startswith((" ", "\t")):
                    j += 1
                    continue
                break
            # 末尾的空行留给后面的内容，避免把段落间空行吃掉
            while j > i + 1 and text_lines[j - 1].strip() == "":
                j -= 1
            return i, j
    return None


def write_usb_cameras(config_path: Path, mapping: dict, mode: str) -> None:
    """把 {角色: 路径} 写进 yaml 的 usb_cameras 段，其余内容原样保留。"""
    text = config_path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=False)

    block = ["usb_cameras:"]
    for role in ROLES:
        if role in mapping:
            block.append(f"  {role}: {mapping[role]}")
    for role, path in mapping.items():
        if role not in ROLES:
            block.append(f"  {role}: {path}")

    span = _find_block(lines)
    if span is None:
        if lines and lines[-1].strip() != "":
            lines.append("")
        lines.append("#####-----USB相机设备绑定-----#####")
        lines.append(
            "# 由 train/bind_usb_cameras.py 标定后自动写入（by-id 优先，无序列号时用 by-path）"
        )
        lines.extend(block)
    else:
        start, stop = span
        lines[start:stop] = block

    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# 预览
# --------------------------------------------------------------------------- #
def open_capture(path: str, params: dict):
    """按生产代码的方式打开相机（V4L2 + MJPG + yaml 全局参数）。"""
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
    for key, prop in PARAM_PROPS.items():
        if key in params:
            cap.set(prop, params[key])
    return cap


def placeholder(path: str, message: str) -> np.ndarray:
    canvas = np.zeros((320, 960, 3), np.uint8)
    cv2.putText(canvas, "CANNOT OPEN CAMERA", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.putText(canvas, path, (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(canvas, message, (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1)
    cv2.putText(canvas, "n=skip  p=prev  d=save  q=quit", (30, 260),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
    return canvas


def draw_overlay(img: np.ndarray, cam: CameraInfo, idx: int, total: int,
                 current_role: str, message: str) -> np.ndarray:
    canvas = img.copy()
    lines = [
        (f"[{idx + 1}/{total}] {cam.node}", (0, 255, 255)),
        (f"by-path: {cam.by_path[0] if cam.by_path else '(none)'}", (200, 200, 200)),
        (f"by-id:   {cam.by_id[0] if cam.by_id else '(none)'}", (200, 200, 200)),
        (f"role:    {current_role or 'unassigned'}", (0, 255, 0) if current_role else (0, 0, 255)),
    ]
    y = 26
    for text, color in lines:
        cv2.putText(canvas, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
        y += 24
    cv2.putText(canvas, message or "l=left  r=right  b=back  n=skip  p=prev  d=save  q=quit",
                (10, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1)
    return canvas


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def print_table(cameras: list, mode: str, mapping: dict) -> None:
    bound = {path: role for role, path in mapping.items()}
    print("\n发现的采集节点：")
    print(f"  {'设备节点':<14}{'yaml 路径':<70}{'当前角色'}")
    for cam in cameras:
        ident = device_identifier(cam, mode)
        role = bound.get(ident, "-")
        print(f"  {cam.node:<14}{ident:<70}{role}")
    print()


def bind_interactive(cameras: list, mode: str, mapping: dict, params: dict, start: int) -> dict | None:
    """逐个预览，返回绑定结果；用户放弃时返回 None。"""
    result = dict(mapping)  # 先继承 yaml 里已有的绑定，未重新指定的角色保持原值
    idx = max(0, min(start, len(cameras) - 1))
    action = "next"
    message = ""
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    while 0 <= idx < len(cameras):
        if action == "prev":
            idx -= 1
            if idx < 0:
                idx = 0
                message = "已经是第一台"
        cam = cameras[idx]
        path = device_identifier(cam, mode)
        cap = open_capture(path, params)

        if cap is None:
            message = "打开失败：检查相机是否已插好、是否被其它进程占用（sentry_xbh 先关掉）"
        else:
            message = ""
        current_role = next((r for r, p in result.items() if p == path), "")

        while True:
            if cap is None:
                canvas = placeholder(path, message)
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    canvas = placeholder(path, "读帧失败：相机可能已掉线或被占用")
                else:
                    canvas = draw_overlay(frame, cam, idx, len(cameras), current_role, message)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(30) & 0xFF

            if key in (ord("q"), 27):
                if cap is not None:
                    cap.release()
                cv2.destroyAllWindows()
                return None
            if key in ROLE_KEYS:
                role = ROLE_KEYS[key]
                for other, p in list(result.items()):
                    if other != role and p == path:
                        del result[other]
                if role in result and result[role] != path:
                    print(f"注意：{role} 原绑定 {result[role]} 被改为 {path}")
                result[role] = path
                current_role = role
                print(f"已绑定 {role} -> {path}")
                action = "next"
                break
            if key in (ord("n"), ord(" "), 13):
                action = "next"
                break
            if key == ord("p"):
                action = "prev"
                break
            if key == ord("d"):
                if cap is not None:
                    cap.release()
                cv2.destroyAllWindows()
                return result

        if cap is not None:
            cap.release()
        if action == "next":
            idx += 1

    cv2.destroyAllWindows()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="USB 摄像头角色绑定（写入 sentry_xbh.yaml 的 usb_cameras）")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="yaml 配置文件路径")
    parser.add_argument("--list", action="store_true", help="只打印设备清单，不预览、不写文件")
    parser.add_argument("--dry-run", action="store_true", help="预览并绑定，但不写回 yaml")
    parser.add_argument("--index", type=int, default=0, help="从第几台相机开始预览（0 起）")
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else (PROJECT_ROOT / args.config)
    if not config_path.exists():
        print(f"错误：找不到配置文件 {config_path}", file=sys.stderr)
        return 1

    cameras = enumerate_cameras()
    if not cameras:
        print("错误：没有找到任何 video4linux 采集节点（/dev/video*）", file=sys.stderr)
        return 1

    mapping, params = load_config(config_path)
    mode = choose_identifier_mode(cameras)

    print(f"配置文件: {config_path}")
    print(f"标识方式: {mode} -> {identifier_mode_reason(cameras, mode)}")
    print_table(cameras, mode, mapping)

    if args.list:
        return 0

    result = bind_interactive(cameras, mode, mapping, params, args.index)
    if result is None:
        print("已放弃，yaml 未修改")
        return 0

    print("\n最终绑定：")
    for role in ROLES:
        print(f"  {role:<6}{result.get(role, '(未设置，运行时会打不开)')}")

    missing = [r for r in ROLES if r not in result]
    if missing:
        print(f"警告：{', '.join(missing)} 尚未绑定", file=sys.stderr)

    if args.dry_run:
        print("--dry-run：未写回 yaml")
        return 0

    write_usb_cameras(config_path, result, mode)
    print(f"已写回 {config_path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    sys.exit(main())
