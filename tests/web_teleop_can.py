#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""局域网网页遥控（工业相机预览 + SocketCAN 底盘/云台指令）

功能
----
* 在 0.0.0.0:1727 提供网页控制界面（局域网内任意设备可访问）
* 取工业相机画面并以 MJPEG 推送到网页
    - 自动模式：优先海康 MVS SDK（/opt/MVS），失败回退 OpenCV/UVC
    - 网页可随时切换 auto / mvs / uvc
    - 网页可实时调整曝光与增益（MVS 走 MV_CC_SetFloatValue，UVC 走 V4L2）
      拖动滑条即生效，无需重启脚本
* 把网页的鼠标/键盘输入转换成底盘 vx、vy 与云台 yaw、pitch
    - 指针锁定后鼠标移动 -> yaw/pitch（角度累加，int16 / 100 编码）
    - yaw 默认反向；且**不设软件限位**：转过 +180 立刻从 -180 继续，可无限连续转
    - pitch 仍按 --pitch-min / --pitch-max 限位（云台机械限位必须保护）
    - W/S -> vx，A/D -> vy，Shift 加速
    - 鼠标左键按下 -> shoot_flag = 1；同时 control_flag 保持 1
* 通过 SocketCAN（默认 can0，1 Mbit/s）以 100 Hz 下发 8 字节标准帧

协议（与 Navigation/test/test_navigation/src/test_navigation.cpp 一致）
--------------------------------------------------------------------
    frame.data[0] bit0 = control_flag, bit1 = shoot_flag
    frame.data[1..2]  = yaw   int16 大端，单位 0.01 度
    frame.data[3..4]  = pitch int16 大端，单位 0.01 度
    frame.data[5..7]  = vx / vy 各 12 位补码打包，单位 1/200 m/s
                        vx_raw = (d5 << 4) | (d6 >> 4)
                        vy_raw = ((d6 & 0x0F) << 8) | d7

回传（下位机 -> 网页，解析方式与 io/cboard.cpp + io/socketcan.hpp 一致）
--------------------------------------------------------------------
下位机只持续上报四元数，没有"实际 yaw/pitch/速度"的反馈帧。
因此网页上的实际姿态全部由四元数换算（与 Solver 的做法一致：
R_gimbal2world = MᵀQM 后取 Z-Y-X 欧拉角；本车 M = 单位阵，故与 IMU 体系相同）：

    0x100  四元数：x,y,z,w 各 int16 大端 / 1e4，模长须在 1 ± 1e-2 内
    0x101  弹速/模式（可选，未收到则显示 —）：
           d0..1 弹速 int16 /1e2，d2 mode，d4..5 ft_angle /1e4
           （d3 为历史遗留字节：原哨兵双枪口 shoot_mode，视觉侧已不再解析，仅原样显示）

ID 可用 --rx-quat-id / --rx-speed-id 改，收到其它 ID 的帧直接忽略。
--rx-feedback-id 默认 0 表示不监听；仅当以后下位机新增反馈帧时才需要填。

注意：IMU 的 yaw 零点等于上电瞬间的朝向，与网页指令 yaw 的零点不同，
两者相减只反映跟踪趋势，不代表绝对偏差（pitch 同理，还多一个安装倾角）。

落点参考线（弹道下坠标定）
--------------------------
* 画面中心叠加三根短横线（类似倍镜分划，无放大效果），**纯网页 canvas 叠加层**，
  不画进视频帧，因此录像/截图里不会有
* 每根线可调：上下位置（画面高度百分比，正数在中心下方）、长度（画面宽度百分比）、
  粗细（屏幕像素）；缩放窗口时按 object-fit: contain 的实际显示区域换算，不会跑位
* 网页可一键隐藏；参数改动实时生效，并写入 tests/web_teleop_reticle.json
  （--reticle-file 可改路径，--no-reticle-save 关闭读写），下次启动自动恢复

安全策略
--------
* 页面失焦 / 指针解锁 / 页面隐藏 / 收到急停 / 客户端断开
  -> control_flag = 0、shoot_flag = 0、vx = vy = 0
* 超过 --watchdog 秒没有收到网页输入，自动进入上述停止状态
* 程序退出前连续下发若干帧零指令

用法
----
    python3 web_teleop_can.py                       # can0 + 0xFF，相机自动
    python3 web_teleop_can.py --setup-can           # 先以 1M 拉起 can0（需 root）
    python3 web_teleop_can.py --no-can              # 只跑网页与相机（不发 CAN）
    python3 web_teleop_can.py --no-rx               # 关闭下位机回传显示
    python3 web_teleop_can.py --camera uvc --uvc-index 0
    candump -t d can0,0FF:7FF                       # 另开终端观察下发报文
    candump -t d can0,100:1FF                       # 观察回传四元数(0x100)/弹速(0x101)
"""

import argparse
import json
import math
import os
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #


def clamp(value, low, high):
    return low if value < low else high if value > high else value


def wrap_deg(deg):
    """角度折回 [-180, 180)。

    yaw 不设软件限位：转过 +180 立刻从 -180 继续，反之亦然，
    这样云台可以一圈圈连续转，不会被卡在 ±180 上。
    """
    return (deg + 180.0) % 360.0 - 180.0


def encode_motion_frame(control, shoot, yaw_deg, pitch_deg, vx, vy, flip_y=True):
    """按协议打包 8 字节运动/云台指令（vx、vy 单位 m/s，yaw、pitch 单位度）"""
    yaw_raw = int(round(yaw_deg * 100.0))
    pitch_raw = int(round(pitch_deg * 100.0))
    yaw_raw = clamp(yaw_raw, -32768, 32767)
    pitch_raw = clamp(pitch_raw, -32768, 32767)

    # 下位机对 vy 的符号约定与网页/导航侧相反，与 test_navigation.cpp 一致地取反
    if flip_y:
        vy = -vy
    vx_raw = clamp(int(round(vx * 200.0)), -2048, 2047) & 0x0FFF
    vy_raw = clamp(int(round(vy * 200.0)), -2048, 2047) & 0x0FFF

    data = bytearray(8)
    data[0] = (0x01 if control else 0x00) | (0x02 if shoot else 0x00)
    data[1] = (yaw_raw >> 8) & 0xFF
    data[2] = yaw_raw & 0xFF
    data[3] = (pitch_raw >> 8) & 0xFF
    data[4] = pitch_raw & 0xFF
    data[5] = (vx_raw >> 4) & 0xFF
    data[6] = ((vx_raw & 0x0F) << 4) | ((vy_raw >> 8) & 0x0F)
    data[7] = vy_raw & 0xFF
    return bytes(data)


# --------------------------------------------------------------------------- #
# 回传解析（与 io/cboard.cpp 的 callback 逐位对应）
# --------------------------------------------------------------------------- #


def _s16_be(hi, lo):
    """两字节大端 -> 有符号 16 位（等价先拼 uint16 再窄化，避免实现定义行为）"""
    value = ((hi & 0xFF) << 8) | (lo & 0xFF)
    return value - 0x10000 if value & 0x8000 else value


def _s12(raw):
    """12 位补码符号扩展（对应 C++ 里的 if (raw & 0x800) raw |= 0xF000）"""
    raw &= 0x0FFF
    return raw - 0x1000 if raw & 0x0800 else raw


def decode_quaternion_frame(data):
    """0x100：x,y,z,w 各 int16 / 1e4，模长明显不为 1 视为脏数据（与 CBoard 一致）"""
    if len(data) < 8:
        return None
    x = _s16_be(data[0], data[1]) / 1e4
    y = _s16_be(data[2], data[3]) / 1e4
    z = _s16_be(data[4], data[5]) / 1e4
    w = _s16_be(data[6], data[7]) / 1e4
    norm = x * x + y * y + z * z + w * w
    if norm < 1e-6 or abs(norm - 1.0) > 1e-2:
        return None
    return {
        "w": round(w, 4), "x": round(x, 4), "y": round(y, 4), "z": round(z, 4),
        "norm": round(norm, 4), "t": time.monotonic(),
    }


def decode_bullet_speed_frame(data):
    """0x101：弹速 int16/1e2，mode，d3（历史遗留字节），ft_angle int16/1e4"""
    if len(data) < 6:
        return None
    return {
        "speed": round(_s16_be(data[0], data[1]) / 100.0, 2),
        "mode": int(data[2]),
        "d3": int(data[3]),
        "ft_angle": round(_s16_be(data[4], data[5]) / 1e4, 4),
        "t": time.monotonic(),
    }


def decode_feedback_frame(data):
    """回传帧：control/shoot + 实际 yaw/pitch(0.01°) + vx/vy(1/200 m/s)"""
    if len(data) < 8:
        return None
    vx_raw = (data[5] << 4) | ((data[6] >> 4) & 0x0F)
    vy_raw = ((data[6] & 0x0F) << 8) | data[7]
    return {
        "control": (data[0] >> 0) & 0x01,
        "shoot": (data[0] >> 1) & 0x01,
        "yaw": round(_s16_be(data[1], data[2]) / 100.0, 2),
        "pitch": round(_s16_be(data[3], data[4]) / 100.0, 2),
        "vx": round(_s12(vx_raw) / 200.0, 3),
        "vy": round(_s12(vy_raw) / 200.0, 3),
        "t": time.monotonic(),
    }


def quat_to_euler(w, x, y, z):
    """单位四元数 -> (yaw, pitch, roll)，Z-Y-X 顺序，单位度"""
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return (round(math.degrees(yaw), 2),
            round(math.degrees(pitch), 2),
            round(math.degrees(roll), 2))


def local_ipv4_list():
    ips = set()
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.settimeout(0.2)
        probe.connect(("8.8.8.8", 80))
        ips.add(probe.getsockname()[0])
        probe.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #


class Config(object):
    def __init__(self, args):
        self.host = args.host
        self.port = args.port

        # CAN
        self.can_interface = args.can_interface
        self.can_id = args.can_id
        self.can_bitrate = args.can_bitrate
        self.setup_can = args.setup_can
        self.no_can = args.no_can
        self.send_hz = args.send_hz
        self.flip_y = not args.no_flip_y

        # 回传（下位机 -> 网页）
        self.no_rx = args.no_rx
        self.rx_quat_id = args.rx_quat_id
        self.rx_speed_id = args.rx_speed_id
        self.rx_feedback_id = args.rx_feedback_id

        # 相机
        self.camera = args.camera
        self.exposure_ms = args.exposure_ms
        self.gain = args.gain
        self.hik_fps = args.hik_fps
        self.uvc_index = args.uvc_index
        self.uvc_width = args.uvc_width
        self.uvc_height = args.uvc_height
        self.uvc_fps = args.uvc_fps
        self.stream_width = args.stream_width
        self.jpeg_quality = args.jpeg_quality

        # 控制量
        self.watchdog = args.watchdog
        self.max_speed = args.max_speed
        self.pitch_min = args.pitch_min
        self.pitch_max = args.pitch_max
        self.invert_yaw = args.invert_yaw
        self.invert_pitch = args.invert_pitch

        # 落点参考线（网页 canvas 叠加，不烧进视频帧）
        self.reticle_file = args.reticle_file
        self.reticle_save = not args.no_reticle_save


# --------------------------------------------------------------------------- #
# 控制状态
# --------------------------------------------------------------------------- #


class TeleopState(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()

        self.control = False
        self.shoot = False
        self.yaw = 0.0
        self.pitch = 0.0
        self.vx = 0.0
        self.vy = 0.0

        self.sensitivity = 0.08  # 度 / 像素
        self.speed_cmd = 1.0     # m/s
        self.last_input = 0.0
        self.last_reason = "boot"
        self.inputs = 0
        self.invert_yaw = cfg.invert_yaw
        self.invert_pitch = cfg.invert_pitch

    def stop(self, reason="stop"):
        with self.lock:
            self.control = False
            self.shoot = False
            self.vx = 0.0
            self.vy = 0.0
            self.last_reason = reason

    def reset_view(self, reason="reset"):
        with self.lock:
            self.yaw = 0.0
            self.pitch = 0.0
            self.last_reason = reason

    def apply_input(self, payload):
        now = time.monotonic()
        cfg = self.cfg

        active = bool(payload.get("active", True))
        keys = payload.get("keys") or {}
        if not isinstance(keys, dict):
            keys = {}

        if not active:
            self.stop("client-inactive")
            with self.lock:
                self.last_input = now
            return

        try:
            sens = clamp(float(payload.get("sensitivity", 0.08)), 0.005, 1.0)
        except (TypeError, ValueError):
            sens = 0.08
        try:
            speed = clamp(float(payload.get("speed", 1.0)), 0.0, cfg.max_speed)
        except (TypeError, ValueError):
            speed = 1.0
        try:
            yaw_px = float(payload.get("yaw_px", 0.0))
            pitch_px = float(payload.get("pitch_px", 0.0))
        except (TypeError, ValueError):
            yaw_px = pitch_px = 0.0

        with self.lock:
            # 网页/命令行可实时切换方向（不发送该字段则沿用上次设置）
            if payload.get("invert_yaw") is not None:
                self.invert_yaw = bool(payload.get("invert_yaw"))
            if payload.get("invert_pitch") is not None:
                self.invert_pitch = bool(payload.get("invert_pitch"))

            k_yaw = -1.0 if self.invert_yaw else 1.0
            k_pitch = -1.0 if self.invert_pitch else 1.0
            # 鼠标：右移 yaw 增大（反向时减小），下移 pitch 减小（反向时增大）
            # yaw 不限位，只在 ±180 处回绕，可以无限连续转
            self.yaw = wrap_deg(self.yaw + yaw_px * sens * k_yaw)
            self.pitch = clamp(self.pitch - pitch_px * sens * k_pitch,
                               cfg.pitch_min, cfg.pitch_max)

            vx = (1.0 if keys.get("w") else 0.0) - (1.0 if keys.get("s") else 0.0)
            vy = (1.0 if keys.get("d") else 0.0) - (1.0 if keys.get("a") else 0.0)
            if vx and vy:  # 斜向不加速
                vx *= 0.70710678
                vy *= 0.70710678
            boost = 1.5 if keys.get("shift") else 1.0
            vx *= speed * boost
            vy *= speed * boost
            norm = math.hypot(vx, vy)
            if norm > cfg.max_speed:
                k = cfg.max_speed / norm
                vx *= k
                vy *= k

            self.vx = vx
            self.vy = vy
            self.shoot = bool(payload.get("fire"))
            self.control = True
            self.sensitivity = sens
            self.speed_cmd = speed
            self.last_input = now
            self.inputs += 1

    def snapshot(self, watchdog):
        now = time.monotonic()
        with self.lock:
            if self.control and (now - self.last_input) > watchdog:
                self.control = False
                self.shoot = False
                self.vx = 0.0
                self.vy = 0.0
                self.last_reason = "watchdog"
            age = (now - self.last_input) if self.last_input else 999.0
            return {
                "control": self.control,
                "shoot": self.shoot,
                "yaw": round(self.yaw, 3),
                "pitch": round(self.pitch, 3),
                "vx": round(self.vx, 3),
                "vy": round(self.vy, 3),
                "sensitivity": round(self.sensitivity, 4),
                "speed": round(self.speed_cmd, 3),
                "input_age": round(age, 3),
                "inputs": self.inputs,
                "last_reason": self.last_reason,
                "invert_yaw": self.invert_yaw,
                "invert_pitch": self.invert_pitch,
            }


# --------------------------------------------------------------------------- #
# 落点参考线（网页 canvas 叠加层，不烧进视频帧）
# --------------------------------------------------------------------------- #

RETICLE_LINES = 3
RETICLE_Y_RANGE = (-45.0, 45.0)      # 上下位置：画面高度百分比，正 = 中心下方
RETICLE_LEN_RANGE = (2.0, 60.0)      # 线长：画面宽度百分比
RETICLE_THICK_RANGE = (1.0, 20.0)    # 线粗：屏幕像素


def default_reticle():
    """默认三根横线：中心下方等距排布、越靠下越长，形似倍镜分划"""
    return {
        "enabled": True,
        "lines": [
            {"y": 3.0, "len": 10.0, "thick": 3.0},
            {"y": 7.0, "len": 14.0, "thick": 3.0},
            {"y": 11.0, "len": 18.0, "thick": 3.0},
        ],
    }


def _num(value, default):
    """宽松转 float，NaN / inf / 类型错误一律回退默认值"""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(val) or math.isinf(val):
        return default
    return val


class ReticleState(object):
    """三根落点参考线的参数：内存态 + JSON 持久化（改动即写盘）

    网页每次拖动滑条都会 POST 一次，量很小（一个几百字节的 JSON），
    前端已做去抖，直接重写文件即可，不必再搞延迟落盘。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.Lock()
        self.path = cfg.reticle_file or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "web_teleop_reticle.json")
        self.data = default_reticle()
        self._load()

    # -- 持久化 ---------------------------------------------------------- #
    def _load(self):
        if not self.cfg.reticle_save:
            return
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except FileNotFoundError:
            return
        except Exception as e:
            print("[reticle] 读取 %s 失败: %s" % (self.path, e))
            return
        self.data = self._sanitize(raw, self.data)
        print("[reticle] 已恢复参考线参数 %s" % self.path)

    def save(self):
        if not self.cfg.reticle_save:
            return
        with self.lock:
            payload = {"enabled": self.data["enabled"],
                       "lines": [dict(line) for line in self.data["lines"]]}
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        except Exception as e:
            print("[reticle] 写入 %s 失败: %s" % (self.path, e))

    # -- 校验 ------------------------------------------------------------ #
    @staticmethod
    def _sanitize(raw, base):
        """以 base 为底、用 raw 覆盖并限幅；非法字段丢弃，避免滑条乱跳"""
        result = {"enabled": bool(base["enabled"]),
                  "lines": [dict(line) for line in base["lines"]]}
        if not isinstance(raw, dict):
            return result
        if raw.get("enabled") is not None:
            result["enabled"] = bool(raw.get("enabled"))

        lines = raw.get("lines")
        if isinstance(lines, list):
            for i, item in enumerate(lines[:RETICLE_LINES]):
                if not isinstance(item, dict):
                    continue
                line = result["lines"][i]
                line["y"] = round(clamp(_num(item.get("y"), line["y"]),
                                        *RETICLE_Y_RANGE), 2)
                line["len"] = round(clamp(_num(item.get("len"), line["len"]),
                                          *RETICLE_LEN_RANGE), 2)
                line["thick"] = round(clamp(_num(item.get("thick"), line["thick"]),
                                            *RETICLE_THICK_RANGE), 1)
        return result

    # -- 对外 ------------------------------------------------------------ #
    def snapshot(self):
        with self.lock:
            return {
                "enabled": bool(self.data["enabled"]),
                "lines": [dict(line) for line in self.data["lines"]],
                "file": os.path.basename(self.path),
                "saved": bool(self.cfg.reticle_save),
            }

    def update(self, payload):
        """网页下发参数；payload 带 reset=true 时先回到默认再覆盖"""
        reset = bool(payload.get("reset")) if isinstance(payload, dict) else False
        with self.lock:
            base = default_reticle() if reset else self.data
            self.data = self._sanitize(payload, base)
        self.save()
        return self.snapshot()


# --------------------------------------------------------------------------- #
# 视频帧分发（MJPEG）
# --------------------------------------------------------------------------- #


class FrameHub(object):
    def __init__(self):
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._fps = 0.0
        self._last = 0.0
        self._backend = "-"
        self._width = 0
        self._height = 0
        self._error = ""

    def _touch_fps(self, now):
        if self._last:
            dt = now - self._last
            if 0.001 < dt < 10.0:
                inst = 1.0 / dt
                self._fps = inst if self._fps <= 0.1 else self._fps * 0.85 + inst * 0.15
        self._last = now

    def publish(self, jpeg, width, height, backend):
        now = time.monotonic()
        with self._cond:
            self._jpeg = jpeg
            self._seq += 1
            self._width = width
            self._height = height
            self._backend = backend
            self._touch_fps(now)
            self._cond.notify_all()

    def set_error(self, error):
        with self._cond:
            self._error = error or ""

    def set_backend(self, backend):
        with self._cond:
            self._backend = backend

    def info(self):
        with self._cond:
            return {
                "backend": self._backend,
                "width": self._width,
                "height": self._height,
                "fps": round(self._fps, 2),
                "error": self._error,
            }

    def wait(self, last_seq, timeout=1.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            if self._seq == last_seq:
                return last_seq, None
            return self._seq, self._jpeg


# --------------------------------------------------------------------------- #
# 相机
# --------------------------------------------------------------------------- #


class CameraError(RuntimeError):
    pass


_MVS_MODULE = None


def _import_mvs():
    """加载海康 MVS 官方 Python 封装（ctypes 方式，无需编译）"""
    global _MVS_MODULE
    if _MVS_MODULE is not None:
        return _MVS_MODULE

    if not os.environ.get("MVCAM_COMMON_RUNENV"):
        if os.path.isdir("/opt/MVS/lib"):
            os.environ["MVCAM_COMMON_RUNENV"] = "/opt/MVS/lib"

    roots = [
        "/opt/MVS/Samples/64/Python/MvImport",
        "/opt/MVS/Samples/32/Python/MvImport",
        os.path.join(os.environ.get("MVCAM_COMMON_RUNENV", ""), "Samples", "Python", "MvImport"),
    ]
    for root in roots:
        if os.path.isfile(os.path.join(root, "MvCameraControl_class.py")):
            if root not in sys.path:
                sys.path.insert(0, root)
            import importlib

            _MVS_MODULE = importlib.import_module("MvCameraControl_class")
            return _MVS_MODULE

    raise CameraError("未找到海康 MVS Python 包（需要 /opt/MVS/Samples/64/Python/MvImport）")


class MvsCamera(object):
    name = "mvs"
    param_hint = "曝光 ms / 增益"

    def __init__(self, cfg):
        self.cfg = cfg
        self.mv = None
        self.cam = None
        self._created = False
        self._opened = False
        self._grabbing = False

        try:
            mv = _import_mvs()
            self.mv = mv
            self.cam = mv.MvCamera()

            try:
                mv.MvCamera.MV_CC_Initialize()
            except Exception:
                pass

            devices = mv.MV_CC_DEVICE_INFO_LIST()
            layer = mv.MV_GIGE_DEVICE | mv.MV_USB_DEVICE
            ret = mv.MvCamera.MV_CC_EnumDevices(layer, devices)
            if ret != 0:
                raise CameraError("MV_CC_EnumDevices 失败 0x%x" % (ret & 0xFFFFFFFF))
            if devices.nDeviceNum == 0:
                raise CameraError("MVS 未发现相机")

            # 优先 USB3 相机（现场用的是 USB 工业相机），否则取第一台
            index = 0
            layer_type = None
            for i in range(devices.nDeviceNum):
                info = mv.cast(devices.pDeviceInfo[i], mv.POINTER(mv.MV_CC_DEVICE_INFO)).contents
                if info.nTLayerType == mv.MV_USB_DEVICE:
                    index = i
                    layer_type = info.nTLayerType
                    break
            if layer_type is None:
                info = mv.cast(devices.pDeviceInfo[0], mv.POINTER(mv.MV_CC_DEVICE_INFO)).contents
                layer_type = info.nTLayerType
                index = 0
            info = mv.cast(devices.pDeviceInfo[index], mv.POINTER(mv.MV_CC_DEVICE_INFO)).contents

            ret = self.cam.MV_CC_CreateHandle(info)
            if ret != 0:
                raise CameraError("MV_CC_CreateHandle 失败 0x%x" % (ret & 0xFFFFFFFF))
            self._created = True

            ret = self.cam.MV_CC_OpenDevice(mv.MV_ACCESS_Exclusive, 0)
            if ret != 0:
                raise CameraError("MV_CC_OpenDevice 失败 0x%x" % (ret & 0xFFFFFFFF))
            self._opened = True

            if layer_type in (getattr(mv, "MV_GIGE_DEVICE", -1),):
                try:
                    packet = self.cam.MV_CC_GetOptimalPacketSize()
                    if int(packet) > 0:
                        self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", int(packet))
                except Exception:
                    pass

            self._set_enum("TriggerMode", mv.MV_TRIGGER_MODE_OFF)
            self._set_enum("ExposureAuto", mv.MV_EXPOSURE_AUTO_MODE_OFF)
            self._set_enum("GainAuto", mv.MV_GAIN_MODE_OFF)
            self._set_enum("BalanceWhiteAuto", mv.MV_BALANCEWHITE_AUTO_CONTINUOUS)
            self._set_float("ExposureTime", cfg.exposure_ms * 1000.0)
            self._set_float("Gain", cfg.gain)
            try:
                self.cam.MV_CC_SetBoolValue("AcquisitionFrameRateEnable", True)
            except Exception:
                pass
            self._set_float("AcquisitionFrameRate", cfg.hik_fps)

            ret = self.cam.MV_CC_StartGrabbing()
            if ret != 0:
                raise CameraError("MV_CC_StartGrabbing 失败 0x%x" % (ret & 0xFFFFFFFF))
            self._grabbing = True
            self.name = "mvs"
        except Exception:
            self.close()
            raise

    # -- SDK 参数设置（失败不影响取流） ---------------------------------- #
    def _set_enum(self, key, value):
        try:
            ret = self.cam.MV_CC_SetEnumValue(key, value)
            if ret != 0:
                print("[camera] SetEnumValue(%s) -> 0x%x" % (key, ret & 0xFFFFFFFF))
        except Exception:
            pass

    def _set_float(self, key, value):
        try:
            ret = self.cam.MV_CC_SetFloatValue(key, float(value))
            if ret != 0:
                print("[camera] SetFloatValue(%s) -> 0x%x" % (key, ret & 0xFFFFFFFF))
        except Exception:
            pass

    def set_exposure_gain(self, exposure_ms=None, gain=None):
        """网页实时调参：曝光(ms) / 增益"""
        if exposure_ms is not None:
            ret = self.cam.MV_CC_SetFloatValue("ExposureTime", float(exposure_ms) * 1000.0)
            if ret != 0:
                raise CameraError(
                    "曝光 %.2f ms 设置失败 (0x%x)，可能超出当前帧率允许范围"
                    % (exposure_ms, ret & 0xFFFFFFFF))
        if gain is not None:
            ret = self.cam.MV_CC_SetFloatValue("Gain", float(gain))
            if ret != 0:
                raise CameraError("增益 %.2f 设置失败 (0x%x)，可能超出允许范围"
                                  % (gain, ret & 0xFFFFFFFF))

    # -- 取流 ------------------------------------------------------------ #
    def read(self):
        mv = self.mv
        frame = mv.MV_FRAME_OUT()
        mv.memset(mv.byref(frame), 0, mv.sizeof(frame))
        ret = self.cam.MV_CC_GetImageBuffer(frame, 1000)
        if ret != 0 or not frame.pBufAddr:
            raise CameraError("MV_CC_GetImageBuffer 超时 0x%x" % (ret & 0xFFFFFFFF))

        try:
            info = frame.stFrameInfo
            width = int(info.nWidth)
            height = int(info.nHeight)
            length = int(info.nFrameLen)
            if width <= 0 or height <= 0 or length <= 0:
                raise CameraError("MVS 返回非法帧尺寸 %dx%d/%d" % (width, height, length))
            raw = mv.string_at(frame.pBufAddr, length)
            pixel_type = int(info.enPixelType)
        finally:
            self.cam.MV_CC_FreeImageBuffer(frame)

        return self._convert(raw, width, height, pixel_type)

    def _convert(self, raw, width, height, pixel_type):
        mv = self.mv
        try:
            src = (mv.c_ubyte * len(raw)).from_buffer_copy(raw)
            cvt = mv.MV_CC_PIXEL_CONVERT_PARAM()
            mv.memset(mv.byref(cvt), 0, mv.sizeof(cvt))
            cvt.nWidth = width
            cvt.nHeight = height
            cvt.enSrcPixelType = pixel_type
            cvt.pSrcData = mv.cast(src, mv.POINTER(mv.c_ubyte))
            cvt.nSrcDataLen = len(raw)
            cvt.enDstPixelType = mv.PixelType_Gvsp_BGR8_Packed
            dst_size = width * height * 3
            dst = (mv.c_ubyte * dst_size)()
            cvt.pDstBuffer = mv.cast(dst, mv.POINTER(mv.c_ubyte))
            cvt.nDstBufferSize = dst_size

            ret = self.cam.MV_CC_ConvertPixelType(cvt)
            if ret == 0 and int(cvt.nDstLen) >= dst_size:
                return np.frombuffer(dst, np.uint8, count=dst_size).reshape(height, width, 3).copy()
        except Exception:
            pass

        return self._convert_fallback(raw, width, height, pixel_type)

    def _convert_fallback(self, raw, width, height, pixel_type):
        mv = self.mv
        arr = np.frombuffer(raw, np.uint8)
        if pixel_type == mv.PixelType_Gvsp_Mono8:
            return cv2.cvtColor(arr.reshape(height, width), cv2.COLOR_GRAY2BGR)

        bayer = {
            getattr(mv, "PixelType_Gvsp_BayerGR8", -1): cv2.COLOR_BayerGR2BGR,
            getattr(mv, "PixelType_Gvsp_BayerRG8", -1): cv2.COLOR_BayerRG2BGR,
            getattr(mv, "PixelType_Gvsp_BayerGB8", -1): cv2.COLOR_BayerGB2BGR,
            getattr(mv, "PixelType_Gvsp_BayerBG8", -1): cv2.COLOR_BayerBG2BGR,
        }
        code = bayer.get(pixel_type)
        if code is not None:
            return cv2.cvtColor(arr.reshape(height, width), code)
        raise CameraError("不支持的像素格式 0x%x" % pixel_type)

    def close(self):
        cam = self.cam
        if cam is None:
            return
        try:
            if self._grabbing:
                cam.MV_CC_StopGrabbing()
                self._grabbing = False
        except Exception:
            pass
        try:
            if self._opened:
                cam.MV_CC_CloseDevice()
                self._opened = False
        except Exception:
            pass
        try:
            if self._created:
                cam.MV_CC_DestroyHandle()
                self._created = False
        except Exception:
            pass


class UvcCamera(object):
    name = "uvc"
    param_hint = "曝光 (V4L2 单位 100us) / 增益"

    def __init__(self, cfg):
        self.cap = cv2.VideoCapture(cfg.uvc_index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise CameraError("无法打开 /dev/video%d" % cfg.uvc_index)
        # MJPG 才能拿到高帧率；相机不支持时 set 会静默失败
        try:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.uvc_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.uvc_height)
            self.cap.set(cv2.CAP_PROP_FPS, cfg.uvc_fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.name = "uvc:%d" % cfg.uvc_index

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError("UVC 取帧失败")
        return frame

    def set_exposure_gain(self, exposure_ms=None, gain=None):
        """UVC 尽力而为：V4L2 曝光单位通常是 100us，增益为设备原始值"""
        if exposure_ms is not None:
            self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # 1 = 手动
            if not self.cap.set(cv2.CAP_PROP_EXPOSURE, max(1, int(round(exposure_ms * 10.0)))):
                raise CameraError("UVC 不支持设置曝光，可用 v4l2-ctl 手动设置")
        if gain is not None:
            if not self.cap.set(cv2.CAP_PROP_GAIN, float(gain)):
                raise CameraError("UVC 不支持设置增益，可用 v4l2-ctl 手动设置")

    def close(self):
        try:
            self.cap.release()
        except Exception:
            pass


def open_camera(mode, cfg):
    if mode == "mvs":
        cam = MvsCamera(cfg)
        cam.read()
        return cam
    if mode == "uvc":
        cam = UvcCamera(cfg)
        cam.read()
        return cam

    # auto：先海康 MVS，再回退 UVC
    errors = []
    cam = None
    try:
        cam = MvsCamera(cfg)
        cam.read()
        return cam
    except Exception as e:
        errors.append("MVS: %s" % e)
        if cam is not None:
            cam.close()
    cam = None
    try:
        cam = UvcCamera(cfg)
        cam.read()
        return cam
    except Exception as e:
        errors.append("UVC: %s" % e)
        if cam is not None:
            cam.close()
    raise CameraError("；".join(errors))


def make_placeholder(message, width=960, height=540):
    img = np.zeros((height, width, 3), np.uint8)
    img[:] = (26, 20, 16)
    cv2.rectangle(img, (0, 0), (width - 1, height - 1), (60, 70, 90), 2)
    cv2.putText(img, "CAMERA NOT AVAILABLE", (width // 2 - 190, height // 2 - 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 170, 255), 2, cv2.LINE_AA)
    line_y = height // 2 + 4
    for chunk in _wrap_text(str(message), 78):
        cv2.putText(img, chunk, (40, line_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        line_y += 22
    cv2.putText(img, "check camera / MVS SDK / /dev/video*", (40, height - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1, cv2.LINE_AA)
    return img


def _wrap_text(text, limit):
    lines = []
    for raw_line in text.splitlines() or [""]:
        while len(raw_line) > limit:
            lines.append(raw_line[:limit])
            raw_line = raw_line[limit:]
        lines.append(raw_line)
    return lines[:8]


def draw_hud(img, snap, can_ready, backend, fps):
    height, width = img.shape[:2]
    cx, cy = width // 2, height // 2
    color = (80, 255, 120) if snap["control"] else (160, 160, 160)
    cv2.circle(img, (cx, cy), 26, color, 1, cv2.LINE_AA)
    cv2.line(img, (cx - 16, cy), (cx + 16, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - 16), (cx, cy + 16), color, 1, cv2.LINE_AA)

    lines = [
        "CTRL %d   SHOOT %d" % (1 if snap["control"] else 0, 1 if snap["shoot"] else 0),
        "vx %+.2f  vy %+.2f m/s" % (snap["vx"], snap["vy"]),
        "yaw %+.2f  pitch %+.2f deg" % (snap["yaw"], snap["pitch"]),
        "CAN %s   CAM %s %.1ffps" % ("OK" if can_ready else "DOWN", backend, fps),
    ]
    panel_w = 360
    panel_h = 14 + 20 * len(lines)
    overlay = img[0:panel_h, 0:panel_w].copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    img[0:panel_h, 0:panel_w] = cv2.addWeighted(overlay, 0.55, img[0:panel_h, 0:panel_w], 0.45, 0)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (10, 22 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (80, 255, 180) if i == 0 else (235, 235, 235), 1, cv2.LINE_AA)
    return img


class CameraManager(object):
    def __init__(self, cfg, hub, state):
        self.cfg = cfg
        self.hub = hub
        self.state = state
        self.mode = cfg.camera
        self._lock = threading.Lock()
        self._gen = 0
        self._thread = None

        # 曝光 / 增益：HTTP 线程写入 pending，相机线程在取流间隙应用
        self._param_lock = threading.Lock()
        self._applied = {"exposure_ms": cfg.exposure_ms, "gain": cfg.gain}
        self._pending = {"exposure_ms": None, "gain": None}
        self._param_error = ""
        self._param_hint = "曝光 ms / 增益"

    def start(self):
        with self._lock:
            self._gen += 1
            self._spawn_locked()

    def _spawn_locked(self):
        gen = self._gen
        mode = self.mode
        self._thread = threading.Thread(target=self._worker, args=(gen, mode),
                                        name="camera", daemon=True)
        self._thread.start()

    def switch(self, mode):
        if mode not in ("auto", "mvs", "uvc"):
            return False
        with self._lock:
            self.mode = mode
            self._gen += 1
            old = self._thread
            self._thread = None
        if old is not None and old.is_alive():
            old.join(timeout=3.0)
        with self._lock:
            self._spawn_locked()
        print("[camera] switch -> %s" % mode)
        return True

    def stop(self):
        with self._lock:
            self._gen += 1
            old = self._thread
            self._thread = None
        if old is not None and old.is_alive():
            old.join(timeout=3.0)

    def _alive(self, gen):
        return gen == self._gen

    # -- 曝光 / 增益（网页实时调节） ------------------------------------- #
    def params(self):
        with self._param_lock:
            return {
                "exposure_ms": round(self._applied["exposure_ms"], 2),
                "gain": round(self._applied["gain"], 2),
                "hint": self._param_hint,
                "error": self._param_error,
            }

    def set_params(self, exposure_ms=None, gain=None):
        with self._param_lock:
            if exposure_ms is not None:
                try:
                    self._pending["exposure_ms"] = clamp(float(exposure_ms), 0.05, 200.0)
                except (TypeError, ValueError):
                    pass
            if gain is not None:
                try:
                    self._pending["gain"] = clamp(float(gain), 0.0, 100.0)
                except (TypeError, ValueError):
                    pass
        return self.params()

    def _sync_params(self, cam):
        with self._param_lock:
            exposure = self._pending["exposure_ms"]
            gain = self._pending["gain"]
            self._pending["exposure_ms"] = None
            self._pending["gain"] = None
        if exposure is None and gain is None:
            return
        try:
            cam.set_exposure_gain(exposure, gain)
            with self._param_lock:
                if exposure is not None:
                    self._applied["exposure_ms"] = exposure
                if gain is not None:
                    self._applied["gain"] = gain
                self._param_error = ""
                applied = dict(self._applied)
            print("[camera] 曝光 %.2f ms / 增益 %.2f" % (applied["exposure_ms"], applied["gain"]))
        except Exception as e:
            with self._param_lock:
                self._param_error = str(e)
            print("[camera] 参数设置失败: %s" % e)

    def _apply_current(self, cam):
        with self._param_lock:
            exposure = self._applied["exposure_ms"]
            gain = self._applied["gain"]
        try:
            cam.set_exposure_gain(exposure, gain)
        except Exception as e:
            with self._param_lock:
                self._param_error = str(e)

    def _publish(self, img, backend):
        cfg = self.cfg
        height, width = img.shape[:2]
        if cfg.stream_width and width > cfg.stream_width:
            scale = float(cfg.stream_width) / width
            img = cv2.resize(img, (cfg.stream_width, int(round(height * scale))),
                             interpolation=cv2.INTER_AREA)
        snap = self.state.snapshot(cfg.watchdog)
        can = getattr(self, "can_status", None)
        can_ready = bool(can and can().get("ready"))
        draw_hud(img, snap, can_ready, backend, self.hub.info()["fps"])
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
        if not ok:
            return
        self.hub.publish(buf.tobytes(), img.shape[1], img.shape[0], backend)

    def _wait_alive(self, gen, seconds, message, backend):
        deadline = time.monotonic() + seconds
        while self._alive(gen) and time.monotonic() < deadline:
            try:
                self._publish(make_placeholder(message), backend)
            except Exception:
                pass
            time.sleep(0.4)

    def _worker(self, gen, mode):
        backoff = 0.5
        while self._alive(gen):
            cam = None
            try:
                cam = open_camera(mode, self.cfg)
                self.hub.set_error("")
                self.hub.set_backend(cam.name)
                with self._param_lock:
                    self._param_hint = getattr(cam, "param_hint", "")
                self._apply_current(cam)
                print("[camera] opened: %s" % cam.name)
                backoff = 0.5
                while self._alive(gen):
                    self._sync_params(cam)
                    img = cam.read()
                    if img is None:
                        continue
                    self._publish(img, cam.name)
            except Exception as e:
                message = "%s" % e
                self.hub.set_error(message)
                self.hub.set_backend(mode if mode != "auto" else "auto")
                print("[camera] %s" % message)
                if cam is not None:
                    try:
                        cam.close()
                    except Exception:
                        pass
                    cam = None
                self._wait_alive(gen, backoff, message, mode)
                backoff = min(backoff * 2.0, 5.0)
            finally:
                if cam is not None:
                    try:
                        cam.close()
                    except Exception:
                        pass
        print("[camera] worker(%s) exit" % mode)


# --------------------------------------------------------------------------- #
# CAN 发送
# --------------------------------------------------------------------------- #


class CanSender(object):
    def __init__(self, cfg, state):
        self.cfg = cfg
        self.state = state
        self._lock = threading.Lock()
        self._sock = None
        self._thread = None
        self._stop = threading.Event()
        self._dry_last_log = 0.0
        self._stats = {
            "enabled": not cfg.no_can,
            "ready": False,
            "dry_run": bool(cfg.no_can),
            "interface": cfg.can_interface,
            "can_id": cfg.can_id,
            "frames": 0,
            "errors": 0,
            "last_error": "",
            "last_frame": "",
        }

    def start(self):
        if self.cfg.setup_can:
            self._setup_interface()
        self._thread = threading.Thread(target=self._run, name="can", daemon=True)
        self._thread.start()

    def status(self):
        with self._lock:
            return dict(self._stats)

    def _update(self, **kwargs):
        with self._lock:
            self._stats.update(kwargs)

    def _set_error(self, message):
        with self._lock:
            self._stats["last_error"] = message
            self._stats["errors"] += 1

    def _setup_interface(self):
        cmds = [
            ["ip", "link", "set", "dev", self.cfg.can_interface, "down"],
            ["ip", "link", "set", "dev", self.cfg.can_interface,
             "type", "can", "bitrate", str(self.cfg.can_bitrate)],
            ["ip", "link", "set", "dev", self.cfg.can_interface, "up"],
        ]
        for cmd in cmds:
            try:
                result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if result.returncode != 0:
                    print("[can] %s -> %s" % (" ".join(cmd),
                                              result.stdout.decode("utf-8", "replace").strip()))
            except Exception as e:
                print("[can] 执行 %s 失败: %s" % (" ".join(cmd), e))
        print("[can] 已尝试以 %d bit/s 拉起 %s" % (self.cfg.can_bitrate, self.cfg.can_interface))
        self.print_interface_state()

    def print_interface_state(self):
        """打印接口当前 state / bitrate / 是否 busy，便于排查配置问题"""
        try:
            result = subprocess.run(["ip", "-details", "link", "show", self.cfg.can_interface],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            text = result.stdout.decode("utf-8", "replace")
            printed = False
            for line in text.splitlines():
                low = line.lower()
                if "can" in low or "bitrate" in low or "state" in low:
                    print("[can] %s" % line.strip())
                    printed = True
            if result.returncode != 0 or not printed:
                print("[can] 无法读取 %s 状态，接口可能不存在" % self.cfg.can_interface)
        except Exception as e:
            print("[can] 读取 %s 状态失败: %s" % (self.cfg.can_interface, e))

    def _open(self):
        if not hasattr(socket, "AF_CAN"):
            raise OSError("当前 Python/系统不支持 SocketCAN")
        sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            sock.bind((self.cfg.can_interface,))
        except Exception:
            sock.close()
            raise
        return sock

    def _close(self):
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _send(self, data):
        sock = self._sock
        if sock is None:
            return False
        frame = struct.pack("=IB3x8s", self.cfg.can_id & 0x7FF, len(data), data)
        try:
            sock.send(frame)
            return True
        except OSError as e:
            self._set_error("发送失败: %s" % e)
            self._close()
            self._update(ready=False)
            return False

    def _run(self):
        cfg = self.cfg
        period = 1.0 / max(cfg.send_hz, 1)
        next_t = time.monotonic()

        while not self._stop.is_set():
            snap = self.state.snapshot(cfg.watchdog)
            data = encode_motion_frame(snap["control"], snap["shoot"], snap["yaw"],
                                       snap["pitch"], snap["vx"], snap["vy"], cfg.flip_y)

            if cfg.no_can:
                now = time.monotonic()
                with self._lock:
                    self._stats["frames"] += 1
                    self._stats["ready"] = True
                    self._stats["last_frame"] = data.hex(" ")
                if now - self._dry_last_log > 1.0:
                    self._dry_last_log = now
                    print("[can] dry-run %s" % data.hex(" "))
            else:
                if self._sock is None:
                    try:
                        self._sock = self._open()
                        self._update(ready=True, last_error="")
                        print("[can] %s 已打开，ID=0x%03X，%d Hz"
                              % (cfg.can_interface, cfg.can_id, cfg.send_hz))
                    except OSError as e:
                        self._set_error("%s 打开失败: %s" % (cfg.can_interface, e))
                        self._update(ready=False)
                        print("[can] %s 打开失败: %s" % (cfg.can_interface, e))
                        print("[can] 提示: sudo ip link set %s down && "
                              "sudo ip link set %s up type can bitrate %d"
                              % (cfg.can_interface, cfg.can_interface, cfg.can_bitrate))
                        self.print_interface_state()
                        self._stop.wait(1.0)
                        next_t = time.monotonic()
                        continue

                if self._send(data):
                    with self._lock:
                        self._stats["frames"] += 1
                        self._stats["ready"] = True
                        self._stats["last_frame"] = data.hex(" ")

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            elif delay < -1.0:
                next_t = time.monotonic()

    def stop(self):
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        # 退出前补发几帧零指令
        data = encode_motion_frame(False, False, 0.0, 0.0, 0.0, 0.0, self.cfg.flip_y)
        if self._sock is not None:
            for _ in range(3):
                self._send(data)
                time.sleep(0.01)
        self._close()


# --------------------------------------------------------------------------- #
# CAN 接收（下位机 -> 网页）
# --------------------------------------------------------------------------- #


class CanReceiver(object):
    """只读接收下位机回传，解析后供网页显示。

    结构与 io/socketcan.hpp 相同：独立 socket 绑同一接口 + 阻塞等待 + 按 can_id
    分发；四元数解析与 io/cboard.cpp 的 callback 完全一致（含模长校验）。
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._sock = None
        self._thread = None
        self._stop = threading.Event()
        self._stats = {
            "enabled": not cfg.no_rx,
            "ready": False,
            "interface": cfg.can_interface,
            "quat_id": cfg.rx_quat_id,
            "speed_id": cfg.rx_speed_id,
            "feedback_id": cfg.rx_feedback_id,
            "frames": 0,
            "quat_frames": 0,
            "speed_frames": 0,
            "feedback_frames": 0,
            "invalid_quat": 0,
            "errors": 0,
            "rate": 0.0,
            "last_error": "",
            "last_id": None,
            "last_frame": "",
        }
        self._quat = None
        self._speed = None
        self._feedback = None
        self._last_rx = 0.0

    # -- 生命周期 -------------------------------------------------------- #
    def start(self):
        if self.cfg.no_rx:
            print("[rx] --no-rx 已开启：不接收下位机回传")
            return
        self._thread = threading.Thread(target=self._run, name="can-rx", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._close()

    # -- 对外快照 -------------------------------------------------------- #
    def status(self):
        with self._lock:
            return dict(self._stats)

    def snapshot(self):
        now = time.monotonic()
        with self._lock:
            stats = dict(self._stats)
            quat = dict(self._quat) if self._quat else None
            speed = dict(self._speed) if self._speed else None
            fb = dict(self._feedback) if self._feedback else None
            last = self._last_rx

        if last and (now - last) > 1.0:
            stats["rate"] = 0.0

        if quat:
            quat["age"] = round(now - quat.pop("t"), 3)
            yaw, pitch, roll = quat_to_euler(quat["w"], quat["x"], quat["y"], quat["z"])
            quat["yaw"] = yaw
            quat["pitch"] = pitch
            quat["roll"] = roll
        if speed:
            speed["age"] = round(now - speed.pop("t"), 3)
        if fb:
            fb["age"] = round(now - fb.pop("t"), 3)

        return {
            "status": stats,
            "quat": quat,
            "speed": speed,
            "feedback": fb,
            "age": round(now - last, 3) if last else None,
        }

    # -- 内部 ------------------------------------------------------------ #
    def _update(self, **kwargs):
        with self._lock:
            self._stats.update(kwargs)

    def _set_error(self, message):
        with self._lock:
            self._stats["last_error"] = message
            self._stats["errors"] += 1

    def _open(self):
        if not hasattr(socket, "AF_CAN"):
            raise OSError("当前 Python/系统不支持 SocketCAN")
        sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            sock.bind((self.cfg.can_interface,))
        except Exception:
            sock.close()
            raise
        sock.settimeout(0.2)
        return sock

    def _close(self):
        sock = self._sock
        self._sock = None
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def _run(self):
        cfg = self.cfg
        extra = (" 反馈 0x%03X" % cfg.rx_feedback_id) if cfg.rx_feedback_id else ""
        print("[rx] 回传监听: 四元数 0x%03X / 弹速 0x%03X%s (%s)"
              % (cfg.rx_quat_id, cfg.rx_speed_id, extra, cfg.can_interface))

        while not self._stop.is_set():
            if self._sock is None:
                try:
                    self._sock = self._open()
                    self._update(ready=True, last_error="")
                    print("[rx] %s 接收端口已打开（只读，不影响下发）" % cfg.can_interface)
                except OSError as e:
                    self._set_error("%s 接收打开失败: %s" % (cfg.can_interface, e))
                    self._update(ready=False)
                    print("[rx] %s 接收打开失败: %s" % (cfg.can_interface, e))
                    self._stop.wait(1.0)
                    continue

            try:
                ready, _, _ = select.select([self._sock], [], [], 0.2)
                if not ready:
                    continue
                raw = self._sock.recv(16)
            except (OSError, ValueError) as e:
                self._set_error("接收失败: %s" % e)
                self._update(ready=False)
                self._close()
                self._stop.wait(1.0)
                continue

            if len(raw) < 16:
                continue
            try:
                self._handle(raw)
            except Exception as e:  # 单帧解析异常不能拖死接收线程
                self._set_error("解析异常: %s" % e)

    def _handle(self, raw):
        can_id, _dlc, data = struct.unpack("=IB3x8s", raw)
        can_id &= 0x1FFFFFFF
        cfg = self.cfg

        if can_id == cfg.rx_quat_id:
            key, parsed = "quat", decode_quaternion_frame(data)
        elif can_id == cfg.rx_speed_id:
            key, parsed = "speed", decode_bullet_speed_frame(data)
        elif cfg.rx_feedback_id and can_id == cfg.rx_feedback_id:
            key, parsed = "feedback", decode_feedback_frame(data)
        else:
            return

        now = time.monotonic()
        with self._lock:
            stats = self._stats
            stats["frames"] += 1
            stats["last_id"] = can_id
            stats["last_frame"] = data.hex(" ")
            if self._last_rx:
                dt = now - self._last_rx
                if 0.0005 < dt < 5.0:
                    inst = 1.0 / dt
                    stats["rate"] = (inst if stats["rate"] <= 0.1
                                     else stats["rate"] * 0.85 + inst * 0.15)
            self._last_rx = now

            if key == "quat":
                stats["quat_frames"] += 1
                if parsed is None:
                    stats["invalid_quat"] += 1
                    return
                self._quat = parsed
            elif key == "speed":
                stats["speed_frames"] += 1
                self._speed = parsed
            else:
                stats["feedback_frames"] += 1
                if parsed is not None:
                    self._feedback = parsed


# --------------------------------------------------------------------------- #
# 网页
# --------------------------------------------------------------------------- #

PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>视觉遥控 · 1727</title>
<style>
:root{color-scheme:dark;--bg:#0d1117;--panel:#161b22;--line:#2a313c;--fg:#e6edf3;--dim:#8b949e;
--ok:#3fb950;--warn:#d29922;--bad:#f85149}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans SC",sans-serif}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 16px;
border-bottom:1px solid var(--line);background:#0f141b;position:sticky;top:0;z-index:5}
.brand{font-weight:600;letter-spacing:.5px}
.brand small{color:var(--dim);font-weight:400;margin-left:8px}
.pills{display:flex;gap:8px;flex-wrap:wrap}
.pill{font-size:12px;padding:3px 9px;border-radius:999px;border:1px solid var(--line);
color:var(--dim);font-variant-numeric:tabular-nums;white-space:nowrap}
.pill.ok{color:#0d1117;background:var(--ok);border-color:var(--ok);font-weight:600}
.pill.warn{color:#0d1117;background:var(--warn);border-color:var(--warn);font-weight:600}
.pill.bad{color:#0d1117;background:var(--bad);border-color:var(--bad);font-weight:600}
main{display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:12px;padding:12px}
@media(max-width:920px){main{grid-template-columns:1fr}}
.stage{position:relative;background:#000;border:1px solid var(--line);border-radius:10px;
overflow:hidden;display:flex;align-items:center;justify-content:center;min-height:240px;cursor:crosshair}
.stage.locked{cursor:none;border-color:var(--ok);box-shadow:0 0 0 1px var(--ok) inset}
.stage img{display:block;width:100%;height:auto;max-height:calc(100vh - 170px);object-fit:contain;background:#000;
user-select:none;-webkit-user-drag:none;pointer-events:auto}
.reticle{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.retline{margin-top:8px;padding-top:6px;border-top:1px dashed var(--line)}
.retline:first-child{margin-top:4px;padding-top:0;border-top:0}
.retline b{font-size:11px;color:var(--dim);font-weight:600;letter-spacing:.4px}
.rl{display:grid;grid-template-columns:34px 1fr 42px;align-items:center;gap:6px;margin:3px 0}
.rl span{font-size:11px;color:var(--dim)}
.rl span.rv{text-align:right;color:var(--fg);font-variant-numeric:tabular-nums}
.rl input[type=range]{height:14px}
.hint{position:absolute;left:10px;bottom:10px;right:10px;font-size:12px;color:#c9d1d9;
background:#000a;padding:6px 10px;border-radius:6px;pointer-events:none;line-height:1.5}
.panel{display:flex;flex-direction:column;gap:10px;min-width:0}
.left{display:flex;flex-direction:column;gap:12px;min-width:0}
#frames3d{display:block;width:100%;height:280px;border-radius:8px;background:#000;
border:1px solid var(--line);cursor:grab;touch-action:none}
#frames3d:active{cursor:grabbing}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.card h3{margin:0 0 8px;font-size:12px;color:var(--dim);font-weight:600;letter-spacing:.6px;text-transform:uppercase}
label.row{display:flex;justify-content:space-between;font-size:12px;color:var(--dim);margin:8px 0 2px}
input[type=range]{width:100%;accent-color:var(--ok)}
.btns{display:flex;flex-wrap:wrap;gap:6px}
button{background:#21262d;color:var(--fg);border:1px solid var(--line);border-radius:7px;
padding:6px 10px;font-size:12px;cursor:pointer}
button:hover{background:#30363d}
button.danger{background:#4a1416;border-color:#f8514955;color:#ffb4ad}
button.danger:hover{background:#63181b}
button.active{border-color:var(--ok);color:var(--ok)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:5px 10px;font-size:12px;font-variant-numeric:tabular-nums}
.kv span:nth-child(odd){color:var(--dim)}
.kv span:nth-child(even){text-align:right;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.legend{font-size:12px;line-height:1.8;color:var(--dim)}
.legend b{color:var(--fg);font-weight:600}
.err{font-size:12px;color:#ffb4ad;word-break:break-all;line-height:1.5}
</style>
</head>
<body>
<header>
  <div class="brand">视觉遥控 <small>CAN 1M · 100 Hz</small></div>
  <div class="pills">
    <span class="pill" id="pill-can">CAN …</span>
    <span class="pill" id="pill-cam">CAM …</span>
    <span class="pill" id="pill-ctl">CTRL 0</span>
    <span class="pill" id="pill-fire">SHOOT 0</span>
    <span class="pill" id="pill-rx">RX …</span>
  </div>
</header>
<main>
  <div class="left">
    <section class="stage" id="stage">
      <img id="stream" src="/stream.mjpg" alt="camera stream" draggable="false">
      <canvas class="reticle" id="reticle"></canvas>
      <div class="hint" id="hint">点击画面：锁定鼠标 → 移动转动云台，左键开火，WASD 平移，Esc 解锁并停车</div>
    </section>
    <div class="card">
      <h3>坐标系与变换 <span id="frameshint" style="text-transform:none;font-weight:400"></span></h3>
      <canvas id="frames3d"></canvas>
      <div class="legend" style="margin-top:8px;line-height:1.7">
        <b style="color:#9aa7bd">灰 = world / imuabs</b>（z 上，固定不动）　
        <b style="color:#4a9eff">蓝 = gimbal / imubody</b>（随回传四元数转动）　
        <b style="color:#37d3a0">绿 = camera</b>（z 沿光轴，固定在云台前方 14 cm）<br>
        箭头链：pixel ‑内参→ camera ‑手眼标定→ gimbal ‑四元数→ world；
        绿虚线为相机相对转轴的平移 t_camera2gimbal
      </div>
    </div>
  </div>
  <aside class="panel">
    <div class="card">
      <h3>实时状态</h3>
      <div class="kv">
        <span>vx</span><span id="vx">0.00</span>
        <span>vy</span><span id="vy">0.00</span>
        <span>yaw</span><span id="yaw">0.00</span>
        <span>pitch</span><span id="pitch">0.00</span>
        <span>输入间隔</span><span id="age">—</span>
        <span>相机</span><span id="cam">-</span>
        <span>帧率</span><span id="camfps">0.0 fps</span>
        <span>CAN 帧数</span><span id="canframes">0</span>
        <span>CAN 错误</span><span id="canerr">无</span>
        <span>鼠标锁定</span><span id="locked">否</span>
        <span>鼠标 dx / dy</span><span id="dxy">0 / 0</span>
        <span>鼠标事件</span><span id="mouset">—</span>
      </div>
      <div class="err" id="camerr"></div>
      <div class="err" id="mouseerr"></div>
    </div>
    <div class="card">
      <h3>手感</h3>
      <label class="row" for="sens"><span>鼠标灵敏度</span><span id="sensv">0.08</span></label>
      <input id="sens" type="range" min="0.01" max="0.40" step="0.01" value="0.08">
      <label class="row" for="speed"><span>平移速度 m/s</span><span id="speedv">1.0</span></label>
      <input id="speed" type="range" min="0" max="2" step="0.05" value="1.0">
      <label class="row" for="invyaw" style="margin-top:10px">
        <span>yaw 反向（左右）</span><input id="invyaw" type="checkbox">
      </label>
      <label class="row" for="invpitch">
        <span>pitch 反向（上下）</span><input id="invpitch" type="checkbox">
      </label>
    </div>
    <div class="card">
      <h3>相机参数 <span id="paramhint" style="text-transform:none;font-weight:400"></span></h3>
      <label class="row" for="exposure"><span>曝光</span><span id="expv">—</span></label>
      <input id="exposure" type="range" min="0.1" max="60" step="0.1" value="30.8">
      <label class="row" for="gain"><span>增益</span><span id="gainv">—</span></label>
      <input id="gain" type="range" min="0" max="30" step="0.5" value="10">
      <div class="err" id="paramerr"></div>
    </div>
    <div class="card">
      <h3>落点参考线 <span id="retfile" style="text-transform:none;font-weight:400"></span></h3>
      <label class="row" for="reton" style="margin-top:2px">
        <span>显示三根横线（不烧进视频）</span><input id="reton" type="checkbox" checked>
      </label>
      <div id="retctl"></div>
      <div class="legend" style="margin-top:8px;line-height:1.6">
        位置 = 画面高度百分比（正数在中心下方，负数为上方）；长度 = 画面宽度百分比；
        粗细 = 屏幕像素。用于标定弹丸下坠的抛物线落点。
      </div>
      <div class="btns" style="margin-top:8px">
        <button id="retreset">恢复默认</button>
      </div>
    </div>
    <div class="card">
      <h3>操作</h3>
      <div class="btns">
        <button class="danger" id="stop">急停 STOP</button>
        <button id="reset">视角归零</button>
        <button id="lockbtn">锁定鼠标</button>
      </div>
      <label class="row" for="dragmode" style="margin-top:10px">
        <span>拖动模式（不锁指针，按住右键拖动）</span>
        <input id="dragmode" type="checkbox">
      </label>
      <div class="btns" style="margin-top:8px">
        <button data-backend="auto">相机 自动</button>
        <button data-backend="mvs">海康 MVS</button>
        <button data-backend="uvc">UVC</button>
      </div>
    </div>
    <div class="card">
      <h3>下位机回传 <span id="rxstate" style="text-transform:none;font-weight:400"></span></h3>
      <div class="kv">
        <span>实际 yaw / pitch</span><span id="t-ypr">—</span>
        <span>实际 roll</span><span id="t-roll">—</span>
        <span>四元数 w x y z</span><span id="t-quat">—</span>
        <span>四元数模长</span><span id="t-norm">—</span>
        <span>弹速</span><span id="t-bullet">—</span>
        <span>mode / d3</span><span id="t-mode">—</span>
        <span>指令−实际 yaw</span><span id="t-dyaw">—</span>
        <span>指令−实际 pitch</span><span id="t-dpitch">—</span>
        <span>RX 帧率</span><span id="t-rate">—</span>
        <span>RX 帧数</span><span id="t-frames">0</span>
        <span>RX 错误</span><span id="t-err">无</span>
      </div>
      <div class="err" id="rxerr"></div>
      <div class="legend" style="margin-top:6px">
        姿态全部由四元数换算。yaw 零点 = 上电瞬间朝向，与指令 yaw 的零点不同，
        差值只反映跟踪趋势。
      </div>
    </div>
    <div class="card">
      <h3>快捷键</h3>
      <div class="legend">
        <b>鼠标移动</b> 云台 yaw / pitch<br>
        <b>鼠标左键</b> 开火（shoot=1）<br>
        <b>W / S</b> 前进 / 后退（vx）<br>
        <b>A / D</b> 左移 / 右移（vy）<br>
        <b>Shift</b> 加速 1.5 倍<br>
        <b>R</b> 视角归零<br>
        <b>Esc</b> 解锁鼠标并立即停车
      </div>
    </div>
  </aside>
</main>
<script>
const q = id => document.getElementById(id);
const stage = q("stage"), hint = q("hint"), stream = q("stream");
const sensEl = q("sens"), speedEl = q("speed");
const expEl = q("exposure"), gainEl = q("gain");
let expTouching = false, gainTouching = false, paramTimer = null;
const keys = {w:false, a:false, s:false, d:false, shift:false};
let fire = false, pendX = 0, pendY = 0, locked = false, inflight = false;
let dragMode = false, dragging = false, totalX = 0, totalY = 0, lastMouseT = 0;
let lastPos = null, mouseError = "", moveCount = 0, invInited = false;

function post(path, body){
  return fetch(path, {method:"POST", headers:{"Content-Type":"application/json"},
                      body:JSON.stringify(body || {})});
}
function release(reason){
  fire = false; pendX = 0; pendY = 0;
  for (const k in keys) keys[k] = false;
  post("/api/stop", {reason: reason}).catch(() => {});
}
function setPill(el, text, cls){ el.textContent = text; el.className = "pill " + (cls || ""); }
function setMouseError(msg){ mouseError = msg || ""; q("mouseerr").textContent = mouseError; }
function updateHint(){
  if (dragMode)
    hint.textContent = "拖动模式：按住右键拖动转云台，左键开火，WASD 平移";
  else if (locked)
    hint.textContent = "已锁定：移动=云台，左键=开火，WASD=平移，Esc=解锁并停车";
  else
    hint.textContent = "点击画面：锁定鼠标 → 移动转动云台，左键开火，WASD 平移，Esc 解锁并停车";
}

function tryLock(){
  if (dragMode) return;
  if (!stage.requestPointerLock) {
    setMouseError("当前浏览器不支持指针锁定，请勾选「拖动模式」");
    return;
  }
  setMouseError("");
  try {
    const p = stage.requestPointerLock();
    if (p && p.catch) p.catch(err => setMouseError("指针锁定失败: " + (err && err.message || err)));
  } catch (err) {
    setMouseError("指针锁定失败: " + err);
  }
}

document.addEventListener("pointerlockerror", () => {
  setMouseError("浏览器拒绝锁定指针（可改用拖动模式）");
});
document.addEventListener("pointerlockchange", () => {
  locked = (document.pointerLockElement === stage);
  stage.classList.toggle("locked", locked);
  updateHint();
  if (!locked) release("pointer-unlock");
});
document.addEventListener("mousemove", e => {
  moveCount += 1;
  let dx = e.movementX || 0, dy = e.movementY || 0;
  // 少数浏览器/触控板在未锁定时没有 movementX，用坐标差兜底
  if (!dx && !dy && lastPos) { dx = e.clientX - lastPos[0]; dy = e.clientY - lastPos[1]; }
  lastPos = [e.clientX, e.clientY];
  lastMouseT = performance.now();
  if (!locked && !(dragMode && dragging)) return;
  pendX += dx;
  pendY += dy;
  totalX += dx;
  totalY += dy;
});
stage.addEventListener("mousedown", e => {
  if (dragMode && e.button === 2) { dragging = true; e.preventDefault(); return; }
  if (e.button !== 0) return;
  e.preventDefault();
  if (!locked && !dragMode) { tryLock(); return; }
  fire = true;
});
window.addEventListener("mouseup", e => {
  if (e.button === 0) fire = false;
  if (e.button === 2) dragging = false;
});
stage.addEventListener("contextmenu", e => e.preventDefault());
stage.addEventListener("dragstart", e => e.preventDefault());

document.addEventListener("keydown", e => {
  const k = e.key.toLowerCase();
  if (k in keys) { keys[k] = true; e.preventDefault(); return; }
  if (k === " ") { fire = true; e.preventDefault(); return; }
  if (k === "r") post("/api/reset", {reason:"key"}).catch(() => {});
});
document.addEventListener("keyup", e => {
  const k = e.key.toLowerCase();
  if (k in keys) { keys[k] = false; e.preventDefault(); return; }
  if (k === " ") fire = false;
});
window.addEventListener("blur", () => release("blur"));
document.addEventListener("visibilitychange", () => { if (document.hidden) release("hidden"); });
window.addEventListener("pagehide", () => { navigator.sendBeacon("/api/stop"); });

async function pump(){
  if (inflight) return;
  inflight = true;
  const body = {
    active: document.hasFocus() && !document.hidden,
    keys: keys,
    fire: fire,
    yaw_px: pendX,
    pitch_px: pendY,
    sensitivity: parseFloat(sensEl.value),
    speed: parseFloat(speedEl.value)
  };
  // 首次拉取服务端状态之前不要覆盖命令行 --invert-* 的设置
  if (invInited) {
    body.invert_yaw = q("invyaw").checked;
    body.invert_pitch = q("invpitch").checked;
  }
  pendX = 0; pendY = 0;
  try { await post("/api/input", body); } catch (err) {}
  inflight = false;
}
setInterval(pump, 40);

function nfmt(v, n){
  const d = (n === undefined) ? 2 : n;
  if (v === null || v === undefined) return "—";
  if (typeof v === "number" && isNaN(v)) return "—";
  return Number(v).toFixed(d);
}

/* ================= 坐标系 3D（world / gimbal / imubody / camera） ================= */
const R_CAM2GIM = [        // camera -> gimbal，行主序（configs/sentry.yaml 手眼标定值）
   0.032639696868023815, -0.036759753996829618,  0.99879095444164689,
  -0.99887312087976099,   0.033250167713093415,  0.033866129554135031,
  -0.03445487733674011,  -0.99877081797234324,  -0.035633054802619135
];
const T_CAM2GIM = [0.14101717228340893, -0.0037588582686702578, 0.041448283463686619];

let viewAz = -2.15, viewEl = 0.52;
let curQ = [1, 0, 0, 0];   // 显示用（平滑后）imubody -> imuabs
let tgtQ = [1, 0, 0, 0];   // 目标（来自 0x100 四元数回传）
let drag3d = false, lastX3d = 0, lastY3d = 0;

function qnorm(a){
  const n = Math.sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]) || 1;
  return [a[0]/n, a[1]/n, a[2]/n, a[3]/n];
}
function qslerp(a, b, t){
  let d = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
  let bb = b;
  if (d < 0){ d = -d; bb = [-b[0], -b[1], -b[2], -b[3]]; }
  if (d > 0.9995){
    return qnorm([a[0] + t*(bb[0]-a[0]), a[1] + t*(bb[1]-a[1]),
                  a[2] + t*(bb[2]-a[2]), a[3] + t*(bb[3]-a[3])]);
  }
  const th0 = Math.acos(Math.min(1, d));
  const th = th0 * t;
  const s0 = Math.sin(th0 - th) / Math.sin(th0);
  const s1 = Math.sin(th) / Math.sin(th0);
  return [a[0]*s0 + bb[0]*s1, a[1]*s0 + bb[1]*s1, a[2]*s0 + bb[2]*s1, a[3]*s0 + bb[3]*s1];
}
function qmat(a){          // 四元数 -> 3x3 行主序：v_world = R * v_body
  const w = a[0], x = a[1], y = a[2], z = a[3];
  return [
    1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y),
    2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x),
    2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)
  ];
}
function m3mul(a, b){
  const r = new Array(9);
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      r[i*3+j] = a[i*3]*b[j] + a[i*3+1]*b[3+j] + a[i*3+2]*b[6+j];
  return r;
}
function m3v(m, v){
  return [m[0]*v[0] + m[1]*v[1] + m[2]*v[2],
          m[3]*v[0] + m[4]*v[1] + m[5]*v[2],
          m[6]*v[0] + m[7]*v[1] + m[8]*v[2]];
}

function drawFrames(){
  const c = q("frames3d");
  if (!c) return;
  const dpr = window.devicePixelRatio || 1;
  const W = c.clientWidth || 480, H = 280;
  if (c.width !== Math.round(W*dpr) || c.height !== Math.round(H*dpr)){
    c.width = Math.round(W*dpr);
    c.height = Math.round(H*dpr);
  }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const sc = Math.min(W, H) * 0.78 / 1.15;
  const cx = W / 2, cy = H * 0.58;

  const ca = Math.cos(viewAz), sa = Math.sin(viewAz);
  const ce = Math.cos(viewEl), se = Math.sin(viewEl);
  const F = [ce*ca, ce*sa, se];
  const Rr = [-sa, ca, 0];
  const U = [F[1]*Rr[2] - F[2]*Rr[1], F[2]*Rr[0] - F[0]*Rr[2], F[0]*Rr[1] - F[1]*Rr[0]];
  const prj = p => [cx + (p[0]*Rr[0] + p[1]*Rr[1] + p[2]*Rr[2]) * sc,
                    cy - (p[0]*U[0]  + p[1]*U[1]  + p[2]*U[2])  * sc];

  function seg(a, b, color, lw, dash){
    const A = prj(a), B = prj(b);
    g.save();
    g.strokeStyle = color; g.lineWidth = lw || 1.4;
    if (dash) g.setLineDash(dash);
    g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.stroke();
    g.restore();
  }
  function txt(p, s, color, dx, dy){
    const P = prj(p);
    g.fillStyle = color; g.font = "11px ui-monospace,monospace";
    g.fillText(s, P[0] + (dx || 0), P[1] + (dy || 0));
  }
  function axes3(Rm, o, len, color, labels){
    const dirs = [[1,0,0], [0,1,0], [0,0,1]];
    for (let i = 0; i < 3; i++){
      const d = m3v(Rm, dirs[i]);
      const e = [o[0] + d[0]*len, o[1] + d[1]*len, o[2] + d[2]*len];
      seg(o, e, color, 1.8);
      txt(e, labels[i], color, 5, -3);
    }
    const O = prj(o);
    g.fillStyle = color;
    g.fillRect(O[0] - 2, O[1] - 2, 4, 4);
  }

  const O = [0, 0, 0];
  const Rg = qmat(curQ);   // imubody -> world（本车 M = 单位阵，故与 gimbal 同）

  /* yaw 参考圆 */
  g.save();
  g.strokeStyle = "rgba(74,158,255,.20)"; g.lineWidth = 1; g.setLineDash([3, 5]);
  g.beginPath();
  for (let k = 0; k <= 72; k++){
    const a = k / 72 * Math.PI * 2;
    const P = prj([Math.cos(a) * 0.30, Math.sin(a) * 0.30, 0]);
    if (k) g.lineTo(P[0], P[1]); else g.moveTo(P[0], P[1]);
  }
  g.stroke();
  g.restore();

  /* 世界系（固定） */
  axes3([1,0,0, 0,1,0, 0,0,1], O, 0.26, "#9aa7bd", ["X", "Y", "Z"]);
  txt([0, 0, 0.26], "world", "#9aa7bd", 8, -16);

  /* 相机系（挂在云台上） */
  const camO = m3v(Rg, T_CAM2GIM);
  seg(O, camO, "rgba(55,211,160,.45)", 1.2, [4, 4]);
  const Rc = m3mul(Rg, R_CAM2GIM);
  axes3(Rc, camO, 0.16, "#37d3a0", ["x", "y", "z"]);
  txt(camO, "camera", "#37d3a0", 6, 16);
  const zAxis = m3v(Rc, [0, 0, 1]);
  const rayEnd = [camO[0] + zAxis[0]*0.62, camO[1] + zAxis[1]*0.62, camO[2] + zAxis[2]*0.62];
  seg(camO, rayEnd, "rgba(55,211,160,.55)", 1.6, [6, 5]);
  txt(rayEnd, "光轴", "#37d3a0", 6, -6);

  /* 云台 / IMU 系（随四元数转） */
  axes3(Rg, O, 0.24, "#4a9eff", ["x", "y", "z"]);
  txt(O, "gimbal/imubody", "#4a9eff", -64, -10);

  /* 角标 */
  g.fillStyle = "#5b6a82"; g.font = "11px ui-monospace,monospace";
  g.fillText("q " + curQ.map(v => Number(v).toFixed(3)).join(" "), 10, H - 10);
  g.textAlign = "right";
  g.fillText("拖动旋转视角", W - 10, H - 10);
  g.textAlign = "left";
}

function framesLoop(){
  const dot = Math.abs(curQ[0]*tgtQ[0] + curQ[1]*tgtQ[1] + curQ[2]*tgtQ[2] + curQ[3]*tgtQ[3]);
  if (1 - Math.min(1, dot) > 1e-5){
    curQ = qslerp(curQ, tgtQ, 0.25);
    drawFrames();
  }
  requestAnimationFrame(framesLoop);
}

(function bindFrames3d(){
  const c = q("frames3d");
  if (!c) return;
  c.addEventListener("pointerdown", e => {
    drag3d = true; lastX3d = e.clientX; lastY3d = e.clientY;
    try { c.setPointerCapture(e.pointerId); } catch (err) {}
  });
  c.addEventListener("pointermove", e => {
    if (!drag3d) return;
    viewAz -= (e.clientX - lastX3d) * 0.008;
    viewEl = Math.max(-1.35, Math.min(1.35, viewEl + (e.clientY - lastY3d) * 0.008));
    lastX3d = e.clientX; lastY3d = e.clientY;
    drawFrames();
  });
  c.addEventListener("pointerup", e => {
    drag3d = false;
    try { c.releasePointerCapture(e.pointerId); } catch (err) {}
  });
  c.addEventListener("pointercancel", () => { drag3d = false; });
  window.addEventListener("resize", drawFrames);
  setTimeout(drawFrames, 0);
  requestAnimationFrame(framesLoop);
})();

function updateTelemetry(t, s){
  const st = t.status || {};
  const qd = t.quat || null, sp = t.speed || null;
  const off = (st.enabled === false);

  q("rxstate").textContent = off ? "（已关闭）" : (st.ready ? "" : "（未就绪）");
  q("t-ypr").textContent    = qd ? (nfmt(qd.yaw, 1) + " / " + nfmt(qd.pitch, 1) + "°") : "—";
  q("t-roll").textContent   = qd ? (nfmt(qd.roll, 1) + "°") : "—";
  q("t-quat").textContent   = qd ? [qd.w, qd.x, qd.y, qd.z].map(v => Number(v).toFixed(3)).join(" ") : "—";
  q("t-norm").textContent   = qd ? Number(qd.norm).toFixed(4) : "—";
  q("t-bullet").textContent = sp ? (nfmt(sp.speed, 2) + " m/s") : "—";
  q("t-mode").textContent   = sp ? (sp.mode + " / " + sp.d3) : "—";
  q("t-dyaw").textContent   = (qd && s) ? (nfmt(s.yaw - qd.yaw, 2) + "°") : "—";
  q("t-dpitch").textContent = (qd && s) ? (nfmt(s.pitch - qd.pitch, 2) + "°") : "—";
  q("t-rate").textContent   = off ? "—"
    : (nfmt(st.rate, 1) + " /s" + (t.age === null || t.age === undefined ? "" : "，" + nfmt(t.age, 2) + " s 前"));
  q("t-frames").textContent = String(st.frames || 0);
  q("t-err").textContent    = st.last_error ? st.last_error : "无";
  q("rxerr").textContent    = st.invalid_quat ? ("模长非法的四元数帧 " + st.invalid_quat + " 个（已丢弃）") : "";

  const fh = q("frameshint");
  if (fh) fh.textContent = qd ? "" : "（无回传数据，显示单位姿态）";
  if (qd) tgtQ = qnorm([Number(qd.w), Number(qd.x), Number(qd.y), Number(qd.z)]);

  setPill(q("pill-rx"),
    off ? "RX OFF" : ("RX " + (st.ready ? "OK" : "DOWN") + " " + nfmt(st.rate, 0) + "/s"),
    off ? "warn" : (st.ready ? "ok" : "bad"));
}

async function poll(){
  try {
    const r = await fetch("/api/state", {cache:"no-store"});
    const j = await r.json();
    const s = j.state, c = j.can, cam = j.camera;
    q("vx").textContent = s.vx.toFixed(2);
    q("vy").textContent = s.vy.toFixed(2);
    q("yaw").textContent = s.yaw.toFixed(2);
    q("pitch").textContent = s.pitch.toFixed(2);
    q("age").textContent = s.control ? (s.input_age.toFixed(2) + " s") : "—";
    q("cam").textContent = (cam.backend || "-") + (cam.width ? (" " + cam.width + "x" + cam.height) : "");
    q("camfps").textContent = (cam.fps || 0).toFixed(1) + " fps";
    q("canframes").textContent = String(c.frames);
    q("canerr").textContent = c.last_error ? c.last_error : "无";
    q("camerr").textContent = cam.error || "";
    q("locked").textContent = dragMode ? (dragging ? "拖动中" : "拖动模式") : (locked ? "是" : "否");
    q("dxy").textContent = totalX + " / " + totalY;
    q("mouset").textContent = lastMouseT
      ? (moveCount + " 次 / " + Math.round(performance.now() - lastMouseT) + " ms 前")
      : "未收到鼠标事件";
    if (!invInited) {
      q("invyaw").checked = !!s.invert_yaw;
      q("invpitch").checked = !!s.invert_pitch;
      invInited = true;
    }
    const pr = cam.params || {};
    q("paramhint").textContent = pr.hint ? ("（" + pr.hint + "）") : "";
    if (!expTouching && typeof pr.exposure_ms === "number") {
      expEl.value = pr.exposure_ms;
      q("expv").textContent = pr.exposure_ms.toFixed(1) + " ms";
    }
    if (!gainTouching && typeof pr.gain === "number") {
      gainEl.value = pr.gain;
      q("gainv").textContent = pr.gain.toFixed(1);
    }
    q("paramerr").textContent = pr.error || "";

    if (j.reticle && !retTouching) applyReticle(j.reticle);
    else drawReticle();

    setPill(q("pill-can"), c.enabled
      ? ("CAN " + c.interface + " / 0x" + c.can_id.toString(16).toUpperCase() + (c.ready ? " OK" : " DOWN"))
      : "CAN OFF", c.enabled ? (c.ready ? "ok" : "bad") : "warn");
    setPill(q("pill-cam"), "CAM " + (cam.backend || "-"), cam.error ? "bad" : "ok");
    setPill(q("pill-ctl"), "CTRL " + (s.control ? "1" : "0"), s.control ? "ok" : "");
    setPill(q("pill-fire"), "SHOOT " + (s.shoot ? "1" : "0"), s.shoot ? "bad" : "");
    updateTelemetry(j.telemetry || {}, s);
  } catch (err) {
    setPill(q("pill-can"), "服务器断开", "bad");
  }
  setTimeout(poll, 200);
}
/* ================= 落点参考线（canvas 叠加层，不烧进视频帧） ================= */
const retCanvas = q("reticle"), retCtl = q("retctl");
const retData = {enabled: true, lines: [
  {y: 3, len: 10, thick: 3},
  {y: 7, len: 14, thick: 3},
  {y: 11, len: 18, thick: 3}
]};
let retTouching = false, retTimer = null, retRelease = null;
const retSliders = [];

function retFmt(v, unit){
  return unit === "px" ? String(Math.round(v)) : Number(v).toFixed(1);
}

(function buildReticleCtl(){
  if (!retCtl) return;
  for (let i = 0; i < 3; i++){
    const block = document.createElement("div");
    block.className = "retline";
    const head = document.createElement("b");
    head.textContent = "横线 " + (i + 1);
    block.appendChild(head);

    const mk = (key, label, min, max, step, unit) => {
      const row = document.createElement("label");
      row.className = "rl";
      const name = document.createElement("span");
      name.textContent = label;
      const inp = document.createElement("input");
      inp.type = "range"; inp.min = min; inp.max = max; inp.step = step;
      const val = document.createElement("span");
      val.className = "rv";
      row.appendChild(name); row.appendChild(inp); row.appendChild(val);
      inp.addEventListener("input", () => {
        retTouching = true;
        retData.lines[i][key] = parseFloat(inp.value);
        val.textContent = retFmt(retData.lines[i][key], unit);
        drawReticle();
        pushReticle();
      });
      inp.addEventListener("change", () => {
        // 松手后先等一次下发回包，避免轮询把滑条拉回上一个值
        clearTimeout(retRelease);
        retRelease = setTimeout(() => { retTouching = false; }, 300);
      });
      block.appendChild(row);
      return {inp: inp, val: val, unit: unit};
    };

    retSliders.push({
      y: mk("y", "位置", -45, 45, 0.1, "%"),
      len: mk("len", "长度", 2, 60, 0.5, "%"),
      thick: mk("thick", "粗细", 1, 20, 1, "px")
    });
    retCtl.appendChild(block);
  }
})();

function retSyncCtl(){
  retSliders.forEach((ctl, i) => {
    const ln = retData.lines[i];
    ctl.y.inp.value = ln.y;         ctl.y.val.textContent = retFmt(ln.y, "%");
    ctl.len.inp.value = ln.len;     ctl.len.val.textContent = retFmt(ln.len, "%");
    ctl.thick.inp.value = ln.thick; ctl.thick.val.textContent = retFmt(ln.thick, "px");
  });
}

function applyReticle(rt){
  if (!rt || !rt.lines) return;
  retData.enabled = rt.enabled !== false;
  for (let i = 0; i < retData.lines.length; i++){
    const src = rt.lines[i] || {}, dst = retData.lines[i];
    if (typeof src.y === "number") dst.y = src.y;
    if (typeof src.len === "number") dst.len = src.len;
    if (typeof src.thick === "number") dst.thick = src.thick;
  }
  q("reton").checked = retData.enabled;
  if (rt.file) q("retfile").textContent = "（" + rt.file + (rt.saved === false ? "，未保存" : "") + "）";
  retSyncCtl();
  drawReticle();
}

function pushReticle(){
  clearTimeout(retTimer);
  retTimer = setTimeout(async () => {
    try {
      const r = await post("/api/reticle", {enabled: retData.enabled, lines: retData.lines});
      const j = await r.json();
      if (j.reticle && !retTouching) applyReticle(j.reticle);
    } catch (err) {}
  }, 150);
}

/* 显示区域几何：按 object-fit:contain 的实际成像框换算（图像居中） */
function reticleBox(){
  const box = retCanvas ? retCanvas.getBoundingClientRect() : stage.getBoundingClientRect();
  const W = box.width || 1, H = box.height || 1;
  const nw = stream.naturalWidth || 0, nh = stream.naturalHeight || 0;
  let dw = W, dh = H;
  if (nw > 0 && nh > 0){
    const s = Math.min(W / nw, H / nh);
    dw = nw * s; dh = nh * s;
  }
  return {W: W, H: H, dw: dw, dh: dh, cx: W / 2, cy: H / 2};
}

function drawReticle(){
  if (!retCanvas) return;
  const g = retCanvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const geo = reticleBox();
  const W = Math.max(1, Math.round(geo.W)), H = Math.max(1, Math.round(geo.H));
  if (retCanvas.width !== Math.round(W * dpr) || retCanvas.height !== Math.round(H * dpr)){
    retCanvas.width = Math.round(W * dpr);
    retCanvas.height = Math.round(H * dpr);
  }
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  if (!retData.enabled) return;

  g.lineCap = "butt";
  retData.lines.forEach(ln => {
    const y = geo.cy + (ln.y / 100) * geo.dh;
    const half = Math.max(1.5, (ln.len / 100) * geo.dw / 2);
    const th = Math.max(1, ln.thick);
    // 先描黑边再描亮线：任何背景下都看得清
    g.strokeStyle = "rgba(0,0,0,.7)"; g.lineWidth = th + 2;
    g.beginPath(); g.moveTo(geo.cx - half, y); g.lineTo(geo.cx + half, y); g.stroke();
    g.strokeStyle = "#37ffb0"; g.lineWidth = th;
    g.beginPath(); g.moveTo(geo.cx - half, y); g.lineTo(geo.cx + half, y); g.stroke();
  });
}

q("reton").addEventListener("change", e => {
  retTouching = true;
  retData.enabled = e.target.checked;
  drawReticle();
  pushReticle();
  clearTimeout(retRelease);
  retRelease = setTimeout(() => { retTouching = false; }, 300);
});
q("retreset").addEventListener("click", async () => {
  try {
    const r = await post("/api/reticle", {reset: true});
    const j = await r.json();
    if (j.reticle) applyReticle(j.reticle);
  } catch (err) {}
});
window.addEventListener("resize", drawReticle);
stream.addEventListener("load", drawReticle);
retSyncCtl();
setTimeout(drawReticle, 0);

poll();

document.querySelectorAll("[data-backend]").forEach(btn => {
  btn.addEventListener("click", async () => {
    const backend = btn.getAttribute("data-backend");
    document.querySelectorAll("[data-backend]").forEach(b => b.classList.toggle("active", b === btn));
    try { await post("/api/camera", {backend: backend}); } catch (err) {}
  });
});
q("stop").addEventListener("click", () => release("button"));
q("reset").addEventListener("click", () => post("/api/reset", {reason:"button"}).catch(() => {}));
q("lockbtn").addEventListener("click", () => tryLock());
q("dragmode").addEventListener("change", e => {
  dragMode = e.target.checked;
  dragging = false;
  if (dragMode && document.pointerLockElement) document.exitPointerLock();
  updateHint();
  setMouseError(dragMode ? "拖动模式：按住鼠标右键在画面上拖动" : "");
});
q("sensv").textContent = sensEl.value;
q("speedv").textContent = speedEl.value;
sensEl.addEventListener("input", () => { q("sensv").textContent = sensEl.value; });
speedEl.addEventListener("input", () => { q("speedv").textContent = speedEl.value; });

function pushParams(){
  clearTimeout(paramTimer);
  paramTimer = setTimeout(async () => {
    try {
      const r = await post("/api/camera/params",
        {exposure_ms: parseFloat(expEl.value), gain: parseFloat(gainEl.value)});
      const j = await r.json();
      if (j.params) q("paramerr").textContent = j.params.error || "";
    } catch (err) {
      q("paramerr").textContent = "参数下发失败";
    }
  }, 120);
}
expEl.addEventListener("input", () => {
  expTouching = true;
  q("expv").textContent = parseFloat(expEl.value).toFixed(1) + " ms";
  pushParams();
});
expEl.addEventListener("change", () => { expTouching = false; });
gainEl.addEventListener("input", () => {
  gainTouching = true;
  q("gainv").textContent = parseFloat(gainEl.value).toFixed(1);
  pushParams();
});
gainEl.addEventListener("change", () => { gainTouching = false; });
</script>
</body>
</html>
"""


class TeleopApp(object):
    def __init__(self, cfg):
        self.cfg = cfg
        self.state = TeleopState(cfg)
        self.reticle = ReticleState(cfg)
        self.hub = FrameHub()
        self.can = CanSender(cfg, self.state)
        self.rx = CanReceiver(cfg)
        self.camera = CameraManager(cfg, self.hub, self.state)
        self.camera.can_status = self.can.status  # HUD 显示 CAN 状态
        self.server = None

    # -- 生命周期 -------------------------------------------------------- #
    def start(self):
        self.can.start()
        self.rx.start()
        self.camera.start()

    def shutdown(self):
        print("[exit] 停止相机与 CAN ...")
        try:
            self.reticle.save()
        except Exception:
            pass
        try:
            self.camera.stop()
        except Exception:
            pass
        try:
            self.rx.stop()
        except Exception:
            pass
        try:
            self.can.stop()
        except Exception:
            pass

    def serve(self):
        try:
            self.server = ThreadingHTTPServer((self.cfg.host, self.cfg.port), RequestHandler)
        except OSError as e:
            print("[web] 无法监听 %s:%d -> %s" % (self.cfg.host, self.cfg.port, e))
            return False
        self.server.app = self
        self.server.daemon_threads = True
        self.start()

        print("[web] 控制界面: http://%s:%d" % (self.cfg.host, self.cfg.port))
        for ip in local_ipv4_list():
            print("[web] 局域网访问: http://%s:%d" % (ip, self.cfg.port))
        print("[web] 相机模式: %s | CAN: %s ID=0x%03X %d Hz | vy 取反: %s | yaw 反向: %s"
              % (self.cfg.camera, self.cfg.can_interface, self.cfg.can_id,
                 self.cfg.send_hz, self.cfg.flip_y, self.cfg.invert_yaw))
        print("[web] 曝光 %.2f ms | yaw 无限旋转（±180 回绕，无软件限位）| pitch %.0f~%.0f°"
              % (self.cfg.exposure_ms, self.cfg.pitch_min, self.cfg.pitch_max))
        if self.cfg.no_rx:
            print("[web] 回传: 已关闭（--no-rx）")
        else:
            print("[web] 回传: 0x%03X 四元数 / 0x%03X 弹速 / 0x%03X 反馈"
                  % (self.cfg.rx_quat_id, self.cfg.rx_speed_id, self.cfg.rx_feedback_id))
        print("[web] 落点参考线: %s"
              % (self.reticle.path if self.cfg.reticle_save else "不保存（--no-reticle-save）"))
        if self.cfg.no_can:
            print("[web] --no-can 已开启：仅打印 CAN 内容，不实际发送")
        print("[web] Ctrl+C 退出")
        try:
            self.server.serve_forever(poll_interval=0.2)
        finally:
            self.server.server_close()
        return True

    # -- 供 HTTP 使用 ---------------------------------------------------- #
    def state_dict(self):
        return {
            "ok": True,
            "time": time.time(),
            "state": self.state.snapshot(self.cfg.watchdog),
            "can": self.can.status(),
            "telemetry": self.rx.snapshot(),
            "camera": dict(self.hub.info(), params=self.camera.params()),
            "reticle": self.reticle.snapshot(),
            "config": {
                "watchdog": self.cfg.watchdog,
                "max_speed": self.cfg.max_speed,
                "pitch_min": self.cfg.pitch_min,
                "pitch_max": self.cfg.pitch_max,
                "send_hz": self.cfg.send_hz,
                "flip_y": self.cfg.flip_y,
            },
        }


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "VisionTeleop/1.0"

    def log_message(self, fmt, *args):  # 静默常规访问日志
        pass

    # -- 工具 ------------------------------------------------------------ #
    def _json_body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 64 * 1024))
        try:
            payload = json.loads(raw.decode("utf-8") or "{}")
            return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}

    def _send_bytes(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body)

    # -- 路由 ------------------------------------------------------------ #
    def do_GET(self):
        path = urlparse(self.path).path
        app = self.server.app
        if path in ("/", "/index.html"):
            self._send_bytes(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif path in ("/favicon.ico",):
            self._send_bytes(404, "text/plain", b"")
        elif path == "/stream.mjpg":
            self._stream()
        elif path == "/api/state":
            self._send_json(app.state_dict())
        elif path == "/api/stop":
            app.state.stop("client-get")
            self._send_json(app.state_dict())
        else:
            self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")

    def do_POST(self):
        path = urlparse(self.path).path
        app = self.server.app

        if path == "/api/input":
            app.state.apply_input(self._json_body())
            self._send_json({"ok": True})
        elif path == "/api/stop":
            payload = self._json_body()
            app.state.stop(str(payload.get("reason") or "client"))
            self._send_json({"ok": True})
        elif path == "/api/reset":
            payload = self._json_body()
            app.state.reset_view(str(payload.get("reason") or "client"))
            self._send_json({"ok": True})
        elif path == "/api/camera":
            backend = str(self._json_body().get("backend") or "").lower()
            ok = app.camera.switch(backend)
            self._send_json({"ok": ok, "backend": backend}, 200 if ok else 400)
        elif path == "/api/camera/params":
            payload = self._json_body()
            params = app.camera.set_params(payload.get("exposure_ms"), payload.get("gain"))
            self._send_json({"ok": True, "params": params})
        elif path == "/api/reticle":
            snap = app.reticle.update(self._json_body())
            self._send_json({"ok": True, "reticle": snap})
        else:
            self._send_bytes(404, "text/plain; charset=utf-8", b"Not Found")

    # -- MJPEG ----------------------------------------------------------- #
    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        last = -1
        try:
            while True:
                seq, jpeg = self.server.app.hub.wait(last, timeout=2.0)
                if jpeg is None:
                    if seq == last:
                        continue
                    continue
                last = seq
                header = ("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                          % len(jpeg)).encode("ascii")
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="局域网网页遥控：工业相机预览 + 鼠标键盘 -> vx/vy/yaw/pitch -> SocketCAN",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="0.0.0.0", help="监听地址")
    parser.add_argument("--port", type=int, default=1727, help="监听端口")

    can = parser.add_argument_group("CAN")
    can.add_argument("--can-interface", default="can0", help="SocketCAN 接口")
    can.add_argument("--can-id", type=lambda s: int(s, 0), default=0x0FF, help="CAN 标准帧 ID")
    can.add_argument("--can-bitrate", type=int, default=1000000, help="--setup-can 使用的波特率")
    can.add_argument("--setup-can", action="store_true",
                     help="启动前用 ip link 以 1M 拉起接口（需要 root）")
    can.add_argument("--no-can", action="store_true", help="不真正发送，仅打印帧内容")
    can.add_argument("--send-hz", type=int, default=100, help="下发频率")
    can.add_argument("--no-flip-y", action="store_true",
                     help="不对 vy 取反（默认与导航一致，下发前取反）")

    rx = parser.add_argument_group("回传（下位机 -> 网页）")
    rx.add_argument("--no-rx", action="store_true", help="不接收下位机回传")
    rx.add_argument("--rx-quat-id", type=lambda s: int(s, 0), default=0x100,
                    help="四元数回传 CAN ID（默认 0x100，与 sentry.yaml 的 quaternion_canid 一致）")
    rx.add_argument("--rx-speed-id", type=lambda s: int(s, 0), default=0x101,
                    help="弹速/模式回传 CAN ID（默认 0x101，与 bullet_speed_canid 一致）")
    rx.add_argument("--rx-feedback-id", type=lambda s: int(s, 0), default=0,
                    help="可选反馈帧 CAN ID（默认 0 = 不监听；本车下位机只发四元数）")

    cam = parser.add_argument_group("相机")
    cam.add_argument("--camera", choices=("auto", "mvs", "uvc"), default="auto", help="相机后端")
    cam.add_argument("--exposure-ms", type=float, default=30.8, help="曝光时间（ms）")
    cam.add_argument("--gain", type=float, default=10.0, help="MVS 增益")
    cam.add_argument("--hik-fps", type=float, default=60.0, help="MVS 目标帧率")
    cam.add_argument("--uvc-index", type=int, default=0, help="UVC 设备号 /dev/videoN")
    cam.add_argument("--uvc-width", type=int, default=1280, help="UVC 宽度")
    cam.add_argument("--uvc-height", type=int, default=1024, help="UVC 高度")
    cam.add_argument("--uvc-fps", type=int, default=60, help="UVC 帧率")
    cam.add_argument("--stream-width", type=int, default=960,
                     help="网页推流宽度（等比缩放，0 表示不缩放）")
    cam.add_argument("--jpeg-quality", type=int, default=70, help="JPEG 质量")

    ctl = parser.add_argument_group("控制")
    ctl.add_argument("--watchdog", type=float, default=0.6,
                     help="无网页输入多少秒后自动停车")
    ctl.add_argument("--max-speed", type=float, default=2.0, help="平移速度上限 m/s")
    ctl.add_argument("--pitch-min", type=float, default=-30.0, help="pitch 下限（度）")
    ctl.add_argument("--pitch-max", type=float, default=60.0, help="pitch 上限（度）")
    ctl.add_argument("--no-invert-yaw", dest="invert_yaw", action="store_false",
                     help="取消 yaw 反向（默认反向：鼠标右移对应 yaw 减小）")
    ctl.add_argument("--invert-pitch", action="store_true",
                     help="pitch 反向（鼠标下移对应 pitch 增大）")

    ret = parser.add_argument_group("落点参考线")
    ret.add_argument("--reticle-file", default="",
                     help="参考线参数 JSON 路径（默认脚本同目录 web_teleop_reticle.json）")
    ret.add_argument("--no-reticle-save", action="store_true",
                     help="不读写参考线参数文件（参数仅当次运行有效）")

    return parser.parse_args(argv)


def main(argv=None):
    cfg = Config(parse_args(argv))
    app = TeleopApp(cfg)
    code = 0
    try:
        if not app.serve():
            code = 1
    except KeyboardInterrupt:
        print("\n[exit] Ctrl+C")
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        app.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
