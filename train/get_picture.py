#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hikrobot 工业相机（MV-CS016-10UC）实时取图工具。

初始化流程与 io/hikrobot/hikrobot.cpp 保持一致，此处用 ctypes 直接调用
/opt/MVS/lib/64/libMvCameraControl.so：

    预览窗口实时显示画面，按 p 保存当前帧到 assets/pictures（时间戳命名），
    按 v 开关视觉识别（默认关；模型与参数取自 --config 指定的 sentry_xbh.yaml，
    按主相机实例读取 main_xbh_score_threshold 并支持 use_roi / roi），
    按 q 或 ESC 退出。开启识别后按 p 仍然保存未叠加任何绘制内容的原始图像。

    加 --video 后切换为录像模式：按 p 开始录制（再按 p 停止并保存），
    视频写入 assets/videos（时间戳命名，mp4），按 q 或 ESC 停止录制并退出；
    录像模式下 v 识别同样可用，p 录制的始终是原始帧。

相机参数（曝光 / 增益 / vid_pid）直接写死在 CAMERA_CONFIG 中，不再读 configs/camera.yaml。

用法：
    taskset -c 0-3 python3 train/get_picture.py
    python3 train/get_picture.py --out-dir /tmp/pics
    python3 train/get_picture.py --exposure 2.0 --gain 10.0
    python3 train/get_picture.py --config configs/sentry_xbh.yaml
    python3 train/get_picture.py --video
    python3 train/get_picture.py --video --video-dir /tmp/videos
"""

import argparse
import ctypes
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# 复用 train/tune_cameras.py 中已有的 yolo11-pose 识别与配置解析模块，避免维护两套实现
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_cameras import Config, XbhYoloPose, draw_shrink_boxes

# --------------------------------------------------------------------------- #
# 相机参数（写死，对应 configs/camera.yaml 中 hikrobot 的那一段）
# --------------------------------------------------------------------------- #
CAMERA_CONFIG = {
    "camera_name": "hikrobot",  # 本脚本只支持海康 MVS SDK
    "exposure_ms": 30,         # 曝光时间(ms) -> MV_CC_SetFloatValue("ExposureTime", us)
    "gain": 16.9,               # 模拟增益 -> MV_CC_SetFloatValue("Gain", dB)
    "vid_pid": "2bdf:0001",     # 设备 PID/VID，仅用于校验是否连上了目标相机
}

FRAME_RATE = 150  # 与 hikrobot.cpp 一致

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = PROJECT_ROOT / "assets" / "pictures"
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "assets" / "videos"
DEFAULT_SDK_LIB_DIR = Path("/opt/MVS/lib")
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "sentry_xbh.yaml"

MV_OK = 0

# 传输层 / 枚举常量（CameraParams.h）
MV_GIGE_DEVICE = 0x00000001
MV_USB_DEVICE = 0x00000004
MV_MAX_DEVICE_NUM = 256
INFO_MAX_BUFFER_SIZE = 64

# 抓流策略（CameraParams.h）
MV_GrabStrategy_LatestImagesOnly = 1

# 自动模式（CameraParams.h）
MV_BALANCEWHITE_AUTO_CONTINUOUS = 1
MV_EXPOSURE_AUTO_MODE_OFF = 0
MV_GAIN_MODE_OFF = 0

# 像素格式（PixelType.h）
MV_GVSP_PIX_MONO = 0x01000000
MV_GVSP_PIX_COLOR = 0x02000000


def _pix(fmt: int, bits: int, pixel_id: int) -> int:
    return fmt | (bits << 16) | pixel_id


PIXEL_TYPE_MONO8 = _pix(MV_GVSP_PIX_MONO, 8, 0x0001)
PIXEL_TYPE_BAYER_GR8 = _pix(MV_GVSP_PIX_MONO, 8, 0x0008)
PIXEL_TYPE_BAYER_RG8 = _pix(MV_GVSP_PIX_MONO, 8, 0x0009)
PIXEL_TYPE_BAYER_GB8 = _pix(MV_GVSP_PIX_MONO, 8, 0x000A)
PIXEL_TYPE_BAYER_BG8 = _pix(MV_GVSP_PIX_MONO, 8, 0x000B)
PIXEL_TYPE_RGB8 = _pix(MV_GVSP_PIX_COLOR, 24, 0x0014)
PIXEL_TYPE_BGR8 = _pix(MV_GVSP_PIX_COLOR, 24, 0x0015)

BAYER_CV_CODES = {
    PIXEL_TYPE_BAYER_GR8: cv2.COLOR_BayerGR2BGR,
    PIXEL_TYPE_BAYER_RG8: cv2.COLOR_BayerRG2BGR,
    PIXEL_TYPE_BAYER_GB8: cv2.COLOR_BayerGB2BGR,
    PIXEL_TYPE_BAYER_BG8: cv2.COLOR_BayerBG2BGR,
}

BYTE = ctypes.c_ubyte
BYTE_P = ctypes.POINTER(BYTE)


# --------------------------------------------------------------------------- #
# SDK 结构体（对应 io/hikrobot/include/CameraParams.h）
# --------------------------------------------------------------------------- #
class MV_GIGE_DEVICE_INFO(ctypes.Structure):
    _fields_ = [
        ("nIpCfgOption", ctypes.c_uint),
        ("nIpCfgCurrent", ctypes.c_uint),
        ("nCurrentIp", ctypes.c_uint),
        ("nCurrentSubNetMask", ctypes.c_uint),
        ("nDefultGateWay", ctypes.c_uint),
        ("chManufacturerName", BYTE * 32),
        ("chModelName", BYTE * 32),
        ("chDeviceVersion", BYTE * 32),
        ("chManufacturerSpecificInfo", BYTE * 48),
        ("chSerialNumber", BYTE * 16),
        ("chUserDefinedName", BYTE * 16),
        ("nNetExport", ctypes.c_uint),
        ("nReserved", ctypes.c_uint * 4),
    ]


class MV_USB3_DEVICE_INFO(ctypes.Structure):
    _fields_ = [
        ("CrtlInEndPoint", BYTE),
        ("CrtlOutEndPoint", BYTE),
        ("StreamEndPoint", BYTE),
        ("EventEndPoint", BYTE),
        ("idVendor", ctypes.c_ushort),
        ("idProduct", ctypes.c_ushort),
        ("nDeviceNumber", ctypes.c_uint),
        ("chDeviceGUID", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chVendorName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chModelName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chFamilyName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chDeviceVersion", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chManufacturerName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chSerialNumber", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chUserDefinedName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("nbcdUSB", ctypes.c_uint),
        ("nDeviceAddress", ctypes.c_uint),
        ("nReserved", ctypes.c_uint * 2),
    ]


class MV_CamL_DEV_INFO(ctypes.Structure):
    _fields_ = [
        ("chPortID", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chModelName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chFamilyName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chDeviceVersion", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chManufacturerName", BYTE * INFO_MAX_BUFFER_SIZE),
        ("chSerialNumber", BYTE * INFO_MAX_BUFFER_SIZE),
        ("nReserved", ctypes.c_uint * 38),
    ]


class _MV_DEVICE_SPECIAL_INFO(ctypes.Union):
    _fields_ = [
        ("stGigEInfo", MV_GIGE_DEVICE_INFO),
        ("stUsb3VInfo", MV_USB3_DEVICE_INFO),
        ("stCamLInfo", MV_CamL_DEV_INFO),
    ]


class MV_CC_DEVICE_INFO(ctypes.Structure):
    _fields_ = [
        ("nMajorVer", ctypes.c_ushort),
        ("nMinorVer", ctypes.c_ushort),
        ("nMacAddrHigh", ctypes.c_uint),
        ("nMacAddrLow", ctypes.c_uint),
        ("nTLayerType", ctypes.c_uint),
        ("nReserved", ctypes.c_uint * 4),
        ("SpecialInfo", _MV_DEVICE_SPECIAL_INFO),
    ]


class MV_CC_DEVICE_INFO_LIST(ctypes.Structure):
    _fields_ = [
        ("nDeviceNum", ctypes.c_uint),
        ("pDeviceInfo", ctypes.POINTER(MV_CC_DEVICE_INFO) * MV_MAX_DEVICE_NUM),
    ]


class MV_FRAME_OUT_INFO_EX(ctypes.Structure):
    # 注意：C++ 里 enum MvGvspPixelType 含 0x8xxxxxxx 枚举值，GCC 下底层类型为 8 字节，
    # 所以这里必须用 c_int64，否则后续字段偏移全部错位。
    _fields_ = [
        ("nWidth", ctypes.c_ushort),
        ("nHeight", ctypes.c_ushort),
        ("enPixelType", ctypes.c_int64),
        ("nFrameNum", ctypes.c_uint),
        ("nDevTimeStampHigh", ctypes.c_uint),
        ("nDevTimeStampLow", ctypes.c_uint),
        ("nReserved0", ctypes.c_uint),
        ("nHostTimeStamp", ctypes.c_int64),
        ("nFrameLen", ctypes.c_uint),
        ("nSecondCount", ctypes.c_uint),
        ("nCycleCount", ctypes.c_uint),
        ("nCycleOffset", ctypes.c_uint),
        ("fGain", ctypes.c_float),
        ("fExposureTime", ctypes.c_float),
        ("nAverageBrightness", ctypes.c_uint),
        ("nRed", ctypes.c_uint),
        ("nGreen", ctypes.c_uint),
        ("nBlue", ctypes.c_uint),
        ("nFrameCounter", ctypes.c_uint),
        ("nTriggerIndex", ctypes.c_uint),
        ("nInput", ctypes.c_uint),
        ("nOutput", ctypes.c_uint),
        ("nOffsetX", ctypes.c_ushort),
        ("nOffsetY", ctypes.c_ushort),
        ("nChunkWidth", ctypes.c_ushort),
        ("nChunkHeight", ctypes.c_ushort),
        ("nLostPacket", ctypes.c_uint),
        ("nUnparsedChunkNum", ctypes.c_uint),
        ("UnparsedChunkList", ctypes.c_void_p),
        ("nExtendWidth", ctypes.c_uint),
        ("nExtendHeight", ctypes.c_uint),
        ("nReserved", ctypes.c_uint * 34),
    ]


class MV_FRAME_OUT(ctypes.Structure):
    _fields_ = [
        ("pBufAddr", BYTE_P),
        ("stFrameInfo", MV_FRAME_OUT_INFO_EX),
        ("nRes", ctypes.c_uint * 16),
    ]


class MV_CC_PIXEL_CONVERT_PARAM(ctypes.Structure):
    _fields_ = [
        ("nWidth", ctypes.c_ushort),
        ("nHeight", ctypes.c_ushort),
        ("enSrcPixelType", ctypes.c_int64),
        ("pSrcData", BYTE_P),
        ("nSrcDataLen", ctypes.c_uint),
        ("enDstPixelType", ctypes.c_int64),
        ("pDstBuffer", BYTE_P),
        ("nDstLen", ctypes.c_uint),
        ("nDstBufferSize", ctypes.c_uint),
        ("nRes", ctypes.c_uint * 4),
    ]


# --------------------------------------------------------------------------- #
# 路径与配置
# --------------------------------------------------------------------------- #
def default_sdk_lib() -> Path:
    arch = platform.machine()
    if arch in ("x86_64", "AMD64"):
        arch_dir = "64"
    elif arch in ("aarch64", "arm64"):
        arch_dir = "aarch64"
    else:
        raise RuntimeError(f"不支持的 CPU 架构: {arch}")
    return DEFAULT_SDK_LIB_DIR / arch_dir / "libMvCameraControl.so"


def parse_vid_pid(vid_pid: str):
    vid_str, _, pid_str = vid_pid.partition(":")
    try:
        return int(vid_str, 16), int(pid_str, 16)
    except ValueError:
        return None


def describe_device(index: int, info: MV_CC_DEVICE_INFO) -> str:
    if info.nTLayerType == MV_USB_DEVICE:
        usb = info.SpecialInfo.stUsb3VInfo
        model = bytes(usb.chModelName).decode("utf-8", "ignore").strip("\x00 ")
        sn = bytes(usb.chSerialNumber).decode("utf-8", "ignore").strip("\x00 ")
        return (
            f"[{index}] {model or 'unknown'} (sn={sn or 'unknown'}, "
            f"vid:pid={usb.idVendor:04x}:{usb.idProduct:04x})"
        )
    return f"[{index}] 未知传输层设备 (nTLayerType={info.nTLayerType:#x})"


# --------------------------------------------------------------------------- #
# 相机封装
# --------------------------------------------------------------------------- #
class HikRobotCamera:
    """Hikrobot USB3 相机，行为对齐 io::HikRobot。"""

    def __init__(self, exposure_ms: float, gain: float, frame_rate: int, sdk_lib: Path):
        self.exposure_ms = exposure_ms
        self.gain = gain
        self.frame_rate = frame_rate
        self.sdk_lib = sdk_lib
        self.handle = ctypes.c_void_p()
        self.sdk = None
        self._dst_buffer = None
        self._dst_shape = None
        self.width = 0
        self.height = 0

    # ------------------------------ 加载 SDK ------------------------------ #
    def _load_sdk(self) -> None:
        if not self.sdk_lib.exists():
            raise FileNotFoundError(
                f"找不到 Hikrobot MVS SDK: {self.sdk_lib}（请确认已安装 MVS，或手动指定 --sdk-lib）"
            )

        self.sdk = ctypes.CDLL(str(self.sdk_lib))

        self.sdk.MV_CC_EnumDevices.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(MV_CC_DEVICE_INFO_LIST),
        ]
        self.sdk.MV_CC_EnumDevices.restype = ctypes.c_int

        self.sdk.MV_CC_CreateHandle.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(MV_CC_DEVICE_INFO),
        ]
        self.sdk.MV_CC_CreateHandle.restype = ctypes.c_int

        self.sdk.MV_CC_DestroyHandle.argtypes = [ctypes.c_void_p]
        self.sdk.MV_CC_DestroyHandle.restype = ctypes.c_int

        self.sdk.MV_CC_OpenDevice.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_ushort]
        self.sdk.MV_CC_OpenDevice.restype = ctypes.c_int

        self.sdk.MV_CC_CloseDevice.argtypes = [ctypes.c_void_p]
        self.sdk.MV_CC_CloseDevice.restype = ctypes.c_int

        self.sdk.MV_CC_SetEnumValue.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        self.sdk.MV_CC_SetEnumValue.restype = ctypes.c_int

        self.sdk.MV_CC_SetFloatValue.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
        self.sdk.MV_CC_SetFloatValue.restype = ctypes.c_int

        self.sdk.MV_CC_SetBoolValue.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_bool]
        self.sdk.MV_CC_SetBoolValue.restype = ctypes.c_int

        self.sdk.MV_CC_SetFrameRate.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self.sdk.MV_CC_SetFrameRate.restype = ctypes.c_int

        self.sdk.MV_CC_SetGrabStrategy.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self.sdk.MV_CC_SetGrabStrategy.restype = ctypes.c_int

        self.sdk.MV_CC_StartGrabbing.argtypes = [ctypes.c_void_p]
        self.sdk.MV_CC_StartGrabbing.restype = ctypes.c_int

        self.sdk.MV_CC_StopGrabbing.argtypes = [ctypes.c_void_p]
        self.sdk.MV_CC_StopGrabbing.restype = ctypes.c_int

        self.sdk.MV_CC_GetImageBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(MV_FRAME_OUT),
            ctypes.c_uint,
        ]
        self.sdk.MV_CC_GetImageBuffer.restype = ctypes.c_int

        self.sdk.MV_CC_FreeImageBuffer.argtypes = [ctypes.c_void_p, ctypes.POINTER(MV_FRAME_OUT)]
        self.sdk.MV_CC_FreeImageBuffer.restype = ctypes.c_int

        self.sdk.MV_CC_ConvertPixelType.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(MV_CC_PIXEL_CONVERT_PARAM),
        ]
        self.sdk.MV_CC_ConvertPixelType.restype = ctypes.c_int

    # ------------------------------ 打开相机 ------------------------------ #
    def open(self, device_index: int = 0) -> None:
        self._load_sdk()

        device_list = MV_CC_DEVICE_INFO_LIST()
        ret = self.sdk.MV_CC_EnumDevices(MV_USB_DEVICE, ctypes.byref(device_list))
        if ret != MV_OK:
            raise RuntimeError(f"MV_CC_EnumDevices 失败, ret={ret:#x}")
        if device_list.nDeviceNum == 0:
            raise RuntimeError("未发现 Hikrobot USB 相机（检查 USB3 连接、供电与 udev 权限）")

        for i in range(device_list.nDeviceNum):
            print(f"发现设备 {describe_device(i, device_list.pDeviceInfo[i].contents)}")

        if device_index >= device_list.nDeviceNum:
            raise RuntimeError(
                f"device-index {device_index} 超出范围，共 {device_list.nDeviceNum} 台相机"
            )

        vid_pid = parse_vid_pid(CAMERA_CONFIG["vid_pid"])
        usb_info = device_list.pDeviceInfo[device_index].contents.SpecialInfo.stUsb3VInfo
        if vid_pid is not None and (usb_info.idVendor, usb_info.idProduct) != vid_pid:
            print(
                f"警告: 目标设备 vid:pid 与配置 {CAMERA_CONFIG['vid_pid']} 不一致，仍继续尝试。"
            )

        ret = self.sdk.MV_CC_CreateHandle(
            ctypes.byref(self.handle), device_list.pDeviceInfo[device_index]
        )
        if ret != MV_OK:
            raise RuntimeError(f"MV_CC_CreateHandle 失败, ret={ret:#x}")

        ret = self.sdk.MV_CC_OpenDevice(self.handle, 0, 0)
        if ret != MV_OK:
            raise RuntimeError(f"MV_CC_OpenDevice 失败, ret={ret:#x}（相机可能被其它程序占用）")

        self._apply_settings()
        print(
            f"相机已打开: 曝光={self.exposure_ms}ms 增益={self.gain} "
            f"帧率={self.frame_rate}fps 分辨率={self.width}x{self.height}"
        )

    def _set_enum(self, name: str, value: int) -> None:
        ret = self.sdk.MV_CC_SetEnumValue(self.handle, name.encode(), value)
        if ret != MV_OK:
            print(f"警告: 设置 {name}={value} 失败, ret={ret:#x}")

    def _set_float(self, name: str, value: float) -> None:
        ret = self.sdk.MV_CC_SetFloatValue(self.handle, name.encode(), value)
        if ret != MV_OK:
            print(f"警告: 设置 {name}={value} 失败, ret={ret:#x}")

    def _apply_settings(self) -> None:
        # 与 io/hikrobot/hikrobot.cpp 保持一致的参数设定
        self._set_enum("BalanceWhiteAuto", MV_BALANCEWHITE_AUTO_CONTINUOUS)
        self._set_enum("ExposureAuto", MV_EXPOSURE_AUTO_MODE_OFF)
        self._set_enum("GainAuto", MV_GAIN_MODE_OFF)
        self._set_float("ExposureTime", self.exposure_ms * 1e3)  # ms -> us
        self._set_float("Gain", self.gain)
        self.sdk.MV_CC_SetBoolValue(self.handle, b"AcquisitionFrameRateEnable", True)
        self.sdk.MV_CC_SetFrameRate(self.handle, self.frame_rate)
        self.sdk.MV_CC_SetGrabStrategy(self.handle, MV_GrabStrategy_LatestImagesOnly)

        ret = self.sdk.MV_CC_StartGrabbing(self.handle)
        if ret != MV_OK:
            raise RuntimeError(f"MV_CC_StartGrabbing 失败, ret={ret:#x}")

        self.width, self.height = self._probe_resolution()

    def _probe_resolution(self):
        """取一帧来确定实际分辨率。"""
        for _ in range(20):
            img = self.read()
            if img is not None:
                return img.shape[1], img.shape[0]
            time.sleep(0.05)
        raise RuntimeError("取图超时，无法获取相机分辨率")

    # ------------------------------ 读帧 ------------------------------ #
    def _prepare_dst_buffer(self, width: int, height: int):
        """按 BGR8 输出尺寸预分配缓冲：3 字节/像素。"""
        if self._dst_shape != (height, width):
            self._dst_buffer = (BYTE * (width * height * 3))()
            self._dst_shape = (height, width)
        return self._dst_buffer

    def _convert(self, frame: MV_FRAME_OUT, width: int, height: int):
        """把原始帧转成 BGR8，返回 ndarray；失败返回 None。"""
        info = frame.stFrameInfo
        src_type = info.enPixelType

        if src_type == PIXEL_TYPE_BGR8:
            raw = ctypes.string_at(frame.pBufAddr, width * height * 3)
            return np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()

        if src_type == PIXEL_TYPE_RGB8:
            raw = ctypes.string_at(frame.pBufAddr, width * height * 3)
            rgb = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # 优先用 SDK 自带的转换接口（支持 Bayer/Mono/YUV 等绝大多数格式）
        dst = self._prepare_dst_buffer(width, height)
        param = MV_CC_PIXEL_CONVERT_PARAM()
        param.nWidth = width
        param.nHeight = height
        param.enSrcPixelType = src_type
        param.pSrcData = frame.pBufAddr
        param.nSrcDataLen = info.nFrameLen
        param.enDstPixelType = PIXEL_TYPE_BGR8
        param.pDstBuffer = ctypes.cast(dst, BYTE_P)
        param.nDstBufferSize = len(dst)

        ret = self.sdk.MV_CC_ConvertPixelType(self.handle, ctypes.byref(param))
        if ret == MV_OK:
            return np.frombuffer(dst, np.uint8, count=width * height * 3).reshape(
                height, width, 3
            ).copy()

        # 回退：8bit Bayer / Mono 用 OpenCV 转换
        if src_type in BAYER_CV_CODES or src_type == PIXEL_TYPE_MONO8:
            raw = ctypes.string_at(frame.pBufAddr, width * height)
            gray = np.frombuffer(raw, np.uint8).reshape(height, width)
            if src_type == PIXEL_TYPE_MONO8:
                return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            return cv2.cvtColor(gray, BAYER_CV_CODES[src_type])

        print(f"警告: 不支持的像素格式 {src_type:#x}（转换接口 ret={ret:#x}）")
        return None

    def read(self):
        """返回一帧 BGR 图像；失败返回 None。"""
        frame = MV_FRAME_OUT()
        ret = self.sdk.MV_CC_GetImageBuffer(self.handle, ctypes.byref(frame), 1000)
        if ret != MV_OK:
            return None

        try:
            info = frame.stFrameInfo
            width = info.nExtendWidth or info.nWidth
            height = info.nExtendHeight or info.nHeight
            if width <= 0 or height <= 0:
                return None
            return self._convert(frame, width, height)
        finally:
            self.sdk.MV_CC_FreeImageBuffer(self.handle, ctypes.byref(frame))

    # ------------------------------ 释放 ------------------------------ #
    def close(self) -> None:
        if self.sdk is None or not self.handle:
            return

        self.sdk.MV_CC_StopGrabbing(self.handle)
        self.sdk.MV_CC_CloseDevice(self.handle)
        self.sdk.MV_CC_DestroyHandle(self.handle)
        self.handle = ctypes.c_void_p()
        print("相机已关闭")


# --------------------------------------------------------------------------- #
# 存图
# --------------------------------------------------------------------------- #
def make_output_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_picture(img: np.ndarray, out_dir: Path) -> Path:
    """按 20261118_143012_837.jpg 形式的时间戳保存并返回路径。"""
    now = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    millis = int((now % 1) * 1000)
    path = out_dir / f"{stamp}_{millis:03d}.jpg"
    index = 1
    while path.exists():  # 同一毫秒内连续保存时避免覆盖
        path = out_dir / f"{stamp}_{millis:03d}_{index}.jpg"
        index += 1

    ok = cv2.imwrite(str(path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError(f"保存失败: {path}")
    return path


class VideoRecorder:
    """把预览帧按原始分辨率 / 原始帧率顺序写入 mp4。"""

    def __init__(self, video_dir: Path, fps: float):
        self.video_dir = video_dir
        self.fps = fps
        self.path = None  # 录制中为当前 mp4 路径，否则为 None
        self.writer = None
        self.frame_count = 0
        self.start_time = 0.0

    @property
    def recording(self) -> bool:
        return self.writer is not None

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time if self.recording else 0.0

    def start(self, img: np.ndarray) -> Path:
        """按 20261126_143012.mp4 形式创建文件，并写入首帧。"""
        self.video_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        path = self.video_dir / f"{stamp}.mp4"
        index = 1
        while path.exists():
            path = self.video_dir / f"{stamp}_{index}.mp4"
            index += 1

        height, width = img.shape[:2]
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"无法创建视频文件: {path}")

        self.path, self.writer = path, writer
        self.frame_count, self.start_time = 0, time.time()
        self.write(img)
        return path

    def write(self, img: np.ndarray) -> None:
        if self.writer is None:
            return
        self.writer.write(img)
        self.frame_count += 1

    def stop(self):
        """停止录制并返回 (路径, 帧数, 时长)；未在录制时返回 None。"""
        if self.writer is None:
            return None
        writer, path, frames = self.writer, self.path, self.frame_count
        duration = self.elapsed
        self.writer = None
        writer.release()
        return path, frames, duration


def to_display(img: np.ndarray, max_width: int = 1280) -> np.ndarray:
    """超过 max_width 时等比缩小，仅影响显示，不影响保存的原图。"""
    height, width = img.shape[:2]
    if width <= max_width:
        return img
    scale = max_width / float(width)
    return cv2.resize(img, (max_width, int(height * scale)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- #
# 视觉识别（复用 tune_cameras.py 的 XbhYoloPose；v 键开关，首次开启时懒加载）
# --------------------------------------------------------------------------- #
class VisionRecognizer:
    """工业相机实时识别：按 v 开关，主相机阈值 + ROI 配置取自 sentry_xbh.yaml。"""

    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.cfg = None
        self.model = None
        self.enabled = False
        self.score_threshold = 0.7
        self.detect_ms = 0.0
        self.message = ""

    def _ensure_loaded(self) -> bool:
        if self.model is not None:
            return True
        if not self.config_path.exists():
            self.message = f"配置文件不存在: {self.config_path}"
            print(f"[YOLO] !! {self.message}")
            return False
        try:
            self.cfg = Config(self.config_path)
            model_path = self.cfg.model_path()
            if not model_path.exists():
                self.message = f"YOLO 模型不存在: {model_path}"
                print(f"[YOLO] !! {self.message}")
                return False
            # 工业相机属于主相机实例：static / tunable 共用同一份 yaml 配置
            self.model = XbhYoloPose(model_path, self.cfg.yolo, self.cfg.yolo)
            self.score_threshold = float(self.cfg.yolo["main_xbh_score_threshold"])
        except Exception as exc:
            self.model = None
            self.message = f"YOLO 加载失败: {exc}"
            print(f"[YOLO] !! {self.message}")
            return False

        yolo = self.cfg.yolo
        roi_info = ""
        if yolo.get("use_roi"):
            roi = yolo.get("roi") or {}
            roi_info = (
                f"  ROI=({roi.get('x')},{roi.get('y')},"
                f"{roi.get('width')}x{roi.get('height')})"
            )
        print(
            f"[YOLO] 已加载 {model_path}  输入 {yolo['xbh_input_width']}x{yolo['xbh_input_height']}"
            f"  score 门限 {self.score_threshold:.2f}{roi_info}"
        )
        self.message = ""
        return True

    def toggle(self) -> None:
        if self.enabled:
            self.enabled = False
            print("[YOLO] 已关闭")
            return
        self.message = ""
        if not self._ensure_loaded():
            return
        self.enabled = True
        print("[YOLO] 已开启")

    def detect(self, img: np.ndarray) -> list:
        """返回当前帧的检测结果；未开启或推理失败时返回空列表。"""
        if not self.enabled or self.model is None:
            return []
        start = time.perf_counter()
        try:
            detections = self.model.detect(img, self.score_threshold)
        except Exception as exc:  # 模型输入尺寸不符等，关闭识别并提示
            self.enabled = False
            self.message = f"YOLO 推理失败: {exc}"
            print(f"[YOLO] !! {self.message}")
            return []
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.detect_ms = (
            self.detect_ms * 0.8 + elapsed_ms * 0.2
            if self.detect_ms > 0.0 else elapsed_ms
        )
        return detections

    def status_text(self) -> str:
        if not self.enabled:
            base = "YOLO: OFF (v: toggle)"
            return f"{base}  {self.message}" if self.message else base
        return f"YOLO: ON  det={self.detect_ms:.1f}ms  score={self.score_threshold:.2f}"


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(description="Hikrobot 相机实时预览 + 按 p 存图 / 录像")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="图片保存目录")
    parser.add_argument("--sdk-lib", type=Path, default=None, help="libMvCameraControl.so 路径（默认按架构自动定位）")
    parser.add_argument("--device-index", type=int, default=0, help="多相机时的设备索引")
    parser.add_argument(
        "--exposure", type=float, default=CAMERA_CONFIG["exposure_ms"], help="曝光时间(ms)"
    )
    parser.add_argument("--gain", type=float, default=CAMERA_CONFIG["gain"], help="增益值")
    parser.add_argument("--frame-rate", type=int, default=FRAME_RATE, help="采集帧率")
    parser.add_argument("--video", action="store_true", help="录像模式：p 开始/停止录制")
    parser.add_argument(
        "--video-dir", type=Path, default=DEFAULT_VIDEO_DIR, help="视频保存目录（仅 --video 时生效）"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG,
        help="sentry_xbh.yaml 路径（v 识别使用的模型/阈值/ROI 配置）",
    )
    args = parser.parse_args()

    out_dir = make_output_dir(args.out_dir)
    print(f"图片保存目录: {out_dir}")
    print(
        f"相机参数: {CAMERA_CONFIG['camera_name']} vid_pid={CAMERA_CONFIG['vid_pid']} "
        f"曝光={args.exposure}ms 增益={args.gain}"
    )
    print(f"识别配置: {args.config}（按 v 开启/关闭视觉识别）")

    video_recorder = None
    if args.video:
        video_recorder = VideoRecorder(args.video_dir, float(args.frame_rate))
        video_recorder.video_dir.mkdir(parents=True, exist_ok=True)
        print(f"录像模式已启用，视频保存目录: {video_recorder.video_dir} (p: 开始/停止录制)")

    sdk_lib = args.sdk_lib if args.sdk_lib is not None else default_sdk_lib()
    camera = HikRobotCamera(args.exposure, args.gain, args.frame_rate, sdk_lib)
    recognizer = VisionRecognizer(args.config)

    if video_recorder is None:
        window = "Hikrobot Camera (p: save, v: yolo, q/ESC: quit)"
    else:
        window = "Hikrobot Camera (p: rec, v: yolo, q/ESC: quit)"
    fps, last_time, frames = 0.0, time.time(), 0

    try:
        camera.open(device_index=args.device_index)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

        while True:
            img = camera.read()
            if img is None:
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue

            frames += 1
            now = time.time()
            if now - last_time >= 0.5:
                fps = frames / (now - last_time)
                frames, last_time = 0, now

            if video_recorder is not None:
                video_recorder.write(img)

            # 识别在原始图像上进行，绘制只改动 display 副本，p 保存/录像仍是原始图像
            detections = recognizer.detect(img)
            display = to_display(img).copy()
            if detections:
                display_scale = display.shape[1] / float(img.shape[1])
                XbhYoloPose.draw(display, detections, display_scale)
                if recognizer.cfg is not None:
                    draw_shrink_boxes(
                        display, detections,
                        int(recognizer.cfg.yolo.get("xbh_color_shrink", 1)), display_scale)
            cv2.putText(
                display,
                f"FPS {fps:.1f}  {img.shape[1]}x{img.shape[0]}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )
            if video_recorder is not None and video_recorder.recording:
                hint, hint_color = "p: stop rec   v: yolo   q/ESC: quit", (0, 0, 255)
                cv2.circle(display, (display.shape[1] - 30, 26), 12, (0, 0, 255), -1)
                cv2.putText(
                    display,
                    f"REC {video_recorder.elapsed:.1f}s  {video_recorder.frame_count} frames",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
                status_y = 150
            elif video_recorder is not None:
                hint, hint_color = "p: start rec   v: yolo   q/ESC: quit", (0, 255, 0)
                status_y = 90
            else:
                hint, hint_color = "p: save   v: yolo   q/ESC: quit", (0, 255, 0)
                status_y = 90
            cv2.putText(
                display, hint, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, hint_color, 2
            )
            status_color = (0, 255, 0) if recognizer.enabled else (150, 150, 150)
            cv2.putText(
                display,
                recognizer.status_text(),
                (10, status_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                status_color,
                2,
            )
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("v"):
                recognizer.toggle()
            if key == ord("p"):
                if video_recorder is None:
                    try:
                        path = save_picture(img, out_dir)
                        print(f"已保存: {path}")
                    except Exception as exc:  # 保存失败不应中断预览
                        print(f"保存失败: {exc}")
                elif video_recorder.recording:
                    path, count, duration = video_recorder.stop()
                    print(
                        f"停止录制: {path} ({count} 帧, {duration:.1f}s, "
                        f"{count / duration if duration > 0 else 0.0:.1f} fps)"
                    )
                else:
                    try:
                        path = video_recorder.start(img)
                        print(f"开始录制: {path} ({img.shape[1]}x{img.shape[0]} @ {args.frame_rate}fps)")
                    except Exception as exc:  # 录像失败不应中断预览
                        video_recorder.writer = None
                        print(f"开始录制失败: {exc}")
    except KeyboardInterrupt:
        print("\n用户中断")
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 1
    finally:
        if video_recorder is not None and video_recorder.recording:
            path, count, duration = video_recorder.stop()
            print(f"已保存录像: {path} ({count} 帧, {duration:.1f}s)")
        camera.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
    sys.exit(main())
