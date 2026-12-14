#ifndef IO__USBCamera_HPP
#define IO__USBCamera_HPP

#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <thread>

#include "tools/thread_safe_queue.hpp"

namespace io
{
class USBCamera
{
public:
  /// open_name 有两种含义：
  ///   1) 角色名（left / right / back）：设备路径取自 yaml 的 usb_cameras.<角色>，
  ///      由 train/bind_usb_cameras.py 标定写入，不再依赖 /dev/videoN 编号；
  ///   2) 旧调用方式（video0 / video2 / video4 或绝对路径）：yaml 中没有对应角色时回退按该名字打开。
  USBCamera(const std::string & open_name, const std::string & config_path);
  ~USBCamera();
  cv::Mat read();
  void read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp);
  std::string device_name;

private:
  struct CameraData
  {
    cv::Mat img;
    std::chrono::steady_clock::time_point timestamp;
  };

  std::mutex cap_mutex_;
  cv::VideoCapture cap_;
  cv::Mat img_;
  std::string open_name_;
  // 实际打开的设备路径（yaml 绑定的 /dev/v4l/by-id|by-path 链接，或旧的 /dev/videoN）
  std::string device_path_;
  // true = 路径来自 yaml 的 usb_cameras.<角色>，device_name 直接用角色名
  bool bound_;
  int usb_exposure_, usb_frame_rate_, sharpness_;
  int open_count_;
  double image_width_, image_height_;
  int usb_gamma_, usb_gain_, usb_brightness_, usb_contrast_, usb_saturation_;
  bool quit_, ok_;
  // 无相机/无帧时警告的限频时间戳，避免日志刷屏
  std::chrono::steady_clock::time_point last_warn_time_{};
  std::thread capture_thread_;
  std::thread daemon_thread_;
  tools::ThreadSafeQueue<CameraData> queue_;

  void try_open();
  void open();
  void close();
};

}  // namespace io

#endif
