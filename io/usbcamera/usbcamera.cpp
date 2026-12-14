#include "usbcamera.hpp"

#include <stdexcept>

#include "tools/logger.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono_literals;

namespace io
{
USBCamera::USBCamera(const std::string & open_name, const std::string & config_path)
: open_name_(open_name), bound_(false), quit_(false), ok_(false), queue_(1), open_count_(0)
{
  auto yaml = tools::load(config_path);

  /// 设备绑定：yaml 的 usb_cameras.<角色> 存 v4l2 设备路径
  /// （有唯一序列号的相机是 /dev/v4l/by-id/...，无序列号时是 /dev/v4l/by-path/...），
  /// 由 train/bind_usb_cameras.py 标定后写入。直接打开该路径可避免 /dev/videoN 编号漂移。
  const auto bound_cameras = yaml["usb_cameras"];
  if (bound_cameras && bound_cameras[open_name_]) {
    const auto path = bound_cameras[open_name_].as<std::string>();
    if (!path.empty()) {
      device_path_ = path;
      bound_ = true;
    }
  }

  // 兼容旧调用（video0 / video2 / video4）与直接传绝对路径的情况
  if (device_path_.empty()) {
    device_path_ = (!open_name_.empty() && open_name_[0] == '/') ? open_name_ : "/dev/" + open_name_;
    tools::logger()->warn(
      "[{}] 未在 configs 中找到 usb_cameras.{}，回退按设备名打开 {}", open_name_, open_name_,
      device_path_);
  }

  device_name = open_name_;

  /// 相机参数：先读全局键，usb_camera_params.<角色> 中的同名键优先（每台可单独覆盖）
  auto param = [&](const std::string & key) -> double {
    const auto overrides = yaml["usb_camera_params"];
    if (overrides && overrides[open_name_] && overrides[open_name_][key])
      return overrides[open_name_][key].as<double>();
    return tools::read<double>(yaml, key);
  };

  image_width_ = param("image_width");
  image_height_ = param("image_height");
  usb_exposure_ = param("usb_exposure");
  usb_frame_rate_ = param("usb_frame_rate");
  usb_gamma_ = param("usb_gamma");
  usb_gain_ = param("usb_gain");
  usb_brightness_ = param("usb_brightness");
  usb_contrast_ = param("usb_contrast");
  usb_saturation_ = param("usb_saturation");

  tools::logger()->info(
    "USBCamera [{}] device path: {}{}", open_name_, device_path_,
    bound_ ? "" : " (未绑定，按编号打开)");

  try_open();

  // 守护线程
  daemon_thread_ = std::thread{[this] {
    // tools::logger()->info("daemon thread start");
    while (!quit_) {
      std::this_thread::sleep_for(100ms);

      if (ok_) continue;

      if (open_count_ > 20) {
        tools::logger()->warn("Give up to open {} USB camera", this->device_name);
        quit_ = true;

        {
          std::lock_guard<std::mutex> lock(cap_mutex_);
          close();  // 先关闭摄像头
        }

        if (capture_thread_.joinable()) {
          tools::logger()->warn("Stopping capture thread");
          capture_thread_.join();
        }

        break;
      }

      if (capture_thread_.joinable()) capture_thread_.join();

      {
        std::lock_guard<std::mutex> lock(cap_mutex_);
        close();
      }
      try_open();
    }
    // tools::logger()->info("daemon thread exit");
  }};
}

USBCamera::~USBCamera()
{
  quit_ = true;
  {
    std::lock_guard<std::mutex> lock(cap_mutex_);
    close();
  }
  if (daemon_thread_.joinable()) daemon_thread_.join();
  if (capture_thread_.joinable()) capture_thread_.join();
  tools::logger()->info("USBCamera destructed.");
}

cv::Mat USBCamera::read()
{
  std::lock_guard<std::mutex> lock(cap_mutex_);
  if (!cap_.isOpened()) {
    tools::logger()->warn("Failed to read {} USB camera", this->device_name);
    return cv::Mat();
  }
  cap_ >> img_;
  return img_;
}

void USBCamera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  // 相机没打开或暂时没有新帧时，直接返回空图并警告，不阻塞主循环。
  // 队列只有一个消费者（本函数），empty() 为 false 时随后的 pop() 不会等不到数据。
  if (queue_.empty()) {
    img = cv::Mat();
    timestamp = std::chrono::steady_clock::now();

    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - last_warn_time_).count() > 2.0) {
      tools::logger()->warn("[{}] no frame from USB camera, return empty image", open_name_);
      last_warn_time_ = now;
    }
    return;
  }

  CameraData data;
  queue_.pop(data);

  img = data.img;
  timestamp = data.timestamp;
}

void USBCamera::open()
{
  std::lock_guard<std::mutex> lock(cap_mutex_);
  // device_path_ 为 yaml 绑定的 /dev/v4l/by-id|by-path 链接（或旧的 /dev/videoN），直接打开
  cap_.open(device_path_, cv::CAP_V4L);
  if (!cap_.isOpened()) {
    tools::logger()->warn(
      "Failed to open USB camera [{}] from {}{}", device_name, device_path_,
      bound_ ? "（确认相机的 USB 插口未变，否则重跑 train/bind_usb_cameras.py 重新标定）" : "");
    return;
  }

  // 角色名由 yaml 绑定决定；仅旧调用方式（video0/video2/video4）才仍按锐度区分左右后
  if (!bound_) {
    sharpness_ = static_cast<int>(cap_.get(cv::CAP_PROP_SHARPNESS));
    if (sharpness_ == 2) {
      device_name = "left";
    } else if (sharpness_ == 3) {
      device_name = "right";
    } else if (sharpness_ == 4) {
      device_name = "back";
    }
  }

  // 相机参数统一按 yaml（全局值 + usb_camera_params.<角色> 覆盖）设置，
  // 不再像以前那样只有锐度为 2/3/4 时才生效
  cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
  cap_.set(cv::CAP_PROP_FPS, usb_frame_rate_);
  cap_.set(cv::CAP_PROP_AUTO_EXPOSURE, 1);
  cap_.set(cv::CAP_PROP_GAMMA, usb_gamma_);
  cap_.set(cv::CAP_PROP_GAIN, usb_gain_);
  cap_.set(cv::CAP_PROP_FRAME_WIDTH, image_width_);
  cap_.set(cv::CAP_PROP_FRAME_HEIGHT, image_height_);
  cap_.set(cv::CAP_PROP_EXPOSURE, usb_exposure_);
  cap_.set(cv::CAP_PROP_CONTRAST, usb_contrast_);      // 对比度
  cap_.set(cv::CAP_PROP_BRIGHTNESS, usb_brightness_);  // 亮度
  cap_.set(cv::CAP_PROP_SATURATION, usb_saturation_);  // 饱和度

  tools::logger()->info("{} USBCamera opened (device {})", device_name, device_path_);
  // tools::logger()->info("USBCamera exposure time:{}", cap_.get(cv::CAP_PROP_EXPOSURE));
  tools::logger()->info("USBCamera fps:{}", cap_.get(cv::CAP_PROP_FPS));
  // tools::logger()->info("USBCamera gamma:{}", cap_.get(cv::CAP_PROP_GAMMA));

  // 取图线程
  capture_thread_ = std::thread{[this] {
    ok_ = true;
    std::this_thread::sleep_for(50ms);
    tools::logger()->info("[{} USB camera] capture thread started ", this->device_name);
    while (!quit_) {
      std::this_thread::sleep_for(1ms);

      cv::Mat img;
      bool success;
      {
        std::lock_guard<std::mutex> lock(cap_mutex_);
        if (!cap_.isOpened()) {
          break;
        }
        success = cap_.read(img);
      }

      if (!success) {
        tools::logger()->warn("Failed to read frame, exiting capture thread");
        break;
      }

      auto timestamp = std::chrono::steady_clock::now();
      queue_.push({img, timestamp});
    }
    ok_ = false;
  }};
}

void USBCamera::try_open()
{
  try {
    open();
    open_count_++;
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void USBCamera::close()
{
  if (cap_.isOpened()) {
    cap_.release();
    tools::logger()->info("USB camera released.");
  }
}

}  // namespace io
