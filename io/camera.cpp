#include "camera.hpp"

#include <stdexcept>

#include "hikrobot/hikrobot.hpp"
#include "mindvision/mindvision.hpp"
#include "tools/yaml.hpp"

namespace io
{
Camera::Camera(const std::string & config_path)
{
  auto yaml = tools::load(config_path);
  auto camera_name = tools::read<std::string>(yaml, "camera_name");
  auto exposure_ms = tools::read<double>(yaml, "exposure_ms");

  if (camera_name == "mindvision") {
    auto gamma = tools::read<double>(yaml, "gamma");//伽马矫正参数
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid");//相机的设备标识
    // 注意：这里必须给成员 camera_ 赋值，写成 "auto camera_ = ..." 会声明局部变量把成员遮蔽掉
    camera_ = std::make_unique<MindVision>(exposure_ms, gamma, vid_pid);
  }

  else if (camera_name == "hikrobot") {
    auto gain = tools::read<double>(yaml, "gain");
    auto vid_pid = tools::read<std::string>(yaml, "vid_pid");
    // 注意：这里必须给成员 camera_ 赋值，写成 "auto camera_ = ..." 会声明局部变量把成员遮蔽掉
    camera_ = std::make_unique<HikRobot>(exposure_ms, gain, vid_pid);
  }

  else {
    throw std::runtime_error("Unknow camera_name: " + camera_name + "!");
  }
}

void Camera::read(cv::Mat & img, std::chrono::steady_clock::time_point & timestamp)
{
  // 判空保护：camera_name 不合法时构造函数会抛异常，但相机句柄未成功创建时
  // camera_ 仍可能为空，这里明确报错，避免解引用空指针直接段错误
  if (!camera_) throw std::runtime_error("Camera is not created! Check camera_name in the config.");

  camera_->read(img, timestamp);
}

}  // namespace io