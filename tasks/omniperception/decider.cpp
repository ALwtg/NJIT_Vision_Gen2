#include "decider.hpp"

#include <yaml-cpp/yaml.h>

#include <filesystem>
#include <opencv2/opencv.hpp>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace omniperception
{
Decider::Decider(const std::string & config_path) : count_(0)
{
  auto yaml = YAML::LoadFile(config_path);
  img_width_ = yaml["image_width"].as<double>();
  img_height_ = yaml["image_height"].as<double>();
  fov_h_ = yaml["fov_h"].as<double>();
  fov_v_ = yaml["fov_v"].as<double>();
  new_fov_h_ = yaml["new_fov_h"].as<double>();
  new_fov_v_ = yaml["new_fov_v"].as<double>();
  enemy_color_ =
    (yaml["enemy_color"].as<std::string>() == "red") ? auto_aim::Color::red : auto_aim::Color::blue;
  mode_ = yaml["mode"].as<double>();
  // 置信度门限与识别侧的分数门限统一到同一 yaml 键，避免两处门限不一致导致检测被静默丢弃
  if (yaml["main_xbh_score_threshold"])
    min_confidence_ = yaml["main_xbh_score_threshold"].as<double>();
}

/////////重载 三个usb相机///////////////
io::Command Decider::decide(
  auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::USBCamera & usbcam1,
  io::USBCamera & usbcam2, io::USBCamera & usbcam3)
{
  if (count_ < 0 || count_ > 2) {
    throw std::runtime_error("count_ out of valid range [0,2]");
  }
  io::USBCamera * cams[] = {&usbcam1, &usbcam2, &usbcam3};
  cv::Mat usb_img;
  std::chrono::steady_clock::time_point timestamp;
  cams[count_]->read(usb_img, timestamp);

  return decide_with(yolo.detect(usb_img), *cams[count_], gimbal_pos);
}

// USB 相机全向搜索：与主相机同一套 yolo11-pose 模型（XbhYolo11Pose）
io::Command Decider::decide(
  auto_aim::XbhYolo11Pose & yolo, const Eigen::Vector3d & gimbal_pos, io::USBCamera & usbcam1,
  io::USBCamera & usbcam2, io::USBCamera & usbcam3)
{
  if (count_ < 0 || count_ > 2) {
    throw std::runtime_error("count_ out of valid range [0,2]");
  }
  io::USBCamera * cams[] = {&usbcam1, &usbcam2, &usbcam3};
  cv::Mat usb_img;
  std::chrono::steady_clock::time_point timestamp;
  cams[count_]->read(usb_img, timestamp);

  return decide_with(yolo.detect(usb_img), *cams[count_], gimbal_pos);
}

// decide() 的公共后半段：armors 已由调用方用各自模型检测完成
io::Command Decider::decide_with(
  std::list<auto_aim::Armor> armors, io::USBCamera & cam, const Eigen::Vector3d & gimbal_pos)
{
  Eigen::Vector2d delta_angle;
  auto empty = armor_filter(armors);
  
  // ///debug///
  // cv::resize(usb_img, usb_img, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  // cv::imshow(cam.device_name, usb_img);
  // auto key = cv::waitKey(1);

  // 过滤条件2：目标数量异常（误识别通常会出现很多框）
  if (armors.size() > 2) {
      tools::logger()->debug("[{}] Too many armors: {}, skip", cam.device_name, armors.size());
      count_ = (count_ + 1) % 3;
      return io::Command{false, false, 0, 0};
  }

  if (!empty) {
    auto current_name = armors.front().name;

      // 过滤条件2：连续帧确认
    if (current_name == last_armor_name_[count_]) {
      confirm_count_[count_]++;  // 同一目标，计数+1
    } else {
      confirm_count_[count_] = 1;          // 新目标，重新计数
      last_armor_name_[count_] = current_name;
    }

    // 未达到确认阈值，认为是误识别
    if (confirm_count_[count_] < CONFIRM_THRESHOLD) {
      tools::logger()->debug("[{}] Confirming target {}/{}: {}",
          cam.device_name,
          confirm_count_[count_], CONFIRM_THRESHOLD,
          auto_aim::ARMOR_NAMES[current_name]);
      count_ = (count_ + 1) % 3;
      return io::Command{false, false, 0, 0};
    }
    
    
    delta_angle = this->delta_angle(armors, cam.device_name);
    // tools::logger()->info(
    //   "[{} camera] delta yaw:{:.2f},target pitch:{:.2f},armor number:{},armor name:{}",
    //   cam.device_name, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3)*57.3, delta_angle[1],
    //   armors.size(), auto_aim::ARMOR_NAMES[armors.front().name]);

    count_ = (count_ + 1) % 3;
    return io::Command{
      true, false, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3),
      tools::limit_rad(delta_angle[1] / 57.3)};
  }

  // 没有目标，重置计数器
  confirm_count_[count_] = 0;
  count_ = (count_ + 1) % 3;
  // 如果没有找到目标，返回默认命令
  return io::Command{false, false, 0, 0};
}


io::Command Decider::decide_show(
  auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::USBCamera & usbcam1,
  io::USBCamera & usbcam2, io::USBCamera & usbcam3)
{
  Eigen::Vector2d delta_angle;
  io::USBCamera * cams[] = {&usbcam1, &usbcam2, &usbcam3};

  cv::Mat usb_img;
  std::chrono::steady_clock::time_point timestamp;
  if (count_ < 0 || count_ > 2) {
    throw std::runtime_error("count_ out of valid range [0,2]");
  } 
  cams[count_]->read(usb_img, timestamp);  

  auto armors = yolo.detect(usb_img);
  auto empty = armor_filter(armors);
  
  ///debug///
  cv::resize(usb_img, usb_img, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  cv::imshow(cams[count_]->device_name, usb_img);
  auto key = cv::waitKey(1);

  // 过滤条件2：目标数量异常（误识别通常会出现很多框）
  if (armors.size() > 2) {
      tools::logger()->debug("[{}] Too many armors: {}, skip", cams[count_]->device_name, armors.size());
      count_ = (count_ + 1) % 3;
      return io::Command{false, false, 0, 0};
  }

  if (!empty) {
    auto current_name = armors.front().name;

      // 过滤条件2：连续帧确认
    if (current_name == last_armor_name_[count_]) {
      confirm_count_[count_]++;  // 同一目标，计数+1
    } else {
      confirm_count_[count_] = 1;          // 新目标，重新计数
      last_armor_name_[count_] = current_name;
    }

    // 未达到确认阈值，认为是误识别
    if (confirm_count_[count_] < CONFIRM_THRESHOLD) {
      tools::logger()->debug("[{}] Confirming target {}/{}: {}",
          cams[count_]->device_name,
          confirm_count_[count_], CONFIRM_THRESHOLD,
          auto_aim::ARMOR_NAMES[current_name]);
      count_ = (count_ + 1) % 3;
      return io::Command{false, false, 0, 0};
    }
    
    
    delta_angle = this->delta_angle(armors, cams[count_]->device_name);
    tools::logger()->info(
      "[{} camera] delta yaw:{:.2f},target pitch:{:.2f},armor number:{},armor name:{}",
      cams[count_]->device_name, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3)*57.3, delta_angle[1],
      armors.size(), auto_aim::ARMOR_NAMES[armors.front().name]);

    count_ = (count_ + 1) % 3;
    return io::Command{
      true, false, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3),
      tools::limit_rad(delta_angle[1] / 57.3)};
  }

  // 没有目标，重置计数器
  confirm_count_[count_] = 0;
  count_ = (count_ + 1) % 3;
  // 如果没有找到目标，返回默认命令
  return io::Command{false, false, 0, 0};
}

io::Command Decider::decide(
  auto_aim::YOLO & yolo, const Eigen::Vector3d & gimbal_pos, io::USBCamera & back_camera)
{
  cv::Mat img;
  std::chrono::steady_clock::time_point timestamp;
  back_camera.read(img, timestamp);
  auto armors = yolo.detect(img);

    // 过滤条件2：目标数量异常（误识别通常会出现很多框）
  if (armors.size() >=2) {
      tools::logger()->debug("[{}] Too many armors: {}, skip", back_camera.device_name, armors.size());
      return io::Command{false, false, 0, 0};
  }

  auto empty = armor_filter(armors);

  cv::resize(img, img, {}, 0.5, 0.5);  // 显示时缩小图片尺寸
  cv::imshow(back_camera.device_name, img);
  auto key = cv::waitKey(1);
  
  if (!empty) {
    auto delta_angle = this->delta_angle(armors, back_camera.device_name);
    tools::logger()->debug(
      "[back camera] delta yaw:{:.2f},target pitch:{:.2f},armor number:{},armor name:{}",
      delta_angle[0], delta_angle[1], armors.size(), auto_aim::ARMOR_NAMES[armors.front().name]);

    return io::Command{
      true, false, tools::limit_rad(gimbal_pos[0] + delta_angle[0] / 57.3),
      tools::limit_rad(delta_angle[1] / 57.3)};
  }

  return io::Command{false, false, 0, 0};
}

io::Command Decider::decide(const std::vector<DetectionResult> & detection_queue)
{
  if (detection_queue.empty()) {
    return io::Command{false, false, 0, 0};
  }

  DetectionResult dr = detection_queue.front();
  if (dr.armors.empty()) return io::Command{false, false, 0, 0};
  tools::logger()->info(
    "omniperceptron find {},delta yaw is {:.4f}", auto_aim::ARMOR_NAMES[dr.armors.front().name],
    dr.delta_yaw * 57.3);

  return io::Command{true, false, dr.delta_yaw, dr.delta_pitch};
};

// 先Yaw 再Pitch
Eigen::Vector2d Decider::delta_angle(
  const std::list<auto_aim::Armor> & armors, const std::string & camera)
{
  Eigen::Vector2d delta_angle;
  if (camera == "left") {
    delta_angle[0] = 90 + (new_fov_h_ / 2) - armors.front().center_norm.x * new_fov_h_;
    delta_angle[1] = armors.front().center_norm.y * new_fov_v_ - new_fov_v_ / 2;
    return delta_angle;
  }

  else if (camera == "right") {
    delta_angle[0] = -90 + (new_fov_h_ / 2) - armors.front().center_norm.x * new_fov_h_;
    delta_angle[1] = armors.front().center_norm.y * new_fov_v_ - new_fov_v_ / 2;
    return delta_angle;
  }

  else {
    delta_angle[0] = 180 + (new_fov_h_ / 2) - armors.front().center_norm.x * new_fov_h_;
    // delta_angle[1] = armors.front().center_norm.y * new_fov_v_ - new_fov_v_ / 2 + 15;// 15度相机倾角
    delta_angle[1] = 0;
    return delta_angle;
  }
}

bool Decider::armor_filter(std::list<auto_aim::Armor> & armors)
{
  if (armors.empty()) return true;
  // 低于 yaml 的 main_xbh_score_threshold（默认 0.7）的识别结果丢弃
  armors.remove_if(
    [&](const auto_aim::Armor & a) { return a.confidence < min_confidence_; });
  // 过滤非敌方装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.color != enemy_color_; });
  // 25赛季没有5号装甲板
  armors.remove_if([&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::five; });
  // 不打工程
  armors.remove_if([&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::two; });
  armors.remove_if([&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::four; });
  // 不打前哨站
  armors.remove_if(
    [&](const auto_aim::Armor & a) { return a.name == auto_aim::ArmorName::outpost; });

  // 过滤掉刚复活无敌的装甲板
  armors.remove_if([&](const auto_aim::Armor & a) {
    return std::find(invincible_armor_.begin(), invincible_armor_.end(), a.name) !=
           invincible_armor_.end();
  });

  return armors.empty();
}

void Decider::set_priority(std::list<auto_aim::Armor> & armors)
{
  if (armors.empty()) return;

  const PriorityMap & priority_map = (mode_ == MODE_ONE) ? mode1 : mode2;

  if (!armors.empty()) {
    for (auto & armor : armors) {
      armor.priority = priority_map.at(armor.name);
    }
  }
}

void Decider::sort(std::vector<DetectionResult> & detection_queue)
{
  if (detection_queue.empty()) return;

  // 对每个 DetectionResult 调用 armor_filter 和 set_priority
  for (auto & dr : detection_queue) {
    armor_filter(dr.armors);
    set_priority(dr.armors);

    // 对每个 DetectionResult 中的 armors 进行排序
    dr.armors.sort(
      [](const auto_aim::Armor & a, const auto_aim::Armor & b) { return a.priority < b.priority; });
  }

  // 根据优先级对 DetectionResult 进行排序
  std::sort(
    detection_queue.begin(), detection_queue.end(),
    [](const DetectionResult & a, const DetectionResult & b) {
      return a.armors.front().priority < b.armors.front().priority;
    });
}

Eigen::Vector4d Decider::get_target_info(
  const std::list<auto_aim::Armor> & armors, const std::list<auto_aim::Target> & targets)
{
  if (armors.empty() || targets.empty()) return Eigen::Vector4d::Zero();

  auto target = targets.front();

  for (const auto & armor : armors) {
    if (armor.name == target.name) {
      return Eigen::Vector4d{
        armor.xyz_in_gimbal[0], armor.xyz_in_gimbal[1], 1,
        static_cast<double>(armor.name) + 1};  //避免歧义+1(详见通信协议)
    }
  }

  return Eigen::Vector4d::Zero();
}

void Decider::get_invincible_armor(const std::vector<int8_t> & invincible_enemy_ids)
{
  invincible_armor_.clear();

  if (invincible_enemy_ids.empty()) return;

  for (const auto & id : invincible_enemy_ids) {
    tools::logger()->info("invincible armor id: {}", id);
    invincible_armor_.push_back(auto_aim::ArmorName(id - 1));
  }
}

void Decider::get_auto_aim_target(
  std::list<auto_aim::Armor> & armors, const std::vector<int8_t> & auto_aim_target)
{
  if (auto_aim_target.empty()) return;

  std::vector<auto_aim::ArmorName> auto_aim_targets;

  for (const auto & target : auto_aim_target) {
    if (target <= 0 || static_cast<size_t>(target) > auto_aim::ARMOR_NAMES.size()) {
      tools::logger()->warn("Received invalid auto_aim target value: {}", int(target));
      continue;
    }
    auto_aim_targets.push_back(static_cast<auto_aim::ArmorName>(target - 1));
    tools::logger()->info("nav send auto_aim target is {}", auto_aim::ARMOR_NAMES[target - 1]);
  }

  if (auto_aim_targets.empty()) return;

  armors.remove_if([&](const auto_aim::Armor & a) {
    return std::find(auto_aim_targets.begin(), auto_aim_targets.end(), a.name) ==
           auto_aim_targets.end();
  });
}

}  // namespace omniperception