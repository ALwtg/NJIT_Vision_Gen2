#include "shooter.hpp"

#include <yaml-cpp/yaml.h>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace auto_aim
{
Shooter::Shooter(const std::string & config_path) : last_command_{false, false, 0, 0}
{
  auto yaml = YAML::LoadFile(config_path);
  first_tolerance_ = yaml["first_tolerance"].as<double>() / 57.3;    // degree to rad
  second_tolerance_ = yaml["second_tolerance"].as<double>() / 57.3;  // degree to rad
  judge_distance_ = yaml["judge_distance"].as<double>();
  auto_fire_ = yaml["auto_fire"].as<bool>();
}

bool Shooter::shoot(
  const io::Command & command, const auto_aim::Aimer & aimer,
  const std::list<auto_aim::Target> & targets, const Eigen::Vector3d & gimbal_pos)
{
  if (!command.control || targets.empty() || !auto_fire_) return false;

  auto target_x = targets.front().ekf_x()[0];
  auto target_y = targets.front().ekf_x()[2];
  auto tolerance = std::sqrt(tools::square(target_x) + tools::square(target_y)) > judge_distance_
                     ? second_tolerance_
                     : first_tolerance_;
  // yaw 差值必须先折回 [-pi, pi]：指令角与云台角都在 ±180° 附近时可能落在分界两侧，
  // 直接相减会得到约 2π 的差值，导致 shoot 在机器人正后方方向永远无法置 1
  const double d_cmd_yaw = tools::limit_rad(command.yaw - last_command_.yaw);
  const double d_gimbal_yaw = tools::limit_rad(gimbal_pos[0] - last_command_.yaw);

  if (
    std::abs(d_cmd_yaw) < tolerance * 3 &&                     //此时认为command突变不应该射击
    std::abs(d_gimbal_yaw) < tolerance &&                      //应该减去上一次command的yaw值
    aimer.debug_aim_point.valid &&
    std::abs(gimbal_pos[1] - last_command_.pitch) < tolerance * 2) {
    last_command_ = command;
    return true;
  }

  last_command_ = command;
  return false;
}

}  // namespace auto_aim