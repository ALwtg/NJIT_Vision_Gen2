#include "xbh_cboard.hpp"

#include <algorithm>
#include <cstring>

#include "tools/math_tools.hpp"
#include "tools/yaml.hpp"

namespace io
{
namespace
{
constexpr double RAD_TO_DEG = 57.29577951308232;

// 角度折回 [-180, 180)，与 web_teleop_can.py 的 wrap_deg 一致
double wrap_deg(double deg)
{
  return deg - 360.0 * std::floor((deg + 180.0) / 360.0);
}

// 度 -> int16 大端编码值（0.01 度）
int16_t encode_deg(double deg)
{
  const double raw = std::clamp(deg * 100.0, -32767.0, 32767.0);
  return static_cast<int16_t>(std::lround(raw));
}
}  // namespace

XbhCBoard::XbhCBoard(const std::string & config_path)
: bullet_speed(0),
  mode(Mode::idle),
  shoot_mode(ShootMode::left_shoot),
  ft_angle(0),
  queue_(5000),
  can_(read_yaml(config_path), std::bind(&XbhCBoard::callback, this, std::placeholders::_1))
// 注意: callback的运行会早于XbhCBoard构造函数的完成
{
  tools::logger()->info("[XbhCboard] Waiting for queue_...");
  queue_.pop(data_ahead_);  //给data_ahead_一个初始值
  queue_.pop(data_behind_); //给data_behind_一个初始值
  tools::logger()->info("[XbhCboard] Opened.");
}

Eigen::Quaterniond XbhCBoard::imu_at(std::chrono::steady_clock::time_point timestamp)
{
  if (data_behind_.timestamp < timestamp) data_ahead_ = data_behind_;

  while (true) {
    queue_.pop(data_behind_);
    if (data_behind_.timestamp > timestamp) break;
    data_ahead_ = data_behind_;
  }

  Eigen::Quaterniond q_a = data_ahead_.q.normalized();
  Eigen::Quaterniond q_b = data_behind_.q.normalized();
  auto t_a = data_ahead_.timestamp;
  auto t_b = data_behind_.timestamp;
  auto t_c = timestamp;
  std::chrono::duration<double> t_ab = t_b - t_a;
  std::chrono::duration<double> t_ac = t_c - t_a;

  // 四元数插值
  auto k = t_ac / t_ab;
  Eigen::Quaterniond q_c = q_a.slerp(k, q_b).normalized();

  return q_c;
}

void XbhCBoard::send(Command command) const
{
  const double yaw_deg = wrap_deg(command.yaw * RAD_TO_DEG);
  const double pitch_deg = command.pitch * RAD_TO_DEG;
  const int16_t yaw_raw = encode_deg(yaw_deg);
  const int16_t pitch_raw = encode_deg(pitch_deg);

  can_frame frame;
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  std::memset(frame.data, 0, sizeof(frame.data));

  // 自瞄只控云台，vx / vy 固定为 0（d5..d7 保持 0）
  frame.data[0] = (command.control ? 0x01 : 0x00) | (command.shoot ? 0x02 : 0x00);
  //frame.data[0] = (command.control ? 0x01 : 0x00) | (command.shoot ? 0x00: 0x00);
  frame.data[1] = (yaw_raw >> 8) & 0xFF;
  frame.data[2] = yaw_raw & 0xFF;
  frame.data[3] = (pitch_raw >> 8) & 0xFF;
  frame.data[4] = pitch_raw & 0xFF;

  try {
    can_.write(&frame);
  } catch (const std::exception & e) {
    tools::logger()->warn("{}", e.what());
  }
}

void XbhCBoard::callback(const can_frame & frame)
{
  auto timestamp = std::chrono::steady_clock::now();

  if (frame.can_id == quaternion_canid_) {
    auto x = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e4;
    auto y = (int16_t)(frame.data[2] << 8 | frame.data[3]) / 1e4;
    auto z = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;
    auto w = (int16_t)(frame.data[6] << 8 | frame.data[7]) / 1e4;

    if (std::abs(x * x + y * y + z * z + w * w - 1) > 1e-2) {
      tools::logger()->warn("Invalid q: {} {} {} {}", w, x, y, z);
      return;
    }

    queue_.push({{w, x, y, z}, timestamp});
  }

  else if (frame.can_id == bullet_speed_canid_) {
    bullet_speed = (int16_t)(frame.data[0] << 8 | frame.data[1]) / 1e2;
    mode = Mode(frame.data[2]);
    shoot_mode = ShootMode(frame.data[3]);
    ft_angle = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;

    // 限制日志输出频率为1Hz
    static auto last_log_time = std::chrono::steady_clock::time_point::min();
    auto now = std::chrono::steady_clock::now();

    if (bullet_speed > 0 && tools::delta_time(now, last_log_time) >= 1.0) {
      const auto mode_index = static_cast<size_t>(mode);
      const auto shoot_mode_index = static_cast<size_t>(shoot_mode);
      tools::logger()->info(
        "[XbhCBoard] Bullet speed: {:.2f} m/s, Mode: {}, Shoot mode: {}, FT angle: {:.2f} rad",
        bullet_speed,
        mode_index < MODES.size() ? MODES[mode_index] : std::to_string(mode_index),
        shoot_mode_index < SHOOT_MODES.size() ? SHOOT_MODES[shoot_mode_index]
                                             : std::to_string(shoot_mode_index),
        ft_angle);
      last_log_time = now;
    }
  }
}

std::string XbhCBoard::read_yaml(const std::string & config_path)
{
  auto yaml = tools::load(config_path);

  quaternion_canid_ = tools::read<int>(yaml, "quaternion_canid");
  bullet_speed_canid_ = tools::read<int>(yaml, "bullet_speed_canid");
  send_canid_ = tools::read<int>(yaml, "send_canid");

  if (!yaml["can_interface"]) {
    throw std::runtime_error("Missing 'can_interface' in YAML configuration.");
  }

  return yaml["can_interface"].as<std::string>();
}

}  // namespace io
