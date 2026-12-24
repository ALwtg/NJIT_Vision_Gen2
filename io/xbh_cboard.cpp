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
  ft_angle(0),
  queue_(5000),
  can_(read_yaml(config_path), std::bind(&XbhCBoard::callback, this, std::placeholders::_1))
// 注意: callback的运行会早于XbhCBoard构造函数的完成
{
  tools::logger()->info("[XbhCboard] Waiting for queue_...");
  queue_.pop(data_ahead_);  //给data_ahead_一个初始值
  queue_.pop(data_behind_); //给data_behind_一个初始值

  if (can_mode_ == CanMode::ros_publish) {
#ifdef IO_HAS_ROS2
    aim_pub_ = std::make_unique<AimCmdPublisher>(aim_cmd_topic_);
    if (aim_pub_->ok()) {
      tools::logger()->info(
        "[XbhCboard] 自瞄帧发布到 {}，由 can_command 合帧后唯一写 CAN", aim_cmd_topic_);
    } else {
      aim_pub_.reset();
      tools::logger()->warn("[XbhCboard] aim_cmd 发布器不可用，回退直发 CAN");
    }
#else
    tools::logger()->warn("[XbhCboard] 本次编译未包含 ROS2，aim_can_mode=ros_publish 退化为直发 CAN");
#endif
  } else {
    tools::logger()->info("[XbhCboard] aim_can_mode=direct_can，本类直写 CAN（注意总线写者冲突）");
  }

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

  // 自瞄只控云台，vx / vy 固定为 0（d5..d7 保持 0）
  CanFrame8 data{};
  data[0] = (command.control ? 0x01 : 0x00) | (command.shoot ? 0x02 : 0x00) |
            (command.deploy ? 0x04 : 0x00);
  //data[0] = (command.control ? 0x01 : 0x00) | (command.shoot ? 0x00: 0x00);
  data[1] = (yaw_raw >> 8) & 0xFF;
  data[2] = yaw_raw & 0xFF;
  data[3] = (pitch_raw >> 8) & 0xFF;
  data[4] = pitch_raw & 0xFF;

#ifdef IO_HAS_ROS2
  // 交由 io::CanCommand 与导航帧合并后唯一写总线；
  // 话题上没有订阅者（can_command_node 没启动）时回退直发，避免云台完全不动
  if (can_mode_ == CanMode::ros_publish && aim_pub_ && aim_pub_->ok()) {
    if (aim_pub_->subscribers() > 0) {
      aim_pub_->publish(data);
      return;
    }

    static auto last_warn = std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    if (last_warn == std::chrono::steady_clock::time_point{} || tools::delta_time(now, last_warn) >= 1.0) {
      last_warn = now;
      tools::logger()->warn("[XbhCboard] {} 无订阅者（can_command_node 未运行），回退直发 CAN", aim_cmd_topic_);
    }
  }
#endif

  can_frame frame;
  frame.can_id = send_canid_;
  frame.can_dlc = 8;
  std::memset(frame.data, 0, sizeof(frame.data));
  std::copy(data.begin(), data.end(), frame.data);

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
    // data[3] 原为 shoot_mode（哨兵双枪口选择），本车单发射口，视觉侧不再解析
    ft_angle = (int16_t)(frame.data[4] << 8 | frame.data[5]) / 1e4;

    // 限制日志输出频率为1Hz
    static auto last_log_time = std::chrono::steady_clock::time_point::min();
    auto now = std::chrono::steady_clock::now();

    if (bullet_speed > 0 && tools::delta_time(now, last_log_time) >= 1.0) {
      const auto mode_index = static_cast<size_t>(mode);
      tools::logger()->info(
        "[XbhCBoard] Bullet speed: {:.2f} m/s, Mode: {}, FT angle: {:.2f} rad", bullet_speed,
        mode_index < MODES.size() ? MODES[mode_index] : std::to_string(mode_index), ft_angle);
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

  // 下发方式：ros_publish（默认）把 8 字节帧发布到 aim_cmd_topic，交 can_command 唯一写总线；
  // direct_can 保留旧行为，本类直写 CAN（此时总线上会有两个写者，仅作调试回退）
  const std::string mode =
    yaml["aim_can_mode"] ? yaml["aim_can_mode"].as<std::string>() : std::string("ros_publish");
  if (mode == "direct_can" || mode == "direct") {
    can_mode_ = CanMode::direct_can;
  } else {
    if (mode != "ros_publish" && mode != "ros") {
      tools::logger()->warn("[XbhCboard] 未知 aim_can_mode='{}'，按 ros_publish 处理", mode);
    }
    can_mode_ = CanMode::ros_publish;
  }

  aim_cmd_topic_ =
    yaml["aim_cmd_topic"] ? yaml["aim_cmd_topic"].as<std::string>() : std::string("/aim_cmd");

  return yaml["can_interface"].as<std::string>();
}

}  // namespace io
