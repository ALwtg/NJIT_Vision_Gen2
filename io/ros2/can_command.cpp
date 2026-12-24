#include "can_command.hpp"

#include <algorithm>
#include <utility>

#include "tools/logger.hpp"
#include "tools/math_tools.hpp"

namespace io
{
namespace
{
// 秒级限频日志：同一类告警每秒最多输出一次，避免 100Hz 定时器刷屏
bool due_for_log(std::chrono::steady_clock::time_point & last)
{
  const auto now = std::chrono::steady_clock::now();
  if (last != std::chrono::steady_clock::time_point{} && tools::delta_time(now, last) < 1.0) {
    return false;
  }
  last = now;
  return true;
}
}  // namespace

CanCommand::CanCommand(const CanCommandParams & params, const std::string & node_name)
: Node(node_name), params_(params)
{
  // 独立启动时可用 --ros-args -p can_interface:=can0 -p can_id:=255 ... 覆盖
  params_.can_interface = declare_parameter<std::string>("can_interface", params_.can_interface);
  params_.can_id = declare_parameter<int>("can_id", params_.can_id);
  params_.send_period_ms = declare_parameter<int>("send_period_ms", params_.send_period_ms);
  params_.input_timeout_ms = declare_parameter<int>("input_timeout_ms", params_.input_timeout_ms);
  params_.nav_topic = declare_parameter<std::string>("nav_topic", params_.nav_topic);
  params_.aim_topic = declare_parameter<std::string>("aim_topic", params_.aim_topic);

  if (params_.send_period_ms <= 0) {
    RCLCPP_WARN(get_logger(), "非法 send_period_ms=%d，回退 10ms", params_.send_period_ms);
    params_.send_period_ms = 10;
  }
  if (params_.input_timeout_ms <= 0) {
    RCLCPP_WARN(get_logger(), "非法 input_timeout_ms=%d，回退 200ms", params_.input_timeout_ms);
    params_.input_timeout_ms = 200;
  }

  can_ = std::make_unique<SocketCAN>(params_.can_interface, [](const can_frame &) {});

  nav_sub_ = create_subscription<std_msgs::msg::UInt8MultiArray>(
    params_.nav_topic, rclcpp::QoS(10),
    [this](std_msgs::msg::UInt8MultiArray::ConstSharedPtr msg) {
      ingest_frame(params_.nav_topic, *msg, true);
    });

  aim_sub_ = create_subscription<std_msgs::msg::UInt8MultiArray>(
    params_.aim_topic, rclcpp::QoS(10),
    [this](std_msgs::msg::UInt8MultiArray::ConstSharedPtr msg) {
      ingest_frame(params_.aim_topic, *msg, false);
    });

  timer_ = create_wall_timer(
    std::chrono::milliseconds(params_.send_period_ms), [this]() {merge_and_send();});

  RCLCPP_INFO(get_logger(),
    "can_command 就绪: %s id=0x%X 周期=%dms 超时=%dms 订阅 %s + %s(自瞄超时保持角度)",
    params_.can_interface.c_str(), params_.can_id, params_.send_period_ms,
    params_.input_timeout_ms, params_.nav_topic.c_str(), params_.aim_topic.c_str());
}

CanCommand::~CanCommand()
{
  if (timer_) timer_->cancel();
  can_.reset();
  RCLCPP_INFO(get_logger(), "can_command 退出，总线写者交还");
}

void CanCommand::update_nav_frame(const CanFrame8 & frame)
{
  std::lock_guard<std::mutex> lock(mutex_);
  nav_frame_ = frame;
  nav_stamp_ = std::chrono::steady_clock::now();
}

void CanCommand::update_aim_frame(const CanFrame8 & frame)
{
  std::lock_guard<std::mutex> lock(mutex_);
  aim_frame_ = frame;
  aim_stamp_ = std::chrono::steady_clock::now();
}

void CanCommand::ingest_frame(
  const std::string & topic, const std_msgs::msg::UInt8MultiArray & msg, bool is_nav)
{
  if (msg.data.size() < 8) {
    static auto last = std::chrono::steady_clock::time_point{};
    if (due_for_log(last)) {
      RCLCPP_WARN(get_logger(), "%s 帧长度 %zu < 8，丢弃", topic.c_str(), msg.data.size());
    }
    return;
  }

  CanFrame8 frame{};
  std::copy_n(msg.data.begin(), 8, frame.begin());

  if (is_nav) {
    update_nav_frame(frame);
  } else {
    update_aim_frame(frame);
  }
}

void CanCommand::merge_and_send()
{
  const auto now = std::chrono::steady_clock::now();
  const auto timeout = std::chrono::milliseconds(params_.input_timeout_ms);

  CanFrame8 nav{};
  CanFrame8 aim{};
  bool nav_ok = false;
  bool aim_ok = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    nav = nav_frame_;
    aim = aim_frame_;
    nav_ok = nav_stamp_ != std::chrono::steady_clock::time_point{} && (now - nav_stamp_) < timeout;
    aim_ok = aim_stamp_ != std::chrono::steady_clock::time_point{} && (now - aim_stamp_) < timeout;
  }

  CanFrame8 out{};  // 初值全 0，未被任何一侧覆盖的字节即为 0

  // data[0]: control 来自导航，shoot 来自自瞄，deploy 为导航/自瞄按位或（两方都为 0 才 0）；
  // 某一路超时则清掉该路的位（自瞄超时清 shoot/deploy，导航超时清 control/deploy），另一路仍可置 1
  const uint8_t nav_deploy = (nav_ok && (nav[0] & 0x04U)) ? 0x04U : 0U;
  const uint8_t aim_deploy = (aim_ok && (aim[0] & 0x04U)) ? 0x04U : 0U;
  out[0] = static_cast<uint8_t>((nav_ok ? (nav[0] & 0x01U) : 0U) |
                                (aim_ok ? (aim[0] & 0x02U) : 0U) | nav_deploy | aim_deploy);

  // data[1..4]: yaw / pitch 全部来自自瞄；自瞄超时保持最后一帧角度（未收到过时为 0）
  for (int i = 1; i <= 4; ++i) out[i] = aim[i];

  // data[5..7]: vx / vy 全部来自导航；导航超时全 0 = 停车
  for (int i = 5; i <= 7; ++i) out[i] = nav_ok ? nav[i] : 0U;

  write_frame(out);
}

void CanCommand::write_frame(const CanFrame8 & frame)
{
  can_frame raw{};
  raw.can_id = static_cast<canid_t>(params_.can_id);
  raw.can_dlc = 8;
  std::copy(frame.begin(), frame.end(), raw.data);

  try {
    can_->write(&raw);
  } catch (const std::exception & e) {
    // SocketCAN 内部守护线程负责重连，这里只限频告警，绝不抛出到定时器
    static auto last = std::chrono::steady_clock::time_point{};
    if (due_for_log(last)) {
      RCLCPP_WARN(get_logger(), "CAN 写出失败(%s id=0x%X): %s", params_.can_interface.c_str(),
        params_.can_id, e.what());
    }
  }
}

AimCmdPublisher::AimCmdPublisher(const std::string & topic, const std::string & node_name)
{
  try {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
      inited_ros_ = true;
    }

    node_ = std::make_shared<rclcpp::Node>(node_name);
    publisher_ = node_->create_publisher<std_msgs::msg::UInt8MultiArray>(topic, rclcpp::QoS(10));

    executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
    executor_->add_node(node_);
    spin_thread_ = std::thread([this]() {executor_->spin();});

    ok_ = true;
    tools::logger()->info("[AimCmdPublisher] 已发布 {}（自瞄帧交由 can_command 合帧下发）", topic);
  } catch (const std::exception & e) {
    ok_ = false;
    tools::logger()->warn("[AimCmdPublisher] ROS2 初始化失败({}), 回退直发 CAN", e.what());
  }
}

AimCmdPublisher::~AimCmdPublisher()
{
  if (executor_) executor_->cancel();
  if (spin_thread_.joinable()) spin_thread_.join();
  executor_.reset();
  publisher_.reset();
  node_.reset();

  if (inited_ros_) {
    rclcpp::shutdown();
    inited_ros_ = false;
  }
}

void AimCmdPublisher::publish(const CanFrame8 & frame) const
{
  if (!ok_ || !publisher_) return;

  std_msgs::msg::UInt8MultiArray msg;
  msg.data.assign(frame.begin(), frame.end());
  publisher_->publish(msg);
}

}  // namespace io
