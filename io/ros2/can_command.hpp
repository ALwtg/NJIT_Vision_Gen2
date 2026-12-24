#ifndef IO__CAN_COMMAND_HPP
#define IO__CAN_COMMAND_HPP

#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "io/command.hpp"  // io::CanFrame8（8 字节运动帧布局）
#include "io/socketcan.hpp"
#include "rclcpp/executors/single_threaded_executor.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/u_int8_multi_array.hpp"

namespace io
{
// 合并节点参数：独立启动时可被 --ros-args -p xxx:=yyy 覆盖；进程内嵌时直接构造传入
struct CanCommandParams
{
  std::string can_interface{"can0"};
  int can_id{0xff};
  int send_period_ms{10};
  int input_timeout_ms{200};
  std::string nav_topic{"/nav_motion_cmd"};
  std::string aim_topic{"/aim_cmd"};
};

// CAN 指令汇聚节点：订阅导航 / 自瞄两路 8 字节帧，合并成完整一帧，按 send_period_ms 周期
// 唯一写者身份直写总线。合并规则：
//   out[0]    = nav.control | aim.shoot | (nav.deploy | aim.deploy)
//   out[1..4] = aim 帧的 yaw/pitch（自瞄超时保持最后一帧角度，避免云台回 0 点）
//   out[5..7] = nav 帧的 vx/vy（导航超时全 0 = 停车，安全侧）
// 自瞄超时会把 shoot 位清零（角度保留），防止自瞄进程挂掉后持续开火；
// deploy 位（data[0] bit2）两路按位或，超时清掉该路的位。
class CanCommand : public rclcpp::Node
{
public:
  explicit CanCommand(
    const CanCommandParams & params = CanCommandParams(),
    const std::string & node_name = "can_command");

  ~CanCommand() override;

  // 进程内注入（不经 ROS 话题），线程安全
  void update_nav_frame(const CanFrame8 & frame);

  void update_aim_frame(const CanFrame8 & frame);

  const CanCommandParams & params() const {return params_;}

private:
  // 话题回调共用的入口：校验长度后写入对应的缓存与时间戳
  void ingest_frame(
    const std::string & topic, const std_msgs::msg::UInt8MultiArray & msg, bool is_nav);

  void merge_and_send();

  void write_frame(const CanFrame8 & frame);

  CanCommandParams params_;

  std::mutex mutex_;
  CanFrame8 nav_frame_{};
  CanFrame8 aim_frame_{};
  std::chrono::steady_clock::time_point nav_stamp_{};
  std::chrono::steady_clock::time_point aim_stamp_{};

  // 只写不读：回传帧（0x100 / 0x110）仍由 XbhCBoard 自己的 SocketCAN 接收
  std::unique_ptr<SocketCAN> can_;

  rclcpp::Subscription<std_msgs::msg::UInt8MultiArray>::SharedPtr nav_sub_;
  rclcpp::Subscription<std_msgs::msg::UInt8MultiArray>::SharedPtr aim_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

// 自瞄侧发布 /aim_cmd 的薄封装：XbhCBoard 用它把 8 字节帧交给 CanCommand，
// 而不是直写总线。自带 executor 线程，进程内单例使用即可。
class AimCmdPublisher
{
public:
  explicit AimCmdPublisher(
    const std::string & topic = "/aim_cmd",
    const std::string & node_name = "aim_cmd_publisher");

  ~AimCmdPublisher();

  AimCmdPublisher(const AimCmdPublisher &) = delete;
  AimCmdPublisher & operator=(const AimCmdPublisher &) = delete;

  bool ok() const {return ok_;}

  // 当前订阅者数量：为 0 说明 can_command 没在跑，调用方应回退直发 CAN
  size_t subscribers() const {return publisher_ ? publisher_->get_subscription_count() : 0;}

  void publish(const CanFrame8 & frame) const;

private:
  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<std_msgs::msg::UInt8MultiArray>::SharedPtr publisher_;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> executor_;
  std::thread spin_thread_;
  bool inited_ros_{false};
  bool ok_{false};
};

}  // namespace io

#endif  // IO__CAN_COMMAND_HPP
