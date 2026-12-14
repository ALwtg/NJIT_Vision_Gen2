// CAN 指令汇聚节点的独立启动入口：订阅 /nav_motion_cmd 与 /aim_cmd，合并成完整 8 字节帧，
// 以 10ms 周期唯一写 can0/0xFF。也可在进程内直接使用 io::CanCommand 类（见 io/ros2/can_command.hpp）。
//
// 用法：
//   ./build/can_command_node
//   ./build/can_command_node --ros-args -p can_interface:=can0 -p can_id:=255 -p send_period_ms:=10
#include <memory>

#include "io/ros2/can_command.hpp"
#include "rclcpp/rclcpp.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<io::CanCommand>());
  rclcpp::shutdown();
  return 0;
}
