#ifndef IO__XBH_CBOARD_HPP
#define IO__XBH_CBOARD_HPP

#include <Eigen/Geometry>
#include <chrono>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

#include "io/cboard.hpp"
#include "io/command.hpp"
#include "io/socketcan.hpp"
#include "tools/logger.hpp"
#include "tools/thread_safe_queue.hpp"

namespace io
{
// 哨兵（xbh）专有 C 板通信，报文协议与 tests/web_teleop_can.py 一致：
//   data[0]    bit0 = control, bit1 = shoot
//   data[1..2] yaw   int16 大端，单位 0.01 度（wrap 到 [-180, 180)）
//   data[3..4] pitch int16 大端，单位 0.01 度
//   data[5..7] vx / vy 各 12 位补码，单位 1/200 m/s（自瞄不控底盘，固定填 0）
// 回传（0x100 四元数 / 0x110 弹速与模式）与 CBoard 保持一致，
// 因此直接复用 io::Mode / io::ShootMode，便于 aimer 等模块共用。
class XbhCBoard
{
public:
  double bullet_speed;
  Mode mode;
  ShootMode shoot_mode;
  double ft_angle;  //无人机专有

  XbhCBoard(const std::string & config_path);

  Eigen::Quaterniond imu_at(std::chrono::steady_clock::time_point timestamp);

  void send(Command command) const;

private:
  struct IMUData
  {
    Eigen::Quaterniond q;
    std::chrono::steady_clock::time_point timestamp;
  };

  tools::ThreadSafeQueue<IMUData> queue_;  // 必须在can_之前初始化，否则存在死锁的可能
  SocketCAN can_;
  IMUData data_ahead_;
  IMUData data_behind_;

  int quaternion_canid_, bullet_speed_canid_, send_canid_;

  void callback(const can_frame & frame);

  std::string read_yaml(const std::string & config_path);
};

}  // namespace io

#endif  // IO__XBH_CBOARD_HPP
