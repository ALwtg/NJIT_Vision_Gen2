#ifndef IO__COMMAND_HPP
#define IO__COMMAND_HPP

#include <array>
#include <cstdint>

namespace io
{
struct Command
{
  bool control;
  bool shoot;
  double yaw;
  double pitch;
  double horizon_distance = 0;  //无人机专有
  bool deploy = false;           //部署模式位（data[0] bit2），可由导航/自瞄任一方置 1
};

// CAN 运动帧的统一 8 字节布局（导航 + 自瞄合并后的完整报文）：
//   data[0] bit0 = control (导航)   bit1 = shoot (自瞄)   bit2 = deploy (导航 | 自瞄)
//   data[1..2] tar_yaw    int16 大端，单位 0.01 度
//   data[3..4] tar_pitch  int16 大端，单位 0.01 度
//   data[5..7] vx / vy    各 12 位补码，单位 1/200 m/s
using CanFrame8 = std::array<uint8_t, 8>;

}  // namespace io

#endif  // IO__COMMAND_HPP
