#include <fmt/core.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <string>
#include <thread>

#include "io/camera.hpp"
#include "io/xbh_cboard.hpp"
// #include "io/ros2/publish2nav.hpp"
// #include "io/ros2/ros2.hpp"
#include "io/usbcamera/usbcamera.hpp"
#include "tasks/auto_aim/aimer.hpp"
#include "tasks/auto_aim/shooter.hpp"
#include "tasks/auto_aim/solver.hpp"
#include "tasks/auto_aim/tracker.hpp"
#include "tasks/auto_aim/yolo.hpp"
#include "tasks/auto_aim/yolos/xbh_yolo11_pose.hpp"
#include "tasks/omniperception/decider.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"

using namespace std::chrono;

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{trace          | logs/aim_trace.csv     | 逐帧诊断CSV路径（只观测，不复位/不改变控制），留空则关闭}"
  "{@config-path   | configs/sentry_xbh.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto config_path = cli.get<std::string>(0);

  // io::ROS2 ros2;
  io::XbhCBoard xbh_cboard(config_path);
  io::Camera camera(config_path);
  io::USBCamera back_camera("video4", config_path);
  io::USBCamera usbcam1("video0", config_path);
  io::USBCamera usbcam2("video2", config_path);

  // 全向感知沿用原有模型（yolo_name: yolov5）
  auto_aim::YOLO yolo(config_path, false);
  // 主相机自瞄使用新的 yolo11-pose 模型
  auto_aim::XbhYolo11Pose xbh_yolo(config_path);
  auto_aim::Solver solver(config_path);
  auto_aim::Tracker tracker(config_path, solver);
  auto_aim::Aimer aimer(config_path);
  auto_aim::Shooter shooter(config_path);

  omniperception::Decider decider(config_path);

  cv::Mat img;

  std::chrono::steady_clock::time_point timestamp;
  io::Command last_command;
  io::Command command;

  // 识别失败时沿用上一帧有效指令角：角度字段不归零，只把 control 置 0 交回下位机
  // 未收到过任何有效指令前（刚启动）保持默认 0，不做特殊处理
  double last_valid_yaw = 0.0;
  double last_valid_pitch = 0.0;
  bool has_last_valid_angle = false;

  // 调试显示的耗时统计（指数滑动平均，避免数字剧烈跳动）
  double detect_ms = 0.0;
  double loop_ms = 0.0;
  auto last_loop_time = std::chrono::steady_clock::now();

  /// 逐帧诊断日志：只记录，不参与任何控制决策
  /// 用于定位云台抖动来源（state 跳变 / control 跳变 / 指令角跳变 / EKF 抖动 / 观测角抖动）
  std::ofstream trace;
  long trace_frames = 0;
  std::string trace_last_state = "lost";
  const auto trace_start_time = std::chrono::steady_clock::now();
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  {
    const auto trace_path = cli.get<std::string>("trace");
    if (!trace_path.empty()) {
      std::error_code ec;
      const auto parent = std::filesystem::path(trace_path).parent_path();
      if (!parent.empty()) std::filesystem::create_directories(parent, ec);
      trace.open(trace_path, std::ios::out | std::ios::trunc);
      if (!trace) {
        tools::logger()->warn("[trace] 无法写入 {}，逐帧诊断日志已关闭", trace_path);
      } else {
        trace << "t_ms,loop_ms,detect_ms,fps,state,state_chg,det_raw,det_in,"
                 "control,shoot,yaw_cmd,pitch_cmd,yaw_gimbal,pitch_gimbal,d_yaw,d_pitch,"
                 "aim_valid,aim_x,aim_y,aim_z,"
                 "tgt_n,tgt_x,tgt_y,tgt_yaw,tgt_w,tgt_r,tgt_jumped,tgt_div,nif,"
                 "obs_yaw_raw,obs_yaw_opt,obs_dist,obs_ratio,hold\n";
        tools::logger()->info("[trace] 逐帧诊断日志 -> {}（--trace=\"\" 可关闭）", trace_path);
      }
    }
  }
  const auto wrap180 = [](double deg) {
    return deg - 360.0 * std::floor((deg + 180.0) / 360.0);
  };

  while (!exiter.exit()) {
    camera.read(img, timestamp);
    Eigen::Quaterniond q = xbh_cboard.imu_at(timestamp - 1ms);
    // recorder.record(img, q, timestamp);//数据录制

    /// 自瞄核心逻辑
    solver.set_R_gimbal2world(q);
    //把旋转矩阵转换成按照 Z-Y-X 顺序表示的欧拉角
    Eigen::Vector3d gimbal_pos = tools::eulers(solver.R_gimbal2world(), 2, 1, 0);//2 1 0表示z y x

    const auto detect_start = std::chrono::steady_clock::now();
    auto armors = xbh_yolo.detect(img);
    const double raw_detect_ms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - detect_start)
                                   .count();
    const auto detections = armors.size();  // 过滤前的检测数量
    const auto armors_vis = armors;         // 绘制副本：armors 之后会被原地过滤/更新

    //通过 ROS2 获取敌方状态，识别无敌装甲板
    // decider.get_invincible_armor(ros2.subscribe_enemy_status());

    decider.armor_filter(armors);

    //通过 ROS2 接收指定自瞄目标
    // decider.get_auto_aim_target(armors, ros2.subscribe_autoaim_target());

    decider.set_priority(armors);

    auto targets = tracker.track(armors, timestamp);

    // io::Command command{false, false, 0, 0};
    //#####################################################################################
    /// 全向感知逻辑（此处逻辑似乎有问题）##########################################################3
    if (tracker.state() == "lost")//如果目标丢失
    {
      command = decider.decide(yolo, gimbal_pos, usbcam1, usbcam2, back_camera); //全向感知轮训搜索目标
    }
    else                          //如果发现目标
    {
      command = aimer.aim(targets, timestamp, xbh_cboard.bullet_speed, xbh_cboard.shoot_mode);//自瞄，计算云台瞄准角
    }
    //#####################################################################################
    
    
    
    /// 识别不到（aimer/decider 返回 control=false，角度为 0）时：
    /// 角度沿用上一帧有效值，control 保持 false 交回下位机 —— 不再下发 0/0 导致云台自动回 0 点
    bool hold_angle = false;
    if (command.control) {
      last_valid_yaw = command.yaw;
      last_valid_pitch = command.pitch;
      has_last_valid_angle = true;
    } else if (has_last_valid_angle) {
      command.yaw = last_valid_yaw;
      command.pitch = last_valid_pitch;
      hold_angle = true;
    }

    /// 发射逻辑
    command.shoot = shooter.shoot(command, aimer, targets, gimbal_pos);

    /// 调试显示：在算完 command 之后绘制，文本与当前帧同源，不再晚一帧
    /// 左上角 target = aimer/decider 输出的目标角，gimbal = 四元数解算的云台角（degree）
    /// det 前为过滤前检测数、后为送入 tracker 的数量；bs 为弹速反馈，state 为 tracker 状态
    const auto now = std::chrono::steady_clock::now();
    const double raw_loop_ms =
      std::chrono::duration<double, std::milli>(now - last_loop_time).count();
    last_loop_time = now;
    detect_ms = detect_ms > 0.0 ? detect_ms * 0.8 + raw_detect_ms * 0.2 : raw_detect_ms;
    loop_ms = loop_ms > 0.0 ? loop_ms * 0.8 + raw_loop_ms * 0.2 : raw_loop_ms;
    const double fps = loop_ms > 0.0 ? 1000.0 / loop_ms : 0.0;

    const Eigen::Vector3d gimbal_deg = gimbal_pos * 57.3;
    const std::string target_deg =
      command.control ? fmt::format("yaw {:.2f} pitch {:.2f}", command.yaw * 57.3, command.pitch * 57.3)
                      : std::string("yaw -- pitch --");
    const std::string status = fmt::format(
      "target {} | gimbal yaw {:.2f} pitch {:.2f} | det {}->{} | bs {:.1f} | {}",
      target_deg, gimbal_deg[0], gimbal_deg[1], detections, armors.size(),
      xbh_cboard.bullet_speed, tracker.state());
    const std::string perf =
      fmt::format("FPS {:.1f} | detect {:.1f} ms | loop {:.1f} ms", fps, detect_ms, loop_ms);

    /// 逐帧诊断日志：只观测，不改变控制行为
    if (trace) {
      const std::string state = tracker.state();
      const bool state_chg = state != trace_last_state;
      trace_last_state = state;

      double tgt_x = nan, tgt_y = nan, tgt_yaw = nan, tgt_w = nan, tgt_r = nan;
      int tgt_jumped = 0, tgt_div = 0, nif = 0;
      if (!targets.empty()) {
        auto & tgt = targets.front();
        const Eigen::VectorXd x = tgt.ekf_x();
        if (x.size() >= 9) {
          tgt_x = x[0];
          tgt_y = x[2];
          tgt_yaw = x[6] * 57.3;
          tgt_w = x[7];
          tgt_r = x[8];
        }
        tgt_jumped = tgt.jumped ? 1 : 0;
        tgt_div = tgt.diverged() ? 1 : 0;
        nif = std::accumulate(
          tgt.ekf().recent_nis_failures.begin(), tgt.ekf().recent_nis_failures.end(), 0);
      }

      // 观测量（solvePnP / optimize_yaw 输出）：仅 tracking 时 armors 一定已解算
      double obs_yaw_raw = nan, obs_yaw_opt = nan, obs_dist = nan, obs_ratio = nan;
      if (state == "tracking" && !armors.empty()) {
        const auto & a = armors.front();
        obs_yaw_raw = a.yaw_raw * 57.3;
        obs_yaw_opt = a.ypr_in_world[0] * 57.3;
        obs_dist = std::hypot(a.xyz_in_world[0], a.xyz_in_world[1]);
        obs_ratio = a.ratio;
      }

      const auto & ap = aimer.debug_aim_point;
      const bool aim_valid = ap.valid;
      const double aim_x = aim_valid ? ap.xyza[0] : nan;
      const double aim_y = aim_valid ? ap.xyza[1] : nan;
      const double aim_z = aim_valid ? ap.xyza[2] : nan;

      const double d_yaw = command.control ? wrap180(command.yaw * 57.3 - gimbal_deg[0]) : nan;
      const double d_pitch = command.control ? command.pitch * 57.3 - gimbal_deg[1] : nan;
      const double t_ms =
        std::chrono::duration<double, std::milli>(now - trace_start_time).count();

      trace << fmt::format(
        "{:.1f},{:.2f},{:.2f},{:.2f},{},{},{},{},{},{},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f},"
        "{},{:.3f},{:.3f},{:.3f},{},{:.3f},{:.3f},{:.3f},{:.4f},{:.4f},{},{},{},"
        "{:.3f},{:.3f},{:.3f},{:.3f},{}\n",
        t_ms, loop_ms, detect_ms, fps, state, static_cast<int>(state_chg),
        static_cast<int>(detections), static_cast<int>(armors.size()),
        static_cast<int>(command.control), static_cast<int>(command.shoot), command.yaw * 57.3,
        command.pitch * 57.3, gimbal_deg[0], gimbal_deg[1], d_yaw, d_pitch,
        static_cast<int>(aim_valid), aim_x, aim_y, aim_z, static_cast<int>(targets.size()), tgt_x,
        tgt_y, tgt_yaw, tgt_w, tgt_r, tgt_jumped, tgt_div, nif, obs_yaw_raw, obs_yaw_opt, obs_dist,
        obs_ratio, static_cast<int>(hold_angle));

      if (++trace_frames % 60 == 0) trace.flush();

      // 1Hz 控制台摘要，方便现场直接看
      static auto last_summary = std::chrono::steady_clock::time_point{};
      if (std::chrono::duration<double>(now - last_summary).count() >= 1.0) {
        last_summary = now;
        tools::logger()->info(
          "[trace] {} ctl={} cmd({:.2f},{:.2f}) gimbal({:.2f},{:.2f}) d({:.2f},{:.2f}) "
          "tgt={} obs_yaw {:.2f}->{:.2f}",
          state, static_cast<int>(command.control), command.yaw * 57.3, command.pitch * 57.3,
          gimbal_deg[0], gimbal_deg[1], d_yaw, d_pitch, targets.size(), obs_yaw_raw, obs_yaw_opt);
      }
    }

    xbh_yolo.draw_debug(img, armors_vis, status, perf);

    xbh_cboard.send(command);

    // /// ROS2通信
    // Eigen::Vector4d target_info = decider.get_target_info(armors, targets);

    // ros2.publish(target_info);
  }

  if (trace) {
    trace.flush();
    trace.close();
    tools::logger()->info("[trace] 逐帧诊断日志已保存（{} 行）", trace_frames);
  }

  return 0;
}