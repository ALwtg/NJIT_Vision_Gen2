#include <fmt/core.h>

#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>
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
#include "tasks/auto_aim/yolos/xbh_yolo11_pose.hpp"
#include "tasks/omniperception/decider.hpp"
#include "tools/exiter.hpp"
#include "tools/img_tools.hpp"
#include "tools/logger.hpp"
#include "tools/math_tools.hpp"
#include "tools/plotter.hpp"
#include "tools/recorder.hpp"
#include "tools/yaml.hpp"

using namespace std::chrono;

//OMP_NUM_THREADS=4 taskset -c 0,2,4,6 ./build/sentry_xbh

const std::string keys =
  "{help h usage ? |                        | 输出命令行参数说明}"
  "{@config-path   | configs/sentry_xbh.yaml | 位置参数，yaml配置文件路径 }";

int main(int argc, char * argv[])
{
  // debug 窗口左下角按钮点击可在 0 / 1 之间切换该变量
  static bool test = false;
  tools::Exiter exiter;
  tools::Plotter plotter;
  tools::Recorder recorder;

  cv::CommandLineParser cli(argc, argv, keys);
  if (cli.has("help")) {
    cli.printMessage();
    return 0;
  }
  auto config_path = cli.get<std::string>(0);

  /// 弹速：yaml 的 bullet_speed 为 0 时使用下位机 0x110 帧反馈的实时弹速，
  /// 大于 0 时忽略反馈、强制使用该固定值（m/s）
  auto yaml = tools::load(config_path);
  const double fixed_bullet_speed = yaml["bullet_speed"] ? yaml["bullet_speed"].as<double>() : 0.0;

  // io::ROS2 ros2;
  io::XbhCBoard xbh_cboard(config_path);
  io::Camera camera(config_path);
  // 三个 USB 相机按角色打开，实际设备路径取自 sentry_xbh.yaml 的 usb_cameras.<角色>
  // （由 train/bind_usb_cameras.py 标定写入，避免 /dev/videoN 编号漂移导致左右反接）
  io::USBCamera back_camera("back", config_path);
  io::USBCamera usbcam1("left", config_path);
  io::USBCamera usbcam2("right", config_path);

  // 全向感知与主相机共用同一套 yolo11-pose 模型（assets/best.onnx）
  // 来源标记 usb_camera 让它读取 usb_xbh_score_threshold，与主相机的 main_xbh_score_threshold 解耦
  auto_aim::XbhYolo11Pose yolo_omni(config_path, false, auto_aim::XbhSource::usb_camera);
  // 主相机自瞄使用新的 yolo11-pose 模型
  auto_aim::XbhYolo11Pose xbh_yolo(config_path);
  xbh_yolo.bind_debug_switch(&test);  // 按钮点击切换 test（仅 debug 窗口显示时生效）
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
    /// 本帧生效的弹速：yaml 固定值优先，否则用下位机反馈
    const double bullet_speed =
      fixed_bullet_speed > 0 ? fixed_bullet_speed : xbh_cboard.bullet_speed;

    //#####################################################################################
    /// 全向感知逻辑（此处逻辑似乎有问题）##########################################################3
    if (tracker.state() == "lost")//如果目标丢失
    {
      command = decider.decide(yolo_omni, gimbal_pos, usbcam1, usbcam2, back_camera); //全向感知轮训搜索目标
    }
    else                          //如果发现目标
    {
      command = aimer.aim(targets, timestamp, bullet_speed);//自瞄，计算云台瞄准角
    }
    //#####################################################################################
    
    
    
    /// 识别不到（aimer/decider 返回 control=false，角度为 0）时：
    /// 角度沿用上一帧有效值，control 保持 false 交回下位机 —— 不再下发 0/0 导致云台自动回 0 点
    if (command.control) {
      last_valid_yaw = command.yaw;
      last_valid_pitch = command.pitch;
      has_last_valid_angle = true;
    } else if (has_last_valid_angle) {
      command.yaw = last_valid_yaw;
      command.pitch = last_valid_pitch;
    }

    /// 发射逻辑
    command.shoot = shooter.shoot(command, aimer, targets, gimbal_pos);
    command.shoot = false;//自动开火就注释这一段

    /// 部署模式位（CAN data[0] bit2 = 1 表示部署模式）：由 debug 窗口按钮切换的 test 控制
    command.deploy = test;

    /// 调试显示：在算完 command 之后绘制，文本与当前帧同源，不再晚一帧
    /// 左上角 target = aimer/decider 输出的目标角，gimbal = 四元数解算的云台角（degree）
    /// det 前为过滤前检测数、后为送入 tracker 的数量；bs 为本帧生效弹速，state 为 tracker 状态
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
      "target {} | gimbal yaw {:.2f} pitch {:.2f} | det {}->{} | bs {:.1f} | {}", target_deg,
      gimbal_deg[0], gimbal_deg[1], detections, armors.size(), bullet_speed, tracker.state());
    const std::string perf =
      fmt::format("FPS {:.1f} | detect {:.1f} ms | loop {:.1f} ms", fps, detect_ms, loop_ms);

    xbh_yolo.draw_debug(img, armors_vis, status, perf);

    xbh_cboard.send(command);

    // /// ROS2通信
    // Eigen::Vector4d target_info = decider.get_target_info(armors, targets);

    // ros2.publish(target_info);
  }

  return 0;
}