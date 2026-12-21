#ifndef AUTO_AIM__XBH_YOLO11_POSE_HPP
#define AUTO_AIM__XBH_YOLO11_POSE_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"
#include "tasks/auto_aim/armor_color.hpp"

namespace auto_aim
{
// 检测器实例来源：决定读取哪一组分数门限（main_xbh_score_threshold / usb_xbh_score_threshold）
enum class XbhSource
{
  main_camera,
  usb_camera
};

// 独立于历史 YOLO 工厂的 yolo11-pose 检测器，直接读取 onnx（OpenVINO 推理）
// 模型输出：4(xywh) + nc(类别) + kpt_num * kpt_values(关键点)
// 当前模型（4 点 1-pose）：nc = 1，kpt_num = 4，kpt_values = 3(x, y, visibility)
// 模型关键点顺序（kpt_names: left_up/left_down/right_up/right_down）：
// 左灯条上端中点、左灯条下端中点、右灯条上端中点、右灯条下端中点
class XbhYolo11Pose
{
public:
  explicit XbhYolo11Pose(
    const std::string & config_path, bool debug = false,
    XbhSource source = XbhSource::main_camera);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count = -1);

  // 调试可视化：画检测框 + 左上角状态文本 + 右上角帧率/耗时 + 左下角可点击开关按钮。
  // 由主循环在算完 command 之后调用，保证文本是当前帧的数据（不再晚一帧）。
  void draw_debug(
    const cv::Mat & img, const std::list<Armor> & armors, const std::string & status,
    const std::string & perf);

  // 绑定 debug 窗口按钮控制的开关变量：点击按钮在 0 / 1 之间切换该变量。
  // 未绑定（nullptr）时按钮仍会绘制，但点击无效。
  void bind_debug_switch(bool * flag);

private:
  ov::Core core_;
  ov::CompiledModel compiled_model_;

  std::string device_, model_path_;
  int input_w_ = 736, input_h_ = 544;
  int class_num_ = 1, kpt_num_ = 4, kpt_values_ = 3;

  float score_threshold_ = 0.7f;  // 由 main_/usb_xbh_score_threshold 覆盖
  float nms_threshold_ = 0.3f;

  // 模型不输出颜色 / 编号：颜色由传统视觉判色给出（见 armor_color.hpp），
  // armor_color_ 仅在判色无法进行（框无效 / 无发光像素）时作为兜底
  Color armor_color_ = Color::blue;
  ArmorName armor_name_ = ArmorName::sentry;

  // 传统视觉判色器：在四角点连线四边形（按 shrink 等距内缩/外扩）内按红蓝通道差分打分取高分侧
  ArmorColorClassifier color_classifier_;
  // 本赛季只有一种装甲板尺寸，兜底值取不可达，统一判为 small
  double big_armor_ratio_ = 100.0;

  // 装甲板四点对应的关键点索引
  // 模型输出顺序：0 左灯条上端中点、1 左灯条下端中点、2 右灯条上端中点、3 右灯条下端中点
  // 映射后顺序（Armor / Solver 要求）：左上、右上、右下、左下（均为灯条端部中点）
  std::vector<int> kpt_indices_{0, 2, 3, 1};

  // 关键点可见度门限（仅当 kpt_values >= 3 时生效）
  double min_kpt_visibility_ = 0.0;

  bool use_roi_ = false;
  cv::Rect roi_;
  cv::Point2f offset_{0.f, 0.f};

  bool debug_ = false;

  // debug 窗口按钮：外部开关变量指针 + 按钮在显示图上的位置（缩放后坐标）
  bool * debug_switch_ = nullptr;
  cv::Rect debug_button_rect_;
  bool debug_mouse_registered_ = false;

  // 在缩放后的显示图上绘制按钮（绿=1，红=0）
  void draw_debug_button(cv::Mat & display);

  // 鼠标回调：仅在左键点中按钮时切换开关变量
  static void on_debug_mouse(int event, int x, int y, int flags, void * userdata);

  std::list<Armor> parse(
    const cv::Mat & output, double scale, int pad_x, int pad_y, const cv::Mat & raw_img,
    const cv::Mat & bgr_img, int frame_count);
};

}  // namespace auto_aim

#endif  // AUTO_AIM__XBH_YOLO11_POSE_HPP
