#ifndef AUTO_AIM__XBH_YOLO11_POSE_HPP
#define AUTO_AIM__XBH_YOLO11_POSE_HPP

#include <list>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

#include "tasks/auto_aim/armor.hpp"

namespace auto_aim
{
// 独立于历史 YOLO 工厂的 yolo11-pose 检测器，直接读取 onnx（OpenVINO 推理）
// 模型输出：4(xywh) + nc(类别) + kpt_num * kpt_values(关键点)
// 当前模型：nc = 1，kpt_num = 17，kpt_values = 3(x, y, visibility)
// 其中装甲板四点顺序为：左灯条上端点、左灯条下端点、右灯条上端点、右灯条下端点
class XbhYolo11Pose
{
public:
  explicit XbhYolo11Pose(const std::string & config_path, bool debug = false);

  std::list<Armor> detect(const cv::Mat & bgr_img, int frame_count = -1);

private:
  ov::Core core_;
  ov::CompiledModel compiled_model_;

  std::string device_, model_path_;
  int input_w_ = 736, input_h_ = 544;
  int class_num_ = 1, kpt_num_ = 17, kpt_values_ = 3;

  float score_threshold_ = 0.7f;
  float nms_threshold_ = 0.3f;
  double min_confidence_ = 0.85;

  // 模型不输出颜色 / 编号，先按固定值填充（后续可由分类器 / 灯条颜色统计拓展）
  Color armor_color_ = Color::blue;
  ArmorName armor_name_ = ArmorName::sentry;
  double big_armor_ratio_ = 3.0;

  // 装甲板四点对应的关键点索引，顺序即：左灯条上、左灯条下、右灯条上、右灯条下
  std::vector<int> kpt_indices_{0, 1, 2, 3};

  bool use_roi_ = false;
  cv::Rect roi_;
  cv::Point2f offset_{0.f, 0.f};

  bool debug_ = false;

  std::list<Armor> parse(
    const cv::Mat & output, double scale, int pad_x, int pad_y, const cv::Mat & raw_img,
    const cv::Mat & bgr_img, int frame_count);

  void draw_detections(
    const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__XBH_YOLO11_POSE_HPP
