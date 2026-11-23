#include "xbh_yolo11_pose.hpp"

#include <fmt/core.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <utility>

#include "tools/img_tools.hpp"
#include "tools/logger.hpp"

namespace auto_aim
{
namespace
{
Color to_color(const std::string & name)
{
  if (name == "red") return Color::red;
  if (name == "purple") return Color::purple;
  if (name == "extinguish") return Color::extinguish;
  return Color::blue;
}

ArmorName to_armor_name(const std::string & name)
{
  for (std::size_t i = 0; i < ARMOR_NAMES.size(); ++i) {
    if (ARMOR_NAMES[i] == name) return static_cast<ArmorName>(i);
  }
  return ArmorName::sentry;
}

// 将四点整理为 Solver 需要的顺序：左上、右上、右下、左下
void sort_keypoints(std::vector<cv::Point2f> & keypoints)
{
  if (keypoints.size() != 4) return;

  std::sort(keypoints.begin(), keypoints.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.y < b.y;
  });

  std::vector<cv::Point2f> top_points = {keypoints[0], keypoints[1]};
  std::vector<cv::Point2f> bottom_points = {keypoints[2], keypoints[3]};

  std::sort(top_points.begin(), top_points.end(), [](const cv::Point2f & a, const cv::Point2f & b) {
    return a.x < b.x;
  });
  std::sort(
    bottom_points.begin(), bottom_points.end(),
    [](const cv::Point2f & a, const cv::Point2f & b) { return a.x < b.x; });

  keypoints[0] = top_points[0];     // 左上
  keypoints[1] = top_points[1];     // 右上
  keypoints[2] = bottom_points[1];  // 右下
  keypoints[3] = bottom_points[0];  // 左下
}
}  // namespace

XbhYolo11Pose::XbhYolo11Pose(const std::string & config_path, bool debug) : debug_(debug)
{
  auto yaml = YAML::LoadFile(config_path);

  model_path_ = "assets/best.onnx";
  if (yaml["xbh_yolo11_model_path"]) model_path_ = yaml["xbh_yolo11_model_path"].as<std::string>();

  device_ = "CPU";
  if (yaml["xbh_device"])
    device_ = yaml["xbh_device"].as<std::string>();
  else if (yaml["device"])
    device_ = yaml["device"].as<std::string>();

  if (yaml["xbh_input_width"]) input_w_ = yaml["xbh_input_width"].as<int>();
  if (yaml["xbh_input_height"]) input_h_ = yaml["xbh_input_height"].as<int>();
  if (yaml["xbh_class_num"]) class_num_ = yaml["xbh_class_num"].as<int>();
  if (yaml["xbh_kpt_num"]) kpt_num_ = yaml["xbh_kpt_num"].as<int>();
  if (yaml["xbh_kpt_values"]) kpt_values_ = yaml["xbh_kpt_values"].as<int>();
  if (yaml["xbh_kpt_indices"]) kpt_indices_ = yaml["xbh_kpt_indices"].as<std::vector<int>>();

  if (yaml["xbh_score_threshold"]) score_threshold_ = yaml["xbh_score_threshold"].as<float>();
  if (yaml["xbh_nms_threshold"]) nms_threshold_ = yaml["xbh_nms_threshold"].as<float>();
  if (yaml["xbh_big_armor_ratio"]) big_armor_ratio_ = yaml["xbh_big_armor_ratio"].as<double>();

  min_confidence_ = 0.0;
  if (yaml["xbh_min_confidence"]) min_confidence_ = yaml["xbh_min_confidence"].as<double>();

  // 模型不输出红蓝与编号：颜色优先取 xbh_armor_color，否则沿用 enemy_color
  if (yaml["xbh_armor_color"])
    armor_color_ = to_color(yaml["xbh_armor_color"].as<std::string>());
  else if (yaml["enemy_color"])
    armor_color_ = to_color(yaml["enemy_color"].as<std::string>());

  if (yaml["xbh_armor_name"]) armor_name_ = to_armor_name(yaml["xbh_armor_name"].as<std::string>());

  if (yaml["xbh_debug"]) debug_ = yaml["xbh_debug"].as<bool>();

  use_roi_ = false;
  if (yaml["use_roi"]) use_roi_ = yaml["use_roi"].as<bool>();
  if (yaml["roi"]) {
    roi_ = cv::Rect(
      yaml["roi"]["x"].as<int>(), yaml["roi"]["y"].as<int>(), yaml["roi"]["width"].as<int>(),
      yaml["roi"]["height"].as<int>());
    offset_ = cv::Point2f(static_cast<float>(roi_.x), static_cast<float>(roi_.y));
  }

  auto model = core_.read_model(model_path_);

  // 以 onnx 的实际输入尺寸为准，避免 yaml 与模型不一致
  const auto input_shape = model->input().get_partial_shape();
  if (input_shape.rank().is_static() && input_shape.size() == 4) {
    const auto & h = input_shape[2];
    const auto & w = input_shape[3];
    if (h.is_static() && w.is_static()) {
      input_h_ = static_cast<int>(h.get_length());
      input_w_ = static_cast<int>(w.get_length());
    }
  }

  ov::preprocess::PrePostProcessor ppp(model);
  auto & input = ppp.input();

  input.tensor()
    .set_element_type(ov::element::u8)
    .set_shape({1, static_cast<int64_t>(input_h_), static_cast<int64_t>(input_w_), 3})
    .set_layout("NHWC")
    .set_color_format(ov::preprocess::ColorFormat::BGR);

  input.model().set_layout("NCHW");

  input.preprocess()
    .convert_element_type(ov::element::f32)
    .convert_color(ov::preprocess::ColorFormat::RGB)
    .scale(255.0);

  model = ppp.build();
  compiled_model_ = core_.compile_model(
    model, device_, ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));

  tools::logger()->info(
    "[xbh] yolo11-pose loaded: {} input {}x{} class_num {} kpt {}x{} color {} name {}",
    model_path_, input_w_, input_h_, class_num_, kpt_num_, kpt_values_, COLORS[armor_color_],
    ARMOR_NAMES[armor_name_]);
}

std::list<Armor> XbhYolo11Pose::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    tools::logger()->warn("[xbh] empty img, camera drop!");
    return std::list<Armor>();
  }

  cv::Mat bgr_img = raw_img;
  if (use_roi_) {
    cv::Rect roi = roi_;
    if (roi.width == -1) roi.width = raw_img.cols;
    if (roi.height == -1) roi.height = raw_img.rows;
    roi &= cv::Rect(0, 0, raw_img.cols, raw_img.rows);
    if (roi.width <= 0 || roi.height <= 0) {
      tools::logger()->warn("[xbh] invalid roi!");
      return std::list<Armor>();
    }
    bgr_img = raw_img(roi);
  }

  // letterbox：保持比例、居中填充（与 ultralytics 训练/验证一致）
  const double scale = std::min(
    static_cast<double>(input_w_) / bgr_img.cols, static_cast<double>(input_h_) / bgr_img.rows);
  int w = std::max(1, static_cast<int>(std::round(bgr_img.cols * scale)));
  int h = std::max(1, static_cast<int>(std::round(bgr_img.rows * scale)));
  w = std::min(w, input_w_);
  h = std::min(h, input_h_);
  const int pad_x = (input_w_ - w) / 2;
  const int pad_y = (input_h_ - h) / 2;

  cv::Mat input(input_h_, input_w_, CV_8UC3, cv::Scalar(114, 114, 114));
  cv::resize(bgr_img, input(cv::Rect(pad_x, pad_y, w, h)), cv::Size(w, h));

  ov::Tensor input_tensor(
    ov::element::u8, {1, static_cast<size_t>(input_h_), static_cast<size_t>(input_w_), 3},
    input.data);

  auto infer_request = compiled_model_.create_infer_request();
  infer_request.set_input_tensor(input_tensor);
  infer_request.infer();

  auto output_tensor = infer_request.get_output_tensor();
  auto output_shape = output_tensor.get_shape();
  cv::Mat output(
    static_cast<int>(output_shape[1]), static_cast<int>(output_shape[2]), CV_32F,
    output_tensor.data());

  return parse(output, scale, pad_x, pad_y, raw_img, bgr_img, frame_count);
}

std::list<Armor> XbhYolo11Pose::parse(
  const cv::Mat & output, double scale, int pad_x, int pad_y, const cv::Mat & raw_img,
  const cv::Mat & bgr_img, int frame_count)
{
  // 输出为 [4 + nc + kpt_num * kpt_values, anchors]，转成 [anchors, channels]
  cv::Mat pred;
  cv::transpose(output, pred);

  const int kpt_offset = 4 + class_num_;

  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  for (int r = 0; r < pred.rows; ++r) {
    const float * row = pred.ptr<float>(r);

    double score = 0.0;
    int class_id = 0;
    for (int c = 0; c < class_num_; ++c) {
      if (row[4 + c] > score) {
        score = row[4 + c];
        class_id = c;
      }
    }
    if (score < score_threshold_) continue;

    const float cx = row[0], cy = row[1], bw = row[2], bh = row[3];
    const int left = static_cast<int>((cx - 0.5f * bw - pad_x) / scale);
    const int top = static_cast<int>((cy - 0.5f * bh - pad_y) / scale);
    const int width = static_cast<int>(bw / scale);
    const int height = static_cast<int>(bh / scale);
    if (width <= 0 || height <= 0) continue;

    std::vector<cv::Point2f> keypoints;
    keypoints.reserve(4);
    bool valid = true;
    for (int i = 0; i < 4; ++i) {
      const int idx =
        (i < static_cast<int>(kpt_indices_.size())) ? kpt_indices_[i] : i;
      if (idx < 0 || idx >= kpt_num_) {
        valid = false;
        break;
      }
      const float kx = row[kpt_offset + idx * kpt_values_ + 0];
      const float ky = row[kpt_offset + idx * kpt_values_ + 1];
      keypoints.emplace_back(
        static_cast<float>((kx - pad_x) / scale), static_cast<float>((ky - pad_y) / scale));
    }
    if (!valid || keypoints.size() != 4) continue;

    sort_keypoints(keypoints);

    ids.emplace_back(class_id);
    confidences.emplace_back(static_cast<float>(score));
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(std::move(keypoints));
  }

  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  std::list<Armor> armors;
  for (const auto & i : indices) {
    if (use_roi_) {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }

    auto & armor = armors.back();
    armor.color = armor_color_;
    armor.name = armor_name_;
    armor.type = armor.ratio > big_armor_ratio_ ? ArmorType::big : ArmorType::small;
    armor.center_norm = cv::Point2f(
      armor.center.x / static_cast<float>(raw_img.cols),
      armor.center.y / static_cast<float>(raw_img.rows));
  }

  // 过滤退化的四点（重合、比例异常）以及可选的最低置信度
  armors.remove_if([&](const Armor & a) {
    const bool invalid_ratio = !std::isfinite(a.ratio) || a.ratio <= 0.0;
    const bool low_confidence = min_confidence_ > 0.0 && a.confidence < min_confidence_;
    return invalid_ratio || low_confidence;
  });

  if (debug_) draw_detections(raw_img, armors, frame_count);

  return armors;
}

void XbhYolo11Pose::draw_detections(
  const cv::Mat & img, const std::list<Armor> & armors, int frame_count) const
{
  auto detection = img.clone();
  tools::draw_text(detection, fmt::format("[{}]", frame_count), {10, 30}, {255, 255, 255});

  for (const auto & armor : armors) {
    auto info = fmt::format(
      "{:.2f} {} {} {:.2f}", armor.confidence, ARMOR_NAMES[armor.name], ARMOR_TYPES[armor.type],
      armor.ratio);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }

  if (use_roi_) cv::rectangle(detection, roi_, cv::Scalar(0, 255, 0), 2);

  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("xbh detection", detection);
  cv::waitKey(1);
}

}  // namespace auto_aim
