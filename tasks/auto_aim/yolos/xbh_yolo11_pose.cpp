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

// 四点顺序固定为：左上、右上、右下、左下（与 Armor / Solver 一致）
// 只做退化学检查，不再按坐标几何重排，避免破坏模型给出的点序语义
bool valid_quad(const std::vector<cv::Point2f> & keypoints, const cv::Size & img_size)
{
  if (keypoints.size() != 4) return false;

  constexpr double min_len = 1.0;  // px，短于此长度的边视为退化
  for (const auto & pt : keypoints) {
    if (!std::isfinite(pt.x) || !std::isfinite(pt.y)) return false;
    if (pt.x < -img_size.width || pt.x > 2.0f * img_size.width) return false;
    if (pt.y < -img_size.height || pt.y > 2.0f * img_size.height) return false;
  }

  const double width_left = cv::norm(keypoints[0] - keypoints[3]);    // 左灯条
  const double width_right = cv::norm(keypoints[1] - keypoints[2]);   // 右灯条
  const double height_top = cv::norm(keypoints[0] - keypoints[1]);    // 上边
  const double height_bottom = cv::norm(keypoints[3] - keypoints[2]); // 下边

  return std::min(width_left, width_right) > min_len &&
         std::min(height_top, height_bottom) > min_len;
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
  if (yaml["xbh_kpt_visibility_threshold"])
    min_kpt_visibility_ = yaml["xbh_kpt_visibility_threshold"].as<double>();

  min_confidence_ = 0.0;
  if (yaml["xbh_min_confidence"]) min_confidence_ = yaml["xbh_min_confidence"].as<double>();

  // 传统视觉判色参数（可选，缺省沿用 ColorScoreConfig 的默认值）
  ColorScoreConfig color_config;
  if (yaml["xbh_color_min_brightness"])
    color_config.min_brightness = yaml["xbh_color_min_brightness"].as<int>();
  if (yaml["xbh_color_min_saturation"])
    color_config.min_saturation = yaml["xbh_color_min_saturation"].as<double>();
  if (yaml["xbh_color_stride"]) color_config.stride = yaml["xbh_color_stride"].as<int>();
  if (yaml["xbh_color_shrink"]) color_config.shrink = yaml["xbh_color_shrink"].as<int>();
  color_classifier_ = ArmorColorClassifier(color_config);

  // 模型不输出红蓝与编号：armor_color_ 仅作判色兜底（判色由 xbh_color_* 参数控制）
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

  std::string kpt_idx_str;
  for (const auto idx : kpt_indices_) kpt_idx_str += fmt::format("{} ", idx);

  tools::logger()->info(
    "[xbh] yolo11-pose loaded: {} input {}x{} class_num {} kpt {}x{} indices [{}] vis>= {:.2f} "
    "color auto (fallback {}) name {} color_params(brightness>= {}, saturation>= {:.2f}, "
    "stride {}, shrink {})",
    model_path_, input_w_, input_h_, class_num_, kpt_num_, kpt_values_, kpt_idx_str,
    min_kpt_visibility_, COLORS[armor_color_], ARMOR_NAMES[armor_name_],
    color_classifier_.config().min_brightness, color_classifier_.config().min_saturation,
    color_classifier_.config().stride, color_classifier_.config().shrink);
}

std::list<Armor> XbhYolo11Pose::detect(const cv::Mat & raw_img, int frame_count)
{
  if (raw_img.empty()) {
    // 相机不可用时每帧都会走到这里，日志限频，避免刷屏
    static auto last_warn_time = std::chrono::steady_clock::time_point{};
    const auto now = std::chrono::steady_clock::now();
    if (std::chrono::duration<double>(now - last_warn_time).count() > 2.0) {
      tools::logger()->warn("[xbh] empty img (camera not available), skip frame");
      last_warn_time = now;
    }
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
  if (output_shape.size() < 2) {
    tools::logger()->warn("[xbh] unexpected output rank {}", output_shape.size());
    return std::list<Armor>();
  }
  // 取最后两维，兼容 [1, channels, anchors] 与 [channels, anchors]
  const int out_rows = static_cast<int>(output_shape[output_shape.size() - 2]);
  const int out_cols = static_cast<int>(output_shape[output_shape.size() - 1]);
  cv::Mat output(out_rows, out_cols, CV_32F, output_tensor.data());

  return parse(output, scale, pad_x, pad_y, raw_img, bgr_img, frame_count);
}

std::list<Armor> XbhYolo11Pose::parse(
  const cv::Mat & output, double scale, int pad_x, int pad_y, const cv::Mat & raw_img,
  const cv::Mat & bgr_img, int frame_count)
{
  // 模型通道数：4(xywh) + nc + kpt_num * kpt_values（4 点 × 3 值 → 17）
  const int expected_channels = 4 + class_num_ + kpt_num_ * kpt_values_;

  // 统一成 [anchors, channels]，兼容 [1, channels, anchors] 与 [1, anchors, channels] 两种导出
  cv::Mat pred;
  if (output.cols == expected_channels && output.rows != expected_channels) {
    pred = output;
  } else if (output.rows == expected_channels && output.cols != expected_channels) {
    cv::transpose(output, pred);
  } else if (output.rows <= output.cols) {
    // yaml 通道数与模型不一致时，按“较小维度是通道维”兜底
    cv::transpose(output, pred);
  } else {
    pred = output;
  }

  const int kpt_offset = 4 + class_num_;
  const int kpt_channels = pred.cols - kpt_offset;
  if (kpt_num_ <= 0 || kpt_channels <= 0 || kpt_channels % kpt_num_ != 0) {
    tools::logger()->warn(
      "[xbh] unexpected output shape [{}x{}], expected channels {} (nc {} kpt {}x{})", output.rows,
      output.cols, expected_channels, class_num_, kpt_num_, kpt_values_);
    return std::list<Armor>();
  }

  // 以模型实际通道数为准，避免 yaml 的 kpt_values 与模型不一致时越界/错位
  const int kpt_values = kpt_channels / kpt_num_;
  if (kpt_values != kpt_values_) {
    static bool warned = false;
    if (!warned) {
      tools::logger()->warn(
        "[xbh] kpt_values mismatch: yaml {} vs model {}, use model value", kpt_values_,
        kpt_values);
      warned = true;
    }
  }

  const int kpt_count = static_cast<int>(kpt_indices_.size());
  if (kpt_count != 4) {
    tools::logger()->warn("[xbh] xbh_kpt_indices should have 4 elements, got {}", kpt_count);
    return std::list<Armor>();
  }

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

    // 按 kpt_indices_ 固定映射为：左上、右上、右下、左下（不做几何重排）
    std::vector<cv::Point2f> keypoints;
    keypoints.reserve(4);
    bool valid = true;
    for (int i = 0; i < 4; ++i) {
      const int idx = kpt_indices_[i];
      if (idx < 0 || idx >= kpt_num_) {
        valid = false;
        break;
      }
      const float * kpt = row + kpt_offset + idx * kpt_values;
      const float kx = kpt[0];
      const float ky = kpt[1];
      const float kv = (kpt_values >= 3) ? kpt[2] : 1.0f;
      if (kv < static_cast<float>(min_kpt_visibility_)) {
        valid = false;
        break;
      }
      keypoints.emplace_back(
        static_cast<float>((kx - pad_x) / scale), static_cast<float>((ky - pad_y) / scale));
    }
    if (!valid || !valid_quad(keypoints, bgr_img.size())) continue;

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
    // 颜色由传统视觉判色给出：裁剪检测框，按红蓝通道差分打分取高分侧
    // 框无效 / 无发光像素时回退 yaml 的 xbh_armor_color
    armor.color = color_classifier_.judge(bgr_img, armor.box, armor_color_);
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

  (void)frame_count;  // 绘制已移到主循环，帧号不再使用

  return armors;
}

void XbhYolo11Pose::draw_debug(
  const cv::Mat & img, const std::list<Armor> & armors, const std::string & status,
  const std::string & perf) const
{
  if (!debug_ || img.empty()) return;

  auto detection = img.clone();
  // 状态文本：紫色（BGR 255,0,255），绘制在第二行（font_scale=1.0 时行高约 30px）
  tools::draw_text(detection, status, {10, 60}, {255, 0, 255});

  for (const auto & armor : armors) {
    // 判色框在（可能的）ROI 坐标系下，绘制时补偿回原图坐标，同时把红蓝得分打出来便于现场调参
    cv::Rect score_box = armor.box;
    if (use_roi_) {
      score_box.x += static_cast<int>(offset_.x);
      score_box.y += static_cast<int>(offset_.y);
    }
    const auto score = color_classifier_.score(img, score_box);
    auto info = fmt::format(
      "{:.2f} {} {} {} {:.2f} B{:.0f} R{:.0f}", armor.confidence, COLORS[armor.color],
      ARMOR_NAMES[armor.name], ARMOR_TYPES[armor.type], armor.ratio, score.blue, score.red);
    tools::draw_points(detection, armor.points, {0, 255, 0});
    tools::draw_text(detection, info, armor.center, {0, 255, 0});
  }

  if (use_roi_) cv::rectangle(detection, roi_, cv::Scalar(0, 255, 0), 2);

  // 右上角：帧率与单帧耗时，按文本宽度右对齐
  if (!perf.empty()) {
    int baseline = 0;
    const auto size = cv::getTextSize(perf, cv::FONT_HERSHEY_SIMPLEX, 1.0, 2, &baseline);
    const auto origin = cv::Point(detection.cols - size.width - 10, 30);
    tools::draw_text(detection, perf, origin, {0, 255, 255});
  }

  cv::resize(detection, detection, {}, 0.5, 0.5);
  cv::imshow("xbh detection", detection);
  cv::waitKey(1);
}

}  // namespace auto_aim
