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
// debug 可视化窗口名（imshow / setMouseCallback 共用）
constexpr const char * kDebugWindow = "xbh detection";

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

// 四点顺序固定为：左上、右上、右下、左下（与 Armor / Solver 一致），均为灯条端部中点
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

  const double lightbar_len_left = cv::norm(keypoints[0] - keypoints[3]);   // 左灯条高度
  const double lightbar_len_right = cv::norm(keypoints[1] - keypoints[2]);  // 右灯条高度
  const double armor_width_top = cv::norm(keypoints[0] - keypoints[1]);     // 上边宽度
  const double armor_width_bottom = cv::norm(keypoints[3] - keypoints[2]);  // 下边宽度

  return std::min(lightbar_len_left, lightbar_len_right) > min_len &&
         std::min(armor_width_top, armor_width_bottom) > min_len;
}
}  // namespace

XbhYolo11Pose::XbhYolo11Pose(const std::string & config_path, bool debug, XbhSource source)
: debug_(debug)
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

  // 分数门限按实例来源区分：主相机 / USB 全向相机各一套，yaml 未提供时沿用成员初值 0.7
  const std::string score_key =
    (source == XbhSource::usb_camera) ? "usb_xbh_score_threshold" : "main_xbh_score_threshold";
  if (yaml[score_key]) score_threshold_ = yaml[score_key].as<float>();
  if (yaml["xbh_nms_threshold"]) nms_threshold_ = yaml["xbh_nms_threshold"].as<float>();
  if (yaml["xbh_big_armor_ratio"]) big_armor_ratio_ = yaml["xbh_big_armor_ratio"].as<double>();
  if (yaml["xbh_kpt_visibility_threshold"])
    min_kpt_visibility_ = yaml["xbh_kpt_visibility_threshold"].as<double>();

  // 传统视觉判色参数（可选，缺省沿用 ColorScoreConfig 的默认值）
  ColorScoreConfig color_config;
  if (yaml["xbh_color_min_brightness"])
    color_config.min_brightness = yaml["xbh_color_min_brightness"].as<int>();
  if (yaml["xbh_color_min_saturation"])
    color_config.min_saturation = yaml["xbh_color_min_saturation"].as<double>();
  if (yaml["xbh_color_stride"]) color_config.stride = yaml["xbh_color_stride"].as<int>();
  if (yaml["xbh_color_shrink"])
    color_config.shrink =
      std::clamp(yaml["xbh_color_shrink"].as<int>(), kColorShrinkMin, kColorShrinkMax);
  color_classifier_ = ArmorColorClassifier(color_config);

  // 模型不输出红蓝与编号：armor_color_ 仅作判色兜底（判色由 xbh_color_* 参数控制）
  if (yaml["xbh_armor_color"])
    armor_color_ = to_color(yaml["xbh_armor_color"].as<std::string>());
  else if (yaml["enemy_color"])
    armor_color_ = to_color(yaml["enemy_color"].as<std::string>());

  if (yaml["xbh_armor_name"]) armor_name_ = to_armor_name(yaml["xbh_armor_name"].as<std::string>());

  // USB 全向感知实例不参与主相机的调试窗口，强制关闭
  if (source != XbhSource::usb_camera && yaml["xbh_debug"])
    debug_ = yaml["xbh_debug"].as<bool>();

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

  // letterbox：保持比例、居中填充（与 ultralytics 训练/验证一致）把任意大小、任意长宽比的图片，缩放并居中放到一个固定大小的“画布”上，同时不改变图片原本的长宽比例，填充的部分用灰色（114,114,114）填充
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
    input.data);//生成张量 input.data是图像首地址

  auto infer_request = compiled_model_.create_infer_request();//一个推理请求对象
  infer_request.set_input_tensor(input_tensor);//把输入张量设置到推理请求中
  infer_request.infer();//执行推理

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
  // 入口约定：output 是 infer 输出的原始张量（CV_32F，未做任何拷贝），典型形状
  // [1, 17, 14476] = 1 张图 / 17 通道 / 14476 个 anchor 预测量；
  // 17 = 4(cx,cy,w,h) + nc(1 类) + kpt_num(4 点) * kpt_values(3 值 x,y,vis)。
  // scale / pad_x / pad_y 来自 detect() 的 letterbox，本函数只负责把输出坐标还原回
  // bgr_img 坐标系（ROI 模式下即 ROI 坐标系）；raw_img 仅用于计算 center_norm。
  const int expected_channels = 4 + class_num_ + kpt_num_ * kpt_values_;  // 默认 4+1+4*3=17

  // 维度对齐：统一成 [anchors, channels]，后面就能按“每行一个 anchor”遍历。
  // 导出差异：[1,17,14476] 需转置成 [14476,17]；[1,14476,17] 已对齐，直接引用。
  // 若两个维度都不等于 expected_channels（yaml 与模型不一致），按“较小维度是通道维”兜底，
  // 真实通道数以随后算出的 kpt_channels 为准。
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

  // 关键点区起始列：前 4 列是 cx,cy,w,h，紧跟 class_num_ 列类别分数 → 默认 4+1=5
  const int kpt_offset = 4 + class_num_;
  // 关键点实际占用的通道数：默认 17-5=12，后续所有关键点寻址都基于它而非 yaml 的 kpt_values_
  const int kpt_channels = pred.cols - kpt_offset;
  // 合法性校验：必须能被 kpt_num_(默认 4) 整除，否则每个关键点的 (x,y,vis) 三元组会错位，
  // 读到的是相邻关键点的分量，解析出的四点会完全失真，此时直接返回空结果
  if (kpt_num_ <= 0 || kpt_channels <= 0 || kpt_channels % kpt_num_ != 0) {
    tools::logger()->warn(
      "[xbh] unexpected output shape [{}x{}], expected channels {} (nc {} kpt {}x{})", output.rows,
      output.cols, expected_channels, class_num_, kpt_num_, kpt_values_);
    return std::list<Armor>();
  }

  // 以模型实际通道数为准，避免 yaml 的 kpt_values 与模型不一致时越界/错位
  // （默认 12/4=3 → 每个关键点 (x, y, vis)；只有 2 值时视为无可见度，vis 恒为 1）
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

  // 四点映射表合法性：kpt_indices_ 长度必须为 4（默认 {0,2,3,1}，即模型输出顺序
  // 左灯条上端中点/左灯条下端中点/右灯条上端中点/右灯条下端中点 → Armor 要求的
  // 左上、右上、右下、左下），否则四点无法构成装甲板
  const int kpt_count = static_cast<int>(kpt_indices_.size());
  if (kpt_count != 4) {
    tools::logger()->warn("[xbh] xbh_kpt_indices should have 4 elements, got {}", kpt_count);
    return std::list<Armor>();
  }

  // 候选容器：NMS 需要把全部候选先收集齐再统一抑制，所以这里先平铺存，索引一一对应
  std::vector<int> ids;
  std::vector<float> confidences;
  std::vector<cv::Rect> boxes;
  std::vector<std::vector<cv::Point2f>> armors_key_points;

  // 遍历所有预测框（anchor 行）：每行是一条预测，通道布局为
  // [cx, cy, w, h | cls_0..cls_{nc-1} | kpt_0(x,y,vis) .. kpt_{kpt_num-1}(x,y,vis)]
  // 坐标均处在 letterbox 之后的输入尺寸空间（默认 736x544）
  for (int r = 0; r < pred.rows; ++r) {
    const float * row = pred.ptr<float>(r);

    // 类别分支：得分取类别分数最大值（nc=1 时即 row[4]），同时记录对应类别索引
    double score = 0.0;
    int class_id = 0;
    for (int c = 0; c < class_num_; ++c) {
      if (row[4 + c] > score) {
        score = row[4 + c];
        class_id = c;
      }
    }
    if (score < score_threshold_) continue;  // 低分 anchor 提前丢弃，减少后续开销

    // 框坐标反变换：先去 letterbox 中心填充 (pad_x, pad_y)，再除以缩放比 scale，
    // 得到 bgr_img 坐标系下的 (left, top, width, height)；int 截断方向与既有行为一致
    const float cx = row[0], cy = row[1], bw = row[2], bh = row[3];
    const int left = static_cast<int>((cx - 0.5f * bw - pad_x) / scale);
    const int top = static_cast<int>((cy - 0.5f * bh - pad_y) / scale);
    const int width = static_cast<int>(bw / scale);
    const int height = static_cast<int>(bh / scale);
    if (width <= 0 || height <= 0) continue;  // 还原后退化（贴边/极小框），丢弃

    // 按 kpt_indices_ 固定映射为：左上、右上、右下、左下（灯条端部中点，不做几何重排）
    std::vector<cv::Point2f> keypoints;
    keypoints.reserve(4);
    bool valid = true;
    for (int i = 0; i < 4; ++i) {
      const int idx = kpt_indices_[i];
      // 索引越界（yaml 的 xbh_kpt_indices 写错）→ 整框作废，避免越界读到相邻 anchor 的内存
      if (idx < 0 || idx >= kpt_num_) {
        valid = false;
        break;
      }
      // 关键点寻址：行首 + 关键点区起点 kpt_offset + 第 idx 个关键点 * 每点通道数 kpt_values
      const float * kpt = row + kpt_offset + idx * kpt_values;
      const float kx = kpt[0];
      const float ky = kpt[1];
      // 可见度：只有 kpt_values>=3 才带 vis 分量，否则视为恒可见（1.0）
      const float kv = (kpt_values >= 3) ? kpt[2] : 1.0f;
      // 可见度低于门限 → 整框作废（默认门限 0，等于不启用）
      if (kv < static_cast<float>(min_kpt_visibility_)) {
        valid = false;
        break;
      }
      // 关键点坐标同样做 padding 反变换 + 反缩放，落到与检测框相同的坐标系
      keypoints.emplace_back(
        static_cast<float>((kx - pad_x) / scale), static_cast<float>((ky - pad_y) / scale));
    }
    // valid_quad 额外几何校验：四点重合 / 顺序错乱 / 面积过小 / 超出图像 都视为无效框
    if (!valid || !valid_quad(keypoints, bgr_img.size())) continue;

    ids.emplace_back(class_id);
    confidences.emplace_back(static_cast<float>(score));
    boxes.emplace_back(left, top, width, height);
    armors_key_points.emplace_back(std::move(keypoints));
  }//装甲板遍历

  // NMS：对 boxes 做贪心抑制，indices 为保留下来的候选下标
  // （按置信度降序，指向上面四个平行容器）
  // 模型只有 1 个类别，因此等价于全局单类 NMS；IoU 门限为 yaml 的 xbh_nms_threshold
  std::vector<int> indices;
  cv::dnn::NMSBoxes(boxes, confidences, score_threshold_, nms_threshold_, indices);

  // 组装：逐个把候选下标包装成 Armor；ROI 模式下传入 offset_ 让框/点回到 raw_img 坐标
  std::list<Armor> armors;
  for (const auto & i : indices) {
    if (use_roi_) {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i], offset_);
    } else {
      armors.emplace_back(ids[i], confidences[i], boxes[i], armors_key_points[i]);
    }

    auto & armor = armors.back();
    // 颜色由传统视觉判色给出：在四角点连线四边形（按 shrink 等距内缩/外扩）内
    // 按红蓝通道差分打分取高分侧；四边形无效 / 无发光像素时回退 yaml 的 xbh_armor_color
    // （ROI 模式下 armors_key_points[i] 与 bgr_img 同为 ROI 局部坐标）
    armor.color = color_classifier_.judge(bgr_img, armors_key_points[i], armor_color_);
    armor.name = armor_name_;
    // ratio 为四点重建出的宽高比：超过 big_armor_ratio_ 判大装甲板，否则小装甲板
    // （本赛季阈值取不可达值，实际恒为 small）
    armor.type = armor.ratio > big_armor_ratio_ ? ArmorType::big : ArmorType::small;
    // center_norm：用整幅原图尺寸归一化的中心点，供后续网络/可视化使用（与 ROI 无关）
    armor.center_norm = cv::Point2f(
      armor.center.x / static_cast<float>(raw_img.cols),
      armor.center.y / static_cast<float>(raw_img.rows));
  }

  // 过滤退化的四点（重合、比例异常）；置信度门限统一由 score_threshold_ 与
  // Decider::armor_filter 负责，这里不再做二次过滤
  armors.remove_if(
    [&](const Armor & a) { return !std::isfinite(a.ratio) || a.ratio <= 0.0; });

  (void)frame_count;  // 绘制已移到主循环，帧号不再使用

  return armors;
}

void XbhYolo11Pose::bind_debug_switch(bool * flag) { debug_switch_ = flag; }

void XbhYolo11Pose::draw_debug(
  const cv::Mat & img, const std::list<Armor> & armors, const std::string & status,
  const std::string & perf)
{
  if (!debug_ || img.empty()) return;

  auto detection = img.clone();
  // 状态文本：紫色（BGR 255,0,255），绘制在第二行（font_scale=1.0 时行高约 30px）
  tools::draw_text(detection, status, {10, 60}, {255, 0, 255});

  for (const auto & armor : armors) {
    // 判色取样四边形 = 四个关键点连线形成的四边形按 shrink 等距内缩/外扩
    // （armor.points 已含 ROI 偏移，与原图 img 同坐标系）；同时把红蓝得分打出来便于现场调参
    const auto sampling_quad =
      offset_quad(armor.points, color_classifier_.config().shrink);
    const auto score = color_classifier_.score(img, armor.points);
    if (sampling_quad.size() >= 3) {
      for (std::size_t k = 0; k < sampling_quad.size(); ++k) {
        const auto & a = sampling_quad[k];
        const auto & b = sampling_quad[(k + 1) % sampling_quad.size()];
        cv::line(
          detection, cv::Point(cvRound(a.x), cvRound(a.y)),
          cv::Point(cvRound(b.x), cvRound(b.y)), cv::Scalar(0, 165, 255), 1);
      }
    }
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

  // 四个关键点（灯条端部中点，0~3 = 左上/右上/右下/左下）：实心圆点 + 序号。
  // 放在 resize 之后绘制，避免 0.5 缩放把圆点和字号一起缩小
  for (const auto & armor : armors) {
    for (std::size_t i = 0; i < armor.points.size(); ++i) {
      const cv::Point pt(
        static_cast<int>(std::lround(armor.points[i].x * 0.5)),
        static_cast<int>(std::lround(armor.points[i].y * 0.5)));
      cv::circle(detection, pt, 4, {0, 255, 0}, -1);
      tools::draw_text(
        detection, std::to_string(i), pt + cv::Point(6, -6), {0, 255, 0}, 0.45, 1);
    }
  }

  // 按钮画在缩放后的显示图上，鼠标回调拿到的坐标与之一致，无需再做缩放换算
  draw_debug_button(detection);

  cv::imshow(kDebugWindow, detection);

  // 窗口在 imshow 之后才存在，首次绘制时注册一次鼠标回调即可
  if (!debug_mouse_registered_) {
    cv::setMouseCallback(kDebugWindow, on_debug_mouse, this);
    debug_mouse_registered_ = true;
  }

  cv::waitKey(1);
}

void XbhYolo11Pose::draw_debug_button(cv::Mat & display)
{
  const int w = 150, h = 38, margin = 10;
  debug_button_rect_ = cv::Rect(margin, display.rows - h - margin, w, h);

  // 绿 = 开关为 1，红 = 开关为 0；未绑定变量时按 0 显示，点击无效
  const bool on = debug_switch_ != nullptr && *debug_switch_;
  const cv::Scalar color = on ? cv::Scalar(0, 200, 0) : cv::Scalar(0, 0, 200);
  cv::rectangle(display, debug_button_rect_, color, -1);
  cv::rectangle(display, debug_button_rect_, cv::Scalar(255, 255, 255), 1);
  tools::draw_text(
    display, on ? "test: 1" : "test: 0", debug_button_rect_.tl() + cv::Point(12, 26),
    {255, 255, 255}, 0.7, 2);
}

void XbhYolo11Pose::on_debug_mouse(int event, int x, int y, int, void * userdata)
{
  if (event != cv::EVENT_LBUTTONDOWN) return;

  auto * self = static_cast<XbhYolo11Pose *>(userdata);
  if (self == nullptr || self->debug_switch_ == nullptr) return;
  if (!self->debug_button_rect_.contains(cv::Point(x, y))) return;

  *self->debug_switch_ = !*self->debug_switch_;
}

}  // namespace auto_aim
