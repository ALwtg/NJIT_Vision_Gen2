#ifndef AUTO_AIM__ARMOR_COLOR_HPP
#define AUTO_AIM__ARMOR_COLOR_HPP

#include <opencv2/opencv.hpp>

#include "tasks/auto_aim/armor.hpp"

namespace auto_aim
{
/// 传统视觉判色参数
/// 只统计“发光”像素（亮度足够 + 饱和度足够），避免背景、白色数字、灯条光晕干扰
struct ColorScoreConfig
{
  int min_brightness = 90;       // 像素最大通道门限（0~255），低于该值视为背景
  double min_saturation = 0.30;  // (max-min)/max 门限，用于压制蓝板上的淡红反光
  int stride = 1;                // 采样步长，1 表示逐像素
  // 判色边框内缩/外扩像素数：正=内缩，负=外扩，取值范围 [-100, 100]
  int shrink = 1;
};

// shrink 参数允许范围（正=内缩，负=外扩）
constexpr int kColorShrinkMin = -100;
constexpr int kColorShrinkMax = 100;

/// 四个关键点的外接矩形：floor(min) / ceil(max) 向外取整，保证完整覆盖四个角点
cv::Rect keypoints_bounding_rect(const std::vector<cv::Point2f> & points);

/// 对判色基础框应用内缩/外扩（正=内缩，负=外扩，超界自动钳制到 [-100, 100]）
/// 返回取样矩形，可能超出图像边界，由调用方与图像求交
cv::Rect color_sampling_rect(const cv::Rect & box, int shrink);

/// 红蓝打分结果：像素越“纯蓝”blue 越大，越“纯红”red 越大
struct ColorScore
{
  double red = 0.0;
  double blue = 0.0;
  int samples = 0;  // 参与统计的发光像素数量

  double total() const { return red + blue; }

  /// 谁分高算谁（平分时按蓝方）
  Color color() const { return red > blue ? Color::red : Color::blue; }
};

/// 传统视觉判色：在判色基础框（四个关键点的外接矩形）内逐像素做通道差分打分，
/// 分数高的一侧即为该装甲板的实际颜色（不依赖模型输出的颜色）
///   blue += max(0, B - max(R, G))   越蓝得分越高
///   red  += max(0, R - max(B, G))   越红得分越高
class ArmorColorClassifier
{
public:
  ArmorColorClassifier() = default;
  explicit ArmorColorClassifier(const ColorScoreConfig & config) : config_(config) {}

  /// 打分：box 为 bgr_img 坐标系下的判色基础框，按 shrink 内缩/外扩后越界部分自动裁剪
  ColorScore score(const cv::Mat & bgr_img, const cv::Rect & box) const;

  /// 判定颜色：方框无效或无发光像素时返回 fallback_color
  Color judge(const cv::Mat & bgr_img, const cv::Rect & box, Color fallback_color) const;

  const ColorScoreConfig & config() const { return config_; }

private:
  ColorScoreConfig config_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__ARMOR_COLOR_HPP
