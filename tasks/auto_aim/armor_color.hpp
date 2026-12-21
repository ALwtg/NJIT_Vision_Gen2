#ifndef AUTO_AIM__ARMOR_COLOR_HPP
#define AUTO_AIM__ARMOR_COLOR_HPP

#include <opencv2/opencv.hpp>
#include <vector>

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
  // 判色四边形内缩/外扩像素数：正=内缩，负=外扩，取值范围 [-100, 100]
  int shrink = 1;
};

// shrink 参数允许范围（正=内缩，负=外扩）
constexpr int kColorShrinkMin = -100;
constexpr int kColorShrinkMax = 100;

/// 四个角点按顺序连成的四边形，各边沿法线等距偏移 shrink 像素（正=内缩，负=外扩），
/// 返回偏移后的四边形顶点；输入非法 / 边退化 / 偏移后面积翻转或塌缩时返回空（判色回退 fallback）
std::vector<cv::Point2f> offset_quad(const std::vector<cv::Point2f> & quad, int shrink);

/// 点是否在多边形内（含边界），像素按整数网格坐标判定
bool point_in_polygon(double x, double y, const std::vector<cv::Point2f> & poly);

/// 多边形整数格点扫描外接矩形：x=floor(minX)、y=floor(minY)、宽高包含 ceil(maxX/Y) 格点
/// （闭区间 [x, x+w-1] / [y, y+h-1]），用于限定逐像素扫描范围
cv::Rect polygon_bounding_rect(const std::vector<cv::Point2f> & poly);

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

/// 传统视觉判色：在四个关键点连线形成的四边形（按 shrink 内缩/外扩）内逐像素做通道差分打分，
/// 分数高的一侧即为该装甲板的实际颜色（不依赖模型输出的颜色）
///   blue += max(0, B - max(R, G))   越蓝得分越高
///   red  += max(0, R - max(B, G))   越红得分越高
class ArmorColorClassifier
{
public:
  ArmorColorClassifier() = default;
  explicit ArmorColorClassifier(const ColorScoreConfig & config) : config_(config) {}

  /// 打分：quad 为 bgr_img 坐标系下按顺序排列的四个角点，按 shrink 等距内缩/外扩后取样
  ColorScore score(const cv::Mat & bgr_img, const std::vector<cv::Point2f> & quad) const;

  /// 判定颜色：四边形无效或无发光像素时返回 fallback_color
  Color judge(
    const cv::Mat & bgr_img, const std::vector<cv::Point2f> & quad, Color fallback_color) const;

  const ColorScoreConfig & config() const { return config_; }

private:
  ColorScoreConfig config_;
};

}  // namespace auto_aim

#endif  // AUTO_AIM__ARMOR_COLOR_HPP
