#include "armor_color.hpp"

#include <algorithm>
#include <cmath>

namespace auto_aim
{
cv::Rect keypoints_bounding_rect(const std::vector<cv::Point2f> & points)
{
  if (points.empty()) return {};

  float min_x = points[0].x, max_x = points[0].x;
  float min_y = points[0].y, max_y = points[0].y;
  for (const auto & p : points) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  const int x0 = static_cast<int>(std::floor(min_x));
  const int y0 = static_cast<int>(std::floor(min_y));
  const int x1 = static_cast<int>(std::ceil(max_x));
  const int y1 = static_cast<int>(std::ceil(max_y));
  return {x0, y0, x1 - x0, y1 - y0};
}

cv::Rect color_sampling_rect(const cv::Rect & box, int shrink)
{
  const int s = std::clamp(shrink, kColorShrinkMin, kColorShrinkMax);
  cv::Rect roi = box;
  roi.x += s;
  roi.y += s;
  roi.width -= 2 * s;
  roi.height -= 2 * s;
  return roi;
}

ColorScore ArmorColorClassifier::score(const cv::Mat & bgr_img, const cv::Rect & box) const
{
  ColorScore result;
  if (bgr_img.empty() || bgr_img.type() != CV_8UC3) return result;

  // 按内缩/外扩参数调整基础框（正=内缩，负=外扩），再与图像求交
  cv::Rect roi = color_sampling_rect(box, config_.shrink);
  roi &= cv::Rect(0, 0, bgr_img.cols, bgr_img.rows);
  if (roi.width <= 0 || roi.height <= 0) return result;

  const int stride = std::max(1, config_.stride);

  for (int y = roi.y; y < roi.y + roi.height; y += stride) {
    const auto * row = bgr_img.ptr<cv::Vec3b>(y);
    for (int x = roi.x; x < roi.x + roi.width; x += stride) {
      const cv::Vec3b & pixel = row[x];
      const int b = pixel[0], g = pixel[1], r = pixel[2];
      const int max_c = std::max({b, g, r});
      const int min_c = std::min({b, g, r});

      // 亮度门限：跳过暗背景
      if (max_c < config_.min_brightness) continue;
      // 饱和度门限：跳过白色数字、灰色金属、淡色反光
      if (static_cast<double>(max_c - min_c) / static_cast<double>(max_c) <
          config_.min_saturation) {
        continue;
      }

      ++result.samples;

      // 差分加权：淡红反光的 R - max(B,G) 很小，得分自然很低；纯蓝像素的 B - max(R,G) 很高
      const int blue_margin = b - std::max(r, g);
      const int red_margin = r - std::max(b, g);
      if (blue_margin > 0) result.blue += static_cast<double>(blue_margin);
      if (red_margin > 0) result.red += static_cast<double>(red_margin);
    }
  }

  return result;
}

Color ArmorColorClassifier::judge(
  const cv::Mat & bgr_img, const cv::Rect & box, Color fallback_color) const
{
  const auto s = score(bgr_img, box);
  if (s.samples == 0 || s.total() <= 0.0) return fallback_color;
  return s.color();
}

}  // namespace auto_aim
