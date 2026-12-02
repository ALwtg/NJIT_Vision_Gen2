#include "armor_color.hpp"

#include <algorithm>

namespace auto_aim
{
ColorScore ArmorColorClassifier::score(const cv::Mat & bgr_img, const cv::Rect & box) const
{
  ColorScore result;
  if (bgr_img.empty() || bgr_img.type() != CV_8UC3) return result;

  // 方框向内收缩并与图像求交，避免框边缘混入背景
  cv::Rect roi = box;
  roi.x += config_.shrink;
  roi.y += config_.shrink;
  roi.width -= 2 * config_.shrink;
  roi.height -= 2 * config_.shrink;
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
