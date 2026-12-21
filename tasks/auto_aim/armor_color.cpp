#include "armor_color.hpp"

#include <algorithm>
#include <cmath>

namespace auto_aim
{
std::vector<cv::Point2f> offset_quad(const std::vector<cv::Point2f> & quad, int shrink)
{
  constexpr int kQuadVertices = 4;
  if (static_cast<int>(quad.size()) != kQuadVertices) return {};

  const int s = std::clamp(shrink, kColorShrinkMin, kColorShrinkMax);

  for (const auto & p : quad) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) return {};
  }

  // 有向面积两倍：用于判断四边形绕向与退化
  double area2 = 0.0;
  for (int i = 0; i < kQuadVertices; ++i) {
    const auto & a = quad[i];
    const auto & b = quad[(i + 1) % kQuadVertices];
    area2 += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  if (std::abs(area2) <= 1e-9) return {};

  // shrink == 0 直接返回原四边形，避免等距直线求交的数值误差
  if (s == 0) return quad;

  const double sign = area2 > 0.0 ? 1.0 : -1.0;
  // 每条边向内偏移 |s| 后的直线方程：n · x = c（n 为单位内法线，s 为负时自动变成外扩）
  struct Line
  {
    double nx, ny, c;
  };
  Line lines[kQuadVertices];
  for (int i = 0; i < kQuadVertices; ++i) {
    const auto & p0 = quad[i];
    const auto & p1 = quad[(i + 1) % kQuadVertices];
    const double dx = static_cast<double>(p1.x) - p0.x;
    const double dy = static_cast<double>(p1.y) - p0.y;
    const double len = std::hypot(dx, dy);
    if (len <= 1e-9) return {};
    const double ux = dx / len;
    const double uy = dy / len;
    // 图像坐标系 y 向下：绕向为正时内法线为 (-uy, ux)
    const double nx = -uy * sign;
    const double ny = ux * sign;
    lines[i] = {nx, ny, nx * p0.x + ny * p0.y + s};
  }

  // 相邻两条偏移直线的交点即新顶点
  std::vector<cv::Point2f> out;
  out.reserve(kQuadVertices);
  for (int i = 0; i < kQuadVertices; ++i) {
    const Line & l1 = lines[(i + kQuadVertices - 1) % kQuadVertices];
    const Line & l2 = lines[i];
    const double det = l1.nx * l2.ny - l1.ny * l2.nx;
    if (std::abs(det) <= 1e-9) return {};  // 相邻边平行/共线，无法求交
    const double x = (l1.c * l2.ny - l1.ny * l2.c) / det;
    const double y = (l1.nx * l2.c - l1.c * l2.nx) / det;
    if (!std::isfinite(x) || !std::isfinite(y)) return {};
    out.emplace_back(static_cast<float>(x), static_cast<float>(y));
  }

  // 内缩过度时面积会塌缩或绕向翻转，视为无效（判色回退 fallback）
  double area2_out = 0.0;
  for (int i = 0; i < kQuadVertices; ++i) {
    const auto & a = out[i];
    const auto & b = out[(i + 1) % kQuadVertices];
    area2_out += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  if (std::abs(area2_out) <= 1e-9) return {};
  if ((area2_out > 0.0) != (area2 > 0.0)) return {};

  // 偏移后每条边必须与原边同向（内缩过度时边会反向/塌缩，面积绕向却可能仍为正）
  for (int i = 0; i < kQuadVertices; ++i) {
    const int j = (i + 1) % kQuadVertices;
    const double ex = static_cast<double>(out[j].x) - out[i].x;
    const double ey = static_cast<double>(out[j].y) - out[i].y;
    const double ox = static_cast<double>(quad[j].x) - quad[i].x;
    const double oy = static_cast<double>(quad[j].y) - quad[i].y;
    if (ex * ox + ey * oy <= 1e-9) return {};
  }

  return out;
}

bool point_in_polygon(double x, double y, const std::vector<cv::Point2f> & poly)
{
  const int n = static_cast<int>(poly.size());
  if (n < 3) return false;

  bool inside = false;
  for (int i = 0, j = n - 1; i < n; j = i++) {
    const double xi = poly[i].x, yi = poly[i].y;
    const double xj = poly[j].x, yj = poly[j].y;
    // 边界判定：点在线段上（含端点）
    const double cross = (xj - xi) * (y - yi) - (yj - yi) * (x - xi);
    const double dot = (x - xi) * (x - xj) + (y - yi) * (y - yj);
    if (std::abs(cross) <= 1e-9 && dot <= 1e-9) return true;
    // 射线法：向右发射水平射线统计交点奇偶
    if (((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) {
      inside = !inside;
    }
  }
  return inside;
}

cv::Rect polygon_bounding_rect(const std::vector<cv::Point2f> & poly)
{
  if (poly.empty()) return {};

  float min_x = poly[0].x, max_x = poly[0].x;
  float min_y = poly[0].y, max_y = poly[0].y;
  for (const auto & p : poly) {
    min_x = std::min(min_x, p.x);
    max_x = std::max(max_x, p.x);
    min_y = std::min(min_y, p.y);
    max_y = std::max(max_y, p.y);
  }
  const int x0 = static_cast<int>(std::floor(min_x));
  const int y0 = static_cast<int>(std::floor(min_y));
  const int x1 = static_cast<int>(std::ceil(max_x));
  const int y1 = static_cast<int>(std::ceil(max_y));
  // 整数格点闭区间 [x0, x1] / [y0, y1]，宽高需 +1
  return {x0, y0, x1 - x0 + 1, y1 - y0 + 1};
}

ColorScore ArmorColorClassifier::score(
  const cv::Mat & bgr_img, const std::vector<cv::Point2f> & quad) const
{
  ColorScore result;
  if (bgr_img.empty() || bgr_img.type() != CV_8UC3) return result;

  // 按内缩/外扩参数生成取样四边形（正=内缩，负=外扩）
  const auto poly = offset_quad(quad, config_.shrink);
  if (poly.size() < 3) return result;

  const cv::Rect bounds = polygon_bounding_rect(poly);
  const int x0 = std::max(0, bounds.x);
  const int y0 = std::max(0, bounds.y);
  const int x1 = std::min(bgr_img.cols - 1, bounds.x + bounds.width - 1);
  const int y1 = std::min(bgr_img.rows - 1, bounds.y + bounds.height - 1);
  if (x1 < x0 || y1 < y0) return result;

  const int stride = std::max(1, config_.stride);

  for (int y = y0; y <= y1; y += stride) {
    const auto * row = bgr_img.ptr<cv::Vec3b>(y);
    for (int x = x0; x <= x1; x += stride) {
      // 逐像素点在四边形内测试（含边界），像素按整数网格坐标判定
      if (!point_in_polygon(x, y, poly)) continue;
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
  const cv::Mat & bgr_img, const std::vector<cv::Point2f> & quad, Color fallback_color) const
{
  const auto s = score(bgr_img, quad);
  if (s.samples == 0 || s.total() <= 0.0) return fallback_color;
  return s.color();
}

}  // namespace auto_aim
