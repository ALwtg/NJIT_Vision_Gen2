#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""标定结果可视化检查

用途：把 configs/calibration.yaml 里的 camera_matrix / distort_coeffs 拿回来，
在一批标定图片上重算重投影误差，并与"重新标定一次"的结果对比，输出若干直观图片。

用法（工作目录 = NJIT_Vision_Gen2）：
    python3 calibration/check_calibration.py -c configs/calibration.yaml assets/img_with_q
    python3 calibration/check_calibration.py -c configs/calibration.yaml assets/img_with_q --show

输出（默认 assets/calib_check/）：
    yaml_vs_recalib.txt      yaml 内参 vs 重新标定内参的差异表
    residual_*.png           误差最大的几张图：检测点 / 重投影点 / 放大残差箭头
    undistort_compare.png    原图 vs 去畸变图 并排对比（取标定板最大的一张）
    distortion_field.png     畸变位移场：去畸变把每个像素搬动多少像素
    coverage.png             所有图片检测点的成像覆盖 + 主点 / 图像中心
    error_bar.png            每张图的平均重投影误差柱状图

依赖：python3 + opencv-python + numpy（无需 pyyaml，配置用正则解析）。
"""

import argparse
import os
import re

import cv2
import numpy as np


# ---------------------------------------------------------------- yaml 解析
def parse_scalar(text, key):
    m = re.search(rf"^\s*{key}\s*:\s*([-+0-9.eE]+)", text, re.M)
    if m is None:
        raise SystemExit(f"[错误] yaml 中缺少 {key}")
    return float(m.group(1))


def parse_flow_list(text, key):
    m = re.search(rf"^\s*{key}\s*:\s*\[([^\]]*)\]", text, re.M)
    if m is None:
        raise SystemExit(f"[错误] yaml 中缺少 {key}（需要 [a, b, ...] 形式）")
    vals = [float(v) for v in m.group(1).replace("\n", " ").split(",") if v.strip()]
    return np.array(vals, dtype=np.float64)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    cols = int(parse_scalar(text, "pattern_cols"))
    rows = int(parse_scalar(text, "pattern_rows"))
    distance = parse_scalar(text, "center_distance_mm")
    K = parse_flow_list(text, "camera_matrix").reshape(3, 3)
    D = parse_flow_list(text, "distort_coeffs").reshape(1, -1)
    return (cols, rows), distance, K, D


# ---------------------------------------------------------------- 图片加载
def load_images(folder, pattern_size):
    """从 1.jpg 开始连续读取（与 calibrate_camera.cpp 行为一致）"""
    images, img_points, failed = [], [], []
    img_size = None
    i = 1
    while True:
        path = os.path.join(folder, f"{i}.jpg")
        if not os.path.exists(path):
            break
        img = cv2.imread(path)
        if img is None:
            failed.append((i, path))
            i += 1
            continue
        if img_size is None:
            img_size = (img.shape[1], img.shape[0])
        elif (img.shape[1], img.shape[0]) != img_size:
            print(f"[警告] {i}.jpg 尺寸 {img.shape[1]}x{img.shape[0]} 与首张 {img_size} 不一致")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ok, centers = cv2.findCirclesGrid(gray, pattern_size, flags=cv2.CALIB_CB_SYMMETRIC_GRID)
        if not ok:
            failed.append((i, path))
            i += 1
            continue
        images.append((i, img))
        img_points.append(centers.reshape(-1, 2).astype(np.float32))
        i += 1
    return images, img_points, failed, img_size


def object_points(pattern_size, distance):
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * distance
    return objp


# ---------------------------------------------------------------- 误差计算
def pose_by_pnp(objp, corners, K, D):
    ok, rvec, tvec = cv2.solvePnP(objp, corners, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        ok, rvec, tvec = cv2.solvePnP(objp, corners, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, D)
    return proj.reshape(-1, 2), rvec, tvec


def stats(dist):
    return float(dist.mean()), float(np.sqrt((dist ** 2).mean())), float(dist.max())


# ---------------------------------------------------------------- 可视化
def make_residual_overlay(img, corners, proj, err, path, scale=60, zoom=3, pad=90):
    """把检测点 <-> 重投影点的偏差放大画出来"""
    d = proj - corners
    ends = corners + d * scale

    x0 = int(min(corners[:, 0].min(), ends[:, 0].min())) - pad
    y0 = int(min(corners[:, 1].min(), ends[:, 1].min())) - pad
    x1 = int(max(corners[:, 0].max(), ends[:, 0].max())) + pad
    y1 = int(max(corners[:, 1].max(), ends[:, 1].max())) + pad
    x0, y0 = max(0, x0), max(0, y0)
    x1 = min(img.shape[1], x1)
    y1 = min(img.shape[0], y1)

    big = cv2.resize(img[y0:y1, x0:x1], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = (corners - [x0, y0]) * zoom
    e = (ends - [x0, y0]) * zoom

    for p, q in zip(c, e):
        cv2.arrowedLine(big, tuple(np.int32(p)), tuple(np.int32(q)), (0, 220, 255), 1,
                        cv2.LINE_AA, tipLength=0.35)
    for p in c:
        cv2.circle(big, tuple(np.int32(p)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    for q in e:
        cv2.circle(big, tuple(np.int32(q)), 2, (0, 255, 0), -1, cv2.LINE_AA)

    mean_e, rms_e, max_e = stats(err)
    text = f"red=detected  green=reprojected  arrow={scale}x"
    cv2.rectangle(big, (0, 0), (big.shape[1], 64), (0, 0, 0), -1)
    cv2.putText(big, text, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(big, f"mean {mean_e:.3f}px  rms {rms_e:.3f}px  max {max_e:.3f}px",
                (6, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(path, big)


def make_undistort_compare(img, K, D, path):
    und = cv2.undistort(img, K, D)
    h, w = img.shape[:2]
    canvas = np.zeros((h + 40, w * 2 + 6, 3), np.uint8)
    canvas[40:, :w] = img
    canvas[40:, w + 6:] = und
    cv2.putText(canvas, "original", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2,
                cv2.LINE_AA)
    cv2.putText(canvas, "undistorted (K, D from yaml)", (w + 16, 28), cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0, 255, 255), 2, cv2.LINE_AA)
    canvas = cv2.resize(canvas, None, fx=0.55, fy=0.55)
    cv2.imwrite(path, canvas)


def make_distortion_field(img_size, K, D, path, grid=150, scale=8):
    """画出"去畸变"对每个像素的搬运量，直观看出畸变模型的强弱和方向"""
    w, h = img_size
    mapx, mapy = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    dx, dy = mapx - X, mapy - Y
    mag = np.sqrt(dx * dx + dy * dy)

    mag_u8 = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    canvas = cv2.applyColorMap(mag_u8, cv2.COLORMAP_JET)

    for y in range(grid // 2, h, grid):
        for x in range(grid // 2, w, grid):
            p0 = (int(x), int(y))
            p1 = (int(x + dx[y, x] * scale), int(y + dy[y, x] * scale))
            cv2.arrowedLine(canvas, p0, p1, (255, 255, 255), 1, cv2.LINE_AA, tipLength=0.4)

    my, mx = np.unravel_index(np.argmax(mag), mag.shape)
    cv2.putText(canvas, f"undistort displacement field, arrows x{scale}, max {mag.max():.1f}px",
                (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f"undistort displacement field, arrows x{scale}, max {mag.max():.1f}px",
                (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"max at ({mx}, {my});  color = |shift| in px",
                (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, f"max at ({mx}, {my});  color = |shift| in px",
                (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    canvas = cv2.resize(canvas, None, fx=0.6, fy=0.6)
    cv2.imwrite(path, canvas)


def make_coverage(all_points, img_size, K, path):
    w, h = img_size
    canvas = np.full((h, w, 3), 25, np.uint8)
    for pts in all_points:
        for p in pts:
            cv2.circle(canvas, tuple(np.int32(p)), 3, (200, 200, 0), -1, cv2.LINE_AA)

    cx, cy = K[0, 2], K[1, 2]
    cv2.drawMarker(canvas, (int(cx), int(cy)), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.drawMarker(canvas, (w // 2, h // 2), (255, 0, 0), cv2.MARKER_TILTED_CROSS, 30, 2)
    cv2.rectangle(canvas, (1, 1), (w - 2, h - 2), (90, 90, 90), 1)

    cx_off, cy_off = cx - w / 2.0, cy - h / 2.0
    cv2.putText(canvas, f"red: principal point ({cx:.1f}, {cy:.1f})",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"blue: image center ({w//2}, {h//2})   offset "
                        f"({cx_off:+.1f}, {cy_off:+.1f}) px",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 80, 80), 2, cv2.LINE_AA)
    cv2.putText(canvas, "cyan: detected circle centers of all images",
                (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 0), 2, cv2.LINE_AA)
    canvas = cv2.resize(canvas, None, fx=0.6, fy=0.6)
    cv2.imwrite(path, canvas)


def make_error_bar(indices, mean_errs, path, threshold=0.5):
    n = len(indices)
    W = max(640, 32 * n + 120)
    H = 440
    left, bottom, top, right = 70, 70, 40, 30
    pw, ph = W - left - right, H - bottom - top
    canvas = np.full((H, W, 3), 255, np.uint8)

    vmax = max(max(mean_errs) * 1.35, 0.2)
    step = 0.1 if vmax <= 1.0 else 0.2
    v = 0.0
    while v <= vmax:
        y = int(H - bottom - v / vmax * ph)
        cv2.line(canvas, (left, y), (W - right, y), (232, 232, 232), 1)
        cv2.putText(canvas, f"{v:.1f}", (left - 46, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (90, 90, 90), 1, cv2.LINE_AA)
        v += step

    bw = pw / max(n, 1)
    for k, (idx, e) in enumerate(zip(indices, mean_errs)):
        x0 = int(left + k * bw + bw * 0.15)
        x1 = int(left + k * bw + bw * 0.85)
        y = int(H - bottom - e / vmax * ph)
        color = (60, 60, 220) if e > threshold else (90, 180, 90)
        cv2.rectangle(canvas, (x0, y), (x1, H - bottom), color, -1)
        if n <= 20 or k % 3 == 0:
            cv2.putText(canvas, str(idx), (x0 - 2, H - bottom + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (70, 70, 70), 1, cv2.LINE_AA)

    mean_all = float(np.mean(mean_errs))
    y = int(H - bottom - mean_all / vmax * ph)
    cv2.line(canvas, (left, y), (W - right, y), (255, 0, 255), 2)
    cv2.putText(canvas, f"mean {mean_all:.3f}px", (left + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "per-image mean reprojection error (px)", (left, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(canvas, "image index", (W - 130, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (90, 90, 90), 1, cv2.LINE_AA)
    cv2.imwrite(path, canvas)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(description="标定结果可视化检查")
    ap.add_argument("input_folder", help="标定图片文件夹，如 assets/img_with_q")
    ap.add_argument("-c", "--config", default="configs/calibration.yaml", help="yaml 配置文件路径")
    ap.add_argument("-o", "--output", default="assets/calib_check", help="输出文件夹")
    ap.add_argument("--show", action="store_true", help="额外弹窗显示（需要图形界面）")
    ap.add_argument("--top", type=int, default=6, help="输出误差最大的几张残差图")
    args = ap.parse_args()

    pattern_size, distance, K_yaml, D_yaml = load_config(args.config)
    print(f"标定板: {pattern_size[0]}列 x {pattern_size[1]}行, 间距 {distance} mm")
    print(f"yaml 内参 K =\n{np.array2string(K_yaml, precision=4, suppress_small=False)}")
    print(f"yaml 畸变 D = {D_yaml.ravel()}")

    images, img_points, failed, img_size = load_images(args.input_folder, pattern_size)
    if not images:
        raise SystemExit("[错误] 没有成功检测到任何标定板")
    print(f"\n图片: {len(images)} 张成功 / {len(images) + len(failed)} 张，"
          f"失败 {[f[0] for f in failed]}")
    print(f"图像尺寸: {img_size[0]} x {img_size[1]}")

    os.makedirs(args.output, exist_ok=True)
    objp = object_points(pattern_size, distance)
    objps = [objp] * len(img_points)

    # --- 1) 用 yaml 内参做逐图 solvePnP + 重投影 ---
    yaml_errs, yaml_projs = [], []
    for (idx, _), corners in zip(images, img_points):
        proj, _, _ = pose_by_pnp(objp, corners, K_yaml, D_yaml)
        yaml_errs.append(np.linalg.norm(corners - proj, axis=1))
        yaml_projs.append(proj)

    yaml_mean = float(np.concatenate(yaml_errs).mean())
    yaml_rms = float(np.sqrt((np.concatenate(yaml_errs) ** 2).mean()))

    # --- 2) 重新标定一次，作为独立对照 ---
    criteria = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-15)
    rms, K_new, D_new, rvecs, tvecs = cv2.calibrateCamera(
        objps, img_points, img_size, None, None, flags=cv2.CALIB_FIX_K3, criteria=criteria)

    recalib_errs = []
    for i, corners in enumerate(img_points):
        proj, _ = cv2.projectPoints(objp, rvecs[i], tvecs[i], K_new, D_new)
        recalib_errs.append(np.linalg.norm(corners - proj.reshape(-1, 2), axis=1))
    recalib_mean = float(np.concatenate(recalib_errs).mean())

    # --- 3) 终端汇总 ---
    comment = ""
    with open(args.config, "r", encoding="utf-8") as f:
        for line in f:
            if "重投影误差" in line:
                comment = line.strip()
                break

    lines = []
    lines.append("=" * 72)
    lines.append("标定结果核对")
    lines.append("=" * 72)
    lines.append(f"yaml 里的注释          : {comment if comment else '(无)'}")
    lines.append(f"用 yaml 内参 + solvePnP : mean {yaml_mean:.4f} px, rms {yaml_rms:.4f} px")
    lines.append(f"重新标定 calibrateCamera: rms  {rms:.4f} px, mean {recalib_mean:.4f} px")
    diff = abs(yaml_mean - recalib_mean)
    lines.append("")
    if diff < 0.05:
        lines.append(f"[结论] yaml 与这批图片自洽：两者平均误差仅差 {diff:.4f} px。")
    else:
        lines.append(f"[结论] yaml 与这批图片可能不是同一次标定：平均误差相差 {diff:.4f} px。")

    lines.append("")
    lines.append(f"{'':<10}{'fx':>12}{'fy':>12}{'cx':>12}{'cy':>12}")
    lines.append(f"{'yaml':<10}{K_yaml[0,0]:>12.4f}{K_yaml[1,1]:>12.4f}"
                 f"{K_yaml[0,2]:>12.4f}{K_yaml[1,2]:>12.4f}")
    lines.append(f"{'重新标定':<10}{K_new[0,0]:>12.4f}{K_new[1,1]:>12.4f}"
                 f"{K_new[0,2]:>12.4f}{K_new[1,2]:>12.4f}")
    rel = np.abs(np.array([K_yaml[0, 0], K_yaml[1, 1], K_yaml[0, 2], K_yaml[1, 2]]) -
                 np.array([K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]])) / \
        np.array([K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]]) * 100
    lines.append(f"{'相对差%':<10}{rel[0]:>12.3f}{rel[1]:>12.3f}{rel[2]:>12.3f}{rel[3]:>12.3f}")

    names = ["k1", "k2", "p1", "p2", "k3"]
    lines.append("")
    lines.append(f"{'':<10}" + "".join(f"{n:>12}" for n in names))
    lines.append(f"{'yaml':<10}" + "".join(f"{v:>12.6f}" for v in D_yaml.ravel()[:len(names)]))
    lines.append(f"{'重新标定':<10}" + "".join(f"{v:>12.6f}" for v in D_new.ravel()[:len(names)]))
    lines.append("")

    w, h = img_size
    lines.append(f"fx/fy = {(K_yaml[0,0]/K_yaml[1,1]):.4f}   "
                 f"主点偏移 ({(K_yaml[0,2]-w/2):+.1f}, {(K_yaml[1,2]-h/2):+.1f}) px "
                 f"= ({(K_yaml[0,2]-w/2)/w*100:+.2f}%, {(K_yaml[1,2]-h/2)/h*100:+.2f}%)")
    fx = K_yaml[0, 0]
    lines.append(f"fx={fx:.1f}px, 水平FOV {2*np.degrees(np.arctan(w/2/fx)):.2f}°, "
                 f"垂直FOV {2*np.degrees(np.arctan(h/2/K_yaml[1,1])):.2f}°")
    lines.append("")
    lines.append("逐图误差（yaml 内参，mean / max，单位 px）:")
    for (idx, _), e in zip(images, yaml_errs):
        m, s, mx = stats(e)
        lines.append(f"  {idx:>3}.jpg  mean {m:.4f}  rms {s:.4f}  max {mx:.4f}")

    report = "\n".join(lines)
    print("\n" + report)
    with open(os.path.join(args.output, "yaml_vs_recalib.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")

    # --- 4) 图片输出 ---
    order = np.argsort([float(e.mean()) for e in yaml_errs])[::-1]
    for rank, k in enumerate(order[:max(1, args.top)]):
        idx, img = images[int(k)]
        name = f"residual_{rank + 1:02d}_img{idx:02d}_err{float(yaml_errs[k].mean()):.2f}.png"
        make_residual_overlay(img, img_points[int(k)], yaml_projs[int(k)], yaml_errs[int(k)],
                              os.path.join(args.output, name))

    # 取标定板在画面中占比最大的一张，去畸变效果最明显
    areas = [(p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min())
             for p in img_points]
    biggest = int(np.argmax(areas))
    make_undistort_compare(images[biggest][1], K_yaml, D_yaml,
                           os.path.join(args.output, "undistort_compare.png"))
    make_distortion_field(img_size, K_yaml, D_yaml, os.path.join(args.output, "distortion_field.png"))
    make_coverage(img_points, img_size, K_yaml, os.path.join(args.output, "coverage.png"))
    make_error_bar([i for i, _ in images], [float(e.mean()) for e in yaml_errs],
                   os.path.join(args.output, "error_bar.png"))

    print(f"\n输出已保存到 {args.output}/")
    print("  yaml_vs_recalib.txt      文字报告")
    print("  residual_*.png           误差最大的几张图（红=检测点 绿=重投影点，箭头放大 60 倍）")
    print("  undistort_compare.png    原图 / 去畸变 并排对比")
    print("  distortion_field.png     畸变位移场（去畸变把像素搬动多少）")
    print("  coverage.png             所有检测点覆盖 + 主点 vs 图像中心")
    print("  error_bar.png            每图平均误差柱状图")

    if args.show:
        for name in sorted(os.listdir(args.output)):
            if not name.endswith(".png"):
                continue
            img = cv2.imread(os.path.join(args.output, name))
            cv2.imshow(name, img)
            cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
