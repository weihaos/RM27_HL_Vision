"""Headless pinhole calibration from a chessboard clip or image directory."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np


@dataclass
class View:
    name: str
    corners: np.ndarray


def images(source, stride):
    """Yield indexed source images at native resolution, never auto-rotate stills."""
    if source.is_dir():
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.pgm'}
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in exts)
        for p in paths[::stride or 1]:
            gray = cv.imread(str(p), cv.IMREAD_GRAYSCALE | cv.IMREAD_IGNORE_ORIENTATION)
            if gray is None:
                raise ValueError(f'无法解码图像 {p.name}')
            yield p.name, gray
    else:
        src = cv.VideoCapture(str(source))
        try:
            if not src.isOpened():
                raise ValueError('输入应为可读的视频或图像目录')
            if hasattr(cv, 'CAP_PROP_ORIENTATION_AUTO'):
                src.set(cv.CAP_PROP_ORIENTATION_AUTO, 0)
            fps = src.get(cv.CAP_PROP_FPS)
            step = stride or (max(1, round(fps / 4)) if fps > 0 else 1)
            n = 0
            while src.grab():
                if n % step == 0:
                    ok, bgr = src.retrieve()
                    if not ok:
                        raise ValueError(f'无法解码第 {n} 帧')
                    yield str(n), cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
                n += 1
        finally:
            src.release()


def refine(gray, corners, pattern):
    grid = corners.reshape(pattern[1], pattern[0], 2)
    if not np.isfinite(grid).all():
        return 'invalid'
    h, w = gray.shape
    if (grid < 6).any() or (grid >= [w-6, h-6]).any():
        return 'border'
    spacing = min(np.linalg.norm(np.diff(grid, axis=i), axis=2).min() for i in (0, 1))
    if spacing < 9:
        return 'too_small'
    for vertical in (False, True):
        stats, _ = cv.estimateChessboardSharpness(gray, pattern, corners, 0.8, vertical)
        width, low, high = stats[:3]
        if not np.isfinite(stats).all() or not 0 < width <= 3.5 or high-low < 45:
            return 'blur_or_low_contrast'
    # Limit the refinement window to avoid adjacent corners at steep angles.
    radius = min(10, int(.38*spacing), int(grid.min()-1), int(([w, h]-grid).min()-1))
    cv.cornerSubPix(gray, corners, (radius, radius), (-1, -1),
                    (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 30, .001))
    return None


def collect(source, pattern, stride):
    rejected = Counter()
    views, keys = [], []
    size = None
    for name, gray in images(source, stride):
        if size is None:
            size = gray.shape[::-1]
        if gray.shape[::-1] != size:
            raise ValueError(f'采样图像分辨率不一致，见 {name}')
        ok, points = cv.findChessboardCornersSB(gray, pattern, flags=cv.CALIB_CB_NORMALIZE_IMAGE)
        reason = refine(gray, points, pattern) if ok else 'not_found'
        if reason:
            rejected[reason] += 1
            continue
        # Compare corresponding corner positions, allowing reversed board numbering.
        quad = points.reshape(-1, 2)[[0, pattern[0]-1, -1, -pattern[0]]] / size
        if keys:
            variants = [np.roll(quad, i, axis=0) for i in range(4)]
            delta = np.asarray(keys)[:, None] - variants
            if np.mean(np.sum(delta**2, axis=3), axis=2).min() < .035**2:
                rejected['duplicate'] += 1
                continue
        keys.append(quad)
        views.append(View(name, points))
    if len(views) < 15:
        raise ValueError(f'至少需要 15 个清晰且不同的视图，当前 {len(views)} 个，过滤 {dict(rejected)}')
    if len(views) > 50:
        rejected['subsampled'] = len(views)-50
        views = [views[i] for i in np.linspace(0, len(views)-1, 50, dtype=int)]
    return size, views, rejected


def coverage(views, size):
    centers = np.asarray([v.corners.reshape(-1, 2).mean(axis=0) for v in views]) / size
    span = np.ptp(centers, axis=0)
    hull = cv.convexHull(np.vstack([v.corners for v in views]))
    ratio = cv.contourArea(hull) / (size[0]*size[1])
    if ratio < .45 or min(span) < .30:
        raise ValueError(f'训练视图覆盖不足，凸包 {ratio:.1%}、中心跨度 {span[0]:.1%} × {span[1]:.1%}。'
                         '让棋盘移动到画面四周和中央')
    return dict(hull_fraction=ratio, center_span=span.tolist())


def fit(train, obj, size):
    """Reject training outliers one at a time, leaving validation frames untouched."""
    rejected = {}
    limit = len(train)//5
    while True:
        area = coverage(train, size)
        result = cv.calibrateCameraExtended(
            [obj]*len(train), [v.corners for v in train], size, None, None,
            flags=cv.CALIB_FIX_K3 | cv.CALIB_USE_QR)
        rms, k, d, rotations, _, uncertainty, _, errors = result
        errors = errors.ravel()
        if not all(np.isfinite(x).all() for x in (rms, k, d, errors, uncertainty)):
            raise ValueError('拟合发散，请增加不同角度的清晰视图')
        median = np.median(errors)
        mad = np.median(abs(errors-median))
        threshold = min(1., max(.30, median + max(.12, 4*1.4826*mad)))
        worst = int(np.argmax(errors))
        if errors[worst] <= threshold:
            break
        if len(train) <= 12 or len(rejected) >= limit:
            raise ValueError('异常视图过多或剩余训练视图不足 12 个，请检查棋盘平整度和运动模糊')
        rejected[train.pop(worst).name] = float(errors[worst])

    normals = np.array([cv.Rodrigues(r)[0][:2, 2] for r in rotations])
    tilt = np.sqrt(max(0., np.linalg.eigvalsh(np.cov(normals.T))[0]))
    if tilt < .06:
        raise ValueError('棋盘姿态变化不足，请沿两个轴分别倾斜棋盘')
    focals = np.diag(k)[:2]
    principal = k[:2, 2]
    if not ((focals > .2*max(size)).all() and (focals < 12*max(size)).all()
            and (principal > 0).all() and (principal < size).all()):
        raise ValueError('焦距或主点异常，请检查相机模型及棋盘格规格')
    sigma = uncertainty.ravel()[:4]
    if (sigma / np.r_[focals, size]).max() > .03:
        raise ValueError('相机内参不确定度过大，请增加不同位置和倾角的棋盘视图')
    if rms > .60:
        raise ValueError(f'训练重投影 RMS {rms:.3f} px 超过 0.60 px')
    # Guard against polynomial folding outside the observed central region.
    uv = np.array([[x, y] for x in np.linspace(0, size[0]-1, 9)
                   for y in np.linspace(0, size[1]-1, 7)], dtype=np.float64).reshape(-1, 1, 2)
    xy = cv.undistortPointsIter(uv, k, d, None, None, (cv.TERM_CRITERIA_COUNT, 30, 0))
    rays = np.column_stack((xy.reshape(-1, 2), np.ones(len(uv))))
    reproj = cv.projectPoints(rays, np.zeros(3), np.zeros(3), k, d)[0]
    r2 = np.linspace(0, np.sum(xy**2, axis=2).max(), 64)
    deriv = 1 + 3*d.flat[0]*r2 + 5*d.flat[1]*r2**2
    if not (deriv.min() > 0 and np.linalg.norm(reproj-uv, axis=2).max() < .5):
        raise ValueError('边缘畸变不可可靠反解，请补拍边缘视图或检查镜头模型')
    stats = dict(train_rms_px=rms, train_views_px={v.name: float(e) for v, e in zip(train, errors)},
                 rejected_train_px=rejected, std_fx_fy_cx_cy_px=sigma.tolist(),
                 normal_spread=tilt, **area)
    return k, d, stats


def validate(views, obj, k, d):
    errors = {}
    for v in views:
        ok, r, t = cv.solvePnP(obj, v.corners, k, d)
        if not ok or not t[2, 0] > 0:
            raise ValueError(f'留出视图 {v.name} 未能求解外参')
        projected = cv.projectPoints(obj, r, t, k, d)[0]
        delta = projected.reshape(-1, 2)-v.corners.reshape(-1, 2)
        errors[v.name] = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    values = np.array(list(errors.values()))
    rms = float(np.sqrt(np.mean(values**2)))
    if not (rms <= .8 and values.max() <= 1.5):
        raise ValueError(f'留出验证未通过，RMS {rms:.3f} px，最差视图 '
                         f'{max(errors, key=errors.get)} 为 {values.max():.3f} px')
    return dict(validation_rms_px=rms, validation_views_px=errors)


def write_config(path, size, k, d, plate_mm, measured, stats):
    fs = cv.FileStorage('', cv.FILE_STORAGE_WRITE | cv.FILE_STORAGE_MEMORY | cv.FILE_STORAGE_FORMAT_YAML)
    fs.write('reference_only', int(not measured))
    fs.write('camera_model', 'pinhole')
    fs.write('distortion_model', 'plumb_bob')
    fs.write('image_width', size[0])
    fs.write('image_height', size[1])
    fs.write('camera_matrix', k)
    fs.write('distort_coeffs', d)
    fs.write('allow_inferred', 0)
    if plate_mm is not None:
        fs.startWriteStruct('plate_sizes_m', cv.FileNode_MAP)
        fs.write('all', np.array(plate_mm, dtype=float).reshape(1, 2)/1000.)
        fs.endWriteStruct()
    fs.write('calibration_train_rms_px', stats['train_rms_px'])
    fs.write('calibration_validation_rms_px', stats['validation_rms_px'])
    data = fs.releaseAndGetString()
    # Atomic no-replace publication. The destination never contains a partial YAML.
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf8', dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, path)


def calibrate(args):
    if args.output.suffix.lower() not in ('.yml', '.yaml'):
        raise ValueError('输出路径必须为 .yml 或 .yaml')
    if os.path.lexists(args.output):
        raise ValueError('标定文件已存在，请指定新路径，不会覆盖原文件')
    pattern = args.cols, args.rows
    if min(pattern) < 4 or (args.stride is not None and args.stride < 1):
        raise ValueError('内角点行列数均须至少为 4，采样步长须为正整数')
    if not all(np.isfinite(x) and x > 0 for x in [args.square_mm, *(args.plate_mm or [])]):
        raise ValueError('格长和提供的发光边中心距须为有限正数，单位 mm')
    size, views, filtered = collect(args.source, pattern, args.stride)
    obj = np.zeros((args.cols*args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[:args.cols, :args.rows].T.reshape(-1, 2)*(args.square_mm/1000.)
    train = [v for i, v in enumerate(views) if i % 5 != 4]
    holdout = views[4::5]
    k, d, stats = fit(train, obj, size)
    stats.update(validate(holdout, obj, k, d))
    stats.update(image_size=size, pattern=pattern, square_mm=args.square_mm, filtered=dict(filtered),
                 n_train=len(train), n_validation=len(holdout), reference_only=not args.measured,
                 camera_matrix=k.tolist(), distort_coeffs=d.ravel().tolist(), plate_mm=args.plate_mm)
    report = json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False)
    write_config(args.output, size, k, d, args.plate_mm, args.measured, stats)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='棋盘格视频或图像目录')
    parser.add_argument('output', type=Path, help='新的 OpenCV YAML 路径')
    parser.add_argument('--cols', required=True, type=int, help='棋盘内角点列数')
    parser.add_argument('--rows', required=True, type=int, help='棋盘内角点行数')
    parser.add_argument('--square-mm', required=True, type=float, help='单个方格的实测边长，mm')
    parser.add_argument('--stride', type=int, help='每 N 帧取一次，默认目录全取、视频每秒约四帧')
    parser.add_argument('--plate-mm', type=float, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                        help='对边发光中心线间距，所有类别共用，缺省只标定相机')
    parser.add_argument('--measured', action='store_true',
                        help='确认来自真实相机，且已实测所有提供的尺寸。默认保留参考标记')
    args = parser.parse_args()
    cv.setNumThreads(1)
    try:
        print(calibrate(args))
    except (ValueError, OSError, cv.error, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
