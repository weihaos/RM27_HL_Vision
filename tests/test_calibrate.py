"""Rendered checkerboards only. No camera, model or recording is required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import calibrate

W, H, S = 800, 600, .025
K = np.array([[755., 0., 394.], [0., 746., 302.], [0., 0., 1.]])
D = np.array([-.14, .03, .0008, -.0006, 0.])
CLI = [sys.executable, str(Path(calibrate.__file__))]
ARGS = ['--cols', '9', '--rows', '6', '--square-mm', '25']


def render():
    """Inverse-project supersampled rays onto a 10x7 checkerboard plane."""
    y, x = np.indices((2*H, 2*W), dtype=np.float32)
    uv = np.dstack(((x-.5)/2, (y-.5)/2))
    rays = cv.undistortPoints(uv.reshape(-1, 1, 2), K, D).reshape(uv.shape)
    rng = np.random.default_rng(4729)
    for i in range(24):
        tilt = np.deg2rad(rng.uniform([-31, -32, -19], [31, 32, 19]))
        u = W*(.24 + .52*((i*7) % 4)/3)
        v = H*(.28 + .44*((i//4+2*(i%4)) % 6)/5)
        z = rng.uniform(.57, .77)
        t = z*np.linalg.solve(K, [u, v, 1.])
        rot = cv.Rodrigues(tilt)[0]
        plane = np.column_stack((rot[:, :2]*S, t))
        xy = cv.perspectiveTransform(rays, np.linalg.inv(plane))
        xx = xy[:, :, 0]+5
        yy = xy[:, :, 1]+3.5
        black = (np.floor(xx)+np.floor(yy)) % 2 == 0
        mask = (xx >= 0) & (xx < 10) & (yy >= 0) & (yy < 7)
        raw = np.where(mask, np.where(black, 20, 236), 186).astype(np.uint8)
        yield cv.GaussianBlur(cv.resize(raw, (W, H), interpolation=cv.INTER_AREA), (5, 5), .70)


def warped(image):
    y, x = np.indices(image.shape, dtype=np.float32)
    return cv.remap(image, x+1.65*np.sin(y*.050), y, cv.INTER_CUBIC)


def invoke(src, output, *more, ok=True):
    result = subprocess.run([*CLI, str(src), str(output), *ARGS, *more],
                            capture_output=True, text=True, check=False)
    if ok:
        if result.returncode:
            raise AssertionError(result.stderr)
        return json.loads(result.stdout)
    if result.returncode == 0:
        raise AssertionError('invalid calibration accepted')
    return result.stderr


class CalibrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.frames = list(render())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_directory(self):
        src = self.root/'images'
        src.mkdir()
        for n, img in enumerate(self.frames):
            self.assertTrue(cv.imwrite(str(src/f'{n:02}.png'), warped(img) if n == 5 else img))
        cv.imwrite(str(src/'duplicate.png'), self.frames[0])
        cv.imwrite(str(src/'blank.png'), np.full((H, W), 128, np.uint8))
        cv.imwrite(str(src/'blur.png'), cv.GaussianBlur(self.frames[3], (21, 21), 4.))
        dest = self.root/'synthetic.yml'
        report = invoke(src, dest)
        self.check_intrinsics(dest, report)
        self.assertGreaterEqual(report['filtered'].get('duplicate', 0), 1)
        self.assertGreaterEqual(report['filtered'].get('not_found', 0), 1)
        self.assertIn('05.png', report['rejected_train_px'])
        self.assertFalse(set(report['train_views_px']) & set(report['validation_views_px']))
        fs = cv.FileStorage(str(dest), cv.FILE_STORAGE_READ)
        self.assertTrue(fs.getNode('plate_sizes_m').empty())
        fs.release()
        before = dest.read_bytes()
        self.assertIn('不会覆盖', invoke(src, dest, ok=False))
        self.assertEqual(before, dest.read_bytes())

    def test_video(self):
        src = self.root/'boards.avi'
        writer = cv.VideoWriter(str(src), cv.VideoWriter_fourcc(*'FFV1'), 8, (W, H), False)
        self.assertTrue(writer.isOpened())
        for img in self.frames:
            writer.write(img)
            writer.write(img)
        writer.release()
        dest = self.root/'synthetic-video.yml'
        report = invoke(src, dest, '--plate-mm', '170', '150')
        self.check_intrinsics(dest, report)
        fs = cv.FileStorage(str(dest), cv.FILE_STORAGE_READ)
        plate = fs.getNode('plate_sizes_m').getNode('all').mat().ravel()
        np.testing.assert_allclose(plate, [.170, .150])
        fs.release()
        exe = os.environ.get('RM27_TEST_VIDEO_EXE')
        if exe:
            raw = self.root/'from_cpp.jsonl'
            subprocess.run([exe, src, raw, '--pose', dest, '--multi-only'], check=True)
            frames = [json.loads(s) for s in raw.read_text().splitlines()]
            self.assertEqual(len(frames), 2*len(self.frames))
            self.assertTrue(all(f['body'] is None for f in frames))

    def check_intrinsics(self, dest, report):
        fs = cv.FileStorage(str(dest), cv.FILE_STORAGE_READ)
        self.assertTrue(fs.isOpened())
        self.assertEqual(fs.getNode('reference_only').real(), 1)
        self.assertEqual(fs.getNode('image_width').real(), W)
        self.assertEqual(fs.getNode('image_height').real(), H)
        k = fs.getNode('camera_matrix').mat()
        d = fs.getNode('distort_coeffs').mat().ravel()
        fs.release()
        df = np.max(abs(np.diag(k)[:2]/np.diag(K)[:2]-1))
        dc = np.linalg.norm(k[:2, 2]-K[:2, 2])
        print(f'{dest.name} train={report["n_train"]} validation={report["n_validation"]} '
              f'train_rms={report["train_rms_px"]:.5f}px '
              f'validation_rms={report["validation_rms_px"]:.5f}px '
              f'focal_rel_max={df:.5%} principal_error={dc:.4f}px '
              f'k1={d[0]:.6f} removed={report["rejected_train_px"]} filtered={report["filtered"]}')
        self.assertLess(df, .015)
        self.assertLess(dc, 5.)
        self.assertLess(abs(d[0]-D[0]), .025)
        self.assertLess(report['validation_rms_px'], .35)
        self.assertGreaterEqual(report['n_validation'], 3)

    def test_bad_holdout(self):
        src = self.root/'bad-holdout'
        src.mkdir()
        for n, img in enumerate(self.frames):
            cv.imwrite(str(src/f'{n:02}.png'), warped(img) if n in (4, 9, 14, 19) else img)
        out = self.root/'invalid.yml'
        self.assertIn('留出验证未通过', invoke(src, out, ok=False))
        self.assertFalse(out.exists())

    def test_insufficient_and_bad_input(self):
        src = self.root/'repeat'
        src.mkdir()
        for i in range(3):
            cv.imwrite(str(src/f'{i}.png'), self.frames[0])
        out = self.root/'bad.yml'
        self.assertIn('不同的视图', invoke(src, out, ok=False))
        self.assertIn('有限正数', invoke(src, out, '--plate-mm', '0', '100', ok=False))
        cv.imwrite(str(src/'other.png'), self.frames[1][:-1])
        self.assertIn('分辨率不一致', invoke(src, out, ok=False))
        self.assertFalse(out.exists())

    def test_parallel_views(self):
        # Good image coverage cannot resolve the scale ambiguity of parallel planes.
        obj = np.zeros((54, 3), np.float32)
        obj[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)*S
        rng = np.random.default_rng(112)
        views = []
        for i in range(20):
            t = [(i%5-2)*.1-.1, (i//5-1.5)*.1-.06, .65]
            pts = cv.projectPoints(obj, np.zeros(3), np.array(t), K, np.zeros(5))[0]
            pts += rng.normal(0, .005, pts.shape)
            views.append(calibrate.View(str(i), pts))
        with self.assertRaises(ValueError):
            calibrate.fit(views, obj, (W, H))

    def test_low_coverage(self):
        corners = np.float32([[100, 100], [100, 230], [330, 100], [330, 230]])
        repeated = [calibrate.View(str(i), corners+i) for i in range(25)]
        with self.assertRaisesRegex(ValueError, '覆盖不足'):
            calibrate.coverage(repeated, (W, H))


if __name__ == '__main__':
    unittest.main()
