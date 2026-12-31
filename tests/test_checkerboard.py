"""Check A4 geometry, PDF rendering and destination protection."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import checkerboard
import calibrate


class PrintableTarget(unittest.TestCase):
    def test_overflow(self):
        for square in [26, float('inf'),0]:
            with self.assertRaises(ValueError):
                checkerboard.pdf(9, 6, square)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'page.pdf'
            path.write_bytes(b'original')
            run = subprocess.run([sys.executable,checkerboard.__file__,path],capture_output=True)
            self.assertNotEqual(run.returncode,0)
            self.assertEqual(path.read_bytes(),b'original')

    @unittest.skipUnless(shutil.which('pdftoppm'),'needs poppler-utils')
    def test_render_and_recover_metric_spacing(self):
        cv.setNumThreads(1)
        # Ten pixels per millimetre resolves the 12.5 mm half-square margins.
        raster = subprocess.check_output(['pdftoppm','-singlefile','-r','254','-gray','-'],
                                         input=checkerboard.pdf(9,6,25))
        image = cv.imdecode(np.frombuffer(raster,np.uint8), cv.IMREAD_GRAYSCALE)
        np.testing.assert_allclose(image.shape, [2100,2970], atol=1)
        found, pts = cv.findChessboardCornersSB(image, (9,6))
        self.assertTrue(found)
        self.assertIsNone(calibrate.refine(image,pts,(9,6)))
        grid = pts.reshape(6,9,2)
        for axis in (0,1):
            spacing = np.linalg.norm(np.diff(grid,axis=axis),axis=2)/10
            np.testing.assert_allclose(spacing,25.,atol=.1)
