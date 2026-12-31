"""Unit checks for the catalog and manual annotation state machine. No GUI or network needed."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from annotate import Editor, validate
from official import INDEX, SIZE


class DatasetTest(unittest.TestCase):
    def test_catalog(self):
        rows = json.loads(INDEX.read_text())
        self.assertEqual(len(rows), 38)
        for key in ('id', 'member', 'offset', 'name', 'crc32'):
            self.assertEqual(len({r[key] for r in rows}), len(rows))
        self.assertEqual({r['split'] for r in rows}, {'dev', 'val', 'test'})
        self.assertEqual({r['id'] for r in rows if r['split'] == 'test'},
                         {4, 18, 36, 40, 49, 51, 55, 59})
        self.assertTrue(all(r['offset'] + r['compressed_bytes'] < SIZE for r in rows))
        self.assertTrue(all(r['split'] == 'dev' for r in rows if r['prior_access'] == 'full'))

    def test_invalid_annotations(self):
        empty = {'frame': 0, 'objects': []}
        self.assertRaises(ValueError, validate, [empty, empty], 64, 64, 1)
        obj = dict(team='blue', label='base', quad=[[1, 1], [2, 2], [2, 1], [1, 2]])
        self.assertRaises(ValueError, validate, [dict(frame=0, objects=[obj])], 64, 64, 1)
        self.assertRaises(ValueError, validate, [dict(empty, ignore=[[4, 5, 1, 1]])], 64, 64, 1)

    def test_editor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'fixture.avi'
            out = root / 'annotations.json'
            writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*'MJPG'), 25, (64, 64))
            self.assertTrue(writer.isOpened())
            for i in range(3):
                writer.write(np.full((64, 64, 3), 80*i, np.uint8))
            writer.release()
            args = SimpleNamespace(video=video, output=out, team='red', label='3', frame=0, step=1)
            session = Editor(args)
            for idx in (2, 0, 1, 1, 0):
                session.load(idx)
                self.assertLess(abs(session.frame.mean()-80*idx), 2)
            session.key('t')
            session.key('o')
            session.mouse(cv.EVENT_MOUSEWHEEL, 30, 30, 120 << 16, None)
            for x, y in [(15, 15), (45, 15), (45, 45), (15, 45)]:
                session.mouse(cv.EVENT_LBUTTONDOWN, x, y, 0, None)
            session.key('d')
            self.assertEqual(session.i, 0, 'do not discard unsaved edits')
            session.key('i')
            for point in [(0, 0), (5, 5)]:
                session.click(point)
            session.key('s')
            session.key('d')
            session.key('d')
            session.key('s')
            session.cap.release()
            rows = json.loads(out.read_text())
            self.assertEqual([r['frame'] for r in rows], [0, 2])
            self.assertEqual(rows[0]['objects'], [dict(team='blue', label='outpost',
                             quad=[[20, 20], [40, 20], [40, 40], [20, 40]])])
            self.assertEqual(rows[0]['ignore'], [[0, 0, 5, 5]])
            self.assertEqual(rows[1]['objects'], [])
            reopened = Editor(args)
            self.assertEqual(reopened.row, rows[0])
            reopened.cap.release()


if __name__ == '__main__':
    unittest.main()
