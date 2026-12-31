"""Hand-constructed 2D fixtures only."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from real_tracks import evaluate, decode


def gt(k, *objects):
    return dict(frame=k, objects=list(objects))


def obj(i='A', x=0, w=10):
    return dict(id=i, box=[x, 0, x+w, 10], team='red', label='3', occluded=False)


def row(k, *positions):
    ds, tracks = [], []
    for i, x in enumerate(positions):
        ds.append(dict(team='red', label='3', inferred=False, pose=dict(status='ok'),
                       quad=[[x, 0], [x+10, 0], [x+10, 10], [x, 10]]))
        tracks.append(dict(track_id=i+1, team='red', label='3', state='tracking', indices=[i]))
    return dict(frame=k, detections=ds, tracks=tracks)


class RealTracks(unittest.TestCase):
    def test_sparse_and_empty(self):
        r = evaluate([gt(1), gt(3)], [row(0, 20), row(1), row(2, 20), row(3, 0, 30)])
        self.assertEqual((r['ignored_frames'], r['empty_frames'], r['fp'], r['empty_fp']), (2, 2, 2, 2))
        self.assertEqual(r['empty_false_rate'], .5)
        self.assertIsNone(r['recall'])

    def test_envelope(self):
        p = row(0, 0, 30)
        p['tracks'].pop()
        p['tracks'][0]['indices'] = [1, 0]
        r = evaluate([gt(0, dict(obj(w=40), occluded=True))], [p])
        self.assertEqual((r['precision'], r['recall'], r['occluded_recall']), (1., 1., 1.))

    def test_annotation_resume(self):
        import tempfile
        import cv2
        import numpy as np
        from unittest.mock import MagicMock, patch
        from real_tracks import annotate
        frame = np.zeros((40,70,3), np.uint8)
        cap = MagicMock()
        cap.read.side_effect = [(True,frame)]*3+[(False,None)]
        with tempfile.TemporaryDirectory() as root, \
                patch.object(cv2,'VideoCapture',return_value=cap), \
                patch.object(cv2,'imshow'), patch.object(cv2,'destroyAllWindows'), \
                patch.object(cv2,'selectROI',return_value=(2,4,10,9)), \
                patch.object(cv2,'waitKey',side_effect=map(ord,'asne')), \
                patch('builtins.input',return_value='A red 3 0'), patch('builtins.print'):
            path=Path(root)/'new'/'labels.json'
            annotate('fake-video',path,1)
            saved=decode(path.read_text())
            self.assertEqual([r['frame'] for r in saved],[0,2])
            self.assertEqual(saved[0]['objects'][0]['box'],[2,4,12,13])
            self.assertEqual(saved[1]['objects'],[])
            cap.read.side_effect=[(True,frame),(False,None)]
            annotate('fake-video',path,1)
            self.assertEqual(decode(path.read_text()),saved)

    def test_assignment(self):
        # Ground truth A overlaps both detections. B can only use the first.
        r = evaluate([gt(1, obj(x=2), obj('B'))], [row(1, 1, 5)])
        self.assertEqual(r['tp'], 2)
        r = evaluate([gt(1, obj(w=20))], [row(1, 0, 10)])
        self.assertEqual((r['tp'], r['fp']), (1, 1))

    def test_switch(self):
        p, q = row(1, 0), row(3, 0)
        p['tracks'][0]['track_id'] = 2
        r = evaluate([gt(i, obj()) for i in [0, 1, 3]], [row(0, 0), p, row(2), q])
        self.assertEqual((r['adjacent_matches'], r['id_switches'], r['gap_id_changes']), (1, 1, 1))

    def test_categories(self):
        for bad in (dict(label='1'), dict(team='blue')):
            r = evaluate([gt(0, dict(obj(), **bad))], [row(0, 0)])
            self.assertEqual((r['tp'], r['fp'], r['fn']), (0, 1, 1))

    def test_bad_truth(self):
        for truth in ([], [gt(0), gt(0)], [gt(True)], [gt(0, obj(), obj())],
                      [gt(0, obj()), gt(1, dict(obj(), label='1'))],
                      [gt(0, obj(w=0))], [gt(0, dict(obj(), occluded=0))]):
            self.assertRaises(ValueError, evaluate, truth, [row(0), row(1)])
        self.assertRaises(ValueError, decode, '{"a":1,"a":2}')

    def test_bad_predictions(self):
        for preds in ([], [row(0)]*2, [row(1), row(0)], [dict(frame=0, detections=[])]):
            self.assertRaises(ValueError, evaluate, [gt(0)], preds)
        for change in (dict(indices=[]), dict(indices=[0, 0]), dict(indices=[True]),
                       dict(indices=[-1]), dict(indices=[2]), dict(track_id=2),
                       dict(indices=[1]), dict(state='coasting'), dict(team='blue')):
            p = row(0, 0, 30)
            p['tracks'][0].update(change)
            self.assertRaises(ValueError, evaluate, [gt(0)], [p])
        for change in (dict(inferred=True), dict(pose=None), dict(quad=[[0, 0]]*4),
                       dict(pose=dict(status='high_residual')), dict(quad=[[float('nan'), 0]]*4)):
            p = row(0, 0)
            p['detections'][0].update(change)
            self.assertRaises(ValueError, evaluate, [gt(0)], [p])


if __name__ == '__main__':
    unittest.main()
