"""Regression checks on assignment and denominators. No dataset required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from evaluate import evaluate, load_pair


def obj(x=0, label='1', team='red'):
    return dict(box=[x, 0, x + 20, 20], team=team, label=label)


def metrics(truth, predictions, ignore=()):
    frame = dict(frame=42, objects=truth, ignore=ignore)
    return evaluate([('fixture', frame, predictions)])


class MetricsTest(unittest.TestCase):
    def test_per_board_and_wrong_color(self):
        truth = [obj(), obj(50, '7'), obj(100)]
        result = metrics(truth, [obj(), obj(50, '7', 'blue')])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (1, 1, 2))
        self.assertEqual(result['location_recall'], 2 / 3)
        self.assertEqual(result['classification'], .5)
        self.assertEqual(result['precision'], .5)
        self.assertEqual(result['recall'], 1 / 3)
        self.assertEqual(result['f1'], .4)
        self.assertEqual(result['confusion']['red_7->blue_7'], 1)

    def test_highest_score_claims_truth_first(self):
        for field in ['score', 'ncc']:
            wrong = dict(obj(label='3'), **{field: .92})
            right = dict(obj(), **{field: .86})
            result = metrics([obj()], [right, wrong])
            self.assertEqual(result['localized'], 1)
            self.assertEqual(result['classification'], 0)
            self.assertEqual((result['tp'], result['fp'], result['fn']), (0, 2, 1))
            self.assertEqual([e[2] for e in result['errors']], ['wrong', 'FP'])

    def test_iou_boundary(self):
        half = dict(obj(), box=[0, 0, 10, 20])
        less = dict(obj(), box=[0, 0, 9.99, 20])
        self.assertEqual(metrics([obj()], [half])['tp'], 1)
        result = metrics([obj()], [less])
        self.assertEqual((result['tp'], result['fp'], result['fn']), (0, 1, 1))
        self.assertIsNone(result['classification'])

    def test_ignore_only_unmatched_centers(self):
        result = metrics([obj()], [obj(), obj(50), obj(100)], ignore=[[0, 0, 61, 12]])
        self.assertEqual((result['tp'], result['fp'], result['ignored']), (1, 1, 1))

    def test_corners_require_matched_corner_truth(self):
        gt = dict(quad=[[0, 0], [20, 0], [20, 20], [0, 20]], team='red', label='1')
        pred = dict(gt, quad=[[0, 0], [20, 0], [23, 24], [0, 20]])
        box_only = metrics([obj()], [pred])
        self.assertEqual(box_only['corner_points'], 0)
        self.assertIsNone(box_only['mean_corner_px'])
        result = metrics([gt], [pred])
        self.assertEqual(result['corner_points'], 4)
        self.assertEqual(result['mean_corner_px'], 1.25)

    def test_empty(self):
        result = metrics([], [])
        for key in ['precision', 'recall', 'f1', 'classification', 'location_recall']:
            self.assertIsNone(result[key])

    def test_frames_must_be_complete_and_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt = Path(tmp) / 'gt.json'
            pred = Path(tmp) / 'pred.jsonl'
            truth = dict(frame=4, objects=[obj()])
            row = json.dumps(dict(frame=4, detections=[])) + '\n'
            gt.write_text(json.dumps([truth]))
            pred.write_text('')
            self.assertRaises((KeyError, ValueError), load_pair, gt, pred)
            pred.write_text(row * 2)
            self.assertRaises(ValueError, load_pair, gt, pred)
            pred.write_text(row)
            self.assertEqual(evaluate(load_pair(gt, pred))['fn'], 1)
            gt.write_text(json.dumps([truth, truth]))
            self.assertRaises(ValueError, load_pair, gt, pred)


if __name__ == '__main__':
    unittest.main()
