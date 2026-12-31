"""Scoring-only unit tests, independent of detector output and rendered clips."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
try:
    import multitrack_eval as evaluator
finally:
    sys.path.pop(0)


def car(uid):
    return dict(uid=uid, team='red', label='3', center_m=[.4*uid, 0., 3.],
                area_px=100, visible_px=100, forced_hidden=False,
                radii_m=[.21, .28], omega_rad_s=-2.)


def track(uid):
    c = car(uid)
    return dict(track_id=10+uid, indices=[uid], team=c['team'], label=c['label'],
                center_m=c['center_m'], radii_m=c['radii_m'][::-1], state='tracking',
                yaw_deg=math.degrees(math.atan2(.4*uid, 3.)),
                pitch_deg=0., omega_rad_s=c['omega_rad_s'])


class TestMultitrackEval(unittest.TestCase):
    def setUp(self):
        # Frame 0 empty, frames 1..6 visible. Car 1 disappears only in frame 3.
        self.frames, self.rows = [], []
        for f in range(7):
            cars = [car(0), car(1)] if f else []
            if f == 2:
                cars[1]['visible_px'] = 1
            if f == 3:
                cars[1].update(visible_px=0, forced_hidden=True)
            tracks = [track(c['uid']) for c in reversed(cars) if c['visible_px']]
            self.frames.append(dict(frame=f, cars=cars))
            self.rows.append(dict(frame=f, tracks=tracks, detections=[{}, {}],
                                  body=tracks[-1] if tracks else None))

    def score(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fixture.jsonl'
            path.write_text('\n'.join(json.dumps(r) for r in self.rows))
            return evaluator.score(dict(fps=4, frames=self.frames), path)

    def test_perfect_with_reversed_radii_and_track_order(self):
        counts, samples, extra = self.score()
        self.assertEqual(counts['matched'], 11)
        self.assertEqual(counts['matched_partial'], 1)
        self.assertEqual(counts['hidden'], 1)
        self.assertEqual(counts['empty_frames'], 1)
        self.assertEqual(counts['stable_eligible'], 5)
        metrics = evaluator.summarize(counts, samples)
        self.assertEqual(metrics['f1'], 1.)
        self.assertEqual(metrics['stable_tracking']['count'], 5)
        self.assertEqual(metrics['all_matched']['radii_pair_m']['max'], 0.)
        self.assertEqual(metrics['all_matched']['center_m']['max'], 0.)
        self.assertEqual(extra['failures'], [])
        self.assertTrue(extra['recovery'][1][0]['same_id'])

    def test_assignment_prefers_two_matches_then_minimum_sum(self):
        cars, tracks = [car(0), car(1)], [track(0), track(1)]
        tracks[0]['center_m'][0] = .22  # both eligible, closer to car 1
        tracks[1]['center_m'][0] = .58  # only car 1
        self.assertEqual(evaluator.matches(cars, tracks), {0: 0, 1: 1})
        tracks[1]['center_m'][0] = .12  # now both assignments feasible
        self.assertEqual(evaluator.matches(cars, tracks), {0: 1, 1: 0})

    def test_gate_class_misses_and_false_positives(self):
        self.rows[0]['tracks'].append(track(0))
        self.rows[1]['tracks'][0]['team'] = 'blue'
        self.rows[2]['tracks'][0]['label'] = '4'
        self.rows[3]['tracks'].append(track(1))
        self.rows[4]['tracks'][0]['center_m'][0] += 1.
        self.rows[5]['tracks'].pop()
        counts, _, _ = self.score()
        self.assertEqual(counts['missed'], 4)
        self.assertEqual(counts['false_positive'], 5)
        self.assertEqual(counts['hidden_outputs'], 1)
        self.assertEqual(counts['empty_outputs'], 1)
        self.assertEqual(counts['primary_inconsistent'], 1)
        self.assertEqual(counts['primary_missing_with_tracks'], 1)

    def test_switches_and_delay_after_occlusion(self):
        self.rows[2]['tracks'][1]['track_id'] = 30
        self.rows[4]['tracks'].pop(0)
        for f in (5, 6):
            self.rows[f]['tracks'][0]['track_id'] = 42
        counts, _, extra = self.score()
        self.assertEqual(counts['switches_visible'], 2)
        self.assertEqual(counts['switches_including_returns'], 3)
        gap = extra['recovery'][1][0]
        self.assertFalse(gap['same_id'])
        self.assertEqual(gap['frames_to_first_match'], 1)

    def test_bad_indices_repeated_frame_and_short_output(self):
        self.rows[1]['tracks'][0]['indices'] = [0]
        with self.assertRaises(ValueError):
            self.score()
        self.rows[1]['tracks'][0]['indices'] = [2]
        with self.assertRaises(ValueError):
            self.score()
        self.rows[1]['tracks'][0]['indices'] = [1]
        self.rows[1]['frame'] = 0
        with self.assertRaises(ValueError):
            self.score()
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.score()
