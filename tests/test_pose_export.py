"""CSV/overlay selection checks independent of any recordings."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from pose_export import readings


def board(width, status='ok'):
    ray = dict(yaw_deg=12.5, pitch_deg=-3.0)
    candidate = dict(position_m=[0., 0., 4.], range_m=4.,
                     bearing=dict(yaw_deg=0., pitch_deg=0.),
                     normal=dict(yaw_deg=35., pitch_deg=20.))
    return dict(team='blue', label='4', quad=[[0,0], [width,0], [width,8], [0,8]],
                pose=dict(status=status, reference_only=True, orientation_ambiguous=status=='ok',
                          best=candidate if status=='ok' else None, ray=ray))


class ExportTest(unittest.TestCase):
    def test_metric_bearing_not_plate_normal(self):
        row, = readings(dict(frame=75, detections=[board(15)]), 30.)
        self.assertEqual(float(row['time_s']), 2.5)
        self.assertEqual([row[k] for k in ('x_m','y_m','z_m','distance_m')], [0.,0.,4.,4.])
        self.assertEqual((row['pitch_deg'],row['yaw_deg']), (0.,0.))
        self.assertTrue(row['reference_only'] and row['orientation_ambiguous'])

    def test_priority_and_empty_failed_cells(self):
        data = [board(35,'high_residual'),board(10),board(20),board(12,'inferred')]
        rows = list(readings(dict(frame=12, detections=data), 60.))
        self.assertEqual([(r['slot'],r['detection_index']) for r in rows],
                         [('A',2),('B',1),('',0),('',3)])
        for row in rows[2:]:
            for key in ('x_m','y_m','z_m','distance_m','pitch_deg','yaw_deg'):
                self.assertNotIn(key, row)
        self.assertFalse(list(readings(dict(frame=13,detections=[]), 60.)))

    def test_bearing_only(self):
        row, = readings(dict(frame=0,detections=[board(12,'bearing_only')]), 30.)
        self.assertEqual((row['pitch_deg'],row['yaw_deg']), (-3.,12.5))
        self.assertNotIn('distance_m', row)
        self.assertNotIn('z_m', row)
