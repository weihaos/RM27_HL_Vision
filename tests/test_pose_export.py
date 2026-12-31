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


class PrimaryExportTest(unittest.TestCase):
    def test_single_reading_selected_by_cpp(self):
        from pose_export import primary_reading
        item = dict(frame=32, detections=[board(80),board(20)], primary=dict(
            detection_index=1, team='blue', label='4', status='ok', reference_only=True,
            orientation_ambiguous=True, position_m=[0.,0.,4.], distance_m=4.,
            pitch_deg=-3., yaw_deg=5.))
        row = primary_reading(item, 30, True)
        self.assertEqual((row['valid'],row['detection_index'],row['pitch_deg'],row['yaw_deg']),
                         (1,1,-3.,5.))
        with self.assertRaises(ValueError):
            primary_reading(item, 30, False)

    def test_no_previous_measurements_on_loss(self):
        from pose_export import primary_reading
        row = primary_reading(dict(frame=1,primary=None), 30, True)
        self.assertEqual(row['valid'],0)
        for key in ('detection_index','pitch_deg','yaw_deg','distance_m','x_m'):
            self.assertNotIn(key,row)
        with self.assertRaises(ValueError):
            primary_reading(dict(frame=0,detections=[]),30,False)


class BodyExportTest(unittest.TestCase):
    def test_body_null_and_reference(self):
        from pose_export import body_reading
        item = dict(frame=5, time_s=.25, body_state='coasting', body=None)
        lost = body_reading(item, True)
        self.assertEqual((lost['valid'], lost['observations']), (0,0))
        self.assertNotIn('yaw_deg',lost)
        item.update(body_state='tracking', body=dict(track_id=2, team='blue', label='4',
                    center_m=[.11,.08,2.9], velocity_m_s=[.3,0,0], indices=[0,1],
                    yaw_deg=2.17, pitch_deg=-1.58, distance_m=2.903, omega_rad_s=-2.6,
                    radius_m=.25, reference_only=True))
        found = body_reading(item, True)
        self.assertEqual((found['valid'],found['observations'],found['track_id']),(1,2,2))
        self.assertEqual((found['x_m'],found['vx_m_s'],found['yaw_deg']),(.11,.3,2.17))
        with self.assertRaises(ValueError):
            body_reading(item, False)
        item['body']['indices']=[]
        with self.assertRaises(ValueError):
            body_reading(item, True)
