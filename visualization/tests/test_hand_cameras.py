"""Independent wrist image routing, invalid-depth pixels and bounded decode load."""
import unittest
from types import SimpleNamespace as S
from unittest.mock import Mock, patch
import numpy as np
from h1_2_viewer.configuration import load_profile
from h1_2_viewer.hand_camera_ros import drain
from h1_2_viewer.renderer import Dashboard


def rgb(value):
    return S(width=2, height=1, encoding='rgb8', step=6, data=bytes([value] * 6))


def depth():
    return S(width=2, height=1, encoding='16UC1', step=4,
             is_bigendian=False, data=bytes([0, 0, 232, 3]))


class HandCameras(unittest.TestCase):
    def test_routes_sides_and_decodes_depth_without_requiring_rgb_pair(self):
        d = Mock()
        d.due.return_value = True
        d.errors = {}
        drain({'camera_left_rgb': rgb(40), 'camera_right_depth': depth()}, d, load_profile())
        self.assertEqual(d.hand_image.call_count, 2)
        left, right = d.hand_image.call_args_list
        self.assertEqual(left.args[:2], ('left', 'rgb'))
        np.testing.assert_array_equal(left.args[2], np.full((1, 2, 3), 40, np.uint8))
        self.assertEqual(right.args[:2], ('right', 'depth'))
        np.testing.assert_allclose(right.args[2], [[0, 1]])

    def test_rate_limit_precedes_decode(self):
        d = Mock()
        d.due.return_value = False
        with patch('h1_2_viewer.hand_camera_ros.decode_rgb') as decode:
            drain({'camera_left_rgb': rgb(20)}, d, load_profile())
        decode.assert_not_called()
        d.hand_image.assert_not_called()
        d.accept.assert_called_once_with('camera_left_rgb')

    def test_bad_frame_does_not_block_other_camera_and_recovers(self):
        d = Mock()
        d.due.return_value = True
        d.errors = {}
        invalid = rgb(20)
        invalid.data = b''
        drain({'camera_left_rgb': invalid, 'camera_right_rgb': rgb(60)}, d, load_profile())
        self.assertIn('camera_left_rgb', d.errors)
        self.assertEqual(d.hand_image.call_args.args[:2], ('right', 'rgb'))
        drain({'camera_left_rgb': rgb(20)}, d, load_profile())
        self.assertNotIn('camera_left_rgb', d.errors)

    def test_real_renderer_compresses_rgb_and_preserves_zero_depth(self):
        model = S(log_geometry=lambda: None, hand_reference_note='reference')
        with patch('rerun.log') as log:
            d = Dashboard(model, load_profile())
            log.reset_mock()
            drain({'camera_left_rgb': rgb(40), 'camera_right_depth': depth()}, d, load_profile())
        paths = {c.args[0]: c.args[1] for c in log.call_args_list}
        self.assertEqual(paths['cameras/left/rgb/image'].__class__.__name__, 'EncodedImage')
        self.assertEqual(paths['cameras/right/depth/image'].__class__.__name__, 'DepthImage')
        np.testing.assert_allclose(d._images['cameras/right/depth/image'], [[0, 1]])
        self.assertEqual(d.counts['camera_left_rgb'], 1)
        self.assertEqual(d.counts['camera_right_depth'], 1)

    def test_live_profile_topics_and_defaults_are_opt_in(self):
        from pathlib import Path
        default = load_profile()
        live = load_profile(Path(__file__).parents[1] / 'h1_2_viewer/config/h1_2_live.yaml')
        for side in ('left', 'right'):
            self.assertIsNone(default.settings['hand_cameras'][side]['rgb_topic'])
            self.assertEqual(live.settings['hand_cameras'][side]['rgb_topic'],
                             f'/camera/{side}/color/image_raw')
