"""CLI units, precedence and validation before any ROS collection side effects."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import collect_sort_box
from collect_sort_box import parse_args
from collection_randomization import sample_episode, write_episode_scene
from sort_box_planning import HumanNoise, sample_pinch


WORKSPACE = Path(__file__).resolve().parents[3]
PROFILE = WORKSPACE/'src/kuavo_sim_scenarios/config/human_teleop_profile.json'
SCENE = WORKSPACE/'src/kuavo_assets/models/biped_s400062/xml/scene_sort_box.xml'
DEFAULTS = {
    'cumulative_noise_scale': 1.,
    'cumulative_common_position_std': [.005]*3,
    'cumulative_common_position_threshold': [.035]*3,
    'cumulative_relative_position_std': [.020]*3,
    'cumulative_relative_position_threshold': [.100]*3,
    'cumulative_common_rotation_std': [.010]*3,
    'cumulative_common_rotation_threshold': [.080]*3,
    'cumulative_relative_rotation_std': [.050]*3,
    'cumulative_relative_rotation_threshold': [.300]*3,
    'cumulative_yaw_std': .050,
    'cumulative_yaw_threshold': 3.,
    'grasp_std': [.015]*2,
    'grasp_threshold': [.030]*2,
    'pinch_mean': .0790498543730706,
    'pinch_threshold': .007,
    'box_position_std': [0., 0., np.deg2rad(3.)],
    'box_position_threshold': [.030, .030, np.deg2rad(9.)],
    'target_position_std': [.01]*2,
    'target_position_threshold': [.03]*2,
}


def option_tokens(values):
    tokens = []
    for name, value in values.items():
        tokens.append('--'+name)
        tokens.extend(str(v) for v in value) if isinstance(value, list) else tokens.append(str(value))
    return tokens


class CollectionCliContracts(unittest.TestCase):
    def assert_cli_rejected(self, tokens):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            parse_args(tokens)
        self.assertEqual(raised.exception.code, 2)

    def test_default_values_match_requested_units_and_effective_profile(self):
        args = parse_args([])
        for name, value in DEFAULTS.items():
            with self.subTest(option=name):
                self.assertEqual(getattr(args, name), value)
                self.assertEqual(args.effective_profile[name], value)
        self.assertEqual(args.noise_profile, PROFILE)
        self.assertEqual(args.publish_hz, 100.)

    def test_every_sampling_option_accepts_underscore_override(self):
        overrides = {
            'cumulative_noise_scale': 1.7,
            'cumulative_common_position_std': [.001, .002, .003],
            'cumulative_common_position_threshold': [.01, .02, .03],
            'cumulative_relative_position_std': [.004, .005, .006],
            'cumulative_relative_position_threshold': [.04, .05, .06],
            'cumulative_common_rotation_std': [.007, .008, .009],
            'cumulative_common_rotation_threshold': [.07, .08, .09],
            'cumulative_relative_rotation_std': [.010, .011, .012],
            'cumulative_relative_rotation_threshold': [.10, .11, .12],
            'cumulative_yaw_std': .013,
            'cumulative_yaw_threshold': .13,
            'grasp_std': [.014, .015],
            'grasp_threshold': [.025, .026],
            'pinch_mean': .080,
            'pinch_threshold': .006,
            'box_position_std': [.003, .004, np.deg2rad(5.)],
            'box_position_threshold': [.020, .021, np.deg2rad(8.)],
            'target_position_std': [.01, .012],
            'target_position_threshold': [.02, .028],
        }
        args = parse_args(option_tokens(overrides)+[
            '--hand_y', '.22', '--publish_hz', '75', '--startup_timeout', '90',
            '--master_port', '11400', '--host_uid', '1234', '--host_gid', '1235',
            '--output_dir', '/tmp/collection_cli_not_created'])
        for name, value in overrides.items():
            with self.subTest(option=name):
                self.assertEqual(getattr(args, name), value)
                self.assertEqual(args.effective_profile[name], value)
        self.assertEqual((args.hand_y, args.publish_hz, args.startup_timeout), (.22, 75., 90.))
        self.assertEqual((args.master_port, args.host_uid, args.host_gid), (11400, 1234, 1235))

    def test_legacy_profile_degrees_but_explicit_cli_override_is_radians(self):
        profile = json.loads(PROFILE.read_text())
        del profile['box_position_yaw_unit']
        profile.update(box_position_std=[.025, .025, 3.], box_position_threshold=[.075, .075, 9.])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'legacy.json'
            path.write_text(json.dumps(profile))
            migrated = parse_args(['--noise_profile', str(path)])
            self.assertEqual(migrated.effective_profile['box_position_yaw_unit'], 'rad')
            self.assertAlmostEqual(migrated.box_position_std[2], np.deg2rad(3.))
            args = parse_args(['--noise_profile', str(path), '--box_position_std', '.025', '.025', '.1'])
            self.assertEqual(args.box_position_std, [.025, .025, .1])
            self.assertEqual(args.box_position_threshold, [.075, .075, np.deg2rad(9.)])

    def test_custom_profile_is_selected_and_cli_overrides_only_explicit_keys(self):
        profile = json.loads(PROFILE.read_text())
        profile.update(cumulative_noise_scale=.6, cumulative_yaw_std=.09,
                       grasp_std=[.008, .009], box_position_std=[.004, .006])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'profile.json'
            serialized = json.dumps(profile)
            path.write_text(serialized)
            args = parse_args(['--noise_profile', str(path), '--cumulative_yaw_std', '.07',
                               '--grasp_std', '.011', '.012'])
            self.assertEqual(args.cumulative_noise_scale, .6)
            self.assertEqual(args.cumulative_yaw_std, .07)
            self.assertEqual(args.grasp_std, [.011, .012])
            self.assertEqual(args.box_position_std, [.004, .006, 0.])
            self.assertEqual(args.effective_profile['cumulative_yaw_std'], .07)
            self.assertEqual(args.effective_profile['demonstrated_hand_base_rotations'],
                             profile['demonstrated_hand_base_rotations'])
            self.assertEqual(path.read_text(), serialized)

    def test_zero_noise_and_thresholds_propagate_to_sampling_and_motion_noise(self):
        overrides = {name: [0.]*len(value) if isinstance(value, list) else 0.
                     for name, value in DEFAULTS.items()}
        args = parse_args(option_tokens(overrides))
        placement = sample_episode(args.seed, SCENE, args.grasp_std, args.grasp_threshold,
                                   args.box_position_std, args.box_position_threshold)
        np.testing.assert_array_equal(placement['grasp_offsets_xz_m'], np.zeros((2, 2)))
        np.testing.assert_array_equal(placement['box_offset_xy_m'], [0, 0])
        noise = HumanNoise(args.seed, 3., args.effective_profile, args.cumulative_noise_scale)
        np.testing.assert_array_equal(noise.sample(np.linspace(0, 3, 121)), np.zeros((121, 13)))
        np.testing.assert_array_equal(sample_pinch(args.seed, args.pinch_mean, args.pinch_threshold), [0, 0])

    def test_old_names_and_abbreviations_are_rejected(self):
        for tokens in [
            ['--noise-scale', '1'], ['--noise_scale', '1'], ['--grasp-std', '.01', '.01'],
            ['--grasp_mean', '0', '0'], ['--grasp-mean', '0', '0'],
            ['--grasp_var', '0', '0'], ['--grasp-variance', '0', '0'],
            ['--grasp_randomness', '1'], ['--box_position_mean', '0', '0'],
            ['--box_position_var', '0', '0'], ['--box-position-std', '0', '0'],
            ['--pinch', '.08'], ['--cumulative_common_position_st', '.005', '.005', '.005'],
            ['--host-uid', '1000'], ['--noise-profile', str(PROFILE)],
        ]:
            with self.subTest(tokens=tokens):
                self.assert_cli_rejected(tokens)

    def test_invalid_numbers_dimensions_and_pinch_range_fail_before_side_effects(self):
        invalid = [
            ['--rounds', '0'], ['--rounds', '-1'],
            ['--cumulative_noise_scale', '-1'], ['--cumulative_yaw_std', 'nan'],
            ['--cumulative_yaw_threshold', 'inf'], ['--cumulative_common_rotation_std', '0', '0'],
            ['--cumulative_relative_position_threshold', '.1', '-.1', '.1'],
            ['--grasp_std', '-.001', '.01'], ['--grasp_threshold', 'nan', '.03'],
            ['--box_position_std', '.01'], ['--box_position_threshold', '.03', 'inf'],
            ['--pinch_mean', '-.1'], ['--pinch_threshold', '-.1'],
            ['--pinch_mean', '.02', '--pinch_threshold', '.03'],
            ['--publish_hz', 'nan'], ['--startup_timeout', 'inf'],
        ]
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp)/'never_created'
            with patch('collect_sort_box.subprocess.Popen', side_effect=AssertionError('started process')), \
                    patch('collect_sort_box.subprocess.run', side_effect=AssertionError('ran process')):
                for tokens in invalid:
                    with self.subTest(tokens=tokens):
                        self.assert_cli_rejected(['--output_dir', str(destination)]+tokens)
                with patch.object(sys, 'argv', ['collect_sort_box.py', '--output_dir', str(destination),
                                               '--grasp_std', '-1', '0']), \
                        contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    collect_sort_box.main()
            self.assertFalse(destination.exists())

    def test_invalid_profile_shapes_and_temporal_controls_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'profile.json'
            for overrides in [
                {'grasp_std': [.01]}, {'cumulative_yaw_std': [.05]},
                {'cumulative_common_rotation_threshold': [.08, .08]},
                {'box_position_threshold': [-1., .03]}, {'correction_memory_s': 0.},
                {'smoothing_time_s': -1.}, {'cumulative_noise_scale': float('nan')},
            ]:
                with self.subTest(overrides=overrides):
                    profile = json.loads(PROFILE.read_text())
                    profile.update(overrides)
                    path.write_text(json.dumps(profile))
                    self.assert_cli_rejected(['--noise_profile', str(path)])
            profile = json.loads(PROFILE.read_text())
            del profile['grasp_std']
            profile['grasp_var'] = [.000075, .000075]
            path.write_text(json.dumps(profile))
            self.assert_cli_rejected(['--noise_profile', str(path)])

    def test_cli_to_scene_and_noise_preserves_units_and_independence(self):
        args = parse_args([
            '--seed', '23', '--cumulative_noise_scale', '2',
            '--cumulative_common_position_std', '.001', '.002', '.003',
            '--cumulative_common_position_threshold', '.01', '.02', '.03',
            '--grasp_std', '1', '1', '--grasp_threshold', '.01', '.02',
            '--box_position_std', '1', '1', '--box_position_threshold', '.01', '.02',
            '--pinch_mean', '.08', '--pinch_threshold', '.005'])
        placement = sample_episode(args.seed, SCENE, args.grasp_std, args.grasp_threshold,
                                   args.box_position_std, args.box_position_threshold)
        np.testing.assert_array_equal(np.abs(placement['grasp_offsets_xz_m']), [[.01, .02]]*2)
        np.testing.assert_array_equal(np.abs(placement['box_offset_xy_m']), [.01, .02])
        noise = HumanNoise(args.seed, 3., args.effective_profile, args.cumulative_noise_scale)
        np.testing.assert_allclose(noise.increment_std[:3], np.array([.001, .002, .003])*2*np.sqrt(.05))
        np.testing.assert_array_equal(noise.bounds[:3], [.01, .02, .03])
        pinch = sample_pinch(args.seed, args.pinch_mean, args.pinch_threshold)
        self.assertTrue(np.all((pinch >= .075) & (pinch <= .085)))
        self.assertNotEqual(pinch[0], pinch[1])
        import mujoco
        with tempfile.TemporaryDirectory() as temp:
            scene = write_episode_scene(SCENE, Path(temp)/'episode.xml', placement['box_position_world_m'])
            model = mujoco.MjModel.from_xml_path(str(scene))
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sort_box')
            np.testing.assert_allclose(data.xpos[body], placement['box_position_world_m'], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
