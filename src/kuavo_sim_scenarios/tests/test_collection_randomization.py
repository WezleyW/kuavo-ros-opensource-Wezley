"""Units, reproducibility, placement geometry and generated-scene contracts."""
import hashlib
import importlib.util
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from collection_randomization import validate_std_threshold, sample_episode, scene_geometry, valid_box_placement, write_episode_scene

WORKSPACE = Path(__file__).resolve().parents[3]
SCENE = WORKSPACE/'src/kuavo_assets/models/biped_s400062/xml/scene_sort_box.xml'


class RandomizationContracts(unittest.TestCase):
    def test_std_threshold_validation_and_zero_std(self):
        for std, threshold in [([0], [0, 0]), ([np.nan, 0], [0, 0]), ([-1, 0], [0, 0]),
                               ([0, 0], [-1, 0]), ([0, 0], [0, np.inf]), ([0, 0], [np.nan, 0]),
                               ([np.inf, 0], [0, 0]), ([0, 0], [0])]:
            with self.assertRaises(ValueError):
                validate_std_threshold(std, threshold, 'test')
        result = sample_episode(4, SCENE, grasp_std=[0, 0], box_position_std=[0, 0])
        np.testing.assert_array_equal(result['grasp_offsets_xz_m'], np.zeros((2, 2)))
        np.testing.assert_allclose(result['box_position_world_m'], [.65, 0, .752])
        self.assertEqual(result['box_sampling_attempts'], 1)
        self.assertFalse(np.any(result['grasp_clipped']))
        self.assertFalse(np.any(result['box_clipped']))

    def test_zero_threshold_disables_only_selected_axes(self):
        result = sample_episode(4, SCENE, grasp_std=[.015, .015], grasp_threshold=[0, .03],
                                box_position_std=[.015, .015], box_position_threshold=[.03, 0])
        np.testing.assert_array_equal(np.asarray(result['grasp_offsets_xz_m'])[:, 0], [0, 0])
        self.assertTrue(np.all(np.asarray(result['grasp_offsets_xz_m'])[:, 1] != 0))
        self.assertEqual(result['box_offset_xy_m'][1], 0)
        self.assertNotEqual(result['box_offset_xy_m'][0], 0)

    def test_clipping_has_endpoint_mass_and_records_unclipped_draws(self):
        result = sample_episode(4, SCENE, grasp_std=[1, 1], grasp_threshold=[.003, .005],
                                box_position_std=[1, 1], box_position_threshold=[.005, .01])
        np.testing.assert_array_equal(np.abs(result['grasp_offsets_xz_m']), [[.003, .005]]*2)
        np.testing.assert_array_equal(np.abs(result['box_offset_xy_m']), [.005, .01])
        self.assertTrue(np.all(result['grasp_clipped']))
        self.assertTrue(np.all(result['box_clipped']))
        self.assertTrue(np.all(np.abs(result['grasp_raw_offsets_xz_m']) > [.003, .005]))
        self.assertTrue(np.all(np.abs(result['box_raw_offset_xy_m']) > [.005, .01]))

    def test_box_yaw_radian_inputs_match_seeded_draw_and_exported_quaternion(self):
        seed, std, limit = 888, .10, .025
        sample = sample_episode(seed, SCENE, box_position_std=[0., 0., std],
                                box_position_threshold=[0., 0., limit], target_position_std=[0., 0.])
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(4)[3])
        raw = rng.normal(0., std)
        self.assertGreater(abs(raw), limit)
        expected = np.clip(raw, -limit, limit)
        self.assertAlmostEqual(np.deg2rad(sample['box_raw_yaw_deg']), raw)
        self.assertAlmostEqual(np.deg2rad(sample['box_yaw_deg']), expected)
        with tempfile.TemporaryDirectory() as temp:
            scene = write_episode_scene(SCENE, Path(temp)/'episode.xml', sample['box_position_world_m'],
                                        sample['box_yaw_deg'], sample['target_position_world_m'])
            box = ET.parse(scene).find("./worldbody/body[@name='sort_box']")
            quat = np.fromstring(box.get('quat'), sep=' ')
            np.testing.assert_allclose(quat, [np.cos(expected/2), 0., 0., np.sin(expected/2)], atol=1e-15)

    def test_std_is_not_variance_and_four_grasp_coordinates_are_independent(self):
        geometry = scene_geometry(SCENE)
        with patch('collection_randomization.scene_geometry', return_value=geometry):
            samples = np.array([sample_episode(seed, SCENE, grasp_std=[.006, .012],
                                              grasp_threshold=[.1, .1])['grasp_offsets_xz_m']
                                for seed in range(1600)])
        flat = samples.reshape(len(samples), 4)
        expected_std = [.006, .012, .006, .012]
        np.testing.assert_allclose(flat.std(axis=0), expected_std, rtol=.08)
        self.assertTrue(np.all(np.abs(flat.mean(axis=0)) < .001))
        correlations = np.corrcoef(flat.T)-np.eye(4)
        self.assertLess(np.abs(correlations).max(), .09)

    def test_seed_reproducibility_and_independent_random_streams(self):
        a = sample_episode(0, SCENE, box_position_std=[.1, .1], box_position_threshold=[.1, .1])
        b = sample_episode(0, SCENE, box_position_std=[0, 0])
        c = sample_episode(0, SCENE, box_position_std=[.1, .1], box_position_threshold=[.1, .1])
        self.assertEqual(a, c)
        self.assertEqual(a['grasp_offsets_xz_m'], b['grasp_offsets_xz_m'])
        self.assertNotEqual(a['grasp_offsets_xz_m'][0], a['grasp_offsets_xz_m'][1])
        self.assertGreater(a['box_sampling_attempts'], 1)

    def test_invalid_geometry_retries_are_bounded(self):
        with self.assertRaisesRegex(ValueError, 'No box samples'):
            sample_episode(1, SCENE, box_position_std=[10, 10], box_position_threshold=[.2, .2], max_attempts=2)
        with self.assertRaisesRegex(ValueError, 'No grasp samples'):
            sample_episode(1, SCENE, grasp_std=[10, 10], grasp_threshold=[.2, .2], max_attempts=2)
        for attempts in (0, 1.5):
            with self.assertRaisesRegex(ValueError, 'max_attempts'):
                sample_episode(1, SCENE, max_attempts=attempts)

    def test_table_and_shell_geometry_is_checked(self):
        geometry = scene_geometry(SCENE)
        self.assertTrue(valid_box_placement([.65, 0, .752], geometry))
        self.assertFalse(valid_box_placement([.59, 0, .752], geometry))
        self.assertFalse(valid_box_placement([.71, 0, .752], geometry))
        self.assertFalse(valid_box_placement([.65, .5, .752], geometry))
        self.assertFalse(valid_box_placement([.65, 0, .76], geometry))
        for seed in range(30):
            sample = sample_episode(seed, SCENE, box_position_std=[.05, .05], box_position_threshold=[.06, .06])
            self.assertTrue(valid_box_placement(sample['box_position_world_m'], geometry, yaw_deg=sample['box_yaw_deg'],
                                                target_position=sample['target_position_world_m']))
            self.assertTrue(np.all(np.abs(sample['box_offset_xy_m']) <= .06))

    def test_export_keeps_sources_and_uses_absolute_assets(self):
        before = hashlib.sha256(SCENE.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            path = write_episode_scene(SCENE, Path(temp)/'episode.xml', [.67, .02, .752])
            root = ET.parse(path).getroot()
            self.assertFalse(root.findall('.//include'))
            box = next(b for b in root.findall('./worldbody/body') if b.get('name') == 'sort_box')
            np.testing.assert_allclose(np.fromstring(box.get('pos'), sep=' '), [.67, .02, .752])
            for e in root.iter():
                if 'file' in e.attrib:
                    self.assertTrue(Path(e.get('file')).is_absolute())
                    self.assertTrue(Path(e.get('file')).is_file())
            with self.assertRaises(FileExistsError):
                write_episode_scene(SCENE, path, [.67, .02, .752])
        self.assertEqual(before, hashlib.sha256(SCENE.read_bytes()).hexdigest())

    def test_evaluation_table_preserves_visual_and_default_collection_scene(self):
        with tempfile.TemporaryDirectory() as temp:
            def table(mesh):
                scene = write_episode_scene(SCENE, Path(temp)/('%s.xml' % mesh),
                                            [.67, .02, .752], mesh_tabletop=mesh)
                return ET.parse(scene)
            original, evaluation = table(False), table(True)
            rendered = evaluation.find(".//geom[@name='sort_table_top_visual']")
            before = original.find(".//geom[@name='sort_table_top']")
            collision = evaluation.find(".//geom[@name='sort_table_top']")
            self.assertEqual(dict(before.attrib, name='sort_table_top_visual', contype='0', conaffinity='0'),
                             rendered.attrib)
            self.assertEqual((collision.get('type'), collision.get('class'), collision.get('pos')),
                             ('mesh', before.get('class'), before.get('pos')))
            self.assertEqual(collision.get('rgba'), '0 0 0 0')
            model = evaluation.find(".//mesh[@name='%s']" % collision.get('mesh'))
            vertices = np.fromstring(model.get('vertex'), sep=' ').reshape(8, 3)
            self.assertEqual(len(np.unique(vertices, axis=0)), 8)
            np.testing.assert_array_equal(np.abs(vertices), np.tile(np.fromstring(before.get('size'), sep=' '), (8, 1)))
            self.assertIsNone(original.find(".//mesh[@name='%s']" % collision.get('mesh')))

    @unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo Python required')
    def test_seed_1054_carton_stays_on_evaluation_table(self):
        import mujoco
        placement = sample_episode(1054, SCENE, box_position_std=(.025, .025, .05),
                                   box_position_threshold=(.05, .05, .15),
                                   target_position_std=(0., 0.), target_position_threshold=(0., 0.))
        with tempfile.TemporaryDirectory() as temp:
            path = write_episode_scene(SCENE, Path(temp)/'episode.xml', placement['box_position_world_m'],
                                       placement['box_yaw_deg'], mesh_tabletop=True)
            exported = ET.parse(path)
        # Isolate the contact pair that launched the carton at t=0.924 s in 3.0.1.
        pair = ET.Element('mujoco')
        pair.append(exported.find('option'))
        pair.append(exported.find('default'))
        assets = ET.SubElement(pair, 'asset')
        assets.append(exported.find(".//mesh[@name='sort_table_top_collision_mesh']"))
        world = ET.SubElement(pair, 'worldbody')
        for body in ('sort_table', 'sort_box'):
            world.append(exported.find("./worldbody/body[@name='%s']" % body))
        for geom in world.iter('geom'):
            geom.attrib.pop('material', None)
        model = mujoco.MjModel.from_xml_string(ET.tostring(pair, encoding='unicode'))
        data = mujoco.MjData(model)
        carton = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sort_box')
        spawn = np.asarray(placement['box_position_world_m'])
        for _ in range(2000):
            mujoco.mj_step(model, data)
            self.assertLess(np.max(np.abs(data.xpos[carton] - spawn)), .005)

    @unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo Python required')
    def test_export_compiles_and_zero_initialized_slides_keep_sampled_spawn(self):
        import mujoco
        with tempfile.TemporaryDirectory() as temp:
            path = write_episode_scene(SCENE, Path(temp)/'episode.xml', [.67, .02, .752], 9., [1.08, -.025, .60])
            model = mujoco.MjModel.from_xml_path(str(path))
            data = mujoco.MjData(model)
            # Same extra-slide initialization as the native simulator.
            for name in ('sort_box_x', 'sort_box_y', 'sort_box_z'):
                joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                data.qpos[model.jnt_qposadr[joint]] = 0.
            mujoco.mj_forward(model, data)
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sort_box')
            np.testing.assert_allclose(data.xpos[body], [.67, .02, .752], atol=1e-12)

            target = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sort_container')
            np.testing.assert_allclose(data.xpos[target], [1.08, -.025, .60])
            np.testing.assert_allclose(data.xquat[body], [np.cos(np.deg2rad(4.5)), 0., 0., np.sin(np.deg2rad(4.5))])
            self.assertAlmostEqual(model.body_mass[body], 1.)
            self.assertFalse(valid_box_placement([.67, 0., .752], scene_geometry(SCENE), yaw_deg=45.))
            self.assertFalse(valid_box_placement([.67, 0., .752], scene_geometry(SCENE),
                                                 target_position=[1.16, 0., .60]))

    @unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo Python required')
    def test_freejoint_keyframe_world_coordinates_follow_spawn_offset(self):
        import mujoco
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp)/'source.xml'
            source.write_text('''<mujoco><worldbody>
              <body name="sort_table" pos=".85 0 0"><geom name="sort_table_top" type="box" pos="0 0 .57" size=".4 .6 .03"/></body>
              <body name="sort_container" pos="1.05 0 .6"><geom type="box" pos="0 0 .01" size=".2 .2 .01"/></body>
              <body name="sort_box" pos=".65 0 .752"><freejoint name="box_free"/><geom name="sort_box_geom" type="box" size=".15 .15 .15" mass=".5"/></body>
              </worldbody><keyframe><key qpos=".65 0 .752 1 0 0 0"/></keyframe></mujoco>''')
            path = write_episode_scene(source, Path(temp)/'episode.xml', [.67, .02, .752])
            model = mujoco.MjModel.from_xml_path(str(path))
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sort_box')
            np.testing.assert_allclose(data.xpos[body], [.67, .02, .752], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
