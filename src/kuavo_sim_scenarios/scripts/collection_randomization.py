"""Episode-local Gaussian placement, without changing the canonical scene.

Position inputs use metres and box yaw inputs use radians about world Z.
Archived fields ending in _deg retain degrees.
Zero-mean grasp offsets use the X/Z tangent plane at each carton side midpoint.
Box placement uses world X/Y and retains the original tabletop spawn height.
"""
import hashlib
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def validate_std_threshold(std, threshold, label, size=2):
    std = np.asarray(std, dtype=float)
    threshold = np.asarray(threshold, dtype=float)
    if std.shape != (size,) or threshold.shape != (size,):
        raise ValueError(f'{label} std and threshold must each have {size} components')
    if not np.all(np.isfinite(std)) or not np.all(np.isfinite(threshold)):
        raise ValueError('%s std and threshold must be finite' % label)
    if np.any(std < 0) or np.any(threshold < 0):
        raise ValueError('%s std and threshold must be non-negative' % label)
    return std, threshold


def _numbers(element, attribute, default):
    value = np.fromstring(element.get(attribute, default), sep=' ')
    if not np.all(np.isfinite(value)):
        raise ValueError('Non-finite scene geometry: %s' % attribute)
    return value


def _expanded_scene(source):
    """Expand includes, remembering each resource's original source directory."""
    origins, resources = {}, {}

    def load(path, stack):
        path = path.resolve()
        if path in stack:
            raise ValueError('Recursive MJCF include: %s' % path)
        data = path.read_bytes()
        resources[str(path)] = hashlib.sha256(data).hexdigest()
        root = ET.fromstring(data)
        for element in root.iter():
            origins[id(element)] = path.parent

        def expand(parent):
            for index, child in reversed(list(enumerate(parent))):
                if child.tag == 'include':
                    included = load(path.parent / child.attrib['file'], stack + [path])
                    parent.remove(child)
                    for offset, nested in enumerate(list(included)):
                        parent.insert(index + offset, nested)
                else:
                    expand(child)
        expand(root)
        return root

    root = load(Path(source), [])
    return root, origins, resources


def _axis_aligned(element):
    # This sampler deliberately supports the current axis-aligned tabletop.
    # Fail loudly if a later scene rotates a body/geom instead of validating
    # it using a wrong axis-aligned extent.
    for name, identity in [('euler', [0, 0, 0]), ('quat', [1, 0, 0, 0]),
                           ('axisangle', [0, 0, 1, 0])]:
        if name in element.attrib and not np.allclose(_numbers(element, name, ''), identity):
            raise ValueError('Randomization geometry requires axis-aligned %s' % element.get('name', element.tag))
    if 'xyaxes' in element.attrib or 'zaxis' in element.attrib:
        raise ValueError('Explicit axes are unsupported in placement bounds')


def scene_geometry(source_scene):
    root, _, resources = _expanded_scene(source_scene)
    bodies = {b.get('name'): b for wb in root.findall('worldbody') for b in wb.findall('body')}
    try:
        box, table, container = (bodies[n] for n in ('sort_box', 'sort_table', 'sort_container'))
        box_geom = next(g for g in box.findall('geom') if g.get('name') == 'sort_box_geom')
        table_geom = next(g for g in table.findall('geom') if g.get('name') == 'sort_table_top')
    except (KeyError, StopIteration) as exc:
        raise ValueError('Expected sort_box, sort_table_top and sort_container geometry') from exc
    for e in (box, table, container, box_geom, table_geom):
        _axis_aligned(e)
    half = _numbers(box_geom, 'size', '')
    table_half = _numbers(table_geom, 'size', '')
    if box_geom.get('type') != 'box' or table_geom.get('type') != 'box' or len(half) != 3 or len(table_half) != 3:
        raise ValueError('Carton and tabletop must be three-dimensional box geoms')
    box_position = _numbers(box, 'pos', '0 0 0')
    table_center = _numbers(table, 'pos', '0 0 0') + _numbers(table_geom, 'pos', '0 0 0')
    container_position = _numbers(container, 'pos', '0 0 0')
    shell_lows, shell_highs = [], []
    for geom in container.findall('geom'):
        _axis_aligned(geom)
        if geom.get('type') != 'box':
            raise ValueError('Container bounds require box geoms')
        center = container_position + _numbers(geom, 'pos', '0 0 0')
        extent = _numbers(geom, 'size', '')
        shell_lows.append(center - extent)
        shell_highs.append(center + extent)
    return dict(box_position=box_position, box_half_size=half, container_position=container_position,
                table_low=table_center-table_half, table_high=table_center+table_half,
                container_low=np.min(shell_lows, axis=0), container_high=np.max(shell_highs, axis=0),
                source_xml_sha256=resources)


def valid_box_placement(position, geometry, margin=.005, *, yaw_deg=0., target_position=None):
    position = np.asarray(position, dtype=float)
    target = np.asarray(geometry['container_position'] if target_position is None else target_position, dtype=float)
    if (position.shape != (3,) or target.shape != (3,) or not np.isfinite(yaw_deg)
            or not np.isfinite(position).all() or not np.isfinite(target).all()):
        return False
    if (not np.isclose(position[2], geometry['box_position'][2], rtol=0., atol=1e-10)
            or not np.isclose(target[2], geometry['container_position'][2], rtol=0., atol=1e-10)):
        return False
    c, s = np.abs([np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))])
    extent = np.array([[c, s], [s, c]]) @ geometry['box_half_size'][:2]
    low, high = position[:2]-extent, position[:2]+extent
    delta = target[:2]-geometry['container_position'][:2]
    shell_low, shell_high = geometry['container_low'][:2]+delta, geometry['container_high'][:2]+delta
    table_low, table_high = geometry['table_low'][:2], geometry['table_high'][:2]
    return bool(np.all(low >= table_low+margin) and np.all(high <= table_high-margin)
                and np.all(shell_low >= table_low-1e-10) and np.all(shell_high <= table_high+1e-10)
                and np.any((high <= shell_low-margin) | (low >= shell_high+margin)))


def box_pose_components(values):
    """Legacy X/Y inputs keep a fixed yaw; new inputs use X(m), Y(m), yaw(rad)."""
    return [*values, 0.] if len(values) == 2 else values


def sample_episode(seed, source_scene, grasp_std=(.015, .015), grasp_threshold=(.030, .030),
                   box_position_std=(0., 0., np.deg2rad(3.)), box_position_threshold=(.030, .030, np.deg2rad(9.)),
                   max_attempts=256,
                   *, target_position_std=(.01, .01), target_position_threshold=(.03, .03)):
    """Sample independent streams; rejected draws never alter the other stream.

    Zero-mean Gaussian draws are clipped per component to +/- threshold first.
    The resulting candidate must additionally fit tabletop/non-overlap bounds
    and the 20mm edge margin for side-midpoint grasp targets; otherwise retry.
    Clipping leaves probability mass at the thresholds, unlike truncation.
    """
    gs, gt = validate_std_threshold(grasp_std, grasp_threshold, 'grasp X/Z')
    bs, bt = validate_std_threshold(box_pose_components(box_position_std), box_pose_components(box_position_threshold),
                                    'box X/Y/yaw', 3)
    # Keep the seeded draw and archived scene quaternion byte-compatible with
    # earlier degree-based runs, including the original 3° and 9° defaults.
    yaw_std_deg = float(bs[2]) / np.deg2rad(1.)
    yaw_threshold_deg = float(bt[2]) / np.deg2rad(1.)
    ts, tt = validate_std_threshold(target_position_std, target_position_threshold, 'target X/Y')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('seed must be a non-negative integer')
    if not isinstance(max_attempts, (int, np.integer)) or max_attempts < 1:
        raise ValueError('max_attempts must be a positive integer')
    geometry = scene_geometry(source_scene)
    grasp_rng, box_rng, target_rng, yaw_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    face_limit = geometry['box_half_size'][[0, 2]]-.020
    for grasp_attempt in range(1, max_attempts+1):
        grasp_raw = grasp_rng.normal(0., gs, size=(2, 2))
        grasp = np.clip(grasp_raw, -gt, gt)
        if np.all(np.abs(grasp) <= face_limit):
            break
    else:
        raise ValueError('No grasp samples inside side-face bounds after %d attempts; check std/threshold' % max_attempts)
    for box_attempt in range(1, max_attempts+1):
        offset_raw = box_rng.normal(0., bs[:2])
        offset = np.clip(offset_raw, -bt[:2], bt[:2])
        yaw_raw = yaw_rng.normal(0., yaw_std_deg)
        yaw = float(np.clip(yaw_raw, -yaw_threshold_deg, yaw_threshold_deg))
        target_raw = target_rng.normal(0., ts)
        target_offset = np.clip(target_raw, -tt, tt)
        target = geometry['container_position'].copy()
        target[:2] += target_offset
        position = geometry['box_position'].copy()
        position[:2] += offset
        if valid_box_placement(position, geometry, yaw_deg=yaw, target_position=target):
            break
    else:
        raise ValueError('No box samples on tabletop and clear of container after %d attempts; check std/threshold' % max_attempts)
    return dict(schema_version=3, seed=int(seed), source_scene=str(Path(source_scene).resolve()),
                source_xml_sha256=geometry['source_xml_sha256'],
                params=dict(grasp_std_xz_m=gs.tolist(), grasp_threshold_xz_m=gt.tolist(),
                            box_position_std_xy_m=bs[:2].tolist(), box_position_threshold_xy_m=bt[:2].tolist(),
                            box_yaw_std_deg=yaw_std_deg, box_yaw_threshold_deg=yaw_threshold_deg,
                            target_position_std_xy_m=ts.tolist(), target_position_threshold_xy_m=tt.tolist()),
                distribution='independent zero-mean Gaussians, clipped to +/- thresholds, then rejection-filtered by geometry',
                grasp_raw_offsets_xz_m=grasp_raw.tolist(), grasp_clipped=(grasp != grasp_raw).tolist(),
                grasp_offsets_xz_m=grasp.tolist(), grasp_sampling_attempts=grasp_attempt,
                grasp_side_midpoints_box_local_m=[[0., float(geometry['box_half_size'][1]), 0.],
                                                  [0., -float(geometry['box_half_size'][1]), 0.]],
                box_position_original_world_m=geometry['box_position'].tolist(),
                box_raw_offset_xy_m=offset_raw.tolist(), box_clipped=(offset != offset_raw).tolist(),
                box_offset_xy_m=offset.tolist(), box_position_world_m=position.tolist(),
                box_yaw_deg=yaw, box_raw_yaw_deg=float(yaw_raw),
                target_position_original_world_m=geometry['container_position'].tolist(),
                target_raw_offset_xy_m=target_raw.tolist(), target_offset_xy_m=target_offset.tolist(),
                target_position_world_m=target.tolist(), box_sampling_attempts=box_attempt, box_z_randomized=False)


def _use_mesh_tabletop_contact(root):
    """Keep the rendered box and use its eight corners for a finite collision hull.

    MuJoCo 3.0.1's box-box detector can report deeply penetrating contacts for
    a yawed carton resting flat on the tabletop. Box-mesh uses a different
    narrow-phase detector. Both shapes share the original frame and dimensions.
    """
    table = root.find("./worldbody/body[@name='sort_table']")
    visual = table.find("geom[@name='sort_table_top']")
    half_size = _numbers(visual, 'size', '')
    vertices = product(*[(-half, half) for half in half_size])
    asset = root.find('asset')
    if asset is None:
        asset = ET.SubElement(root, 'asset')
    mesh_name = 'sort_table_top_collision_mesh'
    ET.SubElement(asset, 'mesh', name=mesh_name,
                  vertex=' '.join('%.17g' % value for corner in vertices for value in corner))

    # Keep the original material, renderer primitive, and inertia on the visual
    # geom. Contact reports still identify the colliding geom as sort_table_top.
    collision = ET.SubElement(table, 'geom', dict(visual.attrib))
    collision.attrib.pop('size')
    collision.attrib.pop('material', None)
    collision.attrib.pop('mass', None)
    collision.attrib.update(type='mesh', mesh=mesh_name, group='3', rgba='0 0 0 0', density='0')
    visual.attrib.update(name='sort_table_top_visual', contype='0', conaffinity='0')


def write_episode_scene(source_scene, destination, box_position_world_m, box_yaw_deg=0.,
                        target_position_world_m=None, *, mesh_tabletop=False):
    """Write a standalone per-episode scene with absolute original asset paths.

    The current model uses slides+ball: body pos is its fixed spawn origin,
    zero slide qpos is retained in keyframes. A future freejoint carton instead
    needs its keyframe world position translated by the same spawn offset.
    """
    source_scene, destination = Path(source_scene).resolve(), Path(destination).resolve()
    if destination == source_scene:
        raise ValueError('Episode scene destination must differ from the source scene')
    if destination.exists():
        raise FileExistsError('Episode scene already exists: %s' % destination)
    geometry = scene_geometry(source_scene)
    position = np.asarray(box_position_world_m, dtype=float)
    target = geometry['container_position'] if target_position_world_m is None else np.asarray(target_position_world_m)
    if not valid_box_placement(position, geometry, yaw_deg=box_yaw_deg, target_position=target):
        raise ValueError('Box or target outside valid tabletop/non-overlap bounds or changed spawn Z')
    root, origins, _ = _expanded_scene(source_scene)
    compiler_dirs = {'meshdir': source_scene.parent, 'texturedir': source_scene.parent}
    for compiler in root.findall('compiler'):
        for name in compiler_dirs:
            value = compiler.get(name, compiler.get('assetdir'))
            if value is not None:
                compiler_dirs[name] = (origins[id(compiler)] / value).resolve()
                compiler.set(name, str(compiler_dirs[name]))
        compiler.attrib.pop('assetdir', None)
        # Absolute resource paths must not be stripped on compilation.
        compiler.set('strippath', 'false')
    for element in root.iter():
        if 'file' not in element.attrib:
            continue
        path = Path(element.get('file'))
        if not path.is_absolute():
            if element.tag in ('mesh', 'skin'):
                base = compiler_dirs['meshdir']
            elif element.tag in ('texture', 'hfield'):
                base = compiler_dirs['texturedir']
            else:
                base = origins[id(element)]
            path = base / path
        if not path.exists():
            raise FileNotFoundError('Referenced MJCF resource does not exist: %s' % path)
        element.set('file', str(path.resolve()))
    box = next(b for wb in root.findall('worldbody') for b in wb.findall('body') if b.get('name') == 'sort_box')
    box.set('pos', ' '.join('%.17g' % x for x in position))
    half_yaw = np.deg2rad(box_yaw_deg)*.5
    yaw_quat = np.array([np.cos(half_yaw), 0., 0., np.sin(half_yaw)])
    for attribute in ('euler', 'axisangle', 'xyaxes', 'zaxis'):
        box.attrib.pop(attribute, None)
    box.set('quat', ' '.join('%.17g' % x for x in yaw_quat))
    container = root.find("./worldbody/body[@name='sort_container']")
    container.set('pos', ' '.join('%.17g' % x for x in target))
    free = box.find('freejoint')
    if free is None:
        free = next((j for j in box.findall('joint') if j.get('type') == 'free'), None)
    keys = root.findall('./keyframe/key')
    if free is not None and any(k.get('qpos') for k in keys):
        import mujoco
        model = mujoco.MjModel.from_xml_path(str(source_scene))
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'sort_box')
        joint_id = int(model.body_jntadr[body_id])
        address = int(model.jnt_qposadr[joint_id])
        delta = position-geometry['box_position']
        for key in keys:
            if key.get('qpos'):
                q = _numbers(key, 'qpos', '')
                if len(q) != model.nq:
                    raise ValueError('Keyframe qpos length does not match model')
                q[address:address+3] += delta
                quat = q[address+3:address+7].copy()
                mujoco.mju_mulQuat(q[address+3:address+7], yaw_quat, quat)
                key.set('qpos', ' '.join('%.17g' % x for x in q))
    if mesh_tabletop:
        _use_mesh_tabletop_contact(root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(str(destination), encoding='utf-8', xml_declaration=True)
    return destination
