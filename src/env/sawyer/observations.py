"""Read world-frame measurements at the controller's two reference sites."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from env.sawyer.cameras import CAMERAS, SIZE, workspace_rgb


def pose(frame):
    rotation = Rotation.from_matrix(frame.xmat.reshape(3, 3))
    return np.concatenate((frame.xpos, rotation.as_quat()))


def site_state(scene, site):
    velocity = np.empty(6)
    mujoco.mj_objectVelocity(
        scene.model,
        scene.data,
        mujoco.mjtObj.mjOBJ_SITE,
        site.id,
        velocity,
        0,
    )
    return np.concatenate((pose(site), velocity[3:], velocity[:3]))


def observation(env, scene, images):
    joints = env.robots[0].arm_joint_indexes
    positions = scene.model.jnt_qposadr[joints]
    velocities = scene.model.jnt_dofadr[joints]
    data = scene.data
    state = np.concatenate(
        (
            data.qpos[positions],
            data.qvel[velocities],
            site_state(scene, data.site(scene.grip_site)),
            [scene.gap],
            site_state(scene, scene.center),
        )
    )
    error = scene.alignment()
    contact = scene.contacts()
    valid = bool(np.isfinite(error.clearance))
    extras = np.array(
        [
            error.lateral,
            error.yaw,
            error.tilt,
            error.clearance if valid else 0.0,
            error.depth,
            contact.left,
            contact.right,
            contact.peg,
            contact.table,
            contact.touching,
        ]
    )
    sample = {
        "state.npy": state,
        "extras.npy": extras,
        "json": {"time_s": data.time, "clearance_valid": valid},
    }
    if images:
        frames = workspace_rgb(env.sim)
        sample["upper.png"] = frames["workspace_upper"]
        sample["lower.png"] = frames["workspace_lower"]
    return sample


def calibration(scene, name):
    camera = scene.data.camera(name)
    fovy = scene.model.cam_fovy[camera.id]
    focal = SIZE / (2 * np.tan(np.deg2rad(fovy) / 2))
    center = (SIZE - 1) / 2
    # MuJoCo cameras look down -Z with +Y up. OpenCV uses +Z and -Y.
    transform = np.eye(4)
    rotation = np.diag([1, -1, -1]) @ camera.xmat.reshape(3, 3).T
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation @ camera.xpos
    return {
        "intrinsics": [[focal, 0, center], [0, focal, center], [0, 0, 1]],
        "world_to_camera": transform.tolist(),
        "resolution": [SIZE, SIZE],
        "fovy_degrees": fovy,
    }


def scene_info(env, scene):
    obstacle = scene._collision_geom(env.peg2_body_id)
    radius, half_height = scene.model.geom_size[obstacle, :2]
    return {
        "square_peg_pose": pose(scene.data.geom(scene.peg_id)).tolist(),
        "round_peg_pose": pose(scene.data.geom(obstacle)).tolist(),
        "square_peg_size": (2 * scene.peg_size).tolist(),
        "round_peg_radius": radius,
        "round_peg_height": 2 * half_height,
        "nut_opening_size": (2 * scene.opening).tolist(),
        "nut_height": 2 * scene.half_height,
        "table_position": scene.data.geom(scene.table).xpos.tolist(),
        "table_size": (2 * scene.model.geom_size[scene.table]).tolist(),
        "cameras": {name: calibration(scene, name) for name, *_ in CAMERAS},
    }
