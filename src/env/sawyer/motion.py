"""Bounded Cartesian references for Robosuite's joint position controller."""

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from env.sawyer.assembly_geometry import Pose


class MotionError(RuntimeError):
    """A requested movement cannot be executed safely."""


def limited(vector, limit):
    length = np.linalg.norm(vector)
    if length > limit:
        return vector * (limit / length)
    return vector


def progress(time, travel, ramp):
    """Distance fraction with smooth acceleration and braking ramps."""

    # Integral of the cubic velocity ramp 3u² - 2u³, then constant speed.
    def distance(t):
        u = np.clip(t / ramp, 0, 1)
        return ramp * u**3 * (1 - u / 2) + np.maximum(t - ramp, 0)

    return (distance(time) - distance(time - travel)) / travel


def blended_path(free, above, low, up, speed, config, dt):
    """Join free motion to a vertical stroke with overlapping speed ramps."""
    distance = (above.pos - low.pos) @ up
    if min(distance, speed, config.ramp_time) <= 0:
        raise ValueError("Expected positive stroke, speed and ramp time")
    ramp = min(config.ramp_time, distance / speed)
    # Half a ramp of vertical travel occurs before lateral motion ends.
    corner = above.pos + up * (0.5 * speed * ramp)
    turn = Rotation.from_matrix(low.rot @ free.rot.T).as_rotvec()
    incoming = max(
        np.linalg.norm(corner - free.pos) / config.free_speed,
        np.linalg.norm(turn) / config.rotation_speed,
        ramp,
    )
    vertical = distance / speed + ramp / 2
    duration = incoming + vertical + ramp
    times = np.linspace(0, duration, int(np.ceil(duration / dt)) + 1)
    first = progress(times, incoming, ramp)
    second = progress(times - incoming, vertical, ramp)
    positions = (
        free.pos
        + np.outer(first, corner - free.pos)
        + np.outer(second, low.pos - corner)
    )
    turns = Rotation.from_rotvec(np.outer(first, turn))
    rotations = turns.as_matrix() @ free.rot
    return positions, rotations, vertical / duration


def carry_path(start, hover, up, clear_height, config, dt):
    """Lift the hole, turn during transport and blend into vertical descent."""
    ramp = config.ramp_time
    speed = config.free_speed
    descent = config.alignment_speed
    # Leave room both for servo lag and the turn onto the transport stroke.
    lead = speed * max(ramp / 2, 2 * dt)
    rise = clear_height - start.pos @ up + lead + speed * ramp / 2
    drop = clear_height - hover.pos @ up + descent * ramp / 2
    across = hover.pos + drop * up - (start.pos + rise * up)
    turn = Rotation.from_matrix(hover.rot @ start.rot.T).as_rotvec()

    lift_time = max(rise / speed, ramp)
    travel_time = max(
        np.linalg.norm(across) / speed,
        np.linalg.norm(turn) / config.rotation_speed,
        ramp,
    )
    lower_time = max(drop / descent, ramp)
    duration = lift_time + travel_time + lower_time + ramp
    times = np.linspace(0, duration, int(np.ceil(duration / dt)) + 1)
    lift = progress(times, lift_time, ramp)
    travel = progress(times - lift_time, travel_time, ramp)
    lower = progress(times - lift_time - travel_time, lower_time, ramp)
    positions = (
        start.pos
        + np.outer(lift * rise - lower * drop, up)
        + np.outer(travel, across)
    )
    turns = Rotation.from_rotvec(np.outer(travel, turn))
    rotations = turns.as_matrix() @ start.rot
    return positions, rotations, lift_time / duration, lower_time / duration


def damped_inverse(jac, delta):
    system = jac @ jac.T + 0.01**2 * np.eye(6)
    return jac.T @ np.linalg.solve(system, delta)


def pose_error(start, goal):
    rotation = Rotation.from_matrix(goal.rot @ start.rot.T)
    return goal.pos - start.pos, rotation.as_rotvec()


def limit_joint_steps(joints, limit):
    """Stretch the whole motion when any joint exceeds its step limit."""
    if limit <= 0:
        raise ValueError("Expected a positive joint speed")
    samples = len(joints) - 1
    peak = np.max(abs(np.diff(joints, axis=0)))
    if peak <= limit:
        return joints

    curve = CubicSpline(np.arange(samples + 1), joints, bc_type="clamped")
    steps = samples
    while peak > limit:
        steps = max(steps + 1, int(np.ceil(steps * peak / limit)))
        joints = curve(np.linspace(0, samples, steps + 1))
        peak = np.max(abs(np.diff(joints, axis=0)))
    return joints


class SawyerArm:
    def __init__(self, env, workspace, config):
        self.scene = workspace
        self.config = config
        self.dt = env.control_timestep
        self.model = workspace.model
        self.preview = mujoco.MjData(self.model)
        self.jacobian = np.empty((6, self.model.nv))
        robot = env.robots[0]
        joints = robot.arm_joint_indexes
        self.qpos = self.model.jnt_qposadr[joints]
        self.dofs = self.model.jnt_dofadr[joints]
        self.lower, self.upper = self.model.jnt_range[joints].T
        self.neutral = robot.init_qpos.copy()
        self.reference = self.neutral.copy()
        self.home = workspace.grip

    @property
    def positions(self):
        return self.scene.data.qpos[self.qpos]

    @property
    def speed(self):
        return np.max(abs(self.scene.data.qvel[self.dofs]))

    def check_limits(self, joints):
        margin = self.config.joint_margin
        if np.any(joints < self.lower + margin) or np.any(
            joints > self.upper - margin
        ):
            raise MotionError("joint limit margin reached")

    def _evaluate(self, joints, carrying, *, planning=False):
        self.check_limits(joints)
        preview = self.preview
        preview.qpos[:] = self.scene.data.qpos
        preview.qpos[self.qpos] = joints
        mujoco.mj_fwdPosition(self.model, preview)
        collision = self.scene.collision(preview, carrying=carrying)
        if collision:
            raise MotionError(f"predicted collision between {collision}")

        site = self.scene.grip_site
        jac = self.jacobian
        mujoco.mj_jacSite(self.model, preview, jac[:3], jac[3:], site)
        active = jac[:, self.dofs]
        sigma = np.linalg.svd(active, compute_uv=False)[-1]
        # Allow for tracking error and different speeds during execution.
        threshold = self.config.min_singular_value
        if sigma < (1.5 * threshold if planning else threshold):
            raise MotionError("near a wrist or arm singularity")
        return Pose.read(preview.site(site)), active

    def _increment(self, start, jac, goal, speed, ramp):
        delta, rotation = pose_error(start, goal)
        translation = limited(6 * delta, speed * ramp)
        angular = limited(6 * rotation, self.config.rotation_speed * ramp)
        twist = np.concatenate((translation, angular))

        # Damped least squares, with a common scale to preserve direction.
        velocity = damped_inverse(jac, twist)
        scale = max(1, np.max(abs(velocity)) / self.config.joint_speed)
        return self.dt * velocity / scale

    def solve_waypoints(self, waypoints, *, carrying=False, start=None):
        """Return the last joint solution without changing the simulator."""
        joints = (self.reference if start is None else start).copy()
        for goal in waypoints:
            for _ in range(int(self.config.stage_timeout / self.dt)):
                pose, jac = self._evaluate(joints, carrying, planning=True)
                if (
                    np.linalg.norm(goal.pos - pose.pos) < 0.0003
                    and pose.angle_to(goal) < 0.003
                ):
                    break
                joints += self._increment(
                    pose, jac, goal, self.config.free_speed, 1
                )
            else:
                raise MotionError("cannot reach waypoint within stage timeout")
        return joints

    def reachable(self, waypoints, *, carrying=False, start=None):
        try:
            self.solve_waypoints(waypoints, carrying=carrying, start=start)
        except MotionError:
            return False
        return True

    def track(self, target, speed, elapsed, carrying):
        pose, jac = self._evaluate(self.reference, carrying)
        ramp = min(1, (elapsed + self.dt) / self.config.ramp_time)
        increment = self._increment(pose, jac, target, speed, ramp)
        self.set_reference(self.reference + increment, carrying)

    def set_reference(self, joints, carrying=False):
        self._evaluate(joints, carrying)
        self.reference = joints

    def _solve_path(
        self, positions, rotations, *, carrying=False, home_weights=None
    ):
        """Use each IK solution as the starting point for the next sample."""
        joints = np.empty((len(positions), len(self.reference)))
        joints[0] = self.reference
        pose, jac = self._evaluate(joints[0], carrying, planning=True)
        for i in range(1, len(joints)):
            joints[i] = joints[i - 1]
            goal = Pose(positions[i], rotations[i])
            # One predictor step and one correction for the nonlinear arm.
            for iteration in range(2):
                delta = np.concatenate(pose_error(pose, goal))
                if home_weights is not None and iteration == 0:
                    # Use the redundant joint motion to converge to neutral
                    # while the Cartesian correction keeps the tool on path.
                    bias = home_weights[i] * (self.neutral - joints[i])
                    joints[i] += bias
                    delta -= jac @ bias
                joints[i] += damped_inverse(jac, delta)
                pose, jac = self._evaluate(joints[i], carrying, planning=True)
            if (
                np.linalg.norm(goal.pos - pose.pos)
                > self.config.motion_tolerance
                or pose.angle_to(goal) > self.config.angle_tolerance
            ):
                raise MotionError("cannot track the blended path")
        return joints

    def plan_blend(self, above, low, *, returning=False):
        """Preview the complete approach, or reverse the curve to go home."""
        cfg = self.config
        speed = cfg.free_speed if returning else cfg.approach_speed
        free = self.home if returning else self.scene.grip
        positions, rotations, vertical_fraction = blended_path(
            free, above, low, self.scene.up, speed, cfg, self.dt
        )
        weights = None
        if returning:
            positions, rotations = positions[::-1], rotations[::-1]
            # Ease the posture change in after the vertical withdrawal.
            t = np.linspace(0, 1, len(positions))
            u = np.maximum(t - vertical_fraction, 0) / (1 - vertical_fraction)
            remaining = (1 - u) ** 2 * (1 + 2 * u)
            weights = np.r_[0, 1 - remaining[1:] / remaining[:-1]]

        joints = self._solve_path(positions, rotations, home_weights=weights)
        if returning:
            if np.max(abs(joints[-1] - self.neutral)) > cfg.home_tolerance:
                raise MotionError("return path misses neutral configuration")
            joints[-1] = self.neutral

        path = limit_joint_steps(joints, cfg.joint_speed * self.dt)[1:]
        vertical_steps = int(len(path) * vertical_fraction)
        return path, vertical_steps

    def plan_carry(self, hover, clear_height, grasp):
        """Preview the loaded arm using the grasp measured at closure."""
        positions, rotations, lift, lower = carry_path(
            self.scene.hole,
            hover,
            self.scene.up,
            clear_height,
            self.config,
            self.dt,
        )
        joints = self._solve_path(
            positions + rotations @ grasp.pos,
            rotations @ grasp.rot,
            carrying=True,
        )
        path = limit_joint_steps(joints, self.config.joint_speed * self.dt)[1:]
        return path, int(len(path) * lift), int(len(path) * lower)

    def carry(self, joints, correction):
        """Apply the measured change in grasp to the nominal tool pose."""
        tool, jac = self._evaluate(joints, carrying=True)
        delta = np.concatenate(pose_error(tool, tool.compose(correction)))
        command = joints + damped_inverse(jac, delta)
        step = command - self.reference
        limit = self.config.joint_speed * self.dt
        scale = max(1, np.max(abs(step)) / limit)
        self.set_reference(self.reference + step / scale, carrying=True)

    def plan_return(self, grip, height):
        """Allow for servo lag before the first sideways reference."""
        up = self.scene.up
        lead = self.config.free_speed * max(
            self.config.ramp_time / 2, 2 * self.dt
        )
        lifted = grip.shifted(up * (height + lead - grip.pos @ up))
        return self.plan_blend(lifted, grip, returning=True)
