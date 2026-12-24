"""Feedback-driven square nut assembly with Sawyer and the Rethink gripper."""

import logging
from dataclasses import dataclass

import numpy as np

from env.sawyer.assembly_geometry import (
    Alignment,
    Pose,
    Workspace,
    square_orientations,
)
from env.sawyer.motion import MotionError, SawyerArm

OPEN = -1.0
CLOSE = 1.0
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class AssemblyConfig:
    """Use meters, radians, seconds and newtons throughout."""

    free_speed: float = 0.18
    approach_speed: float = 0.045
    alignment_speed: float = 0.055
    insertion_speed: float = 0.12
    rotation_speed: float = 1.3
    joint_speed: float = 1.3
    ramp_time: float = 0.24
    clearance: float = 0.05
    pregrasp_gap: float = 0.065
    hover_gap: float = 0.012
    retract_distance: float = 0.012
    joint_margin: float = 0.06
    min_singular_value: float = 0.035
    motion_tolerance: float = 0.0006
    angle_tolerance: float = 0.008
    lateral_tolerance: float = 0.002
    rotation_tolerance: float = 0.04
    seat_tolerance: float = 0.0006
    home_tolerance: float = 0.004
    slip_tolerance: float = 0.006
    min_grip_force: float = 1.0
    max_peg_force: float = 2.0
    stable_samples: int = 4
    stage_timeout: float = 10.0
    grip_timeout: float = 1.5
    stall_timeout: float = 0.6
    max_retries: int = 2
    retract_speed: float = 0.025


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    task_success: bool
    state: str
    reason: str
    steps: int
    grasp_retries: int
    insertion_retries: int
    peak_peg_force: float
    alignment: Alignment
    home_error: float


class Assembly:
    def __init__(self, env, config):
        self.env = env
        self.config = config
        self.scene = Workspace(env)
        self.arm = SawyerArm(env, self.scene, config)
        self.clear_height = (
            self.scene.obstacle_height
            + self.scene.half_height
            + config.clearance
        )
        self.contacts = self.scene.contacts()
        self.jaw_command = OPEN
        self.grasp = None
        self.grasp_retries = 0
        self.insertion_retries = 0
        self.peak_force = 0.0
        self._actions = self._plan()

    def enter(self, state):
        self.state = state
        self.start_time = self.scene.data.time
        LOG.info("%6.2f s  %s", self.start_time, state)

    @property
    def elapsed(self):
        return self.scene.data.time - self.start_time

    @property
    def home_error(self):
        return np.max(abs(self.arm.positions - self.arm.neutral))

    @property
    def open(self):
        return self.scene.gap > 2 * self.scene.handle_size[1] + 0.018

    @property
    def pinched(self):
        return (
            min(self.contacts.left, self.contacts.right)
            >= self.config.min_grip_force
        )

    def check_grasp(self):
        current = self.scene.grip.relative_to(self.scene.hole)
        if not self.pinched:
            raise MotionError("lost bilateral contact with the handle")
        if (
            np.linalg.norm(current.pos - self.grasp.pos)
            > self.config.slip_tolerance
            or current.angle_to(self.grasp) > 0.08
        ):
            raise MotionError("nut slipped in the gripper")

    def act(self) -> np.ndarray | None:
        """Read live workspace feedback and return one command or None."""
        return next(self._actions, None)

    def command(self):
        if self.env.done:
            raise MotionError("episode horizon reached")
        if self.elapsed >= self.config.stage_timeout:
            raise MotionError("stage timed out")
        yield np.append(self.arm.reference, self.jaw_command)
        self.check_feedback()

    def check_feedback(self):
        self.arm.check_limits(self.arm.positions)
        collision = self.scene.collision(self.scene.data)
        if collision:
            raise MotionError(f"unexpected contact between {collision}")
        self.contacts = self.scene.contacts()
        self.peak_force = max(self.peak_force, self.contacts.peg)
        if self.grasp is not None:
            self.check_grasp()

    def track(self, target, speed):
        self.arm.track(target, speed, self.elapsed, self.grasp is not None)
        yield from self.command()

    def follow(self, joints):
        self.arm.set_reference(joints)
        yield from self.command()

    def tool_target(self, hole_target):
        # Re-measure the grasp transform to compensate for small changes
        # under load. check_grasp bounds drift from the initial transform.
        tool_in_hole = self.scene.grip.relative_to(self.scene.hole)
        return hole_target.compose(tool_in_hole)

    def reached(self, actual, target):
        return (
            np.linalg.norm(actual.pos - target.pos)
            < self.config.motion_tolerance
            and actual.angle_to(target) < self.config.angle_tolerance
            and self.arm.speed < 0.04
        )

    def move(self, state, target, speed, *, move_hole=False):
        self.enter(state)
        while True:
            actual = self.scene.hole if move_hole else self.scene.grip
            if self.reached(actual, target):
                return
            tool = self.tool_target(target) if move_hole else target
            yield from self.track(tool, speed)

    def wait_for_open(self, state):
        self.enter(state)
        self.jaw_command = OPEN
        self.grasp = None
        stable = 0
        while stable < self.config.stable_samples:
            yield from self.command()
            ready = (
                self.open
                and not self.contacts.touching
                and self.contacts.table
                and self.scene.settled
            )
            stable = stable + 1 if ready else 0

    def plan_grasp(self):
        self.enter("plan grasp")
        scene = self.scene
        for grasp in scene.grasp_poses():
            above = scene.pregrasp(grasp, self.config.pregrasp_gap)
            lift = self.clear_height - scene.hole.pos @ scene.up
            lifted = grasp.shifted(scene.up * lift)
            try:
                path, _ = self.arm.plan_blend(above, grasp)
            except MotionError as error:
                LOG.debug("Rejected approach: %s", error)
                continue
            if self.arm.reachable([lifted], start=path[-1]):
                LOG.info("grasp at %s m", grasp.pos.round(4))
                return above, grasp, lifted, path
        raise MotionError("no safe handle approach found")

    def approach(self, above, grasp, path):
        """Pass the pregrasp height in motion and settle only at the handle."""
        self.enter("pregrasp")
        for joints in path:
            yield from self.follow(joints)
            height = (self.scene.grip.pos - above.pos) @ self.scene.up
            if self.state == "pregrasp" and height <= 0:
                self.enter("lower to handle")
        while not self.reached(self.scene.grip, grasp):
            yield from self.track(grasp, self.config.approach_speed)

    def close(self):
        self.enter("close and verify")
        self.jaw_command = CLOSE
        stable = 0
        while self.elapsed < self.config.grip_timeout:
            yield from self.command()
            if self.pinched and self.scene.settled:
                stable += 1
                if stable >= self.config.stable_samples:
                    self.grasp = self.scene.grip.relative_to(self.scene.hole)
                    LOG.info(
                        "handle forces %.2f N left, %.2f N right",
                        self.contacts.left,
                        self.contacts.right,
                    )
                    return True
            else:
                stable = 0
        return False

    def pick_up(self):
        cfg = self.config
        while True:
            above, grasp, _, path = self.plan_grasp()
            yield from self.approach(above, grasp, path)
            handle = self.scene.handle.xpos - self.scene.grip.pos
            offset = abs(handle @ self.scene.grip.rot[:, 0])
            if offset + self.scene.handle_size[1] >= self.scene.gap / 2:
                raise MotionError("handle outside the open jaws")
            if (yield from self.close()):
                break
            yield from self.wait_for_open("reopen")
            yield from self.move("back off", above, cfg.approach_speed)
            if self.grasp_retries >= cfg.max_retries:
                raise MotionError("could not establish a stable grasp")
            self.grasp_retries += 1

    def carry_to_hover(self, hover, path, lift_steps, lower_steps):
        """Use the two corner crossings as progress markers while moving."""
        self.enter("vertical lift")
        scene = self.scene
        for i, joints in enumerate(path):
            if i == lift_steps:
                # Keep the vertical target if the load trails the arm.
                while (
                    self.contacts.table
                    or scene.hole.pos @ scene.up < self.clear_height
                ):
                    yield from self.command()
                self.enter("transfer")
            if i == len(path) - lower_steps:
                self.enter("align")
            # Replace the planned grasp offset with the one under load.
            current = scene.grip.relative_to(scene.hole)
            self.arm.carry(joints, current.relative_to(self.grasp))
            yield from self.command()

        while not self.reached(scene.hole, hover):
            yield from self.track(
                self.tool_target(hover), self.config.alignment_speed
            )

    def transfer(self):
        self.enter("plan transfer")
        scene = self.scene
        for seat, hover in insertion_targets(scene, self.config):
            try:
                path, lift_steps, lower_steps = self.arm.plan_carry(
                    hover, self.clear_height, self.grasp
                )
            except MotionError as error:
                LOG.debug("Rejected transfer: %s", error)
                continue
            if self.arm.reachable(
                [self.tool_target(seat)], carrying=True, start=path[-1]
            ):
                yield from self.carry_to_hover(
                    hover, path, lift_steps, lower_steps
                )
                return seat
        raise MotionError("no safe square orientation for insertion")

    def aligned(self, error):
        return (
            error.lateral <= self.config.lateral_tolerance
            and max(error.yaw, error.tilt) <= self.config.rotation_tolerance
            and error.clearance > 0
        )

    def lower(self, seat):
        self.enter("insert")
        cfg = self.config
        scene = self.scene
        depth = scene.alignment().depth
        last_progress = self.elapsed
        # Slow settling near contact still counts as forward progress.
        progress = min(cfg.seat_tolerance, cfg.insertion_speed * self.arm.dt)
        # Approach table contact with a sub-millimeter compliance allowance.
        target = seat.shifted(-scene.axis * 0.0002)
        while True:
            error = scene.alignment()
            if not self.aligned(error):
                return "alignment lost"
            if self.contacts.peg > cfg.max_peg_force:
                return "excessive peg contact force"
            remaining = scene.seat_depth - error.depth
            if self.contacts.table and abs(remaining) < cfg.seat_tolerance:
                LOG.info(
                    "depth %.2f mm, peak peg force %.2f N",
                    1000 * error.depth,
                    self.peak_force,
                )
                return None
            if error.depth > depth + progress:
                last_progress = self.elapsed
                depth = error.depth
            if self.elapsed - last_progress > cfg.stall_timeout:
                return "insertion stalled"
            yield from self.track(
                self.tool_target(target), cfg.insertion_speed
            )

    def insert(self, seat):
        scene = self.scene
        cfg = self.config
        while True:
            error = scene.alignment()
            LOG.info(
                "offset %.2f mm, yaw %.2f deg, tilt %.2f deg, gap %.2f mm",
                1000 * error.lateral,
                np.degrees(error.yaw),
                np.degrees(error.tilt),
                1000 * error.clearance,
            )
            if self.aligned(error):
                obstruction = yield from self.lower(seat)
            else:
                obstruction = "pre-insertion alignment failed"
            if obstruction is None:
                return

            LOG.warning("%s, retracting", obstruction)
            self.arm.reference = self.arm.positions
            raised = scene.hole.shifted(scene.axis * cfg.retract_distance)
            yield from self.move(
                "retract", raised, cfg.retract_speed, move_hole=True
            )
            if self.insertion_retries >= cfg.max_retries:
                raise MotionError(obstruction)
            self.insertion_retries += 1
            height = (raised.pos - seat.pos) @ scene.axis
            hover = seat.shifted(scene.axis * height)
            yield from self.move(
                "align", hover, cfg.alignment_speed, move_hole=True
            )

    def verify_seat(self):
        error = self.scene.alignment()
        if not (
            self.aligned(error)
            and abs(error.depth - self.scene.seat_depth)
            < self.config.seat_tolerance
            and error.depth > 2 * self.scene.half_height
            and self.contacts.table
            and not self.contacts.touching
            and self.open
            and self.scene.settled
        ):
            raise MotionError("nut is not seated independently on the table")

    def withdraw(self):
        self.arm.reference = self.arm.positions
        yield from self.wait_for_open("release")
        self.verify_seat()
        grip = self.scene.grip
        up = self.scene.up
        self.enter("withdraw vertically")
        height = self.clear_height + self.scene.tip_reach
        path, vertical_steps = self.arm.plan_return(grip, height)
        for joints in path[:vertical_steps]:
            yield from self.follow(joints)
        while self.scene.grip.pos @ up < height:
            yield from self.command()

        self.enter("clear peg")
        away = self.arm.home.pos - grip.pos
        away -= up * (away @ up)
        for joints in path[vertical_steps:]:
            yield from self.follow(joints)
            position = self.scene.grip.pos
            if self.state == "clear peg" and (
                (position - grip.pos) @ away >= (away @ away) / 2
            ):
                self.enter("return to neutral")
        while (
            self.home_error > self.config.home_tolerance
            or self.arm.speed > 0.02
        ):
            yield from self.command()

    def _plan(self):
        """Pause each stage at every command until the collector steps."""
        yield from self.wait_for_open("initialize")
        if self.home_error > self.config.home_tolerance:
            raise MotionError("arm did not reset to neutral")
        LOG.info(
            "hole %s m, handle %s m, peg top %s m",
            self.scene.hole.pos.round(4),
            self.scene.handle.xpos.round(4),
            self.scene.top.round(4),
        )
        yield from self.pick_up()
        seat = yield from self.transfer()
        yield from self.insert(seat)
        yield from self.withdraw()
        self.enter("verify")
        self.verify_seat()
        if not self.env._check_success():
            raise MotionError("Robosuite task check failed")
        self.enter("complete")

    def result(self, reason=""):
        return EpisodeResult(
            self.state == "complete",
            bool(self.env._check_success()),
            self.state,
            reason,
            self.env.timestep,
            self.grasp_retries,
            self.insertion_retries,
            self.peak_force,
            self.scene.alignment(),
            self.home_error,
        )


def insertion_targets(scene, config):
    """Use square symmetry to keep the seated handle on the table."""
    for rotation in square_orientations(scene.peg, scene.hole):
        seat = Pose(scene.seat, rotation)
        if scene.fits_table(seat):
            hover = seat.shifted(
                scene.axis * (scene.seat_depth + config.hover_gap)
            )
            yield seat, hover


def reachable_layout(env, scene):
    """Screen a reset on a coarse copy of the autonomous motion plan."""
    config = AssemblyConfig()
    target = next(insertion_targets(scene, config), None)
    if target is None:
        return False
    seat, hover = target
    arm = SawyerArm(env, scene, config)
    arm.dt = 0.12
    grasp = next(scene.grasp_poses())
    above = scene.pregrasp(grasp, config.pregrasp_gap)
    clear = scene.obstacle_height + scene.half_height + config.clearance
    try:
        path, _ = arm.plan_blend(above, grasp)
        arm.reference = path[-1]
        offset = grasp.relative_to(scene.hole)
        path, _, _ = arm.plan_carry(hover, clear, offset)
        release = seat.compose(offset)
        arm.reference = arm.solve_waypoints(
            [release], carrying=True, start=path[-1]
        )
        arm.plan_return(release, clear + scene.tip_reach)
    except MotionError as error:
        LOG.debug("Rejected layout: %s", error)
        return False
    return True
