from contextlib import nullcontext
from math import tau
from xml.etree.ElementTree import SubElement

import mujoco
import numpy as np
import robosuite as suite
from robosuite import macros
from robosuite.controllers import load_composite_controller_config
from robosuite.environments.manipulation.nut_assembly import NutAssemblySquare
from robosuite.utils import RandomizationError

from env.sawyer.assembly_agent import reachable_layout
from env.sawyer.assembly_geometry import TABLE_MARGIN, Workspace
from env.sawyer.cameras import WorkspaceView, add_workspace_cameras

macros.IMAGE_CONVENTION = "opencv"

# Center-to-center distances in the table plane, in meters.
MIN_PEG_DISTANCE = 0.20
MIN_NUT_DISTANCE = 0.15
MAX_PLACEMENT_ATTEMPTS = 100


class PersistentViewerNutAssemblySquare(NutAssemblySquare):
    """Keep the same MuJoCo window and camera across soft resets."""

    _keep_viewer = False

    def reset(self):
        if (
            self.hard_reset
            or self.renderer != "mjviewer"
            or self.viewer is None
        ):
            return super().reset()

        # The native window is created lazily on the first rendered step.
        window = self.viewer.viewer
        with window.lock() if window is not None else nullcontext():
            self._keep_viewer = True
            try:
                observations = super().reset()
            finally:
                self._keep_viewer = False
        if window is not None:
            window.sync()
        return observations

    def _destroy_viewer(self):
        # Robosuite 1.5.2 calls this even when reusing the model and data.
        if not self._keep_viewer:
            super()._destroy_viewer()


class WorkspaceNutAssemblySquare(PersistentViewerNutAssemblySquare):
    """Sample the nut and optional pegs over the whole tabletop."""

    random_pole = False
    workspace_view = None

    def _load_model(self):
        super()._load_model()
        add_workspace_cameras(self.model, self.table_offset)
        # The two adjacent collision shapes are exactly tangent at j0.
        # Their friction otherwise locks the base even under motor torque.
        prefix = self.robots[0].robot_model.naming_prefix
        SubElement(
            self.model.contact,
            "exclude",
            body1=prefix + "right_arm_base_link",
            body2=prefix + "right_l0",
        )
        samplers = self.placement_initializer.samplers
        # The round nut is removed in NutAssemblySquare.
        samplers["RoundNutSampler"].ensure_valid_placement = False
        self.square_sampler = samplers["SquareNutSampler"]
        self.half_table = np.asarray(self.table_full_size[:2]) / 2
        x, y = self.half_table
        self.square_sampler.x_range = (-x, x)
        self.square_sampler.y_range = (-y, y)

    def _place_pegs(self, nut_xy, rng):
        pegs = [self.peg1_body_id, self.peg2_body_id]
        positions = self.sim.model.body_pos
        if not self.random_pole:
            distance = np.linalg.norm(positions[pegs, :2] - nut_xy, axis=1)
            return min(distance) >= MIN_NUT_DISTANCE

        model = self.sim.model._model
        sizes = model.geom_size[model.body_geomadr[pegs]]
        # The square's half-width and cylinder's radius are both size[0].
        bounds = self.half_table - sizes[:, :1] - TABLE_MARGIN
        for _ in range(MAX_PLACEMENT_ATTEMPTS):
            xy = rng.uniform(-bounds, bounds) + self.table_offset[:2]
            if np.linalg.norm(xy[0] - xy[1]) < MIN_PEG_DISTANCE:
                continue
            if min(np.linalg.norm(xy - nut_xy, axis=1)) >= MIN_NUT_DISTANCE:
                positions[pegs, :2] = xy
                return True
        return False

    def _reset_internal(self):
        if self.deterministic_reset:
            return super()._reset_internal()

        # A rejected layout must not change the next episode's proposals.
        self.square_sampler.rng, rng = self.rng.spawn(2)
        super()._reset_internal()
        nut = self.nuts[self.nut_to_id["square"]]
        model = self.sim.model._model
        preview = mujoco.MjData(model)
        preview.qpos[:] = self.sim.data.qpos
        # Preview from neutral even if interactive mode adds joint noise.
        robot = self.robots[0]
        preview.qpos[model.jnt_qposadr[robot.arm_joint_indexes]] = (
            robot.init_qpos
        )
        joint = self.sim.data._data.joint(nut.joints[0])
        candidate = preview.joint(nut.joints[0])
        for attempt in range(MAX_PLACEMENT_ATTEMPTS):
            if attempt:
                pos, quat, _ = self.square_sampler.sample()[nut.name]
                joint.qpos[:] = np.concatenate((pos, quat))
            if not self._place_pegs(joint.qpos[:2], rng):
                continue
            # Predict the resting height without changing the free fall.
            candidate.qpos[:] = joint.qpos
            candidate.qpos[2] = self.table_offset[2] + nut.top_offset[2]
            mujoco.mj_fwdPosition(model, preview)
            scene = Workspace(self, preview)
            if scene.fits_table(scene.hole) and reachable_layout(self, scene):
                return
        raise RandomizationError("Could not find a safe assembly layout")

    def render(self):
        super().render()
        if self.workspace_view is not None:
            self.workspace_view.show(self.sim)

    def close(self):
        try:
            if self.workspace_view is not None:
                self.workspace_view.close()
        finally:
            super().close()


class RandomPoleNutAssemblySquare(WorkspaceNutAssemblySquare):
    """Randomize the square target and the round obstacle at each reset."""

    random_pole = True


def create_environment(
    render=True,
    camera_obs=True,
    camera_size=256,
    control_freq=20,
    horizon=600,
    seed=None,
    *,
    autonomous=False,
    random_pole=False,
    show_workspace_cameras=False,
    record_images=False,
):
    """Autonomous mode uses absolute joint targets and a neutral reset."""

    controller_config = load_composite_controller_config(
        controller=None if autonomous else "BASIC",
        robot="Sawyer",
    )
    if autonomous:
        controller_config["body_parts"]["right"] = {
            "type": "JOINT_POSITION",
            "input_type": "absolute",
            "input_min": -tau,
            "input_max": tau,
            "kp": 600,
            "damping_ratio": 1,
            "interpolation": None,
            "gripper": {"type": "GRIP"},
        }

    task = (
        RandomPoleNutAssemblySquare
        if random_pole
        else WorkspaceNutAssemblySquare
    )
    show_workspace_cameras = render and show_workspace_cameras
    env = suite.make(
        env_name=task.__name__,
        # Robot
        robots="Sawyer",
        gripper_types="RethinkGripper",
        controller_configs=controller_config,
        initialization_noise=None if autonomous else "default",
        hard_reset=not autonomous,
        # Interactive visualization
        has_renderer=render,
        renderer="mjviewer",
        render_camera=None,
        # Offscreen rendering
        has_offscreen_renderer=(
            camera_obs or show_workspace_cameras or record_images
        ),
        use_camera_obs=camera_obs,
        # Dataset cameras
        camera_names=[
            "agentview",
            "robot0_eye_in_hand",
        ],
        camera_heights=camera_size,
        camera_widths=camera_size,
        camera_depths=False,
        # Object states
        use_object_obs=True,
        # Simulation parameters
        control_freq=control_freq,
        horizon=horizon,
        ignore_done=False,
        # Task parameters
        reward_shaping=True,
        seed=seed,
    )

    if show_workspace_cameras:
        env.workspace_view = WorkspaceView()
    return env
