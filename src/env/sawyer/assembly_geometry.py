"""Ground-truth geometry and contact feedback for NutAssemblySquare."""

from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

TABLE_MARGIN = 0.005


@dataclass(frozen=True)
class Pose:
    pos: np.ndarray
    rot: np.ndarray

    @classmethod
    def read(cls, frame):
        return cls(frame.xpos.copy(), frame.xmat.reshape(3, 3).copy())

    def shifted(self, offset):
        return Pose(self.pos + offset, self.rot)

    def relative_to(self, frame):
        return Pose(
            frame.rot.T @ (self.pos - frame.pos), frame.rot.T @ self.rot
        )

    def compose(self, local):
        return Pose(self.pos + self.rot @ local.pos, self.rot @ local.rot)

    def angle_to(self, other):
        return Rotation.from_matrix(self.rot.T @ other.rot).magnitude()


@dataclass(frozen=True)
class Alignment:
    lateral: float
    yaw: float
    tilt: float
    clearance: float
    depth: float


def square_alignment(hole, peg, opening, half_height, peg_size):
    """Check all four peg edges at both faces of the tilted opening."""
    local = peg.relative_to(hole)
    axis = local.rot[:, 2]
    tilt = np.arccos(np.clip(axis[2], -1, 1))
    yaw = np.arctan2(local.rot[1, 0], local.rot[0, 0])
    yaw = abs((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)

    clearance = -np.inf
    if axis[2] > 0:
        # Intersect the four lines parallel to the peg with the nut faces.
        slope = axis[:2] / axis[2]
        center = local.pos[:2] - slope * local.pos[2]
        section = local.rot[:2, :2] - np.outer(slope, local.rot[2, :2])
        extent = abs(section) @ peg_size[:2] + abs(slope) * half_height
        clearance = np.min(opening - abs(center) - extent)

    offset = peg.rot.T @ (hole.pos - peg.pos)
    depth = peg_size[2] - offset[2] + half_height
    return Alignment(np.linalg.norm(offset[:2]), yaw, tilt, clearance, depth)


def square_orientations(peg, hole):
    turns = Rotation.from_euler("z", np.arange(4)[:, None] * np.pi / 2)
    choices = peg.rot @ turns.as_matrix()
    return sorted(
        choices,
        key=lambda rot: Rotation.from_matrix(hole.rot.T @ rot).magnitude(),
    )


@dataclass
class Contacts:
    left: float = 0
    right: float = 0
    peg: float = 0
    table: bool = False
    touching: bool = False


class Workspace:
    def __init__(self, env, data=None):
        self.model = env.sim.model._model
        self.data = env.sim.data._data if data is None else data
        self._read_nut(env)
        self._read_pegs(env)
        self._read_gripper(env.robots[0])

    def _read_nut(self, env):
        data, model = self.data, self.model
        nut = env.nuts[env.nut_to_id["square"]]
        self.nut_joint = data.joint(nut.joints[0])
        self.center = data.site(nut.naming_prefix + "center_site")
        self.handle = data.site(nut.important_sites["handle"])
        self.nut_geoms = set(env.obj_geom_id[nut.name])
        self.handle_id = min(
            self.nut_geoms,
            key=lambda i: np.linalg.norm(data.geom_xpos[i] - self.handle.xpos),
        )
        self.handle_size = model.geom_size[self.handle_id]
        walls = list(self.nut_geoms - {self.handle_id})
        hole = self.hole
        offsets = (data.geom_xpos[walls] - hole.pos) @ hole.rot
        sizes = model.geom_size[walls]
        # The four wall boxes are parallel to the hole site's local axes.
        self.opening = np.max(abs(offsets[:, :2]) - sizes[:, :2], axis=0)
        self.half_height = max(sizes[:, 2])
        self.rim = max(offsets[:, 0] + sizes[:, 0])

    def _read_pegs(self, env):
        data, model = self.data, self.model
        self.table = model.geom("table_collision").id
        self.up = data.site("table_top").xmat.reshape(3, 3)[:, 2].copy()
        self.peg_id = self._collision_geom(env.peg1_body_id)
        self.peg = Pose.read(data.geom(self.peg_id))
        self.peg_size = model.geom_size[self.peg_id]
        self.axis = self.peg.rot[:, 2]
        self.top = self.peg.pos + self.axis * self.peg_size[2]
        table_offset = self.top - data.site("table_top").xpos
        self.seat_depth = table_offset @ self.up / (self.axis @ self.up)
        self.seat = self.top - self.axis * (self.seat_depth - self.half_height)
        # The second peg is a cylinder, whose half-length is size[1].
        other = self._collision_geom(env.peg2_body_id)
        self.peg_xy = data.geom_xpos[[self.peg_id, other], :2]
        self.peg_radius = max(
            np.linalg.norm(self.peg_size[:2]), model.geom_size[other, 0]
        )
        other_top = data.geom_xpos[other] @ self.up + model.geom_size[other, 1]
        self.obstacle_height = max(self.top @ self.up, other_top)

    def _read_gripper(self, robot):
        data, model = self.data, self.model
        gripper = robot.gripper["right"]
        self.grip_site = robot.eef_site_id["right"]
        fingers = gripper.important_geoms
        self.left = {model.geom(g).id for g in fingers["left_finger"]}
        self.right = {model.geom(g).id for g in fingers["right_finger"]}
        self.pads = [
            model.geom(fingers[side + "_fingerpad"][0]).id
            for side in ("left", "right")
        ]
        self.pad_width = sum(model.geom_size[self.pads, 1])
        grip = self.grip
        self.tip_reach = max(
            (data.geom_xpos[i] - grip.pos) @ grip.rot[:, 2]
            + model.geom_size[i, 2]
            for i in self.left
        )
        prefix = robot.robot_model.naming_prefix
        self.robot_geoms = {
            i
            for i in range(model.ngeom)
            if model.geom(i).name.startswith((prefix, gripper.naming_prefix))
        }

    def _collision_geom(self, body_id):
        model = self.model
        indices = np.flatnonzero(
            (model.geom_bodyid == body_id) & (model.geom_contype != 0)
        )
        return indices.item()

    @property
    def hole(self):
        return Pose.read(self.center)

    @property
    def grip(self):
        return Pose.read(self.data.site(self.grip_site))

    @property
    def gap(self):
        left, right = self.data.geom_xpos[self.pads]
        return np.linalg.norm(right - left) - self.pad_width

    @property
    def settled(self):
        velocity = self.nut_joint.qvel
        return (
            np.linalg.norm(velocity[:3]) < 0.005
            and np.linalg.norm(velocity[3:]) < 0.05
        )

    def alignment(self):
        return square_alignment(
            self.hole, self.peg, self.opening, self.half_height, self.peg_size
        )

    def grasp_poses(self):
        """Keep the jaws across the narrow side, pitching about their axis."""
        hole = self.hole
        handle = Pose.read(self.handle)
        tip = handle.relative_to(hole).pos[0] + self.handle_size[0]
        # Use the outer part of the exposed handle for wrist/peg clearance.
        reach = self.rim + (tip - self.rim) * 2 / 3
        position = hole.pos + reach * handle.rot[:, 0]
        left, right = self.data.geom_xpos[self.pads]
        across = handle.rot[:, 1]
        if (right - left) @ across < 0:
            across = -across
        # Rethink's grip site has +X along the jaws and +Z toward the tips.
        down = -handle.rot[:, 2]
        upright = np.column_stack((across, np.cross(down, across), down))
        pitches = (0, -0.06, 0.06, -0.12, 0.12, -0.18, 0.18, 0.24, 0.32, -0.20)
        for pitch in pitches:
            tilt = Rotation.from_rotvec(pitch * handle.rot[:, 1]).as_matrix()
            # A steeper inward tilt needs more wrist clearance at the peg.
            overlap = 0.5 if pitch < -0.18 else 0.7
            height = self.tip_reach + (1 - overlap) * self.half_height
            yield Pose(position + self.up * height, tilt @ upright)

    def collision(self, data, *, carrying=False):
        """Reject arm contact except the intended finger/handle grasp."""
        for contact in data.contact:
            a, b = contact.geom
            if a not in self.robot_geoms:
                a, b = b, a
            if a not in self.robot_geoms:
                continue
            if carrying and b in self.nut_geoms:
                # A planning copy moves the arm without moving the payload.
                continue
            if b == self.handle_id and (a in self.left or a in self.right):
                continue
            obstacle = self.model.body(self.model.geom_bodyid[b])
            return self.model.geom(a).name, obstacle.name
        return None

    def contacts(self):
        result = Contacts()
        wrench = np.zeros(6)
        for i, contact in enumerate(self.data.contact):
            nut, other = contact.geom
            if nut not in self.nut_geoms:
                nut, other = other, nut
            if nut not in self.nut_geoms:
                continue
            if other == self.table:
                result.table = True
                continue
            mujoco.mj_contactForce(self.model, self.data, i, wrench)
            if other == self.peg_id:
                result.peg += wrench[0]
            elif other in self.robot_geoms:
                result.touching = True
                if nut == self.handle_id and other in self.left:
                    result.left += wrench[0]
                if nut == self.handle_id and other in self.right:
                    result.right += wrench[0]
        return result

    def fits_table(self, hole):
        """Project all five collision boxes, including the handle, onto XY."""
        boxes = list(self.nut_geoms)
        center_site = self.model.site_pos[self.center.id]
        offsets = self.model.geom_pos[boxes] - center_site
        xy = hole.pos[:2] + offsets @ hole.rot[:2].T
        extent = self.model.geom_size[boxes] @ abs(hole.rot[:2].T)
        center = self.data.geom_xpos[self.table, :2]
        limits = self.model.geom_size[self.table, :2] - TABLE_MARGIN
        return np.all(abs(xy - center) + extent <= limits)

    def pregrasp(self, grasp, gap):
        """Stay above both pegs if either lies under the open jaws' path."""
        start = self.grip.pos[:2]
        travel = grasp.pos[:2] - start
        offsets = self.peg_xy - start
        length_sq = travel @ travel
        if length_sq > 0:
            fraction = np.clip(offsets @ travel / length_sq, 0, 1)
            offsets -= np.outer(fraction, travel)
        radius = self.gap / 2 + self.pad_width + self.peg_radius + 0.01
        if min(np.linalg.norm(offsets, axis=1)) < radius:
            height = self.obstacle_height + self.tip_reach + 0.01
            gap = max(gap, height - grasp.pos @ self.up)
        return grasp.shifted(self.up * gap)
