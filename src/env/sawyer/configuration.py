"""Ordered columns in each Sawyer sample, in SI units."""

STATE_FIELDS = {
    "joint_positions": 7,
    "joint_velocities": 7,
    "eef_position": 3,
    "eef_quaternion": 4,
    "eef_linear_velocity": 3,
    "eef_angular_velocity": 3,
    "gripper_width": 1,
    "nut_position": 3,
    "nut_quaternion": 4,
    "nut_linear_velocity": 3,
    "nut_angular_velocity": 3,
}
EXTRA_NAMES = (
    "lateral_error",
    "yaw_error",
    "tilt_error",
    "clearance",
    "insertion_depth",
    "left_finger_force",
    "right_finger_force",
    "peg_contact_force",
    "nut_table_contact",
    "robot_nut_contact",
)
ACTION_NAMES = [f"joint_{i}_target" for i in range(7)] + ["gripper_command"]
