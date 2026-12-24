"""Fixed workspace cameras and synchronized RGB views for nut assembly."""

from xml.etree.ElementTree import SubElement

import cv2
import numpy as np
from robosuite.utils.mjcf_utils import array_to_string

SIZE = 512
FOVY = 50
WINDOW = "Sawyer workspace"
# Name, elevation, azimuth from +X, distance and aim height above the table.
CAMERAS = (
    ("workspace_upper", 70, 83, 1.19, 0.10),
    ("workspace_lower", 25, -37, 1.34, 0.165),
)


def add_workspace_cameras(model, table_center):
    """Attach a stationary camera mount after the existing camera bodies."""
    mount = SubElement(
        model.worldbody,
        "body",
        name="workspace_cameras",
        pos=array_to_string(table_center),
    )
    for name, elevation, azimuth, distance, height in CAMERAS:
        el, az = np.deg2rad([elevation, azimuth])
        radial = np.array([np.cos(az), np.sin(az), 0.0])
        vertical = np.array([0.0, 0.0, 1.0])
        # MuJoCo looks down local -Z. Keep image +Y toward world up.
        back = np.cos(el) * radial + np.sin(el) * vertical
        right = np.cross(vertical, radial)
        up = np.cross(back, right)
        SubElement(
            mount,
            "camera",
            name=name,
            mode="fixed",
            pos=array_to_string(height * vertical + distance * back),
            xyaxes=array_to_string(np.concatenate((right, up))),
            fovy=str(FOVY),
            resolution=f"{SIZE} {SIZE}",
        )


def workspace_rgb(sim):
    """Read two upright RGB images from the same simulation state."""
    return {
        name: np.flipud(
            sim.render(camera_name=name, width=SIZE, height=SIZE, depth=False)
        ).copy()
        for name, *_ in CAMERAS
    }


class WorkspaceView:
    """One persistent OpenCV window with labels outside the RGB frames."""

    def __init__(self):
        self.visible = False
        self.closed = False
        self.panel = np.full(
            (SIZE + 44, 2 * SIZE + 2, 3), (35, 27, 22), np.uint8
        )
        for i, (name, elevation, *_) in enumerate(CAMERAS):
            x = i * (SIZE + 2)
            cv2.putText(
                self.panel,
                name,
                (x + 14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.63,
                (255, 250, 245),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                self.panel,
                f"{elevation} deg",
                (x + SIZE - 80, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (214, 201, 178),
                1,
                cv2.LINE_AA,
            )

    def show(self, sim):
        if self.closed:
            return
        if (
            self.visible
            and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        ):
            self.closed = True
            return

        for i, rgb in enumerate(workspace_rgb(sim).values()):
            x = i * (SIZE + 2)
            self.panel[-SIZE:, x : x + SIZE] = cv2.cvtColor(
                rgb, cv2.COLOR_RGB2BGR
            )
        cv2.imshow(WINDOW, self.panel)
        self.visible = True
        cv2.waitKey(1)

    def close(self):
        if self.visible and not self.closed:
            cv2.destroyWindow(WINDOW)
        self.closed = True
