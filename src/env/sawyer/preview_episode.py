"""Display the two stored views without running MuJoCo."""

import cv2
import numpy as np

from data.sawyer_episode_tar import read_episode
from utils import load_config


def preview_sawyer_episode(config):
    options = config["sawyer"]["preview"]
    delay = max(1, round(1000 / options["fps"]))
    try:
        for sample in read_episode(options["episode"]):
            meta = sample["json"]
            if "upper.png" not in sample:
                raise ValueError("Preview requires an images episode")
            frame = np.hstack((sample["upper.png"], sample["lower.png"]))
            error, depth = sample["extras.npy"][[0, 4]] * 1000
            label = (
                f"{meta['time_s']:.2f}s   {meta['stage']}   "
                f"offset {error:.1f} mm   depth {depth:.1f} mm"
            )
            cv2.putText(
                frame,
                label,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Sawyer", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            if cv2.waitKey(delay) in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    preview_sawyer_episode(load_config("configs"))
