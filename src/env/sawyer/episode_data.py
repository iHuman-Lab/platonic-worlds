"""Keep one pending observation until its outgoing action is known."""

from data.sawyer.episode_tar import write_sample
from env.sawyer.configuration import ACTION_NAMES, EXTRA_NAMES, STATE_FIELDS


def build_sawyer_dataset_info(cfg):
    """Manifest for a Sawyer run: settings plus one summary per collected episode."""
    return {
        "environment": cfg["environment"],
        "collection": cfg["collect"],
        "state_fields": STATE_FIELDS,
        "extra_names": EXTRA_NAMES,
        "action_names": ACTION_NAMES,
        "frame_skip": 1,
        "episodes": [],
        "frame": "world",
        "quaternion": "xyzw",
        "units": "SI",
    }


class Recorder:
    def __init__(self, writer, images):
        self.writer = writer
        self.images = images
        self.step = 0
        self.done = False

    def start(self, initial, scene):
        self.scene = scene
        self.sample = initial
        self.start_time = initial["json"]["time_s"]

    def transition(self, action, reward, done, stage, next_sample):
        self.done = bool(done)
        write_sample(
            self.writer,
            self.step,
            self.sample,
            action,
            reward=float(reward),
            done=self.done,
            stage=stage,
        )
        self.step += 1
        self.sample = next_sample

    def finish(self, result):
        write_sample(
            self.writer,
            self.step,
            self.sample,
            collector_cutoff=not (result.success or self.done),
            done=self.done,
            stage=result.state,
        )
        return {
            "scene": self.scene,
            "num_actions": self.step,
            "num_observations": self.step + 1,
            "duration_s": self.sample["json"]["time_s"] - self.start_time,
            "assembly_success": bool(result.success),
            "task_success": bool(result.task_success),
            "failure_reason": result.reason,
            "grasp_retries": result.grasp_retries,
            "insertion_retries": result.insertion_retries,
            "peak_peg_force": result.peak_peg_force,
        }
