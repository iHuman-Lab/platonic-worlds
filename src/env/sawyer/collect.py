"""Run the existing Sawyer controller and optionally record every step."""

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import webdataset as wds

from env.sawyer.assembly_agent import Assembly, AssemblyConfig
from env.sawyer.configuration import ACTION_NAMES, EXTRA_NAMES, STATE_FIELDS
from env.sawyer.environment import create_environment
from env.sawyer.episode_data import Recorder
from env.sawyer.motion import MotionError
from env.sawyer.observations import observation, scene_info
from utils import load_config


def run_episode(env, config=None, *, recorder=None):
    """Reset and run one episode in create_environment(autonomous=True)."""
    env.reset()
    arm = env.robots[0].part_controllers["right"]
    if arm.name != "JOINT_POSITION" or arm.input_type != "absolute":
        raise ValueError("Use create_environment(autonomous=True)")
    if config is None:
        config = AssemblyConfig()
    return collect_episode(env, Assembly(env, config), recorder)


def collect_episode(env, controller, recorder=None):
    """Record each action with the frame that preceded it."""
    if recorder is not None:
        initial = observation(env, controller.scene, recorder.images)
        recorder.start(initial, scene_info(env, controller.scene))

    try:
        while True:
            action = controller.act()
            if action is None:
                break
            stage = controller.state
            start = time.monotonic()
            _, reward, done, _ = env.step(action)
            # Refresh site poses and contact forces after the last substep.
            env.sim.forward()
            if recorder is not None:
                sample = observation(env, controller.scene, recorder.images)
                recorder.transition(action, reward, done, stage, sample)
            if env.has_renderer:
                env.render()
                elapsed = time.monotonic() - start
                time.sleep(max(0, env.control_timestep - elapsed))
    except MotionError as error:
        return controller.result(str(error))
    return controller.result()


def record_episode(env, output, index, options):
    path = output / f"episode_{index:05d}.tar"
    partial = path.with_suffix(".partial")
    with wds.TarWriter(str(partial)) as writer:
        recorder = Recorder(writer, options["collection_mode"] == "images")
        result = run_episode(env, recorder=recorder)
        summary = recorder.finish(result)
    if result.success or options["keep_failed_episodes"]:
        partial.rename(path)
        summary.update(
            episode_id=index, reset_index=index, seed=options["seed"]
        )
    else:
        partial.unlink()
        summary = None
    return result, summary


def collect_sawyer_data(config):
    cfg = config["sawyer"]
    options = cfg["collect"]
    mode = options["collection_mode"]
    if mode not in ("images", "data", "watch") or options["episodes"] < 1:
        raise ValueError(
            "Expected images, data or watch and positive episodes"
        )
    output = Path(options["output"])
    if mode != "watch":
        output.mkdir(parents=True)
    info = {
        "environment": cfg["environment"],
        "collection": options,
        "state_fields": STATE_FIELDS,
        "extra_names": EXTRA_NAMES,
        "action_names": ACTION_NAMES,
        "frame_skip": 1,
        "episodes": [],
        "frame": "world",
        "quaternion": "xyzw",
        "units": "SI",
    }
    env = create_environment(
        **cfg["environment"],
        seed=options["seed"],
        autonomous=True,
        render=options["render"] or mode == "watch",
        camera_obs=False,
        record_images=mode == "images",
        show_workspace_cameras=options["show_workspace_cameras"],
    )
    with closing(env):
        for index in range(options["episodes"]):
            if mode == "watch":
                result = run_episode(env)
            else:
                result, summary = record_episode(env, output, index, options)
                if summary:
                    info["episodes"].append(summary)
                temp = output / "data_info.tmp"
                temp.write_text(json.dumps(info, indent=2, allow_nan=False))
                temp.replace(output / "data_info.json")
            print(
                f"Episode {index}: {result.steps} steps, "
                f"{result.reason or result.state}"
            )
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Collect Sawyer episodes using configs/sawyer.yaml."
    )
    parser.parse_args()
    collect_sawyer_data(load_config("configs"))
