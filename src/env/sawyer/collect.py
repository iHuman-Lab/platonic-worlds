"""Run the existing Sawyer controller and optionally record every step."""

import time
from pathlib import Path

import numpy as np
import webdataset as wds

from dataset.torch_dataset import list_episodes
from env.sawyer.assembly_agent import Assembly, AssemblyConfig
from env.sawyer.episode_data import Recorder
from env.sawyer.motion import MotionError
from env.sawyer.observations import observation, scene_info
from utils import MANIFEST


def run_episode(env, config=None, *, recorder=None, seed=None):
    """Reset and run one episode in create_environment(autonomous=True)."""
    if seed is not None:
        # Robosuite 1.5.2 has no seed(); the sampler streams are respawned
        # from env.rng at each reset, so reassigning it fixes this episode's layout.
        env.rng = np.random.default_rng(seed)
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


def record_episode(env, output, index, options, seed):
    path = output / f"episode_{index:05d}.tar"
    partial = path.with_suffix(".partial")
    with wds.TarWriter(str(partial)) as writer:
        recorder = Recorder(writer, options["collection_mode"] == "images")
        result = run_episode(env, recorder=recorder, seed=seed)
        summary = recorder.finish(result)
    if result.success or options["keep_failed_episodes"]:
        partial.rename(path)
        summary.update(episode_id=index, reset_index=index, seed=seed)
    else:
        partial.unlink()
        summary = None
    return result, summary


def next_free_seed(cfg, options):
    """Advance the base seed past every seed already recorded under the dataset root."""
    base = options["seed"]
    root = Path(cfg["dataset"]["root"])
    recorded = (
        {episode["seed"] for episode in list_episodes(root)}
        if any(root.glob(f"*/{MANIFEST}"))
        else set()
    )
    while any(base + i in recorded for i in range(options["episodes"])):
        base += 1
    if base != options["seed"]:
        print(f"Seeds from {options['seed']} are collected; using {base}")
    return base
