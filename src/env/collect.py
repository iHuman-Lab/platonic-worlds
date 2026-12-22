"""Run CarRacing episodes and record synchronized observations and actions."""

from __future__ import annotations

import json
import os
import tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame

from env.configuration import SIMULATION_FPS
from env.episode_data import (
    EpisodeData,
    build_dataset_info,
    build_episode_summary,
    capture_image,
    save_episode,
)
from env.race_env import FinishLineCarRacing
from env.random_road_agent import RandomRoadAgent
from env.road_geometry import extract_state


def step_repeated(environment, action, frame_skip, yaw_changes):
    """Hold one action for frame_skip simulator steps, stopping early at episode end."""
    total_reward = 0.0
    for _ in range(frame_skip):
        observation, reward, terminated, truncated, info = environment.step(action)
        total_reward += reward
        hull = environment.unwrapped.car.hull
        yaw_changes.append(float(hull.angularVelocity) / SIMULATION_FPS)
        if terminated or truncated:
            break
    return observation, total_reward, terminated, truncated, info


def collect_episode(environment, args, episode_id, output_dir):
    """Reset, drive, record, and save one episode in execution order."""
    seed = args.seed + episode_id
    observation, _ = environment.reset(seed=seed)
    geometry = environment.geometry
    controller = RandomRoadAgent(
        geometry,
        np.random.default_rng(seed + 900_001),
        exploration=args.exploration,
        max_speed=args.max_speed,
        corner_speed=args.corner_speed,
        safe_exploration=args.safe_exploration,
        boundary_recovery=args.boundary_recovery,
        speed_scale=args.speed_scale,
        babble_prob=args.babble_prob,
        babble_steps=args.babble_steps,
        babble_amp=args.babble_amp,
    )
    state, road, extras = extract_state(environment, geometry)
    recording = EpisodeData(states=[state], extras=[extras])
    collecting = args.collection_mode != "watch"
    with_images = args.collection_mode == "images"
    yaw_changes = deque(maxlen=50)
    speeds = []
    total_reward = 0.0
    stop_reason = "max_steps"
    info = {}

    # Keep the initial observation before recording any action.
    # Spool images to disk so full laps do not fill memory.
    with tempfile.TemporaryFile() as image_file:
        if with_images:
            image = capture_image(environment, observation, args.image_resolution)
            image_file.write(image.tobytes())

        for step in range(args.max_steps):
            if args.render and user_requested_exit():
                stop_reason = "user_closed"
                break

            action, controller_mode, diagnostics = controller.act(state, road)
            observation, reward, terminated, truncated, info = step_repeated(
                environment, action, args.frame_skip, yaw_changes
            )
            next_state, next_road, next_extras = extract_state(
                environment, geometry, road.nearest_segment
            )

            spin_cutoff = bool(
                args.abort_spin
                and (
                    abs(next_state[7]) > 2.35
                    or abs(next_state[5]) > 2.8
                    or abs(sum(yaw_changes)) > 2.70
                )
            )
            step_cap_reached = step + 1 == args.max_steps and not (
                terminated or truncated or spin_cutoff
            )

            if collecting:
                if with_images:
                    image = capture_image(
                        environment, observation, args.image_resolution
                    )
                    image_file.write(image.tobytes())
                recording.states.append(next_state)
                recording.extras.append(next_extras)
                recording.append_transition(
                    action,
                    reward,
                    terminated,
                    truncated,
                    cutoff=spin_cutoff or step_cap_reached,
                    mode=controller_mode,
                    diagnostics=diagnostics,
                )

            total_reward += float(reward)
            speeds.append(float(next_state[11]))
            state, road = next_state, next_road
            if terminated or truncated or spin_cutoff:
                if terminated:
                    stop_reason = (
                        "finish_line" if info.get("lap_finished") else "off_playfield"
                    )
                elif truncated:
                    stop_reason = "gym_truncated"
                else:
                    stop_reason = "spin_safety_cutoff"
                break

        if collecting and stop_reason == "user_closed" and speeds:
            recording.collector_cutoff[-1] = True
        summary = build_episode_summary(
            environment,
            args,
            episode_id,
            recording,
            speeds,
            total_reward,
            stop_reason,
            info,
        )
        if collecting:
            save_episode(
                output_dir,
                episode_id,
                recording,
                geometry,
                summary,
                image_file,
            )
    return summary


def make_environment(args: SimpleNamespace) -> FinishLineCarRacing:
    """Build the environment; headless machines get SDL's dummy video driver."""
    if not args.render and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    return FinishLineCarRacing(
        continuous=True,
        render_mode="human" if args.render else None,
        domain_randomize=args.domain_randomize,
    )


def collect_dataset(args: SimpleNamespace) -> None:
    """Record args.episodes tracks into a new folder args.output, one tar each."""
    args = SimpleNamespace(**vars(args))
    args.render = args.render or args.collection_mode == "watch"
    collecting = args.collection_mode != "watch"
    output_dir = Path(args.output).resolve()
    if collecting:
        output_dir.mkdir(parents=True)  # fails if the dataset already exists

    dataset_info = build_dataset_info(args)
    environment = make_environment(args)
    try:
        for episode_id in range(args.episodes):
            summary = collect_episode(environment, args, episode_id, output_dir)
            dataset_info["episodes"].append(summary)
            if collecting:
                with (output_dir / "data_info.json").open("w") as info_file:
                    json.dump(dataset_info, info_file, indent=2)
            print(
                f"[{episode_id + 1}/{args.episodes}] seed={summary['seed']} "
                f"steps={summary['num_actions']} lap={summary['lap_progress']:.1%} "
                f"stop={summary['stop_reason']}"
            )
            if summary["stop_reason"] == "user_closed":
                break
    finally:
        environment.close()
    if collecting:
        print(f"Saved dataset to: {output_dir}")


def recovery_run_args(config: dict, run: str) -> SimpleNamespace:
    """Settings for one recovery-study run: the shared settings plus the run's own."""
    cfg = config["collect_recovery"]
    output = str(Path(cfg["output_root"]) / run)
    return SimpleNamespace(**cfg["common"], **cfg["runs"][run], output=output)


def user_requested_exit():
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return True
        if event.type == pygame.KEYDOWN and event.key in (
            pygame.K_ESCAPE,
            pygame.K_q,
        ):
            return True
    return False
