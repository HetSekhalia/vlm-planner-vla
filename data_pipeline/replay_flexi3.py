#!/usr/bin/env python3
"""
Replay FlexiStack3 trajectories with pd_ee_delta_pose + RGB cameras,
combining all 12 tasks into one HDF5 file.

Usage (inside Docker):
    python3 replay_flexi3.py \
        --demos-dir /tmp/demos/FlexiStack3 \
        --out-path  /tmp/demos/FlexiStack3/combined.h5
"""

import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/lerobot")

import numpy as np
import h5py
import gymnasium as gym
import torch
import mani_skill.envs
import flexi_stack3_env   # registers FlexiStack3-v0

# Task subdirectory names
TASK_DIRS = [
    "red_on_blue", "red_on_green",
    "blue_on_red", "blue_on_green",
    "green_on_red", "green_on_blue",
    "red_off_blue", "red_off_green",
    "blue_off_red", "blue_off_green",
    "green_off_red", "green_off_blue",
]


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().numpy()
    return np.array(x)


def load_group(grp):
    d = {}
    for k in grp.keys():
        if isinstance(grp[k], h5py.Group):
            d[k] = load_group(grp[k])
        else:
            d[k] = grp[k][:]
    return d


def index_state(state_dict, idx=0):
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, dict):
            out[k] = index_state(v, idx)
        else:
            out[k] = v[idx]
    return out


def replay_trajectory(env, init_state, actions):
    env.reset()
    env.unwrapped.set_state_dict(init_state)
    steps = []

    for action in actions:
        obs_dict = env.unwrapped.get_obs()
        sd       = obs_dict.get("sensor_data", {})

        rgb_base = _to_numpy(sd["base_camera"]["rgb"])
        rgb_hand = _to_numpy(sd["hand_camera"]["rgb"]) if "hand_camera" in sd \
            else np.zeros_like(rgb_base)

        qpos = _to_numpy(obs_dict["agent"]["qpos"])
        tcp  = _to_numpy(obs_dict["extra"]["tcp_pose"])

        _, _, terminated, truncated, info = env.step(
            _to_numpy(action).reshape(1, -1)
        )

        raw     = info.get("success", False)
        success = bool(raw.item() if hasattr(raw, "item") else raw)

        steps.append({
            "rgb_base": rgb_base,
            "rgb_hand": rgb_hand,
            "qpos":     qpos,
            "tcp_pose": tcp,
            "action":   _to_numpy(action),
            "success":  success,
        })

        if (bool(terminated.item() if hasattr(terminated, "item") else terminated) or
                bool(truncated.item()  if hasattr(truncated,  "item") else truncated)):
            break

    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos-dir",  default="/tmp/demos/FlexiStack3")
    ap.add_argument("--out-path",   default="/tmp/demos/FlexiStack3/combined.h5")
    ap.add_argument("--max-trajs",  type=int, default=None,
                    help="max trajectories per task (None = all)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)

    saved = 0
    with h5py.File(args.out_path, "w") as dst:
        for task_dir_name in TASK_DIRS:
            task_dir = os.path.join(args.demos_dir, task_dir_name)
            traj_path = os.path.join(task_dir, "trajectory.h5")
            cfg_path  = os.path.join(task_dir, "task_config.json")

            if not os.path.exists(traj_path) or not os.path.exists(cfg_path):
                print(f"  skipping {task_dir_name} (missing files)")
                continue

            with open(cfg_path) as f:
                cfg = json.load(f)

            obj_idx        = cfg["obj_idx"]
            target_idx     = cfg["target_idx"]
            stacked_on_idx = cfg["stacked_on_idx"]
            task_str       = cfg["task_str"]

            print(f"\n── {task_dir_name}: \"{task_str}\"")

            env = gym.make(
                "FlexiStack3-v0",
                obs_mode="rgb",
                control_mode="pd_joint_pos",
                render_mode=None,
                sensor_configs={
                    "base_camera": {"width": 256, "height": 256},
                    "hand_camera":  {"width": 256, "height": 256},
                },
                obj_idx=obj_idx,
                target_idx=target_idx,
                stacked_on_idx=stacked_on_idx,
                max_episode_steps=300,
            )

            # Peek at cameras
            obs_peek, _ = env.reset()
            print("  cameras:",
                  list(obs_peek.get("sensor_data", {}).keys()))

            src = h5py.File(traj_path, "r")
            traj_keys = sorted(src.keys())
            if args.max_trajs:
                traj_keys = traj_keys[:args.max_trajs]

            task_saved = 0
            for key in traj_keys:
                traj       = src[key]
                actions    = traj["actions"][:]
                init_state = index_state(load_group(traj["env_states"]), idx=0)

                try:
                    steps = replay_trajectory(env, init_state, actions)
                except Exception as e:
                    print(f"    {key} failed: {e}")
                    continue

                if not any(s["success"] for s in steps):
                    continue

                g = dst.create_group(f"traj_{saved}")
                g.create_dataset("obs/sensor_data/base_camera/rgb",
                                 data=np.stack([s["rgb_base"] for s in steps]))
                g.create_dataset("obs/sensor_data/hand_camera/rgb",
                                 data=np.stack([s["rgb_hand"] for s in steps]))
                g.create_dataset("obs/agent/qpos",
                                 data=np.stack([s["qpos"]     for s in steps]))
                g.create_dataset("obs/extra/tcp_pose",
                                 data=np.stack([s["tcp_pose"] for s in steps]))
                g.create_dataset("actions",
                                 data=np.stack([s["action"]   for s in steps]))
                g.create_dataset("success",
                                 data=np.array([s["success"]  for s in steps]))
                # Store task string as a scalar string dataset
                g.create_dataset("task_str",
                                 data=task_str)

                saved      += 1
                task_saved += 1

                if task_saved % 50 == 0 or task_saved <= 3:
                    print(f"    saved {task_saved} / {len(traj_keys)}"
                          f"  (total {saved})")

            src.close()
            env.close()
            print(f"  ✓ {task_dir_name}: {task_saved} replayed")

    print(f"\nDone. {saved} total trajectories → {args.out_path}")


if __name__ == "__main__":
    main()
