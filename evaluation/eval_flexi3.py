#!/usr/bin/env python3
"""
Evaluate a trained SmolVLA checkpoint on FlexiStack3-v0.

Usage (inside Docker):
    python eval_flexi3.py \
        --checkpoint /tmp/train/smolvla_flexi3/checkpoints/last/pretrained_model \
        --n_episodes 10 \
        --max_steps 1000 \
        --videos_dir /tmp/eval_videos_flexi3 \
        --obj_idx 1 --target_idx 0 \
        --task "pick up the blue cube and place it on top of the red cube"

    # Unstack task (red stacked on blue, move red to table):
    python eval_flexi3.py \
        --obj_idx 0 --target_idx 3 --stacked_on_idx 1 \
        --task "pick up the red cube and place it on the table"
"""

import argparse
import json
import sys

sys.path.insert(0, "/lerobot")

import gymnasium as gym
import numpy as np
import torch

import mani_skill.envs
import flexi_stack3_env   # registers FlexiStack3-v0
from flexi_stack3_env import get_task_str

from pathlib import Path


# ── policy loading ────────────────────────────────────────────────────────────

def load_policy_and_processors(checkpoint_dir: str, device: str = "cuda"):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors

    print(f"  Loading SmolVLAPolicy from {checkpoint_dir}...")
    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir)
    policy.config.device = device
    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=checkpoint_dir,
    )
    return policy, preprocessor, postprocessor


def get_model_input_keys(checkpoint_dir: str) -> dict:
    config_path = Path(checkpoint_dir) / "config.json"
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        cfg = json.load(f)
    return cfg.get("input_features", {})


# ── environment ───────────────────────────────────────────────────────────────

def make_env(obj_idx, target_idx, stacked_on_idx,
             camera_hw=256, max_episode_steps=1000):
    env = gym.make(
        "FlexiStack3-v0",
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sensor_configs={
            "base_camera": {"width": camera_hw, "height": camera_hw},
            "hand_camera":  {"width": camera_hw, "height": camera_hw},
        },
        obj_idx=obj_idx,
        target_idx=target_idx,
        stacked_on_idx=stacked_on_idx,
        max_episode_steps=max_episode_steps,
    )
    return env


# ── observation conversion ────────────────────────────────────────────────────

def show_obs_structure(obs, prefix=""):
    for k, v in obs.items():
        if isinstance(v, dict):
            show_obs_structure(v, prefix + k + "/")
        else:
            shape = v.shape if hasattr(v, "shape") else type(v).__name__
            print(f"  {prefix}{k}: {shape}")


def _to_tensor(x, device):
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).to(device)
    return x.to(device)


def extract_obs(raw_obs, device, task_str):
    sd = raw_obs.get("sensor_data", {})

    rgb1 = _to_tensor(sd["base_camera"]["rgb"], device).float()
    if rgb1.max() > 1.0: rgb1 = rgb1 / 255.0
    if rgb1.ndim == 3: rgb1 = rgb1.unsqueeze(0)
    if rgb1.shape[-1] in (1, 3, 4): rgb1 = rgb1.permute(0, 3, 1, 2).contiguous()

    if "hand_camera" in sd and "rgb" in sd["hand_camera"]:
        rgb2 = _to_tensor(sd["hand_camera"]["rgb"], device).float()
        if rgb2.max() > 1.0: rgb2 = rgb2 / 255.0
        if rgb2.ndim == 3: rgb2 = rgb2.unsqueeze(0)
        if rgb2.shape[-1] in (1, 3, 4): rgb2 = rgb2.permute(0, 3, 1, 2).contiguous()
    else:
        rgb2 = torch.zeros_like(rgb1)

    qpos = raw_obs.get("agent", {}).get("qpos")
    if qpos is not None:
        state = _to_tensor(qpos, device).float()
        if state.ndim == 1: state = state.unsqueeze(0)
    else:
        state = torch.zeros(1, 9, device=device)

    return {
        "observation.images.image":  rgb1,
        "observation.images.image2": rgb2,
        "observation.state": state,
        "task": [task_str],
    }


# ── rollout ───────────────────────────────────────────────────────────────────

def _scalar_bool(x):
    if hasattr(x, "__len__"): x = x[0]
    if hasattr(x, "item"): return bool(x.item())
    return bool(x)


def _render_frame(env):
    frame = env.render()
    if frame is None: return None
    if hasattr(frame, "cpu"): frame = frame.cpu().numpy()
    if frame.ndim == 4: frame = frame[0]
    return frame.astype(np.uint8)


def run_episode(env, policy, preprocessor, postprocessor,
                device, task_str, max_steps=1000,
                save_frames=False, n_action_steps=10):
    policy.reset()
    policy.config.n_action_steps = n_action_steps
    obs, info = env.reset()
    done, step, success, frames = False, 0, False, []

    if save_frames:
        f = _render_frame(env)
        if f is not None: frames.append(f)

    while not done and step < max_steps:
        batch = extract_obs(obs, device=device, task_str=task_str)
        batch = preprocessor(batch)

        with torch.inference_mode():
            action = policy.select_action(batch)

        action = postprocessor(action)
        action_np = action.cpu().numpy()[0]

        obs, reward, terminated, truncated, info = env.step(action_np)

        if save_frames:
            f = _render_frame(env)
            if f is not None: frames.append(f)

        if isinstance(info, dict):
            raw = info.get("success", info.get("is_success", False))
            success = _scalar_bool(raw)

        done = _scalar_bool(terminated) or _scalar_bool(truncated) or success
        step += 1

    return success, step, frames


# ── video ─────────────────────────────────────────────────────────────────────

def save_video(frames, path, fps=10):
    if not frames: return
    try:
        import imageio
        imageio.mimwrite(str(path), frames, fps=fps, quality=7)
        print(f"  saved: {path.name}  ({len(frames)} frames)")
    except Exception as e1:
        try:
            import cv2
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for f in frames: writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
            writer.release()
        except Exception as e2:
            print(f"  video save failed: {e1} | {e2}")


# ── main ──────────────────────────────────────────────────────────────────────

def run_eval(checkpoint_dir, obj_idx, target_idx, stacked_on_idx,
             task_language, n_episodes=10, videos_dir=None,
             device="cuda", camera_hw=256, seed=0,
             max_steps=1000, n_action_steps=10):

    print(f"\n{'='*60}")
    print(f"  SmolVLA Eval  –  FlexiStack3-v0")
    print(f"  task         : {task_language}")
    print(f"  obj={obj_idx}  target={target_idx}  stacked_on={stacked_on_idx}")
    print(f"  checkpoint   : {checkpoint_dir}")
    print(f"{'='*60}\n")

    expected = get_model_input_keys(checkpoint_dir)
    if expected:
        print("Model input_features:")
        for k, v in expected.items():
            print(f"  {k}: {v}")
        print()

    policy, preprocessor, postprocessor = load_policy_and_processors(checkpoint_dir, device)

    print("Creating FlexiStack3-v0 environment...")
    env = make_env(obj_idx, target_idx, stacked_on_idx,
                   camera_hw=camera_hw, max_episode_steps=max_steps)

    if videos_dir:
        Path(videos_dir).mkdir(parents=True, exist_ok=True)

    obs_peek, _ = env.reset(seed=seed)
    print("\nObservation structure:")
    show_obs_structure(obs_peek)
    print()

    successes, lengths = [], []

    for ep in range(n_episodes):
        env.reset(seed=seed + ep)
        ok, n_steps, frames = run_episode(
            env, policy, preprocessor, postprocessor,
            device=device, task_str=task_language,
            max_steps=max_steps, save_frames=(videos_dir is not None),
            n_action_steps=n_action_steps,
        )
        successes.append(ok)
        lengths.append(n_steps)
        tag = "SUCCESS" if ok else "fail   "
        print(f"  Episode {ep+1:3d}/{n_episodes}: {tag}  ({n_steps} steps)")

        if videos_dir and frames:
            vpath = Path(videos_dir) / f"ep{ep:03d}_{'success' if ok else 'fail'}.mp4"
            save_video(frames, vpath)

    env.close()

    sr = np.mean(successes) * 100
    print(f"\n{'='*60}")
    print(f"  Success rate : {sr:.1f}%  ({sum(successes)}/{n_episodes})")
    print(f"  Avg steps    : {np.mean(lengths):.1f}")
    if videos_dir: print(f"  Videos       : {videos_dir}")
    print(f"{'='*60}\n")
    return sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/tmp/train/smolvla_flexi3/checkpoints/last/pretrained_model")
    ap.add_argument("--n_episodes",     type=int, default=10)
    ap.add_argument("--videos_dir",     default="/tmp/eval_videos_flexi3")
    ap.add_argument("--device",         default="cuda")
    ap.add_argument("--camera_hw",      type=int, default=256)
    ap.add_argument("--seed",           type=int, default=0)
    ap.add_argument("--max_steps",      type=int, default=1000)
    ap.add_argument("--n_action_steps", type=int, default=10)
    ap.add_argument("--obj_idx",        type=int, default=1,
                    help="0=red, 1=blue, 2=green")
    ap.add_argument("--target_idx",     type=int, default=0,
                    help="0=red, 1=blue, 2=green, 3=table")
    ap.add_argument("--stacked_on_idx", type=int, default=-1,
                    help="-1=flat, 0/1/2=obj starts on this cube")
    ap.add_argument("--task", default=None,
                    help="task string (auto-generated from obj/target if not set)")
    args = ap.parse_args()

    task = args.task or get_task_str(args.obj_idx, args.target_idx)

    run_eval(
        checkpoint_dir=args.checkpoint,
        obj_idx=args.obj_idx,
        target_idx=args.target_idx,
        stacked_on_idx=args.stacked_on_idx,
        task_language=task,
        n_episodes=args.n_episodes,
        videos_dir=args.videos_dir,
        device=args.device,
        camera_hw=args.camera_hw,
        seed=args.seed,
        max_steps=args.max_steps,
        n_action_steps=args.n_action_steps,
    )


if __name__ == "__main__":
    main()
