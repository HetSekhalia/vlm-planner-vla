#!/usr/bin/env python3
"""
Run a multi-step plan sequentially in FlexiStack3-v0, preserving physical state
between primitives so the env doesn't randomize between steps.

Usage (inside Docker):
    python eval_flexi3_chain.py \
        --checkpoint /tmp/train/smolvla_flexi3_v2_resume/checkpoints/last/pretrained_model \
        --n_episodes 5 \
        --videos_dir /tmp/eval_chain

Plan:
  Step 1: unstack red from blue → place on table
  Step 2: pick green → place on blue  (starts from state where step 1 left off)
"""

import argparse
import sys

sys.path.insert(0, "/lerobot")

import gymnasium as gym
import numpy as np
import torch
from pathlib import Path

import mani_skill.envs
import flexi_stack3_env


# ── helpers ───────────────────────────────────────────────────────────────────

def load_policy_and_processors(checkpoint_dir, device="cuda"):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    print(f"  Loading policy from {checkpoint_dir}...")
    policy = SmolVLAPolicy.from_pretrained(checkpoint_dir)
    policy.config.device = device
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=checkpoint_dir)
    return policy, preprocessor, postprocessor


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


def make_env(step_cfg, camera_hw=256, max_episode_steps=1000):
    return gym.make(
        "FlexiStack3-v0",
        obs_mode="rgb",
        control_mode="pd_joint_pos",
        render_mode="rgb_array",
        sensor_configs={
            "base_camera": {"width": camera_hw, "height": camera_hw},
            "hand_camera":  {"width": camera_hw, "height": camera_hw},
        },
        obj_idx=step_cfg["obj_idx"],
        target_idx=step_cfg["target_idx"],
        stacked_on_idx=step_cfg["stacked_on_idx"],
        max_episode_steps=max_episode_steps,
    )


def run_primitive(env, policy, preprocessor, postprocessor,
                  device, task_str, max_steps=1000,
                  save_frames=False, n_action_steps=10,
                  seed=0, carry_state=None):
    """
    Run one primitive.
    carry_state: if provided, overwrite env state after reset so the scene
                 continues from where the previous primitive left off.
    Returns (success, n_steps, frames, final_state_dict)
    """
    policy.reset()
    policy.config.n_action_steps = n_action_steps
    obs, info = env.reset(seed=seed)

    # inject cube positions from previous primitive, but keep arm at home
    if carry_state is not None:
        uenv = env.unwrapped
        # save home arm qpos from the fresh reset above
        home_qpos = uenv.agent.robot.get_qpos().clone()
        home_qvel = torch.zeros_like(home_qpos)
        # overwrite scene with carry_state (cube positions from step 1)
        uenv.set_state_dict(carry_state)
        # restore arm to home so policy starts from training-distribution pose
        uenv.agent.robot.set_qpos(home_qpos)
        uenv.agent.robot.set_qvel(home_qvel)
        obs = uenv.get_obs()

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

    # capture final state to pass to next primitive
    final_state = env.unwrapped.get_state_dict()
    return success, step, frames, final_state


# ── plan definition ───────────────────────────────────────────────────────────
# obj_idx:        0=red, 1=blue, 2=green
# target_idx:     0=red, 1=blue, 2=green, 3=table
# stacked_on_idx: -1=flat, 0/1/2=obj starts stacked on this cube

PLAN = [
    {
        "name":           "unstack green from red → table",
        "obj_idx":        2,
        "target_idx":     3,
        "stacked_on_idx": 0,
        "task_str":       "pick up the green cube and place it on the table",
    },
]


def run_chain(checkpoint_dir, n_episodes=5, videos_dir=None,
              device="cuda", camera_hw=256, seed=0,
              max_steps=1000, n_action_steps=10):

    print(f"\n{'='*60}")
    print(f"  FlexiStack3 Chain Eval  ({len(PLAN)} steps)")
    for i, s in enumerate(PLAN):
        print(f"    [{i+1}] {s['name']}")
    print(f"  checkpoint : {checkpoint_dir}")
    print(f"{'='*60}\n")

    policy, preprocessor, postprocessor = load_policy_and_processors(checkpoint_dir, device)

    if videos_dir:
        Path(videos_dir).mkdir(parents=True, exist_ok=True)

    episode_results = []

    for ep in range(n_episodes):
        print(f"\n── Episode {ep+1}/{n_episodes} ──")
        ep_success = True
        all_frames = []
        carry_state = None   # physical state passed between primitives

        for step_i, step_cfg in enumerate(PLAN):
            env = make_env(step_cfg, camera_hw=camera_hw, max_episode_steps=max_steps)

            ok, n_steps, frames, final_state = run_primitive(
                env, policy, preprocessor, postprocessor,
                device=device, task_str=step_cfg["task_str"],
                max_steps=max_steps, save_frames=(videos_dir is not None),
                n_action_steps=n_action_steps, seed=seed + ep,
                carry_state=carry_state,
            )
            env.close()

            all_frames.extend(frames)
            carry_state = final_state   # pass state to next step

            tag = "SUCCESS" if ok else "FAIL"
            print(f"  Step {step_i+1} [{step_cfg['name']}]: {tag}  ({n_steps} steps)")

            if not ok:
                ep_success = False
                break

        episode_results.append(ep_success)
        print(f"  → Episode {ep+1}: {'SUCCESS' if ep_success else 'fail'}")

        if videos_dir and all_frames:
            label = "success" if ep_success else "fail"
            vpath = Path(videos_dir) / f"ep{ep:03d}_{label}.mp4"
            save_video(all_frames, vpath)

    sr = np.mean(episode_results) * 100
    print(f"\n{'='*60}")
    print(f"  Chain success rate: {sr:.1f}%  ({sum(episode_results)}/{n_episodes})")
    if videos_dir: print(f"  Videos: {videos_dir}")
    print(f"{'='*60}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/tmp/train/smolvla_flexi3_v2_resume/checkpoints/last/pretrained_model")
    ap.add_argument("--n_episodes",     type=int, default=5)
    ap.add_argument("--videos_dir",     default="/tmp/eval_chain")
    ap.add_argument("--device",         default="cuda")
    ap.add_argument("--camera_hw",      type=int, default=256)
    ap.add_argument("--seed",           type=int, default=0)
    ap.add_argument("--max_steps",      type=int, default=1000)
    ap.add_argument("--n_action_steps", type=int, default=10)
    args = ap.parse_args()

    run_chain(
        checkpoint_dir=args.checkpoint,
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
