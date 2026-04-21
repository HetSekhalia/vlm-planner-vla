#!/usr/bin/env python3
"""
Collect demos for all 12 FlexiStack3 tasks using the ManiSkill motion planner.

Tasks (6 place-on-cube + 6 unstack-to-table):
  red→blue, red→green, blue→red, blue→green, green→red, green→blue
  red off blue→table, red off green→table, blue off red→table,
  blue off green→table, green off red→table, green off blue→table

Usage (inside Docker):
    python3 collect_flexi3.py \
        --n-trajs 200 \
        --out-dir /tmp/demos/FlexiStack3
"""

import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, "/lerobot")

import numpy as np
import sapien
import torch
import gymnasium as gym
from transforms3d.euler import euler2quat

import mani_skill.envs
import flexi_stack3_env   # registers FlexiStack3-v0
from flexi_stack3_env import get_task_str

from mani_skill.examples.motionplanning.panda.motionplanner import (
    PandaArmMotionPlanningSolver,
)
from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb,
    get_actor_obb,
)
from mani_skill.utils.wrappers.record import RecordEpisode


# ── all 12 tasks ──────────────────────────────────────────────────────────────
# (obj_idx, target_idx, stacked_on_idx, task_name)
TASKS = [
    # place-on-cube (flat init)
    (0, 1, -1, "red_on_blue"),
    (0, 2, -1, "red_on_green"),
    (1, 0, -1, "blue_on_red"),
    (1, 2, -1, "blue_on_green"),
    (2, 0, -1, "green_on_red"),
    (2, 1, -1, "green_on_blue"),
    # unstack-to-table (stacked init)
    (0, 3,  1, "red_off_blue"),
    (0, 3,  2, "red_off_green"),
    (1, 3,  0, "blue_off_red"),
    (1, 3,  2, "blue_off_green"),
    (2, 3,  0, "green_off_red"),
    (2, 3,  1, "green_off_blue"),
]


# ── motion planner helpers ────────────────────────────────────────────────────

FINGER_LENGTH = 0.025


def _find_free_table_xy(uenv, rng: np.random.Generator):
    """Sample a table position away from all cubes except obj_cube."""
    others = [
        c.pose.p[0, :2].cpu().numpy()
        for i, c in enumerate(uenv.cubes)
        if i != uenv.obj_idx
    ]
    for _ in range(200):
        x = float(rng.uniform(-0.12, 0.12))
        y = float(rng.uniform(-0.18, 0.18))
        cand = np.array([x, y])
        if all(np.linalg.norm(cand - p) > 0.09 for p in others):
            return cand
    return np.array([0.12, 0.15])   # fallback


def solve(env, seed=None, debug=False, vis=False):
    """Motion-planning solution for FlexiStack3-v0."""
    env.reset(seed=seed)
    assert env.unwrapped.control_mode in [
        "pd_joint_pos", "pd_joint_pos_vel",
    ], env.unwrapped.control_mode

    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
    )

    uenv       = env.unwrapped
    obj_cube   = uenv.obj_cube
    rng        = np.random.default_rng(seed)

    # ── grasp pose ────────────────────────────────────────────────────────────
    obb           = get_actor_obb(obj_cube)
    approaching   = np.array([0, 0, -1])
    target_closing = (
        uenv.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    )
    grasp_info    = compute_grasp_info_by_obb(
        obb, approaching=approaching,
        target_closing=target_closing, depth=FINGER_LENGTH,
    )
    closing, center = grasp_info["closing"], grasp_info["center"]
    grasp_pose      = uenv.agent.build_grasp_pose(approaching, closing, center)

    # search valid rotation
    angles = np.arange(0, np.pi * 2 / 3, np.pi / 2)
    angles = np.repeat(angles, 2)
    angles[1::2] *= -1
    for angle in angles:
        gp = grasp_pose * sapien.Pose(q=euler2quat(0, 0, angle))
        if planner.move_to_pose_with_screw(gp, dry_run=True) != -1:
            grasp_pose = gp
            break
    else:
        planner.close()
        return -1

    # ── reach → grasp → lift ─────────────────────────────────────────────────
    planner.move_to_pose_with_screw(grasp_pose * sapien.Pose([0, 0, -0.05]))
    planner.move_to_pose_with_screw(grasp_pose)
    planner.close_gripper()

    lift_pose = sapien.Pose([0, 0, 0.1]) * grasp_pose
    planner.move_to_pose_with_screw(lift_pose)

    # ── place ─────────────────────────────────────────────────────────────────
    if uenv.target_idx < 3:
        # stack on target cube
        goal_pose  = uenv.target_cube.pose * sapien.Pose(
            [0, 0, (uenv.cube_half_size[2] * 2).item()]
        )
        offset     = (goal_pose.p - obj_cube.pose.p).cpu().numpy()[0]
        align_pose = sapien.Pose(lift_pose.p + offset, lift_pose.q)
        planner.move_to_pose_with_screw(align_pose)
    else:
        # place on table
        txy        = _find_free_table_xy(uenv, rng)
        above_pose = sapien.Pose([txy[0], txy[1], 0.02 + 0.06], lift_pose.q)
        lower_pose = sapien.Pose([txy[0], txy[1], 0.02 + 0.01], lift_pose.q)
        planner.move_to_pose_with_screw(above_pose)
        planner.move_to_pose_with_screw(lower_pose)

    res = planner.open_gripper()
    planner.close()
    return res


# ── collection loop ───────────────────────────────────────────────────────────

def collect_task(obj_idx, target_idx, stacked_on_idx, task_name,
                 n_trajs, out_dir, seed_offset):
    task_str  = get_task_str(obj_idx, target_idx)
    task_dir  = os.path.join(out_dir, task_name)
    os.makedirs(task_dir, exist_ok=True)

    # Save task metadata
    meta = {
        "obj_idx":        obj_idx,
        "target_idx":     target_idx,
        "stacked_on_idx": stacked_on_idx,
        "task_str":       task_str,
    }
    with open(os.path.join(task_dir, "task_config.json"), "w") as f:
        json.dump(meta, f, indent=2)

    env = gym.make(
        "FlexiStack3-v0",
        obs_mode="none",
        control_mode="pd_joint_pos",
        render_mode=None,
        sim_backend="cpu",
        obj_idx=obj_idx,
        target_idx=target_idx,
        stacked_on_idx=stacked_on_idx,
    )
    env = RecordEpisode(
        env,
        output_dir=task_dir,
        trajectory_name="trajectory",
        save_video=False,
        source_type="motionplanning",
        source_desc=f"flexi_stack3_{task_name}",
    )

    successes = 0
    attempts  = 0

    while successes < n_trajs:
        seed = seed_offset + attempts
        attempts += 1
        try:
            res = solve(env, seed=seed, debug=False, vis=False)
            if res != -1 and res is not None:
                # Check last step success
                info = env.unwrapped.evaluate()
                raw  = info.get("success", False)
                ok   = bool(raw.item() if hasattr(raw, "item") else raw)
                if hasattr(raw, "__len__"):
                    ok = bool(raw[0].item() if hasattr(raw[0], "item") else raw[0])
            else:
                ok = False

            if ok:
                successes += 1
                if successes % 50 == 0 or successes <= 5:
                    print(f"    [{task_name}] {successes}/{n_trajs}"
                          f"  (attempts: {attempts},"
                          f" rate: {successes/attempts*100:.0f}%)")
            else:
                env.flush_trajectory(save=False)
        except Exception as e:
            print(f"    [{task_name}] attempt {attempts} error: {e}")
            try:
                env.flush_trajectory(save=False)
            except Exception:
                pass

    env.close()
    print(f"  ✓ {task_name}: {successes} demos saved to {task_dir}")
    return successes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trajs",     type=int, default=200,
                    help="demos per task (12 tasks total)")
    ap.add_argument("--out-dir",     default="/tmp/demos/FlexiStack3")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tasks",       default="all",
                    help="comma-separated task names or 'all'")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    tasks = TASKS
    if args.tasks != "all":
        wanted = set(args.tasks.split(","))
        tasks  = [t for t in TASKS if t[3] in wanted]

    print(f"Collecting {args.n_trajs} demos × {len(tasks)} tasks"
          f" → {args.out_dir}")

    total = 0
    for obj_idx, target_idx, stacked_on_idx, task_name in tasks:
        print(f"\n── {task_name} ──")
        n = collect_task(
            obj_idx, target_idx, stacked_on_idx, task_name,
            n_trajs=args.n_trajs,
            out_dir=args.out_dir,
            seed_offset=args.seed_offset,
        )
        total += n

    print(f"\nDone. {total} total demos in {args.out_dir}")


if __name__ == "__main__":
    main()
