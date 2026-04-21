#!/usr/bin/env python3
"""
Convert FlexiStack3 combined.h5 → LeRobot v3.0 dataset format.

Usage (inside Docker):
    python3 convert_flexi3_to_lerobot.py \
        --traj-path /tmp/demos/FlexiStack3/combined.h5 \
        --output-dir /tmp/lerobot_datasets/flexi_stack3
"""

import argparse
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torchvision.io as tvio


FPS        = 30
CHUNK_SIZE = 1000
CAMERAS    = ["observation.images.image", "observation.images.image2"]
CAM_KEYS   = ["base_camera", "hand_camera"]


# ── helpers ───────────────────────────────────────────────────────────────────

def save_video(frames_uint8: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = torch.from_numpy(frames_uint8.astype(np.uint8))
    tvio.write_video(str(path), t, fps=FPS, video_codec="libx264",
                     options={"crf": "18", "preset": "fast"})


def compute_stats(arr: np.ndarray) -> dict:
    if arr.ndim == 1:
        arr = arr[:, None]
    return {
        "mean":  arr.mean(0).tolist(),
        "std":   arr.std(0).tolist(),
        "min":   arr.min(0).tolist(),
        "max":   arr.max(0).tolist(),
        "count": [len(arr)] * arr.shape[1],
    }


def img_stats_approx(n_frames: int, H: int, W: int) -> dict:
    return {
        "mean":  [0.5, 0.5, 0.5],
        "std":   [0.25, 0.25, 0.25],
        "min":   [0.0, 0.0, 0.0],
        "max":   [1.0, 1.0, 1.0],
        "count": [n_frames * H * W] * 3,
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-path",  required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    out = Path(args.output_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    src       = h5py.File(args.traj_path, "r")
    traj_keys = sorted(src.keys(), key=lambda k: int(k.split("_")[1]))
    n_eps     = len(traj_keys)
    print(f"Converting {n_eps} episodes...")

    ep_meta              = []
    all_rows             = []
    global_action_list   = []
    global_state_list    = []
    task_index_map       = {}   # task_str → int index
    frame_offset         = 0
    H, W                 = 256, 256

    for ep_idx, key in enumerate(traj_keys):
        traj    = src[key]
        actions = traj["actions"][:]
        qpos    = traj["obs/agent/qpos"][:]
        task_str = str(traj["task_str"][()].decode()
                       if isinstance(traj["task_str"][()], bytes)
                       else traj["task_str"][()])

        if actions.ndim == 3: actions = actions[:, 0]
        if qpos.ndim    == 3: qpos    = qpos[:, 0]
        T = len(actions)

        # Task index
        if task_str not in task_index_map:
            task_index_map[task_str] = len(task_index_map)
        task_idx = task_index_map[task_str]

        chunk_idx = ep_idx // CHUNK_SIZE
        file_idx  = ep_idx % CHUNK_SIZE

        # Videos
        for cam_key, feat_name in zip(CAM_KEYS, CAMERAS):
            rgb = traj[f"obs/sensor_data/{cam_key}/rgb"][:]
            if rgb.ndim == 5: rgb = rgb[:, 0]
            vid_path = (out / "videos" / feat_name
                        / f"chunk-{chunk_idx:03d}" / f"file-{file_idx:03d}.mp4")
            save_video(rgb, vid_path)
            H, W = rgb.shape[1], rgb.shape[2]

        ep_action_stats = compute_stats(actions)
        ep_state_stats  = compute_stats(qpos)
        global_action_list.append(actions)
        global_state_list.append(qpos)

        ts = np.arange(T, dtype=np.float32) / FPS

        ep_meta.append({
            "episode_index":      ep_idx,
            "data/chunk_index":   chunk_idx,
            "data/file_index":    0,
            "dataset_from_index": frame_offset,
            "dataset_to_index":   frame_offset + T,
            "tasks":              [task_str],
            "length":             T,
            **{f"videos/{c}/chunk_index":    chunk_idx for c in CAMERAS},
            **{f"videos/{c}/file_index":     file_idx  for c in CAMERAS},
            **{f"videos/{c}/from_timestamp": 0.0       for c in CAMERAS},
            **{f"videos/{c}/to_timestamp":   ts[-1]    for c in CAMERAS},
            "stats/action/min":   ep_action_stats["min"],
            "stats/action/max":   ep_action_stats["max"],
            "stats/action/mean":  ep_action_stats["mean"],
            "stats/action/std":   ep_action_stats["std"],
            "stats/action/count": ep_action_stats["count"],
            "stats/observation.state/min":   ep_state_stats["min"],
            "stats/observation.state/max":   ep_state_stats["max"],
            "stats/observation.state/mean":  ep_state_stats["mean"],
            "stats/observation.state/std":   ep_state_stats["std"],
            "stats/observation.state/count": ep_state_stats["count"],
            **{f"stats/{c}/min":   img_stats_approx(T, H, W)["min"]   for c in CAMERAS},
            **{f"stats/{c}/max":   img_stats_approx(T, H, W)["max"]   for c in CAMERAS},
            **{f"stats/{c}/mean":  img_stats_approx(T, H, W)["mean"]  for c in CAMERAS},
            **{f"stats/{c}/std":   img_stats_approx(T, H, W)["std"]   for c in CAMERAS},
            **{f"stats/{c}/count": img_stats_approx(T, H, W)["count"] for c in CAMERAS},
            "stats/timestamp/min":   [float(ts.min())],
            "stats/timestamp/max":   [float(ts.max())],
            "stats/timestamp/mean":  [float(ts.mean())],
            "stats/timestamp/std":   [float(ts.std())],
            "stats/timestamp/count": [T],
            "stats/frame_index/min":   [0],
            "stats/frame_index/max":   [T - 1],
            "stats/frame_index/mean":  [float((T - 1) / 2)],
            "stats/frame_index/std":   [float(np.arange(T).std())],
            "stats/frame_index/count": [T],
            "stats/episode_index/min":   [ep_idx],
            "stats/episode_index/max":   [ep_idx],
            "stats/episode_index/mean":  [float(ep_idx)],
            "stats/episode_index/std":   [0.0],
            "stats/episode_index/count": [T],
            "stats/index/min":   [frame_offset],
            "stats/index/max":   [frame_offset + T - 1],
            "stats/index/mean":  [float(frame_offset + (T - 1) / 2)],
            "stats/index/std":   [float(np.arange(frame_offset, frame_offset + T).std())],
            "stats/index/count": [T],
            "stats/task_index/min":   [task_idx],
            "stats/task_index/max":   [task_idx],
            "stats/task_index/mean":  [float(task_idx)],
            "stats/task_index/std":   [0.0],
            "stats/task_index/count": [T],
            "meta/episodes/chunk_index": chunk_idx,
            "meta/episodes/file_index":  0,
        })

        for t in range(T):
            all_rows.append({
                "action":            actions[t].tolist(),
                "observation.state": qpos[t].tolist(),
                "timestamp":         float(t / FPS),
                "frame_index":       t,
                "episode_index":     ep_idx,
                "index":             frame_offset + t,
                "task_index":        task_idx,
                "task":              task_str,
            })

        frame_offset += T

        if (ep_idx + 1) % 200 == 0 or ep_idx < 5:
            print(f"  episode {ep_idx + 1}/{n_eps}  task: {task_str[:50]}")

    src.close()
    total_frames = frame_offset
    n_tasks      = len(task_index_map)

    # ── data parquets ─────────────────────────────────────────────────────────
    df = pd.DataFrame(all_rows)
    df["action"]            = df["action"].apply(np.array)
    df["observation.state"] = df["observation.state"].apply(np.array)
    df["timestamp"]         = df["timestamp"].astype("float32")
    df["task"]              = df["task"].astype("string")

    for chunk_idx in range((n_eps + CHUNK_SIZE - 1) // CHUNK_SIZE):
        ep_start  = chunk_idx * CHUNK_SIZE
        ep_end    = min(ep_start + CHUNK_SIZE, n_eps)
        mask      = (df["episode_index"] >= ep_start) & (df["episode_index"] < ep_end)
        chunk_df  = df[mask].copy()
        p         = out / "data" / f"chunk-{chunk_idx:03d}" / "file-000.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        chunk_df.to_parquet(str(p), index=False)
    print(f"Wrote {len(df)} frame rows")

    # ── meta/episodes parquets ────────────────────────────────────────────────
    ep_df = pd.DataFrame(ep_meta)
    for chunk_idx in range((n_eps + CHUNK_SIZE - 1) // CHUNK_SIZE):
        ep_start = chunk_idx * CHUNK_SIZE
        ep_end   = min(ep_start + CHUNK_SIZE, n_eps)
        chunk_ep = ep_df[ep_df["episode_index"].between(ep_start, ep_end - 1)]
        p = out / "meta" / "episodes" / f"chunk-{chunk_idx:03d}" / "file-000.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        chunk_ep.to_parquet(str(p), index=False)

    # ── meta/tasks.parquet ────────────────────────────────────────────────────
    # task string is the index, task_index is the value (matches StackCube format)
    tasks_df = pd.DataFrame(
        {"task_index": list(task_index_map.values())},
        index=pd.Index(list(task_index_map.keys()), name=None),
    )
    tasks_df.index.name = None
    (out / "meta").mkdir(exist_ok=True)
    tasks_df.to_parquet(str(out / "meta" / "tasks.parquet"))

    # ── meta/stats.json ───────────────────────────────────────────────────────
    all_actions = np.concatenate(global_action_list, axis=0)
    all_states  = np.concatenate(global_state_list,  axis=0)
    stats = {
        "action":            compute_stats(all_actions),
        "observation.state": compute_stats(all_states),
        **{c: img_stats_approx(total_frames, H, W) for c in CAMERAS},
    }
    (out / "meta" / "stats.json").write_text(json.dumps(stats, indent=2))

    # ── meta/info.json ────────────────────────────────────────────────────────
    action_dim = all_actions.shape[1]
    state_dim  = all_states.shape[1]
    n_chunks   = (n_eps + CHUNK_SIZE - 1) // CHUNK_SIZE
    info = {
        "codebase_version": "v3.0",
        "robot_type":       "panda",
        "total_episodes":   n_eps,
        "total_frames":     total_frames,
        "total_tasks":      n_tasks,
        "total_videos":     n_eps * len(CAMERAS),
        "total_chunks":     n_chunks,
        "chunks_size":      CHUNK_SIZE,
        "fps":              FPS,
        "data_files_size_in_mb": int(
            sum(p.stat().st_size for p in (out / "data").rglob("*.parquet")) / 1e6
        ) + 1,
        "splits":    {"train": f"0:{n_eps}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "action": {
                "dtype": "float32", "shape": [action_dim], "fps": float(FPS),
                "names": [f"action_{i}" for i in range(action_dim)],
            },
            "observation.state": {
                "dtype": "float32", "shape": [state_dim], "fps": float(FPS),
                "names": [f"joint_{i}" for i in range(state_dim)],
            },
            "timestamp":     {"dtype": "float32", "shape": [1], "names": None, "fps": float(FPS)},
            "frame_index":   {"dtype": "int64",   "shape": [1], "names": None, "fps": float(FPS)},
            "episode_index": {"dtype": "int64",   "shape": [1], "names": None, "fps": float(FPS)},
            "index":         {"dtype": "int64",   "shape": [1], "names": None, "fps": float(FPS)},
            "task_index":    {"dtype": "int64",   "shape": [1], "names": None, "fps": float(FPS)},
            "task":          {"dtype": "string",  "shape": [1], "names": None, "fps": float(FPS)},
            "observation.images.image": {
                "dtype": "video", "shape": [H, W, 3], "fps": float(FPS),
                "names": ["height", "width", "channels"],
                "info": {"video.fps": float(FPS), "video.height": H, "video.width": W,
                         "video.channels": 3, "video.codec": "h264",
                         "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                         "has_audio": False},
            },
            "observation.images.image2": {
                "dtype": "video", "shape": [H, W, 3], "fps": float(FPS),
                "names": ["height", "width", "channels"],
                "info": {"video.fps": float(FPS), "video.height": H, "video.width": W,
                         "video.channels": 3, "video.codec": "h264",
                         "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                         "has_audio": False},
            },
        },
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2))

    print(f"\nDone. Dataset at {out}")
    print(f"  episodes : {n_eps}")
    print(f"  frames   : {total_frames}")
    print(f"  tasks    : {n_tasks}")
    for ts, ti in sorted(task_index_map.items(), key=lambda x: x[1]):
        print(f"    [{ti}] {ts}")


if __name__ == "__main__":
    main()
