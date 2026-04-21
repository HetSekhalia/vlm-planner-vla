#!/usr/bin/env python3
"""
FlexiStack3-v0: 3-cube flexible pick-and-place for Franka Panda (wristcam).

Cubes:
  cubeA = red   (idx 0)
  cubeB = blue  (idx 1)
  cubeC = green (idx 2)

Task parameters:
  obj_idx      : which cube to pick (0/1/2)
  target_idx   : 0/1/2 → place on that cube  |  3 → place on table
  stacked_on_idx: -1 = all cubes start flat on table
                  0/1/2 = obj starts stacked on top of this cube (unstack tasks)

Usage:
    import flexi_stack3_env          # registers FlexiStack3-v0
    env = gym.make("FlexiStack3-v0", obj_idx=0, target_idx=1)
"""

import numpy as np
import torch
import sapien

from mani_skill.agents.robots import Panda
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.utils import randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose


CUBE_NAMES  = ["red", "blue", "green"]
CUBE_COLORS = [[1, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1]]


def get_task_str(obj_idx: int, target_idx: int) -> str:
    obj = CUBE_NAMES[obj_idx]
    if target_idx < 3:
        target = CUBE_NAMES[target_idx]
        return f"pick up the {obj} cube and place it on top of the {target} cube"
    else:
        return f"pick up the {obj} cube and place it on the table"


@register_env("FlexiStack3-v0", max_episode_steps=300)
class FlexiStack3Env(BaseEnv):

    SUPPORTED_ROBOTS      = ["panda_wristcam"]
    SUPPORTED_REWARD_MODES = ["none", "sparse"]
    agent: Panda

    def __init__(
        self, *args,
        robot_uids="panda_wristcam",
        obj_idx: int = 0,
        target_idx: int = 1,
        stacked_on_idx: int = -1,
        robot_init_qpos_noise: float = 0.02,
        **kwargs,
    ):
        assert 0 <= obj_idx <= 2
        assert 0 <= target_idx <= 3
        assert obj_idx != target_idx, "obj and target must differ"
        if stacked_on_idx >= 0:
            assert target_idx == 3, "stacked_on_idx only valid when target is table (3)"
            assert stacked_on_idx != obj_idx
        self.obj_idx           = obj_idx
        self.target_idx        = target_idx
        self.stacked_on_idx    = stacked_on_idx
        self.robot_init_qpos_noise = robot_init_qpos_noise
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    # ── cameras ──────────────────────────────────────────────────────────────

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.4], target=[-0.05, 0, 0.1])
        return [CameraConfig("base_camera", pose, 256, 256, np.pi / 2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.6, 0.7, 0.6], [0.0, 0.0, 0.35])
        return CameraConfig("render_camera", pose, 512, 512, 1, 0.01, 100)

    # ── scene ─────────────────────────────────────────────────────────────────

    def _load_scene(self, options: dict):
        self.cube_half_size = common.to_tensor([0.02] * 3)
        self.table_scene = TableSceneBuilder(
            env=self, robot_init_qpos_noise=self.robot_init_qpos_noise
        )
        self.table_scene.build()

        self.cubes = []
        for i in range(3):
            cube = actors.build_cube(
                self.scene,
                half_size=0.02,
                color=CUBE_COLORS[i],
                name=f"cube{CUBE_NAMES[i].capitalize()}",
                initial_pose=sapien.Pose(p=[i * 2.0, 0, 0.2]),
            )
            self.cubes.append(cube)

        # Named aliases expected by PandaArmMotionPlanningSolver helpers
        self.cubeA = self.cubes[0]   # red
        self.cubeB = self.cubes[1]   # blue
        self.cubeC = self.cubes[2]   # green

        self.obj_cube    = self.cubes[self.obj_idx]
        self.target_cube = self.cubes[self.target_idx] if self.target_idx < 3 else None

    # ── episode init ──────────────────────────────────────────────────────────

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)

            region  = [[-0.1, -0.2], [0.1, 0.2]]
            sampler = randomization.UniformPlacementSampler(
                bounds=region, batch_size=b, device=self.device
            )
            radius = torch.linalg.norm(torch.tensor([0.02, 0.02])) + 0.01

            # Cubes that need independent floor positions
            if self.stacked_on_idx >= 0:
                # obj stacks on stacked_on → only 2 floor positions needed
                floor_indices = [i for i in range(3) if i != self.obj_idx]
            else:
                floor_indices = [0, 1, 2]

            positions = {}
            for k, idx in enumerate(floor_indices):
                positions[idx] = sampler.sample(radius, 100, verbose=(k == 0))

            for i, cube in enumerate(self.cubes):
                xyz = torch.zeros((b, 3), device=self.device)
                qs  = randomization.random_quaternions(
                    b, device=self.device,
                    lock_x=True, lock_y=True, lock_z=False,
                )
                if i == self.obj_idx and self.stacked_on_idx >= 0:
                    xyz[:, :2] = positions[self.stacked_on_idx]
                    xyz[:, 2]  = 0.02 * 3        # on top of stacked_on cube
                else:
                    xyz[:, :2] = positions[i]
                    xyz[:, 2]  = 0.02
                cube.set_pose(Pose.create_from_pq(p=xyz, q=qs))

    # ── success ───────────────────────────────────────────────────────────────

    def evaluate(self):
        obj_pos        = self.obj_cube.pose.p
        is_static      = self.obj_cube.is_static(lin_thresh=1e-2, ang_thresh=0.5)
        is_grasped     = self.agent.is_grasping(self.obj_cube)

        if self.target_idx < 3:
            offset  = obj_pos - self.target_cube.pose.p
            xy_ok   = (
                torch.linalg.norm(offset[..., :2], dim=1)
                <= torch.linalg.norm(2 * self.cube_half_size[:2]) + 0.005
            )
            z_ok    = torch.abs(offset[..., 2]) > 0.02
            success = xy_ok & z_ok & is_static & (~is_grasped)
        else:
            on_table = torch.abs(obj_pos[..., 2] - 0.02) < 0.015
            not_on_any = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            for i, cube in enumerate(self.cubes):
                if i == self.obj_idx:
                    continue
                off     = obj_pos - cube.pose.p
                xy_near = (
                    torch.linalg.norm(off[..., :2], dim=1)
                    <= torch.linalg.norm(2 * self.cube_half_size[:2]) + 0.005
                )
                z_above = off[..., 2] > 0.02
                not_on_any = not_on_any & ~(xy_near & z_above)
            success = on_table & not_on_any & is_static & (~is_grasped)

        return {"success": success.bool()}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if "state" in self.obs_mode:
            for i, cube in enumerate(self.cubes):
                obs[f"cube{CUBE_NAMES[i].capitalize()}_pose"] = cube.pose.raw_pose
        return obs
