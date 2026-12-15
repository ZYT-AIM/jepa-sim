"""Project scene geometry into cameras at a simulated ego pose."""
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from pyquaternion import Quaternion

from . import common
from .sim_pose import SimPose

_FEAT = os.path.join(common.CODE_ROOT, 'feat')
if _FEAT not in sys.path:
    sys.path.insert(0, _FEAT)
import nusc_data as nd  # noqa: E402
from nusc_map import MapVectors  # noqa: E402

IDENTITY_ATOL = 1e-9    # 仿真位姿与日志激光时刻位姿的差小于 1 nm 就当作恒等


def pose_to_matrix(pose: SimPose) -> np.ndarray:
    """SimPose（ego 在 global 下的 t, q）→ 4×4 ego2global（float64）。"""
    T = np.eye(4)
    T[:3, :3] = Quaternion(pose.e2g_q).rotation_matrix
    T[:3, 3] = np.asarray(pose.e2g_t, dtype=np.float64)
    return T


class SimLayoutRenderer:
    """infos：`UniADValData.infos`（全局 info 下标 → token），SimPose 的 tmpl_idx / cmd_idx 就是这个下标。"""

    def __init__(self, infos, nd_index=None, map_vecs=None):
        self.infos = infos
        self.idx = nd_index if nd_index is not None else nd.build_index()
        self.map_vecs = map_vecs if map_vecs is not None else MapVectors()

    def nd_frame(self, info_idx: int) -> dict:
        return self.idx['frames'][self.infos[info_idx]['token']]

    def sim_frame(self, pose: SimPose, force_compose: bool = False) -> Tuple[dict, dict]:
        """返回 (fr_sim, fr_map)：fr_sim = 仿真位姿下的合成 nusc 帧（可直接喂 `nd.render_layout` / `nd.boxes_in_ego`），
        fr_map = 取地图折线用的日志关键帧。force_compose=True 时即使是恒等位姿也走矩阵合成（只给自检用）。"""
        fr = self.nd_frame(pose.tmpl_idx)
        E_sim = pose_to_matrix(pose)
        E_l = fr['ego2global']
        same = (not force_compose) and bool(np.allclose(E_sim, E_l, rtol=0.0, atol=IDENTITY_ATOL))
        if same:
            return fr, self.nd_frame(pose.cmd_idx)
        rel = np.linalg.inv(E_l)
        cams = {ch: dict(c, ego2global=E_sim @ rel @ c['ego2global']) for ch, c in fr['cams'].items()}
        return dict(fr, ego2global=E_sim, cams=cams), self.nd_frame(pose.cmd_idx)

    def render(self, pose: SimPose, with_map: bool = True, force_compose: bool = False) -> np.ndarray:
        """仿真位姿下的 6 路 filled layout，uint8 [6,3,H,W]。with_map=False = "不画地图"变体（只画框）。"""
        fr_sim, fr_map = self.sim_frame(pose, force_compose)
        mv = self.map_vecs.for_frame(fr_map) if with_map else None
        return nd.render_layout(fr_sim, map_vec=mv)

    def render_cond(self, pose_prev: SimPose, pose_tgt: SimPose, with_map: bool = True, assoc: bool = False,
                    force_compose: bool = False) -> np.ndarray:
        """预测器条件（``nd.render_layout_cond`` 的仿真位姿版）：assoc=False 时就是 ``render(pose_tgt, with_map)``，uint8 [6,3,H,W]；
        assoc=True 时 [6,6,H,W]，后 3 通道 = 关联通道：上一步（pose_prev 时间对齐的日志帧）的框画进**仿真位姿下**目标帧的相机，
        只画两帧都在场的实例。pose_prev 只用它的 ``tmpl_idx``（其他 agent 按日志回放，与自车位姿无关）；恒等位姿时与训练的
        ``nd.render_layout_cond(kf[i], kf[i+1], assoc=True)`` 逐字节相同（test_layout_reproject 检查）。"""
        fr_sim, fr_map = self.sim_frame(pose_tgt, force_compose)
        mv = self.map_vecs.for_frame(fr_map) if with_map else None
        return nd.render_layout_cond(self.nd_frame(pose_prev.tmpl_idx), fr_sim, map_vec=mv, assoc=assoc)

    def rollout_conditions(self, poses: List[SimPose], with_map: bool = True) -> Dict[str, np.ndarray]:
        """poses = k=0..K 的仿真位姿（k=0 为锚帧）。返回第 i 步（i=0..K-1，预测帧 i+1）的条件：
        actions[i] = poses[i]→poses[i+1] 的自车相对位姿 [dx,dy,dyaw]（前一帧 ego 系，训练口径，见 ``sim_relative_actions``）；
        layouts[i] = render(poses[i+1])。与 a_eval.ARSource.rollout 的约定一致（窗口第 i 帧的 action = nds[i]→nds[i+1]，layout = nds[i+1]）。"""
        return dict(actions=sim_relative_actions(poses),
                    layouts=np.stack([self.render(p, with_map) for p in poses[1:]]))


def sim_relative_actions(poses: List[SimPose]) -> np.ndarray:
    """Compute pose changes in the previous ego frame as [dx, dy, dyaw]."""
    E = [pose_to_matrix(p) for p in poses]
    out = []
    for e0, e1 in zip(E[:-1], E[1:]):
        T = np.linalg.inv(e0) @ e1
        out.append([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])])
    return np.asarray(out, np.float32).reshape(-1, 3)
