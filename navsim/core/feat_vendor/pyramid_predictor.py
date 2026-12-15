"""Predict multi-scale camera features from feature history, actions and optional layouts."""
import importlib.util
from pathlib import Path
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint



import os
_JEPA = str(Path(__file__).parent)


def _load(name):
    spec = importlib.util.spec_from_file_location(f'_jepa_{name}', f'{_JEPA}/{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_acm = _load('ac_modules')
_lay = _load('layout_adapter')
ACBlock, PatchEmbed = _acm.ACBlock, _acm.PatchEmbed
CamLayoutAdapter = _lay.CamLayoutAdapter

LEVEL_GRIDS = ((116, 200), (58, 100), (29, 50), (15, 25))  # 1.0×（928×1600 输入）的 P3..P6
LEVEL_POOLS = (8, 4, 2, 1)
LEVEL_STRIDES = (8, 16, 32, 64)  # 各层相对原图的 stride（px / 格）


def pad_to_tokens(x, pool):
    """[..., h, w] → 右/下补零到 pool 整数倍 [..., ceil(h/p)*p, ceil(w/p)*p]。"""
    h, w = x.shape[-2:]
    Ph, Pw = math.ceil(h / pool) * pool, math.ceil(w / pool) * pool
    return F.pad(x, (0, Pw - w, 0, Ph - h)) if (Ph, Pw) != (h, w) else x


def crop_from_tokens(y, grid):
    """pad_to_tokens 的逆：[..., Ph, Pw] → [..., h, w]（取左上角）。"""
    h, w = grid
    return y[..., :h, :w]


def warp_feat(x, flow):
    """反向 warp：out(i,j) = x(i + flow_y, j + flow_x)（双线性，边界复制）。x [M,C,h,w]；flow [M,2,h,w]（x 在前，单位 = 格）。
    flow = 0 时采样点恰在格心，恒等（fp32 舍入误差 ≤ 1e-4）。"""
    M, C, h, w = x.shape
    ys = (torch.arange(h, device=x.device, dtype=torch.float32) + 0.5).view(1, h, 1)
    xs = (torch.arange(w, device=x.device, dtype=torch.float32) + 0.5).view(1, 1, w)
    gx = (xs + flow[:, 0].float()) / w * 2 - 1
    gy = (ys + flow[:, 1].float()) / h * 2 - 1
    return F.grid_sample(x.float(), torch.stack([gx, gy], -1), mode='bilinear', padding_mode='border', align_corners=False)


class PyramidPredictor(nn.Module):
    def __init__(
        self,
        level_grids=LEVEL_GRIDS,
        level_pools=LEVEL_POOLS,
        n_cams=6,
        in_chans=256,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        action_dim=3,
        enable_layout=True,
        layout_detail=None,
        residual=False,
        warp_levels=(),
        flow_px=32.0,
        assoc_layout=False,
        init_std=0.02,
        use_activation_checkpointing=False,
        level_strides=None,
    ):
        super().__init__()
        self.level_grids = [tuple(g) for g in level_grids]
        self.level_pools = [int(p) for p in level_pools]
        self.L = len(self.level_grids)
        self.n_cams, self.D = n_cams, embed_dim
        self.channels = (in_chans,) * self.L if isinstance(in_chans, int) else tuple(in_chans)
        assert len(self.channels) == self.L
        self.residual, self.init_std = residual, init_std
        self.warp_levels = tuple(sorted(int(l) for l in warp_levels))
        assert all(0 <= l < self.L for l in self.warp_levels), self.warp_levels
        self.flow_px = float(flow_px)
        self.level_strides = tuple(LEVEL_STRIDES if level_strides is None else level_strides)
        assert len(self.level_strides) == self.L and all(s > 0 for s in self.level_strides)
        self.use_activation_checkpointing = use_activation_checkpointing
        # 每层补零后的网格与 token 网格
        self.pad_grids, self.tok_grids = [], []
        for (h, w), p in zip(self.level_grids, self.level_pools):
            Hp, Wp = math.ceil(h / p), math.ceil(w / p)
            self.pad_grids.append((Hp * p, Wp * p))
            self.tok_grids.append((Hp, Wp))
        assert len(set(self.tok_grids)) == 1, f'四层 token 网格必须一致: {self.tok_grids}'
        self.Hp, self.Wp = self.tok_grids[0]
        self.n_tok = self.Hp * self.Wp  # 每 (相机, 层) 的 token 数
        self.tokens_per_frame = n_cams * self.L * self.n_tok

        self.patch_embed = nn.ModuleList([PatchEmbed(patch_size=p, in_chans=c, embed_dim=embed_dim) for p,c in zip(self.level_pools,self.channels)])
        self.cam_embed = nn.Parameter(torch.zeros(n_cams, 1, embed_dim))
        self.level_embed = nn.Parameter(torch.zeros(self.L, 1, embed_dim))
        self.action_encoder = nn.Linear(action_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [ACBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, qk_scale=None, drop=0.0,
                     act_layer=nn.GELU, wide_silu=True, attn_drop=0.0, drop_path=0.0,
                     norm_layer=lambda d: nn.LayerNorm(d, eps=1e-6), ada_cond_dim=embed_dim)
             for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.proj = nn.ModuleList([nn.Linear(embed_dim, c * p * p) for p,c in zip(self.level_pools,self.channels)])
        self.flow_proj = nn.ModuleDict({str(l): nn.Linear(embed_dim, 2 * self.level_pools[l] ** 2) for l in self.warp_levels})

        self.apply(self._init_weights)
        for i, blk in enumerate(self.blocks):
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))
            blk.mlp.fc2.weight.data.div_(math.sqrt(2.0 * (i + 1)))
        nn.init.trunc_normal_(self.cam_embed, std=init_std)
        nn.init.trunc_normal_(self.level_embed, std=init_std)
        if residual:
            for pj in self.proj:
                nn.init.zeros_(pj.weight)
                nn.init.zeros_(pj.bias)
        for l in self.warp_levels:  # 流场与 Δ 都零初始化 → 初始输出 = copy-last
            for pj in (self.flow_proj[str(l)], self.proj[l]):
                nn.init.zeros_(pj.weight)
                nn.init.zeros_(pj.bias)
        # layout adapter 必须在 apply(_init_weights) 之后构造（zero-init 不能被重新随机化）
        self.layout_adapter = None
        if enable_layout:
            self.layout_adapter = CamLayoutAdapter(
                (self.Hp, self.Wp), embed_dim, 3,
                detail=layout_detail or dict(hidden=64, dilations=(1, 2, 4), replace_main=True),
                token_pool=self.level_pools[0])
        # 关联通道（第 7 条）：与 detail 第一层同形状的卷积，输入 = 关联通道 pixel_unshuffle 后的 3·p² 通道；零初始化，构造在 adapter 之后
        self.layout_assoc = None
        if assoc_layout:
            ad = self.layout_adapter
            assert ad is not None and ad.replace_main, 'assoc_layout 需要 enable_layout 且 adapter 为 replace_main'
            c0 = ad.detail[0]
            with torch.random.fork_rng(devices=[]):  # 不消耗全局 CPU RNG：之后 DataLoader 的 worker 种子（相位采样）与不带关联通道的对照臂相同
                self.layout_assoc = nn.Conv2d(3 * ad.token_pool ** 2, c0.out_channels, kernel_size=c0.kernel_size, padding=c0.padding,
                                              dilation=c0.dilation)
            nn.init.zeros_(self.layout_assoc.weight)
            nn.init.zeros_(self.layout_assoc.bias)

        hh, ww = torch.meshgrid(torch.arange(self.Hp), torch.arange(self.Wp), indexing='ij')
        # 同一帧内 token 顺序: [cam][level][token]；RoPE 的 (h,w) 在四层、六相机间重复同一套 12×20 坐标
        self.register_buffer('frame_pos_h', hh.flatten().float().repeat(n_cams * self.L), persistent=False)
        self.register_buffer('frame_pos_w', ww.flatten().float().repeat(n_cams * self.L), persistent=False)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _assoc_layout_tokens(self, layout):
        """layout [B,T,N,6,H,W] → [B, T*N, n_tok, D]。主通道逐步复刻 ``CamLayoutAdapter.forward``（replace_main、画布 = cam_grid 不池化）的同一串算子，
        只在 detail 第一层卷积之后加上关联通道的 ``layout_assoc``（零初始化时加的是精确的 0）。"""
        ad = self.layout_adapter
        B, T, N, C, H, W = layout.shape
        p = ad.token_pool
        assert C == 6, f'assoc_layout 需要 6 通道 layout，收到 {C}'
        assert (H, W) == (ad.pooled_grid[0] * p, ad.pooled_grid[1] * p), (H, W, ad.pooled_grid, p)
        x = layout.reshape(B * T * N, C, H, W)
        h = ad.detail[0](F.pixel_unshuffle(x[:, :3].contiguous(), p)) + self.layout_assoc(F.pixel_unshuffle(x[:, 3:].contiguous(), p))
        for m in ad.detail[1:]:
            h = m(h)
        out = ad.zero_proj(h).flatten(2).transpose(1, 2)
        return out.reshape(B, T * N, -1, out.shape[-1])

    def _embed(self, feats, layout, B, T):
        """feats list[L] of [B,T,N,C,h_l,w_l]、layout [B,T,N,3|6,H,W] → token [B, T*tokens_per_frame, D]（forward / forward_step 共用）。"""
        N, D = self.n_cams, self.D
        lay = None
        if self.layout_adapter is not None:
            assert layout is not None
            if self.layout_assoc is None:
                # adapter 输入 [B, T', 3, H, W]：把 (T,N) 合成 T'，输出 [B, T*N, n_tok, D]
                lay = self.layout_adapter(layout.reshape(B, T * N, 3, *layout.shape[-2:]))
            else:
                lay = self._assoc_layout_tokens(layout)
            lay = lay.view(B, T, N, self.n_tok, D)

        toks = []  # list over level: [B,T,N,n_tok,D]
        for l, (x, p) in enumerate(zip(feats, self.level_pools)):
            h, w = self.level_grids[l]
            x = pad_to_tokens(x.reshape(B * T * N, self.channels[l], h, w), p)
            assert tuple(x.shape[-2:]) == self.pad_grids[l], (tuple(x.shape), self.pad_grids[l])
            t = self.patch_embed[l](x).view(B, T, N, self.n_tok, D)
            t = t + self.cam_embed.view(1, 1, N, 1, D) + self.level_embed[l].view(1, 1, 1, 1, D)
            if lay is not None:
                t = t + lay
            toks.append(t)
        x = torch.stack(toks, dim=3)  # [B,T,N,L,n_tok,D]
        return x.reshape(B, T * self.tokens_per_frame, D)

    def _decode(self, x, feats, B, T):
        """transformer 输出 token [B, T*tokens_per_frame, D] → list[L] of [B,T,N,C,h_l,w_l]（feats 只给 residual / warp 层当上一帧，同样 T 帧）。"""
        N, D = self.n_cams, self.D
        x = self.norm(x).view(B, T, N, self.L, self.n_tok, D)

        outs = []
        for l, p in enumerate(self.level_pools):
            h, w = self.level_grids[l]
            y = self.proj[l](x[:, :, :, l])  # [B,T,N,n_tok,C*p*p]
            y = y.reshape(B * T * N, self.Hp, self.Wp, -1).permute(0, 3, 1, 2)
            y = F.pixel_shuffle(y, p) if p > 1 else y
            y = crop_from_tokens(y, (h, w))
            if l in self.warp_levels:
                f = self.flow_proj[str(l)](x[:, :, :, l]).reshape(B * T * N, self.Hp, self.Wp, -1).permute(0, 3, 1, 2)
                f = F.pixel_shuffle(f, p) if p > 1 else f
                f = crop_from_tokens(f.float(), (h, w)) * (self.flow_px / self.level_strides[l])  # 单位：该层的格
                y = y + warp_feat(feats[l].reshape(B * T * N, self.channels[l], h, w), f)
            elif self.residual:
                y = y + feats[l].reshape(B * T * N, self.channels[l], h, w).to(y.dtype)
            outs.append(y.reshape(B, T, N, self.channels[l], h, w))
        return outs

    def forward(self, feats, actions, layout=None, return_kv_cache=False):
        """feats: list[L] of [B,T,N,C,h_l,w_l]；actions [B,T,A]；layout [B,T,N,3,H,W]（float 0..1，N 路相机；assoc_layout 时 6 通道）。
        返回 list[L] of [B,T,N,C,h_l,w_l]。

        ``return_kv_cache=True``：额外返回这次稠密前向顺带算出的逐层 post-RoPE K/V，``(outs, kv_cache)``，``kv_cache`` 是长 depth 的 list，
        每项 ``(k, v)`` 各 ``[B, H, T, tokens_per_frame, head_dim]``，可直接喂给 ``forward_step`` 续接（见其 docstring 的语义说明）。
        不传时与加这个参数之前逐位相同。"""
        B, T = actions.shape[:2]
        cond = self.action_encoder(actions)  # [B,T,D]
        x = self._embed(feats, layout, B, T)

        pos_d = torch.arange(T, device=x.device, dtype=torch.float32).repeat_interleave(self.tokens_per_frame)
        pos_h, pos_w = self.frame_pos_h.repeat(T), self.frame_pos_w.repeat(T)
        block_causal = (T, self.tokens_per_frame)
        kv_cache = [] if return_kv_cache else None
        for blk in self.blocks:
            if return_kv_cache:
                x, k, v = blk(x, pos_d, pos_h, pos_w, attn_mask=None, block_causal=block_causal, cond=cond, return_kv=True)
                H = k.shape[1]
                kv_cache.append((k.view(B, H, T, self.tokens_per_frame, -1), v.view(B, H, T, self.tokens_per_frame, -1)))
            elif self.use_activation_checkpointing and self.training:
                x = checkpoint(blk, x, pos_d, pos_h, pos_w, None, block_causal, cond, use_reentrant=False)
            else:
                x = blk(x, pos_d, pos_h, pos_w, attn_mask=None, block_causal=block_causal, cond=cond)
        outs = self._decode(x, feats, B, T)
        return (outs, kv_cache) if return_kv_cache else outs

    def forward_step(self, feats, actions, layout, pos, kv_cache):
        """Predict one frame and return the updated attention cache for incremental inference."""
        B, T = actions.shape[:2]
        assert T == 1 and all(f.shape[1] == 1 for f in feats), f'forward_step 只吃单帧，收到 T={T}'
        tpf = self.tokens_per_frame
        cond = self.action_encoder(actions)  # [B,1,D]
        x = self._embed(feats, layout, B, 1)
        pos_d = torch.full((tpf,), float(pos), device=x.device, dtype=torch.float32)
        new_cache = []
        for li, blk in enumerate(self.blocks):
            lc = kv_cache[li] if kv_cache is not None else None
            x, k, v = blk(x, pos_d, self.frame_pos_h, self.frame_pos_w, cond=cond, return_kv=True, kv_cache=lc)
            H = k.shape[1]
            k, v = k.view(B, H, 1, tpf, -1), v.view(B, H, 1, tpf, -1)
            new_cache.append((k, v) if lc is None else (torch.cat([lc[0].to(k.dtype), k], dim=2), torch.cat([lc[1].to(v.dtype), v], dim=2)))
        return self._decode(x, feats, B, 1), new_cache


def trim_kv_cache(kv_cache, keep):
    """只留最近 ``keep`` 帧的缓存（时间维是 dim 2）；``keep`` ≥ 现有帧数时原样返回。"""
    if kv_cache is None or kv_cache[0][0].shape[2] <= keep:
        return kv_cache
    return [(k[:, :, -keep:], v[:, :, -keep:]) for k, v in kv_cache]


def predictor_kwargs_from_args(a):
    """train_pred 的命令行参数 → PyramidPredictor 构造参数（评测加载 ckpt 时重建网络用）。"""
    kw = dict(level_pools=list(a['pools']), depth=a['depth'], enable_layout=not a['no_layout'],
              residual=bool(a.get('residual', False)), warp_levels=tuple(a.get('warp_levels') or ()))
    if a.get('assoc_layout'):
        kw['assoc_layout'] = True
    return kw


def uses_assoc_layout(ck):
    """ckpt（``load_predictor`` 返回的 dict）是否要 6 通道 layout（关联通道）。评测侧据此调 ``nusc_data.render_layout_cond(..., assoc=...)``。"""
    kw = ck.get('model_kwargs') or predictor_kwargs_from_args(ck['args'])
    return bool(kw.get('assoc_layout', False))


def sliding_rollout(predictor, feats, actions, layout, L, F):
    """全 horizon 滑动窗口 rollout（标准化空间）。

    ``feats``  list[4] of [B,T,N,C,h,w]，**只用前 L 帧作真实上下文**（后面的真实帧只在 loss 里当目标，从不进上下文）；
    ``actions`` [B,≥L+F-1,A]、``layout`` [B,≥L+F-1,N,3,H,W] 或 None：位置 t 的条件 = 帧 t→t+1 的动作 / 目标帧 t+1 的 layout，随窗口右移。
    - **窗口 0**：真实帧 0..L-1 一次稠密前向 → ``z_tf``（位置 p ↔ 帧 p+1，逐位置监督）。
    - **第 1 步**：复用窗口 0 最后一个位置的输出（帧 L），不额外前向。
    - **第 j≥2 步**：窗口 = 拼接序列 [真实 0..L-1, 预测 L..L+j-2] 的**最后 L 帧**（丢最旧、只追加最新预测，长度恒为 L），
      **喂给 predictor 前对整个上下文 detach**（TBPTT：各步计算图独立，梯度只流过这一步自己的前向），取最后位置 = 帧 L+j-1 的预测。
      这里取"拼接序列的最后 L 帧"，F>L 时后几步的窗口全是预测帧
      （= 闭环部署的纯自回归口径），不需要这个限制。
    返回 (z_tf, z_ar)：z_tf list[4] of [B,L,...]；z_ar list[4] of [B,F-1,...]（第 2..F 步，z_ar[:, i] ↔ 帧 L+1+i；F=1 时 0 帧）。
    预测拼回上下文时转回 feats 的 dtype（autocast 下 residual 层的输出是 bf16）。"""
    assert F >= 1 and actions.shape[1] >= L + F - 1, (F, L, tuple(actions.shape))
    lay = lambda a, b: layout[:, a:b] if layout is not None else None
    z_tf = predictor([f[:, :L] for f in feats], actions[:, :L], lay(0, L))
    seq = [torch.cat([f[:, :L], z[:, L - 1:L].to(f.dtype)], 1) for f, z in zip(feats, z_tf)]  # 真实 0..L-1 + 预测帧 L
    ar = []
    for j in range(2, F + 1):
        ctx = [s[:, j - 1:].detach() for s in seq]  # 最后 L 帧
        assert ctx[0].shape[1] == L, (ctx[0].shape, L, j)
        z = predictor(ctx, actions[:, j - 1:j - 1 + L], lay(j - 1, j - 1 + L))
        new = [x[:, -1:].to(s.dtype) for x, s in zip(z, seq)]
        ar.append(new)
        seq = [torch.cat([s, n], 1) for s, n in zip(seq, new)]
    z_ar = [torch.cat([a[l] for a in ar], 1) if ar else z_tf[l][:, :0].to(feats[l].dtype) for l in range(len(feats))]
    return z_tf, z_ar


def load_predictor(path, device='cuda'):
    """读 train_pred.py 存的 ckpt（``model`` / ``args`` / 可选 ``model_kwargs``）→ (eval 模式的 PyramidPredictor, ckpt dict)。
    ``model_kwargs`` 缺省时从 ``args`` 还原（旧 ckpt 没有 residual 这一项，按 False）。"""
    ck = torch.load(path, map_location='cpu', weights_only=True)
    kw = ck.get('model_kwargs') or predictor_kwargs_from_args(ck['args'])
    m = PyramidPredictor(**kw)
    m.load_state_dict(ck['model'], strict=True)
    return m.to(device).eval(), ck
