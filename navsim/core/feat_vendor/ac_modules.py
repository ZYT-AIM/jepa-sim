"""Attention and patch embedding adapted from facebookresearch/vjepa2.

The caller supplies token coordinates for multi-camera rotary embeddings.
See licenses/V-JEPA2-MIT.txt for the upstream notice.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath


def build_action_block_causal_attention_mask(
    T: int, tokens_per_frame: int, local_window_time: int | None = None
) -> torch.Tensor:
    """Allow attention to the current frame and earlier frames within the optional window."""
    N_T = tokens_per_frame
    N = T * N_T
    mask = torch.zeros(N, N).bool()
    mask_block = torch.ones(N_T, N_T).bool()
    window = T if local_window_time is None else int(local_window_time)

    for t1 in range(T):
        for t2 in range(max(0, t1 - window + 1), t1 + 1):
            mask[t1 * N_T : (t1 + 1) * N_T, t2 * N_T : (t2 + 1) * N_T] = mask_block

    return mask


def rotate_queries_or_keys(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """对 x[..., N, D] 的最后一维做 RoPE 旋转, pos 为每个 token 的标量位置([N] 或可广播到 x[..., N])。"""
    D = x.size(-1)
    assert D % 2 == 0, 'Embedding dimension must be a multiple of 2 for block matrix rotation'

    # -- compute angle for each position
    # 与官方唯一的数值差别: 角度在 fp32 下计算再 cast 回 x.dtype。官方用 x.dtype(bf16 autocast 下即 bf16),
    # 官方网格仅 16×16 尚可; 本任务 RoPE 公共网格宽达 60, pos·omega≈60 rad 在 bf16 下分辩率约 0.25 rad,
    # 会破坏相对位置性质。结构/公式不变。
    omega = torch.arange(D // 2, dtype=torch.float32, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = torch.einsum('..., f -> ... f', pos.to(torch.float32), omega)  # (..., N, D/2), outer product

    # -- build rotation matrix and apply (官方注释给出的修正版: 频率按相邻对 interleave)
    emb_sin = freq.sin().repeat_interleave(2, dim=-1).to(x.dtype)  # (..., N, D)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1).to(x.dtype)  # (..., N, D)

    # --
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1)
    y = y.flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self, in_features, hidden_features=None, out_features=None, act_layer=nn.SiLU, drop=0.0, wide_silu=True
    ):
        super().__init__()
        out_features = out_features or in_features
        swiglu_hidden_features = hidden_features = hidden_features or in_features
        if wide_silu:
            swiglu_hidden_features = int(2 * hidden_features / 3)
            align_as = 8
            swiglu_hidden_features = (swiglu_hidden_features + align_as - 1) // align_as * align_as
        self.fc1 = nn.Linear(in_features, swiglu_hidden_features)
        # 官方命名保持不变(fc2 为 gate 分支, fc3 为输出投影); ``_rescale_blocks`` 对 fc2 缩放与官方一致
        self.fc2 = nn.Linear(in_features, swiglu_hidden_features)
        self.act = act_layer()
        self.fc3 = nn.Linear(swiglu_hidden_features, out_features)

    def forward(self, x):
        x1 = self.fc1(x)
        x2 = self.fc2(x)
        hidden = F.silu(x1) * x2
        return self.fc3(hidden)


class ACRoPEAttention(nn.Module):
    """Action-conditioned RoPE attention(官方 ``ACRoPEAttention``, 位置改为显式传入)。

    head_dim 按官方切成 d/h/w 三段(各 ``2*((head_dim//3)//2)`` 维)分别旋转, 余下维度不旋转。
    条件 token(action/state/navi)由 predictor 传入 ``pos_h = pos_w = 0``, 只有 d(时间)维实际被旋转。
    """

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_sdpa=True,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        # --
        self.d_dim = int(2 * ((head_dim // 3) // 2))
        self.h_dim = int(2 * ((head_dim // 3) // 2))
        self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.is_causal = is_causal

    def _rope_qk(self, q, k, pos_d, pos_h, pos_w):
        """对 q/k 施加 d/h/w 三维 RoPE(整段前向与单帧增量前向共用, 保证两条路的旋转逐位一致)。"""
        s = 0
        # Rotate depth (time)
        qd = rotate_queries_or_keys(q[..., s : s + self.d_dim], pos=pos_d)
        kd = rotate_queries_or_keys(k[..., s : s + self.d_dim], pos=pos_d)
        s += self.d_dim
        # Rotate height dim
        qh = rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=pos_h)
        kh = rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=pos_h)
        s += self.h_dim
        # Rotate width dim
        qw = rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=pos_w)
        kw = rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=pos_w)
        s += self.w_dim

        # Combine rotated dimension
        if s < self.head_dim:
            qr = q[..., s:]
            kr = k[..., s:]
            q = torch.cat([qd, qh, qw, qr], dim=-1)
            k = torch.cat([kd, kh, kw, kr], dim=-1)
        else:
            q = torch.cat([qd, qh, qw], dim=-1)
            k = torch.cat([kd, kh, kw], dim=-1)
        return q, k

    def forward(self, x, pos_d, pos_h, pos_w, attn_mask=None, block_causal=None, return_kv=False, kv_cache=None):
        """Args:
            x: [B, N, C]; pos_*: [N] 逐 token 位置(frame token 的 h/w 已归一到公共网格, 条件 token 为 0)。
            attn_mask: 官方路径, 稠密 bool mask [N, N](``build_action_block_causal_attention_mask``)。
            block_causal: ``(T, tokens_per_frame)``; 给定时用【逐帧分块】实现同一个块因果 mask:
                帧 t 的 query 只对帧 ≤t 的 key/value 做无 mask 的 SDPA。与稠密 mask 数学上逐元素等价
                且不用物化 N×N mask。二者同时给定时优先 block_causal。
            return_kv: True 时额外返回本次算出的 post-RoPE ``(k, v)``(各 ``[B, H, N, head_dim]``), 给 KV cache 建缓存用。
            kv_cache: ``(k_old, v_old)`` 各 ``[B, H, n, N_T, head_dim]``(post-RoPE, 更早 n 帧); 给定时是**单帧增量前向**:
                ``x`` 是新的一帧(``N = N_T``), 其 query 对 ``n`` 帧缓存 + 自己做无 mask SDPA(块内双向、对旧帧全可见,
                与块因果 mask 下该帧的一行等价), 并返回新帧的 ``(k, v)`` 由调用方推进缓存。此时忽略 attn_mask/block_causal。
        Returns:
            ``x``; ``return_kv`` 或 ``kv_cache`` 非空时是 ``(x, k, v)``。默认(两者皆无)与旧版逐位相同。"""
        B, N, C = x.size()

        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, D]

        q, k = self._rope_qk(q, k, pos_d, pos_h, pos_w)

        dropout_p = self.proj_drop_prob if self.training else 0.0
        if kv_cache is not None:
            k_old, v_old = kv_cache
            K = torch.cat([k_old.flatten(2, 3).to(k.dtype), k], dim=2)  # [B, H, (n+1)*N_T, D]
            V = torch.cat([v_old.flatten(2, 3).to(v.dtype), v], dim=2)
            x = F.scaled_dot_product_attention(q, K, V, dropout_p=dropout_p)
        elif block_causal is not None:
            T, N_T = block_causal
            assert T * N_T == N, f'block_causal {block_causal} does not match N={N}'
            outs = []
            for t in range(T):
                qs = slice(t * N_T, (t + 1) * N_T)
                ks = slice(0, (t + 1) * N_T)
                outs.append(F.scaled_dot_product_attention(q[:, :, qs], k[:, :, ks], v[:, :, ks], dropout_p=dropout_p))
            x = torch.cat(outs, dim=2)
        elif attn_mask is not None or self.use_sdpa:
            x = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout_p, is_causal=self.is_causal, attn_mask=attn_mask
            )
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, N, N]
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        if return_kv or kv_cache is not None:
            return x, k, v
        return x


class ACBlock(nn.Module):
    """官方 ``ACBlock``(pre-norm; attn + MLP/SwiGLU 残差, 可选 DropPath)。

    ``ada_cond_dim > 0`` 时加 AdaLN 动作条件(论文 AD-E2E-JEPA / JEPA-WM 的 "AdaLN + RoPE"):
    两处 pre-norm 之后各做一次 ``y·(1+γ)+β``, ``(γ1, β1, γ2, β2) = Linear(SiLU(cond))``。
    **不加 gate**(不是 DiT 的 adaLN-Zero 6 参数形式): JEPA-WM 消融里 AdaLN-zero 在信号最可靠的
    DROID / PushT / Maze 上不如 AdaLN, 论文最终选 AdaLN。初始化不在这里做, 由外层 ``_init_weights``
    统一(trunc_normal); 想要 AdaLN-zero 式零初始化由外层在 ``apply`` 之后显式置零。
    ``ada_cond_dim=0``(默认)不建 ``ada_ln``, state_dict 与旧版逐键相同。
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        wide_silu=True,
        norm_layer=nn.LayerNorm,
        use_sdpa=True,
        is_causal=False,
        ada_cond_dim=0,
        **kwargs,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = ACRoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            use_sdpa=use_sdpa,
            is_causal=is_causal,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        if act_layer is nn.SiLU:
            self.mlp = SwiGLUFFN(
                in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, wide_silu=wide_silu, drop=drop
            )
        else:
            self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.ada_ln = (
            nn.Sequential(nn.SiLU(), nn.Linear(int(ada_cond_dim), 4 * dim, bias=True)) if ada_cond_dim > 0 else None
        )

    def forward(
        self, x, pos_d, pos_h, pos_w, attn_mask=None, block_causal=None, cond=None, return_kv=False, kv_cache=None
    ):
        """``cond``: ``[B, T, ada_cond_dim]``, 逐帧一份; ``x`` 是 ``[B, T*N_T, D]``(帧 major 展平),
        同一帧的全部 token(含各相机)共用该帧的 γ/β。调制先在 ``[B,T,·]`` 上算完再广播, 不对 N_T 个 token 重复算。
        None = 不调制。

        ``return_kv`` / ``kv_cache``: 透传给 ``ACRoPEAttention``(见其 docstring); 任一非空时返回 ``(x, k, v)``,
        默认(都不传)与旧版逐位相同。单帧增量时 ``x`` 是 ``[B, N_T, D]``、``cond`` 是 ``[B, 1, ada_cond_dim]``。"""
        if cond is not None:
            assert self.ada_ln is not None, 'cond 非空但 ada_cond_dim=0(没建 ada_ln)'
            B, T = cond.shape[:2]
            assert x.shape[1] % T == 0, f'token 数 {x.shape[1]} 不是帧数 {T} 的整数倍'
            g1, b1, g2, b2 = (m.unsqueeze(2) for m in self.ada_ln(cond).chunk(4, dim=-1))  # 各 [B, T, 1, D]
        y = self.norm1(x)
        if cond is not None:
            y = (y.view(B, T, -1, y.shape[-1]) * (1 + g1) + b1).view_as(y)
        want_kv = return_kv or kv_cache is not None
        y = self.attn(
            y, pos_d, pos_h, pos_w, attn_mask=attn_mask, block_causal=block_causal, return_kv=return_kv,
            kv_cache=kv_cache,
        )
        if want_kv:
            y, k, v = y
        x = x + self.drop_path(y)
        y = self.norm2(x)
        if cond is not None:
            y = (y.view(B, T, -1, y.shape[-1]) * (1 + g2) + b2).view_as(y)
        x = x + self.drop_path(self.mlp(y))
        return (x, k, v) if want_kv else x


class PatchEmbed(nn.Module):
    """Map each image patch to a token with a strided convolution."""

    def __init__(self, patch_size=2, in_chans=384, embed_dim=384):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x
