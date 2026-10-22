"""
OFT / OFTv2-style adapters for nn.Conv2d.

Orthogonal Fine-Tuning (OFT) left-multiplies the *output-channel* side of the
convolutional kernel by a block-orthogonal matrix R (Cayley from skew-symmetric
blocks). For a patch linear map W0_mat ∈ R^{C_out × (C_in·k·k)}, the adapted map is
R @ W0_mat. Equivalently y = R @ z with z = conv(x; W0), including bias:
  conv(x, R W0, R b0).

Default train/eval path materializes W' = R W0 (and b' = R b0) and runs a single
conv2d — same spatial cost as full FT; Cayley is O(G b^3), independent of H×W.
apply_on_activations=True keeps the old path (conv(W0) then R on feature maps)
for debugging / speed A/B.

OFTv2: same merge forward, R via Cayley–Neumann instead of exact solve.

Reference shapes: weight (C_out, C_in, kH, kW), bias optional (C_out,).
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.profiler import record_function


def _skew_symmetric(K_param: torch.Tensor, dim: int) -> torch.Tensor:
    """K_param: strict upper-triangle values length dim*(dim-1)//2."""
    return _skew_symmetric_batched(K_param.unsqueeze(0), dim)[0]


def _skew_symmetric_batched(K_param: torch.Tensor, dim: int) -> torch.Tensor:
    """K_param: (G, dim*(dim-1)//2) -> (G, dim, dim) skew-symmetric."""
    g = K_param.shape[0]
    A = K_param.new_zeros(g, dim, dim)
    i, j = torch.triu_indices(dim, dim, offset=1, device=K_param.device)
    A[:, i, j] = K_param
    return A - A.transpose(-1, -2)


def cayley_orthogonal_exact(K: torch.Tensor) -> torch.Tensor:
    """R = (I + K)(I - K)^{-1}, K skew-symmetric -> R orthogonal."""
    d = K.shape[0]
    I = torch.eye(d, device=K.device, dtype=K.dtype)
    return (I + K) @ torch.linalg.solve(I - K, I)


def cayley_orthogonal_exact_batched(K_batch: torch.Tensor) -> torch.Tensor:
    """Same as cayley_orthogonal_exact, vectorized over leading dim G. K_batch: (G, b, b)."""
    g, d, d2 = K_batch.shape
    assert d == d2
    I = torch.eye(d, device=K_batch.device, dtype=K_batch.dtype).expand(g, d, d)
    return (I + K_batch) @ torch.linalg.solve(I - K_batch, I)


def cayley_orthogonal_neumann(K: torch.Tensor, n_terms: int) -> torch.Tensor:
    """
    R ≈ (I + K) * sum_{i=0}^{n_terms} K^i  as proxy for (I + K)(I - K)^{-1}.
    Valid when ||K|| < 1 (OFTv2 discussion); K starts at 0 at init.
    """
    d = K.shape[0]
    I = torch.eye(d, device=K.device, dtype=K.dtype)
    acc = I
    series = I.clone()
    for _ in range(n_terms):
        acc = acc @ K
        series = series + acc
    return (I + K) @ series


def cayley_orthogonal_neumann_batched(K_batch: torch.Tensor, n_terms: int) -> torch.Tensor:
    """Neumann Cayley, batched over dim 0. K_batch: (G, b, b)."""
    g, b, b2 = K_batch.shape
    assert b == b2
    I = torch.eye(b, device=K_batch.device, dtype=K_batch.dtype).expand(g, b, b)
    acc = I.clone()
    series = I.clone()
    for _ in range(n_terms):
        acc = torch.bmm(acc, K_batch)
        series = series + acc
    return torch.bmm(I + K_batch, series)


def effective_peft_block_size(requested: int, c_out: int) -> int:
    """
    Largest divisor of c_out that is <= requested (per-layer fallback for OFT / RandomFT).
  """
    if requested <= 0:
        raise ValueError(f"block size must be positive, got {requested}")
    max_candidate = min(requested, c_out)
    for b in range(max_candidate, 0, -1):
        if c_out % b == 0:
            return b
    return 1


def block_matrix_matched_from_params(
    block_params: list[torch.Tensor],
    block_size: int,
) -> torch.Tensor:
    """
    RandomFT-matched: same b(b-1)/2 scalars per block as OFT (strict upper triangle).

    Fixed rule (documented ablation):
      U = strict upper triangular matrix filled from block_params (diag(U) = 0),
      M = I + U   (general, not orthogonal; no Cayley).

    At init block_params = 0 => U = 0 => M = I (same identity start as OFT with K = 0).
    Returns M_stacked: (num_blocks, block_size, block_size).
    """
    if not block_params:
        raise ValueError("empty block_params")
    g = len(block_params)
    b = block_size
    device = block_params[0].device
    dtype = block_params[0].dtype
    M = torch.eye(b, device=device, dtype=dtype).expand(g, b, b).clone()
    i, j = torch.triu_indices(b, b, offset=1, device=device)
    for g_idx, p in enumerate(block_params):
        M[g_idx, i, j] = p
    return M


def block_orthogonal_from_packed(
    block_params: torch.Tensor,
    block_size: int,
    mode: Literal["exact", "neumann"],
    neumann_terms: int,
) -> torch.Tensor:
    """
    block_params: (G, b(b-1)/2) packed strict-upper Cayley parameters.
    Returns R_stacked: (G, b, b).
    """
    if block_params.ndim != 2:
        raise ValueError(f"packed block_params must be 2D, got {tuple(block_params.shape)}")
    K_batch = _skew_symmetric_batched(block_params, block_size)
    if mode == "exact":
        return cayley_orthogonal_exact_batched(K_batch)
    if mode == "neumann":
        return cayley_orthogonal_neumann_batched(K_batch, neumann_terms)
    raise ValueError(mode)


def block_orthogonal_from_params(
    block_params: list[torch.Tensor],
    block_size: int,
    mode: Literal["exact", "neumann"],
    neumann_terms: int,
) -> torch.Tensor:
    """
    Returns R_stacked: (num_blocks, block_size, block_size) orthogonal per block.
    One batched solve / batched bmm over all blocks (faster than a Python loop).
    """
    if not block_params:
        raise ValueError("empty block_params")
    packed = torch.stack(list(block_params), dim=0)
    return block_orthogonal_from_packed(packed, block_size, mode, neumann_terms)


def apply_block_diag_channel(
    u: torch.Tensor,
    R_stacked: torch.Tensor,
) -> torch.Tensor:
    """
    u: (B, C_out, H, W)
    R_stacked: (num_blocks, b, b) with C_out = num_blocks * b
    y[b,h,w,g,j] = sum_i u[..., g, i] * R[g, j, i]  (same as einsum 'bhwgi,gji->bhwgj').

    Implemented as one batched bmm over blocks to avoid Python-loop launch overhead.
    """
    bsz, c, h, w = u.shape
    num_blocks, bb, bb2 = R_stacked.shape
    assert bb == bb2 and c == num_blocks * bb

    n = bsz * h * w
    x = u.permute(0, 2, 3, 1).reshape(n, num_blocks, bb)
    rt = R_stacked.transpose(1, 2).contiguous()  # (G, b, b), row @ rt[g] = row @ R[g].T
    xg = x.permute(1, 0, 2).contiguous()  # (G, N, b)
    yg = torch.bmm(xg, rt)  # (G, N, b)
    y = yg.permute(1, 0, 2).reshape(bsz, h, w, num_blocks, bb)
    return y.permute(0, 3, 4, 1, 2).reshape(bsz, c, h, w)


class OFTConv2d(nn.Module):
    """
    Frozen Conv2d kernel + learnable block-orthogonal R on output channels.

    Default forward: y = conv2d(x, R W0, R b0) — one convolution, merge independent of H×W.
    apply_on_activations=True: y = R @ conv2d(x, W0, b0) on feature maps (slow on large images).

    mode:
      - "exact": Cayley with torch.linalg.solve (OFT-style small blocks).
      - "neumann": Cayley–Neumann (OFTv2-style approximation).
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        block_size: int | None = None,
        mode: Literal["exact", "neumann"] = "exact",
        neumann_terms: int = 5,
        apply_on_activations: bool = False,
    ):
        super().__init__()
        if conv.groups != 1:
            raise ValueError("OFTConv2d expects groups==1")
        c_out, c_in, kh, kw = conv.weight.shape
        if block_size is None:
            block_size = min(16, c_out)
        if c_out % block_size != 0:
            raise ValueError(f"C_out={c_out} must be divisible by block_size={block_size}")
        self.block_size = block_size
        self.num_blocks = c_out // block_size
        self.mode = mode
        self.neumann_terms = neumann_terms
        self.apply_on_activations = apply_on_activations

        self.register_buffer("weight_frozen", conv.weight.detach().clone())
        if conv.bias is not None:
            self.register_buffer("bias_frozen", conv.bias.detach().clone())
        else:
            self.bias_frozen = None

        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.padding_mode = conv.padding_mode if hasattr(conv, "padding_mode") else "zeros"

        triu = block_size * (block_size - 1) // 2
        self.block_params = nn.Parameter(torch.zeros(self.num_blocks, triu))
        self._R_cached: torch.Tensor | None = None

    def get_R_stacked(self) -> torch.Tensor:
        if self._R_cached is not None:
            return self._R_cached
        return block_orthogonal_from_packed(
            self.block_params,
            self.block_size,
            self.mode,
            self.neumann_terms,
        )

    def _merged_weight_bias(self, R: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        w = self.weight_frozen
        c_out, c_in, kh, kw = w.shape
        w_mat = w.reshape(self.num_blocks, self.block_size, c_in * kh * kw)
        w_new = torch.bmm(R, w_mat).reshape(c_out, c_in, kh, kw)
        if self.bias_frozen is None:
            return w_new, None
        b_new = torch.bmm(R, self.bias_frozen.view(self.num_blocks, self.block_size, 1)).view(c_out)
        return w_new, b_new

    def merged_weight(self) -> torch.Tensor:
        """W' = R W0 (left multiply on output-channel blocks)."""
        w_new, _ = self._merged_weight_bias(self.get_R_stacked())
        return w_new

    def merged_bias(self) -> torch.Tensor | None:
        """b' = R b0 (same block-diag as on activations). None if the base conv had no bias."""
        _, b_new = self._merged_weight_bias(self.get_R_stacked())
        return b_new

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding_mode != "zeros":
            raise NotImplementedError("non-zero padding_mode")
        if self._R_cached is None:
            with record_function("OFTConv2d.get_R_stacked"):
                R = self.get_R_stacked()
        else:
            R = self._R_cached
        if self.apply_on_activations:
            with record_function("OFTConv2d.conv2d"):
                u = F.conv2d(
                    x,
                    self.weight_frozen,
                    self.bias_frozen,
                    self.stride,
                    self.padding,
                    self.dilation,
                    groups=1,
                )
            with record_function("OFTConv2d.apply_block_diag_channel"):
                return apply_block_diag_channel(u, R)
        with record_function("OFTConv2d.merge_RW"):
            w_new, b_new = self._merged_weight_bias(R)
        with record_function("OFTConv2d.conv2d"):
            return F.conv2d(x, w_new, b_new, self.stride, self.padding, self.dilation, groups=1)


def materialize_oft_R(root: nn.Module) -> None:
    """
    One batched Cayley per (block_size, mode) instead of a tiny GPU solve on every layer.
    R slices stay on the autograd graph (cat → Cayley → slice).
    """
    groups: dict[tuple[int, str, int], list[OFTConv2d]] = {}
    for m in root.modules():
        if isinstance(m, OFTConv2d):
            m._R_cached = None
            key = (int(m.block_size), str(m.mode), int(m.neumann_terms))
            groups.setdefault(key, []).append(m)
    for (block_size, mode, neumann_terms), mods in groups.items():
        packed = torch.cat([m.block_params for m in mods], dim=0)
        R = block_orthogonal_from_packed(packed, block_size, mode, neumann_terms)  # type: ignore[arg-type]
        offset = 0
        for m in mods:
            g = m.num_blocks
            m._R_cached = R[offset : offset + g]
            offset += g


def register_oft_batched_cayley(model: nn.Module) -> None:
    if getattr(model, "_oft_batched_cayley", False):
        return

    def _pre(mod: nn.Module, _inputs: tuple) -> None:
        with record_function("OFTConv2d.get_R_stacked"):
            materialize_oft_R(mod)

    model.register_forward_pre_hook(_pre)
    model._oft_batched_cayley = True  # type: ignore[attr-defined]


class OFTv2Conv2d(OFTConv2d):
    """Same as OFTConv2d with Cayley–Neumann parameterization (defaults)."""

    def __init__(
        self,
        conv: nn.Conv2d,
        block_size: int | None = None,
        neumann_terms: int = 5,
    ):
        super().__init__(
            conv,
            block_size=block_size,
            mode="neumann",
            neumann_terms=neumann_terms,
        )


class BlockFTConv2d(nn.Module):
    """
    Block-diagonal left transform on conv outputs with a full learnable b×b matrix per block
    (b² parameters per block, ~2× OFT / RandomFT-matched at the same block size).

    Each block M_g is an unconstrained nn.Parameter of shape (b, b), initialized to I so
    training starts as the identity map (comparable to OFT / RandomFT at zero triu init).
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        block_size: int | None = None,
    ):
        super().__init__()
        if conv.groups != 1:
            raise ValueError("BlockFTConv2d expects groups==1")
        c_out, c_in, kh, kw = conv.weight.shape
        if block_size is None:
            block_size = min(16, c_out)
        if c_out % block_size != 0:
            raise ValueError(f"C_out={c_out} must be divisible by block_size={block_size}")
        self.block_size = block_size
        self.num_blocks = c_out // block_size

        self.register_buffer("weight_frozen", conv.weight.detach().clone())
        if conv.bias is not None:
            self.register_buffer("bias_frozen", conv.bias.detach().clone())
        else:
            self.bias_frozen = None

        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.padding_mode = conv.padding_mode if hasattr(conv, "padding_mode") else "zeros"

        self.block_matrices = nn.ParameterList(
            [nn.Parameter(torch.eye(block_size)) for _ in range(self.num_blocks)]
        )

    def get_M_stacked(self) -> torch.Tensor:
        return torch.stack(list(self.block_matrices), dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_frozen
        b = self.bias_frozen
        if self.padding_mode != "zeros":
            raise NotImplementedError("non-zero padding_mode")
        with record_function("BlockFTConv2d.conv2d"):
            u = F.conv2d(x, w, b, self.stride, self.padding, self.dilation, groups=1)
        with record_function("BlockFTConv2d.get_M_stacked"):
            M = self.get_M_stacked()
        with record_function("BlockFTConv2d.apply_block_diag_channel"):
            return apply_block_diag_channel(u, M)

    def merged_weight(self) -> torch.Tensor:
        w = self.weight_frozen
        c_out, c_in, kh, kw = w.shape
        M = self.get_M_stacked()
        w_mat = w.reshape(c_out, c_in * kh * kw)
        blocks_out = []
        for g in range(self.num_blocks):
            sl = slice(g * self.block_size, (g + 1) * self.block_size)
            blocks_out.append(M[g] @ w_mat[sl, :])
        w_new = torch.cat(blocks_out, dim=0)
        return w_new.reshape(c_out, c_in, kh, kw)


class RandomFTConv2d(nn.Module):
    """
    Ablation: same block-diagonal left transform on conv outputs as OFT, but M is
    general (not orthogonal). Parameter count matches OFT: b(b-1)/2 per block via
    M = I + strict_upper(block_params).
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        block_size: int | None = None,
    ):
        super().__init__()
        if conv.groups != 1:
            raise ValueError("RandomFTConv2d expects groups==1")
        c_out, c_in, kh, kw = conv.weight.shape
        if block_size is None:
            block_size = min(16, c_out)
        if c_out % block_size != 0:
            raise ValueError(f"C_out={c_out} must be divisible by block_size={block_size}")
        self.block_size = block_size
        self.num_blocks = c_out // block_size

        self.register_buffer("weight_frozen", conv.weight.detach().clone())
        if conv.bias is not None:
            self.register_buffer("bias_frozen", conv.bias.detach().clone())
        else:
            self.bias_frozen = None

        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.padding_mode = conv.padding_mode if hasattr(conv, "padding_mode") else "zeros"

        triu = block_size * (block_size - 1) // 2
        self.block_params = nn.ParameterList(
            [nn.Parameter(torch.zeros(triu)) for _ in range(self.num_blocks)]
        )

    def get_M_stacked(self) -> torch.Tensor:
        return block_matrix_matched_from_params(list(self.block_params), self.block_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_frozen
        b = self.bias_frozen
        if self.padding_mode != "zeros":
            raise NotImplementedError("non-zero padding_mode")
        with record_function("RandomFTConv2d.conv2d"):
            u = F.conv2d(x, w, b, self.stride, self.padding, self.dilation, groups=1)
        with record_function("RandomFTConv2d.get_M_stacked"):
            M = self.get_M_stacked()
        with record_function("RandomFTConv2d.apply_block_diag_channel"):
            return apply_block_diag_channel(u, M)

    def merged_weight(self) -> torch.Tensor:
        w = self.weight_frozen
        c_out, c_in, kh, kw = w.shape
        M = self.get_M_stacked()
        w_mat = w.reshape(c_out, c_in * kh * kw)
        blocks_out = []
        for g in range(self.num_blocks):
            sl = slice(g * self.block_size, (g + 1) * self.block_size)
            blocks_out.append(M[g] @ w_mat[sl, :])
        w_new = torch.cat(blocks_out, dim=0)
        return w_new.reshape(c_out, c_in, kh, kw)


def _sanity_weight_vs_activation():
    torch.manual_seed(0)
    conv = nn.Conv2d(8, 12, kernel_size=3, padding=1, bias=True)
    oft_act = OFTConv2d(conv, block_size=4, mode="exact", apply_on_activations=True)
    oft_merge = OFTConv2d(conv, block_size=4, mode="exact", apply_on_activations=False)
    with torch.no_grad():
        oft_act.block_params.copy_(torch.randn_like(oft_act.block_params) * 0.05)
        oft_merge.block_params.copy_(oft_act.block_params)
    x = torch.randn(2, 8, 16, 16)
    y_act = oft_act(x)
    y_merge = oft_merge(x)
    err = (y_act - y_merge).abs().max().item()
    assert err < 1e-5, err
    with torch.no_grad():
        w_m, b_m = oft_merge._merged_weight_bias(oft_merge.get_R_stacked())
        y_w = F.conv2d(x, w_m, b_m, conv.stride, conv.padding, conv.dilation)
    err_b = (y_act - y_w).abs().max().item()
    assert err_b < 1e-5, err_b


def _sanity_blockft_weight_vs_activation():
    torch.manual_seed(0)
    conv = nn.Conv2d(8, 12, kernel_size=3, padding=1, bias=True)
    bft = BlockFTConv2d(conv, block_size=4)
    x = torch.randn(2, 8, 16, 16)
    with torch.no_grad():
        y_act = bft(x)
        w_m = bft.merged_weight()
        y_w = F.conv2d(x, w_m, bft.bias_frozen, conv.stride, conv.padding, conv.dilation)
    err = (y_act - y_w).abs().max().item()
    assert err < 1e-5, err


def _sanity_randomft_weight_vs_activation():
    torch.manual_seed(0)
    conv = nn.Conv2d(8, 12, kernel_size=3, padding=1, bias=True)
    rft = RandomFTConv2d(conv, block_size=4)
    x = torch.randn(2, 8, 16, 16)
    with torch.no_grad():
        y_act = rft(x)
        w_m = rft.merged_weight()
        y_w = F.conv2d(x, w_m, rft.bias_frozen, conv.stride, conv.padding, conv.dilation)
    err = (y_act - y_w).abs().max().item()
    assert err < 1e-5, err


if __name__ == "__main__":
    _sanity_weight_vs_activation()
    print("sanity check OK: OFT merge path matches R on activations (incl. bias)")
    _sanity_randomft_weight_vs_activation()
    print("sanity check OK: RandomFT activation path matches merged M @ W")
    _sanity_blockft_weight_vs_activation()
    print("sanity check OK: BlockFT activation path matches merged M @ W")
