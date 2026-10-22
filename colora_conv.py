"""
CoLoRA (Convolutional Low-Rank Adaptation) for nn.Conv2d.

From Rivera & Hoyos, "CoLoRA: Parameter-Efficient Fine-Tuning for Convolutional Models":
  y = K0 * x + (DeltaK) * x,   DeltaK = Kp ⊛ Kd   (depthwise then pointwise by default)
  or DeltaK = Kd ⊛ Kp         (pointwise then depthwise, Inception-style).

Frozen K0 (+ optional frozen bias); train Kp, Kd (and optional delta bias).
Merged kernel for inference (single Conv2d-equivalent weight):

  dw_pw: DeltaW[t,c,p,q] = Kp[t,c,0,0] * Kd[c,0,p,q]
  pw_dw: DeltaW[t,c,p,q] = Kp[t,c,0,0] * Kd[t,0,p,q]

With rank r > 0, pointwise is split into two 1x1 convolutions; see merged_weight().
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


Order = Literal["dw_pw", "pw_dw"]


class CoLoRAConv2d(nn.Module):
    """
    Residual separable adaptation on top of a frozen Conv2d.

    order:
      - "dw_pw": z = depthwise_Kd(x), delta = pointwise_Kp(z)  (paper eq. 4–6)
      - "pw_dw": z = pointwise_Kp(x), delta = depthwise_Kd(z)  (paper eq. 9–10)

    rank: if None, one full pointwise Cin->Cout. If int r, use Cin->r->Cout 1x1 stack
    (still composed with one depthwise stage as in the paper's two-kernel idea).
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        order: Order = "dw_pw",
        rank: int | None = None,
        learn_delta_bias: bool = False,
    ):
        super().__init__()
        if conv.groups != 1:
            raise ValueError("CoLoRAConv2d expects groups==1")

        self.order = order
        c_out, c_in, kh, kw = conv.weight.shape
        self.kernel_size = (kh, kw)
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        if getattr(conv, "padding_mode", "zeros") != "zeros":
            raise NotImplementedError("only padding_mode='zeros' supported")

        self.register_buffer("weight_frozen", conv.weight.detach().clone())
        if conv.bias is not None:
            self.register_buffer("bias_frozen", conv.bias.detach().clone())
        else:
            self.bias_frozen = None

        if rank is not None and rank < 1:
            raise ValueError("rank must be >= 1 or None")

        # Depthwise: always Cin groups for dw_pw on input side; Cout groups for pw_dw on mixed side
        self.kd = nn.Parameter(torch.zeros(c_in if order == "dw_pw" else c_out, 1, kh, kw))

        if rank is None:
            self.use_bottleneck = False
            if order == "dw_pw":
                self.kp = nn.Parameter(torch.empty(c_out, c_in, 1, 1))
                nn.init.xavier_uniform_(self.kp)
            else:
                self.kp = nn.Parameter(torch.empty(c_out, c_in, 1, 1))
                nn.init.xavier_uniform_(self.kp)
            self.kp_down = self.kp_up = None
        else:
            self.use_bottleneck = True
            r = rank
            if order == "dw_pw":
                self.kp_down = nn.Parameter(torch.empty(r, c_in, 1, 1))
                self.kp_up = nn.Parameter(torch.empty(c_out, r, 1, 1))
                nn.init.xavier_uniform_(self.kp_down)
                nn.init.xavier_uniform_(self.kp_up)
                self.kp = None
            else:
                self.kp_down = nn.Parameter(torch.empty(r, c_in, 1, 1))
                self.kp_up = nn.Parameter(torch.empty(c_out, r, 1, 1))
                nn.init.xavier_uniform_(self.kp_down)
                nn.init.xavier_uniform_(self.kp_up)
                self.kp = None

        if learn_delta_bias:
            self.delta_bias = nn.Parameter(torch.zeros(c_out))
        else:
            self.register_parameter("delta_bias", None)

    def _delta_branch(self, x: torch.Tensor) -> torch.Tensor:
        if self.order == "dw_pw":
            u = F.conv2d(
                x,
                self.kd,
                None,
                self.stride,
                self.padding,
                self.dilation,
                groups=self.kd.shape[0],
            )
            if not self.use_bottleneck:
                return F.conv2d(u, self.kp, None, 1, 0, 1, 1)
            mid = F.conv2d(u, self.kp_down, None, 1, 0, 1, 1)
            return F.conv2d(mid, self.kp_up, None, 1, 0, 1, 1)

        # pw_dw
        if not self.use_bottleneck:
            u = F.conv2d(x, self.kp, None, 1, 0, 1, 1)
        else:
            mid = F.conv2d(x, self.kp_down, None, 1, 0, 1, 1)
            u = F.conv2d(mid, self.kp_up, None, 1, 0, 1, 1)
        return F.conv2d(
            u,
            self.kd,
            None,
            self.stride,
            self.padding,
            self.dilation,
            groups=self.kd.shape[0],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.conv2d(
            x,
            self.weight_frozen,
            self.bias_frozen,
            self.stride,
            self.padding,
            self.dilation,
            1,
        )
        delta = self._delta_branch(x)
        if self.delta_bias is not None:
            delta = delta + self.delta_bias.view(1, -1, 1, 1)
        return base + delta

    def merged_weight(self) -> torch.Tensor:
        """Single kernel K0 + DeltaK (same spatial layout as base conv)."""
        w0 = self.weight_frozen
        c_out, c_in, kh, kw = w0.shape
        device, dtype = w0.device, w0.dtype

        if self.order == "dw_pw":
            # Delta[t,c,p,q] = Kp[t,c] * Kd[c,p,q]
            if not self.use_bottleneck:
                kp = self.kp.squeeze(-1).squeeze(-1)  # (cout, cin)
                kd = self.kd.squeeze(1)  # (cin, kh, kw)
                delta = kp.view(c_out, c_in, 1, 1, 1) * kd.view(1, c_in, kh, kw, 1)
            else:
                # sum_s K_up[t,s] * K_down[s,c] * Kd[c,p,q]
                k_down = self.kp_down.squeeze(-1).squeeze(-1)  # (r, cin)
                k_up = self.kp_up.squeeze(-1).squeeze(-1)  # (cout, r)
                mix = k_up @ k_down  # (cout, cin)
                kd = self.kd.squeeze(1)
                delta = mix.view(c_out, c_in, 1, 1, 1) * kd.view(1, c_in, kh, kw, 1)
        else:
            # pw_dw: Delta[t,c,p,q] = Kp[t,c] * Kd[t,p,q]
            if not self.use_bottleneck:
                kp = self.kp.squeeze(-1).squeeze(-1)
                kd = self.kd.squeeze(1)  # (cout, kh, kw)
                delta = kp.view(c_out, c_in, 1, 1, 1) * kd.view(c_out, 1, kh, kw, 1)
            else:
                k_down = self.kp_down.squeeze(-1).squeeze(-1)  # (r, cin)
                k_up = self.kp_up.squeeze(-1).squeeze(-1)  # (cout, r)
                kd = self.kd.squeeze(1)  # (cout, kh, kw) — depthwise after full Cout mix: wait

                # Rank + pw_dw in forward: x -> PW_down (r) -> PW_up (cout) -> DW(cout)
                # Actually in our __init__ for pw_dw + rank we did: kp_down (r,cin), kp_up (cout,r)
                # Forward: mid = down(x), u = up(mid), delta = DW(u). So channels at DW are Cout.
                # Effective DeltaW[t,c,p,q] = sum_s K_up[t,s] * K_down[s,c] * Kd[t,p,q]
                mix = k_up @ k_down
                delta = mix.view(c_out, c_in, 1, 1, 1) * kd.view(c_out, 1, kh, kw, 1)

        delta = delta.squeeze(-1)
        return w0 + delta

    def merged_bias(self) -> torch.Tensor | None:
        if self.bias_frozen is None:
            if self.delta_bias is None:
                return None
            return self.delta_bias.clone()
        if self.delta_bias is None:
            return self.bias_frozen.clone()
        return self.bias_frozen + self.delta_bias


def count_trainable_colore_params(module: CoLoRAConv2d) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _sanity_merge():
    torch.manual_seed(0)
    conv = nn.Conv2d(4, 6, kernel_size=3, padding=1, bias=True)
    for order in ("dw_pw", "pw_dw"):
        for rank in (None, 3):
            m = CoLoRAConv2d(conv, order=order, rank=rank, learn_delta_bias=True)
            x = torch.randn(2, 4, 12, 12)
            with torch.no_grad():
                y1 = m(x)
                wb = m.merged_weight()
                bb = m.merged_bias()
                y2 = F.conv2d(x, wb, bb, conv.stride, conv.padding, conv.dilation)
            err = (y1 - y2).abs().max().item()
            assert err < 1e-5, (order, rank, err)
    print("CoLoRA merge sanity OK")


if __name__ == "__main__":
    _sanity_merge()
