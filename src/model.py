import math
import torch
import torch.nn as nn


def hadamard(n: int) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix (Sylvester construction), n a power of two."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def ste(w, q):
    """Straight-through estimator: forward uses q, backward passes the gradient to the latent weight w."""
    return w + (q - w).detach()


def quant_absmean(w):
    """BitNet b1.58 absmean quantization: scale = mean|w|, values rounded to {-1, 0, +1} * scale."""
    g = w.abs().mean().clamp_min(1e-5)
    return g * torch.clamp(torch.round(w / g), -1, 1)


def tern(w):
    return ste(w, quant_absmean(w.float()).to(w.dtype))

import torch.nn.functional as F


def hamilton_weight(r, i, j, k):
    """Block weight of the Hamilton product. Channels are ordered [real | i | j | k], each a contiguous block."""
    rows = [torch.cat([r, -i, -j, -k], dim=1),
            torch.cat([i, r, -k, j], dim=1),
            torch.cat([j, k, r, -i], dim=1),
            torch.cat([k, -j, i, r], dim=1)]
    return torch.cat(rows, dim=0)


class QuatLinear(nn.Module):
    """Quaternion linear layer: (in/4) x (out/4) quaternion weights, i.e. 1/4 of the parameters of a real layer of the same width."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        assert d_in % 4 == 0 and d_out % 4 == 0
        std = init_mult * math.sqrt(2.0 / d_in)
        self.w = nn.Parameter(torch.randn(4, d_out // 4, d_in // 4) * std)
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        return F.linear(x, hamilton_weight(*self.w), self.bias)


class TropicalLinear(nn.Module):
    """Max-plus layer: y_j = max_i (x_i + W_ji) + b_j.

    Ops per example: in*out additions and in*out comparisons (2*in*out), the same count as a
    dense layer's in*out multiplies + in*out accumulations.
    """

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in) * (init_mult / math.sqrt(d_in)))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):                                   # x: (B, d_in)
        return (x.unsqueeze(1) + self.weight.unsqueeze(0)).amax(dim=2) + self.bias


class LogMul(nn.Module):
    """Log-domain multiplicative (product-unit) layer: h_j = exp(sum_i w_ij * log p_i + b_j), with p_i = softplus(a_i x_i + c_i) + eps
    a strictly positive learned reparametrization of each input, so the layer is a linear map in the log domain followed by exp.
    The exponent is clamped to [-6, 6] and the output standardized by a non-affine BatchNorm (as in the Wav-KAN layer of E000012)."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.a = nn.Parameter(torch.ones(d_in))
        self.c = nn.Parameter(torch.zeros(d_in))
        self.lin = nn.Linear(d_in, d_out)
        nn.init.normal_(self.lin.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.lin.bias)
        self.bn = nn.BatchNorm1d(d_out, affine=False)

    def forward(self, x):
        p = nn.functional.softplus(self.a * x + self.c) + 1e-3
        return self.bn(torch.exp(self.lin(torch.log(p)).clamp(-6.0, 6.0)))



class MixLayer(nn.Module):
    """Mixed layer of E000019 (logmix): half of the outputs from a dense linear map, half from a log-domain multiplicative layer."""

    def __init__(self, d_in, d_out, init_mult=1.0):
        super().__init__()
        self.dense = nn.Linear(d_in, d_out // 2)
        nn.init.normal_(self.dense.weight, std=init_mult / math.sqrt(d_in)); nn.init.zeros_(self.dense.bias)
        self.log = LogMul(d_in, d_out // 2, init_mult)

    def forward(self, x):
        return torch.cat([self.dense(x), self.log(x)], -1)


class WHTLayer(nn.Module):
    """y = D_k H ... H D_1 pad(x) + b with fixed orthonormal WHT H and learnable diagonals D.

    n_h = 1: D2 H D1 (2n parameters); n_h = 2: D3 H D2 H D1 (3n parameters, ACDC-style).
    The transform is a fixed matmul on GPU; its analytic cost is n*log2(n) adds (fast WHT).
    """

    def __init__(self, d_in, d_out, n_h=1, init_mult=1.0, ternary=False):
        super().__init__()
        self.ternary = ternary
        assert d_in <= d_out and d_out & (d_out - 1) == 0
        self.d_in, self.n = d_in, d_out
        self.register_buffer("H", hadamard(d_out))
        self.diags = nn.ParameterList(nn.Parameter(torch.randn(d_out) * init_mult) for _ in range(n_h + 1))
        self.bias = nn.Parameter(torch.zeros(d_out))

    def forward(self, x):
        x = torch.nn.functional.pad(x, (0, self.n - self.d_in))
        q = tern if self.ternary else (lambda w: w)
        x = x * q(self.diags[0])
        for d in list(self.diags)[1:]:
            x = (x @ self.H.to(x.dtype)) * q(d)
        return x + self.bias


class DenseLinear(nn.Linear):
    def __init__(self, d_in, d_out, init_mult=1.0, ternary=False):
        super().__init__(d_in, d_out)
        self.ternary = ternary
        nn.init.normal_(self.weight, std=init_mult / math.sqrt(d_in))
        nn.init.zeros_(self.bias)

    def forward(self, x):
        w = tern(self.weight) if self.ternary else self.weight
        return nn.functional.linear(x, w, self.bias)


class LowRank(nn.Module):
    """Linear(d_in, r) -> Linear(r, d_out); rank 2 matches the parameter count of the ACDC-style WHT layer."""

    def __init__(self, d_in, d_out, rank=2, init_mult=1.0):
        super().__init__()
        self.a = nn.Linear(d_in, rank, bias=False)
        self.b = nn.Linear(rank, d_out)
        nn.init.normal_(self.a.weight, std=init_mult / math.sqrt(d_in))
        nn.init.normal_(self.b.weight, std=1 / math.sqrt(rank))
        nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return self.b(self.a(x))


def head_layer(kind, d_in, d_out, init_mult):
    lin = {"dense": lambda: DenseLinear(d_in, d_out, init_mult, False),
           "wht": lambda: WHTLayer(d_in, d_out, 1, init_mult, False),
           "quat": lambda: QuatLinear(d_in, d_out, init_mult),
           "logmix": lambda: MixLayer(d_in, d_out, init_mult),
           "maxplus": lambda: TropicalLinear(d_in, d_out, init_mult)}[kind]()
    return nn.Sequential(lin, nn.BatchNorm1d(d_out), nn.ReLU(inplace=True))


def muon_tensors(layer):
    """Tensors of one head layer updated by Muon in the *_muon arms (declared in README 2.2); everything else (BatchNorm,
    biases, the log-domain input reparametrization a and c, the final classifier, the trunk) stays on AdamW."""
    lin = layer[0]
    if isinstance(lin, WHTLayer):
        return list(lin.diags)
    if isinstance(lin, QuatLinear):
        return [lin.w]
    if isinstance(lin, MixLayer):
        return [lin.dense.weight, lin.log.lin.weight]
    return [lin.weight]


FAMILIES = ("dense", "wht", "quat", "logmix", "maxplus")
ARMS = {f + s: f for f in FAMILIES for s in ("", "_muon")}


def conv_block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class Net(nn.Module):
    """Shared conv trunk (identical across arms) + swappable 2-layer head + linear classifier."""

    def __init__(self, arm, init_mult=1.0, width=256):
        super().__init__()
        self.trunk = nn.Sequential(
            *conv_block(3, 64, False), *conv_block(64, 64, True),
            *conv_block(64, 128, True), *conv_block(128, 128, True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        fam = ARMS[arm]
        self.head = nn.Sequential(head_layer(fam, 128, width, init_mult), head_layer(fam, width, width, init_mult))
        self.classifier = nn.Linear(width, 10)

    def muon_params(self):
        return [p for layer in self.head for p in muon_tensors(layer)]

    def forward(self, x):
        return self.classifier(self.head(self.trunk(x)))
