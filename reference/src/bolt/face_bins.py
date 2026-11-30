"""The position and direction bins of a cell face: P = n^2 square position bins and D = m^2 direction bins of equal
solid angle (the concentric equal-area map of the hemisphere onto a square)."""

import math

import numpy as np
import torch

from bolt.geometry import T
from bolt.guard import DT, G


def grid(n):
    return np.linspace(-1.0, 1.0, n + 1)


def square_t(local):
    x, y, z = local[..., 0], local[..., 1], local[..., 2]
    s = torch.sqrt(torch.clamp(1 + z, min=1e-300))
    u, v = x / s, y / s
    r = torch.sqrt(u * u + v * v)
    big = u.abs() >= v.abs()
    b1 = torch.nan_to_num(4 / np.pi * torch.atan(v / u))
    a2 = torch.nan_to_num(4 / np.pi * torch.atan(u / v))
    a = torch.where(big, torch.sign(u) * r, torch.sign(v) * r * a2)
    b = torch.where(big, torch.sign(u) * r * b1, torch.sign(v) * r)
    return a, b


def dir_of_t(a, b):
    big = a.abs() > b.abs()
    sa = torch.where(a != 0, a, torch.ones_like(a))
    sb = torch.where(b != 0, b, torch.ones_like(b))
    r = torch.where(big, a, b)
    phi = torch.where(big, np.pi / 4 * b / sa, np.pi / 2 - np.pi / 4 * a / sb)
    u, v = r * torch.cos(phi), r * torch.sin(phi)
    rr = u * u + v * v
    s = torch.sqrt(torch.clamp(2 - rr, min=0))
    return torch.stack([u * s, v * s, 1 - rr], -1)


class FaceBins:
    """P = n^2 position bins and D = m^2 direction bins (equal solid angle) a face of a cubic cell [lo, lo + h]^3.
    Index of a boundary entry: (face * P + pos) * D + k. Directions are binned in the face frame
    (w[t1], w[t2], s w[a]) with s = +sign for out-going light (outward) and -sign for in-coming light.
    """

    def __init__(self, lo, h, P, D):
        self.lo, self.h, self.P, self.D = T(lo), float(h), P, D
        self.n, self.m = round(math.sqrt(P)), round(math.sqrt(D))
        assert self.n**2 == P and self.m**2 == D
        self.g = T(grid(self.m))
        self.nb = 6 * P * D
        # mean cosine of each direction bin (fine midpoint quadrature in the square)
        q = 64
        f = (torch.arange(q, device=G.dev, dtype=DT) + 0.5) / q
        k = torch.arange(D, device=G.dev)
        i, j = k // self.m, k % self.m
        a = (
            self.g[i][:, None, None]
            + (self.g[i + 1] - self.g[i])[:, None, None] * f[None, :, None]
        )
        b = (
            self.g[j][:, None, None]
            + (self.g[j + 1] - self.g[j])[:, None, None] * f[None, None, :]
        )
        a, b = torch.broadcast_tensors(a, b)
        self.mcos = dir_of_t(a, b)[..., 2].mean((1, 2))  # (D,)
        self.omega = 2 * math.pi / D
        self.area = (self.h / self.n) ** 2
        self.nu = (
            self.area * self.omega * self.mcos
        )  # nu of an entry of any face / pos, by k: A mu

    @staticmethod
    def axes(f):
        a = f // 2
        return a, (1.0 if f % 2 else -1.0), (a + 1) % 3, (a + 2) % 3

    def index(self, face, p, w, outward):
        """Entry index of rays crossing face `face` (tensor) at p with direction w."""
        out = torch.zeros(len(p), dtype=torch.long, device=G.dev)
        for f in range(6):
            sel = face == f
            if not sel.any():
                continue
            a, sign, t1, t2 = self.axes(f)
            s = sign if outward else -sign
            ws = w[sel]
            loc = torch.stack([ws[:, t1], ws[:, t2], s * ws[:, a]], 1)
            A, B = square_t(loc)
            bi = torch.clamp(
                torch.searchsorted(self.g, A.contiguous(), right=True) - 1,
                0,
                self.m - 1,
            )
            bj = torch.clamp(
                torch.searchsorted(self.g, B.contiguous(), right=True) - 1,
                0,
                self.m - 1,
            )
            c1 = (
                ((p[sel, t1] - self.lo[t1]) / self.h * self.n)
                .floor()
                .long()
                .clamp(0, self.n - 1)
            )
            c2 = (
                ((p[sel, t2] - self.lo[t2]) / self.h * self.n)
                .floor()
                .long()
                .clamp(0, self.n - 1)
            )
            out[sel] = (f * self.P + c1 * self.n + c2) * self.D + bi * self.m + bj
        return out

    def sample(self, idx, outward, gen, u=None):
        """A nu-uniform ray in each entry: point on the face, unit direction, weight cos / mean cos of the bin.
        u (n, 4) in [0, 1): given offsets (a lattice) instead of random ones."""
        k = idx % self.D
        pos = (idx // self.D) % self.P
        face = idx // (self.D * self.P)
        n = len(idx)
        if u is None:
            u = torch.rand((n, 4), device=G.dev, dtype=DT, generator=gen)
        bi, bj = k // self.m, k % self.m
        A = self.g[bi] + (self.g[bi + 1] - self.g[bi]) * u[:, 2]
        B = self.g[bj] + (self.g[bj + 1] - self.g[bj]) * u[:, 3]
        loc = dir_of_t(A, B)
        p = torch.zeros((n, 3), device=G.dev, dtype=DT)
        w = torch.zeros((n, 3), device=G.dev, dtype=DT)
        c1, c2 = pos // self.n, pos % self.n
        for f in range(6):
            sel = face == f
            if not sel.any():
                continue
            a, sign, t1, t2 = self.axes(f)
            s = sign if outward else -sign
            p[sel, a] = self.lo[a] + (self.h if f % 2 else 0.0)
            p[sel, t1] = self.lo[t1] + (c1[sel] + u[sel, 0]) * (self.h / self.n)
            p[sel, t2] = self.lo[t2] + (c2[sel] + u[sel, 1]) * (self.h / self.n)
            w[sel, t1] = loc[sel, 0]
            w[sel, t2] = loc[sel, 1]
            w[sel, a] = s * loc[sel, 2]
        wt = loc[:, 2] / self.mcos[k]
        return p, w, wt, face
