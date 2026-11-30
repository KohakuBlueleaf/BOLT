"""Primitives with exact intersections (rectangle, triangle mesh, sphere, sinusoidal height field), materials and
their sampling, and the ray-box helpers of a cubic cell. Every intersection test calls the guard (bolt.guard.G).
"""

import math

import numpy as np
import torch

from bolt.guard import DT, INF, G


def T(x):
    return torch.as_tensor(np.asarray(x, dtype=np.float64), device=G.dev, dtype=DT)


def dot(a, b):
    return (a * b).sum(-1)


def normalize(v):
    return v / v.norm(dim=-1, keepdim=True)


# ----------------------------------------------------------------------------------------------- materials
class Mat:
    """kind: diffuse | mirror | dielectric | emitter (one-sided, black otherwise)."""

    def __init__(self, kind, albedo=(0, 0, 0), ior=1.5, Le=(0, 0, 0)):
        self.kind, self.albedo, self.ior, self.Le = kind, T(albedo), float(ior), T(Le)


SHARP = ("mirror", "dielectric")


def frame(n):
    ref = torch.zeros_like(n)
    use_x = n[..., 0].abs() < 0.9
    ref[..., 0] = use_x.to(n.dtype)
    ref[..., 1] = (~use_x).to(n.dtype)
    t1 = normalize(torch.cross(ref, n, dim=-1))
    return t1, torch.cross(n, t1, dim=-1)


def cos_hemisphere(ns, gen, u=None):
    if u is None:
        u1 = torch.rand(len(ns), device=G.dev, dtype=DT, generator=gen)
        u2 = torch.rand(len(ns), device=G.dev, dtype=DT, generator=gen)
    else:
        u1, u2 = u[:, 0], u[:, 1]
    r, ph = torch.sqrt(u1), 2 * math.pi * u2
    t1, t2 = frame(ns)
    z = torch.sqrt(torch.clamp(1 - u1, min=0))
    return (
        (r * torch.cos(ph))[:, None] * t1
        + (r * torch.sin(ph))[:, None] * t2
        + z[:, None] * ns
    )


def uniform_sphere(n, gen, u=None):
    if u is None:
        u1 = torch.rand(n, device=G.dev, dtype=DT, generator=gen)
        u2 = torch.rand(n, device=G.dev, dtype=DT, generator=gen)
    else:
        u1, u2 = u[:, 0], u[:, 1]
    z = 1 - 2 * u1
    r = torch.sqrt(torch.clamp(1 - z * z, min=0))
    ph = 2 * math.pi * u2
    return torch.stack([r * torch.cos(ph), r * torch.sin(ph), z], 1)


def reflect(d, n):
    return d - 2 * dot(d, n)[:, None] * n


def fresnel(ci, n1, n2):
    st = n1 / n2 * torch.sqrt(torch.clamp(1 - ci * ci, min=0))
    tir = st >= 1
    ct = torch.sqrt(torch.clamp(1 - st * st, min=0))
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n1 * ct - n2 * ci) / (n1 * ct + n2 * ci)
    return torch.where(tir, torch.ones_like(ci), 0.5 * (rs * rs + rp * rp))


def dielectric_branches(d, n, ior):
    """The two sharp branches of a smooth dielectric (n: geometric normal, outside = the side n points to):
    reflected dir, its weight F, refracted dir, its weight 1 - F (0 under total internal reflection).
    """
    c = dot(d, n)
    out = c < 0  # coming from outside
    ns = torch.where(out[:, None], n, -n)
    ci = (-dot(d, ns)).clamp(0, 1)
    n1 = torch.where(out, torch.ones_like(c), torch.full_like(c, ior))
    n2 = torch.where(out, torch.full_like(c, ior), torch.ones_like(c))
    F = fresnel(ci, n1, n2)
    eta = n1 / n2
    k = torch.clamp(1 - eta * eta * (1 - ci * ci), min=0)
    td = eta[:, None] * d + (eta * ci - torch.sqrt(k))[:, None] * ns
    return reflect(d, ns), F, normalize(td), 1 - F


# ----------------------------------------------------------------------------------------------- primitives
class Rect:
    """corner + s e1 + t e2 (e1 . e2 = 0), s, t in [0, 1]; geometric normal e1 x e2."""

    def __init__(self, corner, e1, e2, mat, owner="scene"):
        self.c, self.e1, self.e2, self.mat, self.owner = (
            T(corner),
            T(e1),
            T(e2),
            mat,
            owner,
        )
        assert abs(float(dot(self.e1, self.e2))) < 1e-12
        self.n = normalize(torch.cross(self.e1, self.e2, dim=0))
        self.l1, self.l2 = float(dot(self.e1, self.e1)), float(dot(self.e2, self.e2))
        self.area = math.sqrt(self.l1 * self.l2)

    def hit(self, o, d, tmin=1e-9):
        G.touch(self.owner, len(o))
        den = d @ self.n
        safe = torch.where(den.abs() > 1e-15, den, torch.ones_like(den))
        t = ((self.c - o) @ self.n) / safe
        p = o + t[:, None] * d - self.c
        s, u = (p @ self.e1) / self.l1, (p @ self.e2) / self.l2
        ok = (
            (den.abs() > 1e-15) & (t > tmin) & (s >= 0) & (s <= 1) & (u >= 0) & (u <= 1)
        )
        return torch.where(ok, t, torch.full_like(t, INF)), self.n.expand(len(o), 3)

    def clip(self, lo, hi, owner):
        """The part inside the box [lo, hi) of an axis-aligned rectangle (exact), or None."""
        c, e1, e2 = (x.cpu().numpy() for x in (self.c, self.e1, self.e2))
        a = c.copy()
        b = c + e1 + e2
        mn, mx = np.minimum(a, b), np.maximum(a, b)
        nax = int(np.argmax(np.abs(np.cross(e1, e2))))
        if not (lo[nax] <= c[nax] < hi[nax]):
            return None
        mn2, mx2 = np.maximum(mn, lo), np.minimum(mx, hi)
        mn2[nax], mx2[nax] = c[nax], c[nax]
        if np.any((mx2 - mn2)[[i for i in range(3) if i != nax]] <= 1e-12):
            return None
        # keep orientation: e1, e2 along the same axes and signs as the original
        u = int(np.argmax(np.abs(e1)))
        v = int(np.argmax(np.abs(e2)))
        corner = mn2.copy()
        f1 = np.zeros(3)
        f2 = np.zeros(3)
        if e1[u] < 0:
            corner[u] = mx2[u]
        if e2[v] < 0:
            corner[v] = mx2[v]
        f1[u] = np.sign(e1[u]) * (mx2[u] - mn2[u])
        f2[v] = np.sign(e2[v]) * (mx2[v] - mn2[v])
        return Rect(corner, f1, f2, self.mat, owner)


class Mesh:
    """Triangles (Moller-Trumbore); geometric normal (v1 - v0) x (v2 - v0)."""

    def __init__(self, tris, mat, owner="scene"):
        tris = np.asarray(tris, dtype=np.float64)
        self.v0, self.e1, self.e2 = (
            T(tris[:, 0]),
            T(tris[:, 1] - tris[:, 0]),
            T(tris[:, 2] - tris[:, 0]),
        )
        self.nrm = normalize(torch.cross(self.e1, self.e2, dim=1))
        self.mat, self.owner, self.m = mat, owner, len(tris)

    def hit(self, o, d, tmin=1e-9):
        G.touch(self.owner, len(o) * self.m)
        best = torch.full((len(o),), INF, device=G.dev, dtype=DT)
        nb = torch.zeros((len(o), 3), device=G.dev, dtype=DT)
        for i in range(self.m):
            e1, e2, v0 = self.e1[i], self.e2[i], self.v0[i]
            pv = torch.cross(d, e2.expand_as(d), dim=1)
            det = pv @ e1
            inv = 1 / torch.where(det.abs() > 1e-15, det, torch.ones_like(det))
            tv = o - v0
            u = dot(tv, pv) * inv
            qv = torch.cross(tv, e1.expand_as(tv), dim=1)
            v = dot(d, qv) * inv
            t = (qv @ e2) * inv
            ok = (
                (det.abs() > 1e-15)
                & (u >= 0)
                & (v >= 0)
                & (u + v <= 1)
                & (t > tmin)
                & (t < best)
            )
            best = torch.where(ok, t, best)
            nb = torch.where(ok[:, None], self.nrm[i].expand_as(nb), nb)
        return best, nb


class Sphere:
    def __init__(self, center, radius, mat, owner="scene"):
        self.c, self.r, self.mat, self.owner = T(center), float(radius), mat, owner

    def hit(self, o, d, tmin=1e-9):
        G.touch(self.owner, len(o))
        oc = o - self.c
        b = dot(oc, d)
        cq = dot(oc, oc) - self.r * self.r
        disc = b * b - cq
        sq = torch.sqrt(torch.clamp(disc, min=0))
        t0, t1 = -b - sq, -b + sq
        t = torch.where(
            t0 > tmin, t0, torch.where(t1 > tmin, t1, torch.full_like(t0, INF))
        )
        t = torch.where(disc > 0, t, torch.full_like(t, INF))
        p = o + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * d
        return t, (p - self.c) / self.r


class HeightField:
    """A formula surface with no triangles: y = y0 + A sin(kx x + px) sin(kz z + pz) over [x0, x1] x [z0, z1];
    geometric normal (-h_x, 1, -h_z) (up). Intersection: the first sign change of f(t) = y(t) - h(x(t), z(t)) found
    by marching `steps` equal steps over the ray's part inside the footprint slab, then bisection.
    """

    def __init__(
        self, x0, x1, z0, z1, y0, A, kx, kz, px, pz, mat, owner="scene", steps=48
    ):
        self.b = (x0, x1, z0, z1)
        self.y0, self.A, self.kx, self.kz, self.px, self.pz = y0, A, kx, kz, px, pz
        self.mat, self.owner, self.steps = mat, owner, steps
        self.lo = T([x0, y0 - A, z0])
        self.hi = T([x1, y0 + A, z1])

    def h(self, x, z):
        return self.y0 + self.A * torch.sin(self.kx * x + self.px) * torch.sin(
            self.kz * z + self.pz
        )

    def normal(self, p):
        x, z = p[:, 0], p[:, 2]
        hx = (
            self.A
            * self.kx
            * torch.cos(self.kx * x + self.px)
            * torch.sin(self.kz * z + self.pz)
        )
        hz = (
            self.A
            * self.kz
            * torch.sin(self.kx * x + self.px)
            * torch.cos(self.kz * z + self.pz)
        )
        return normalize(torch.stack([-hx, torch.ones_like(hx), -hz], 1))

    def hit(self, o, d, tmin=1e-9):
        G.touch(self.owner, len(o))
        n = len(o)
        tout = torch.full((n,), INF, device=G.dev, dtype=DT)
        nout = torch.zeros((n, 3), device=G.dev, dtype=DT)
        nout[:, 1] = 1.0
        inv = 1 / torch.where(d.abs() > 1e-15, d, torch.full_like(d, 1e-15))
        ta, tb = (self.lo - o) * inv, (self.hi - o) * inv
        t0 = torch.minimum(ta, tb).max(1).values.clamp(min=tmin)
        t1 = torch.maximum(ta, tb).min(1).values
        sel = torch.nonzero(t1 > t0)[:, 0]
        if len(sel) == 0:
            return tout, nout
        o, d, t0, t1 = o[sel], d[sel], t0[sel], t1[sel]
        f = (
            lambda t: o[:, 1]
            + t * d[:, 1]
            - self.h(o[:, 0] + t * d[:, 0], o[:, 2] + t * d[:, 2])
        )  # noqa: E731
        s = torch.linspace(0, 1, self.steps + 1, device=G.dev, dtype=DT)
        tt = t0[:, None] + (t1 - t0)[:, None] * s[None]
        x = o[:, None, 0] + tt * d[:, None, 0]
        z = o[:, None, 2] + tt * d[:, None, 2]
        fv = o[:, None, 1] + tt * d[:, None, 1] - self.h(x, z)
        ch = (fv[:, :-1] * fv[:, 1:]) <= 0
        has = ch.any(1)
        j = torch.argmax(ch.to(torch.int8), 1)
        rows = torch.arange(len(o), device=G.dev)
        a, b = tt[rows, j], tt[rows, j + 1]
        fa = fv[rows, j]
        for _ in range(40):
            m = 0.5 * (a + b)
            fm = f(m)
            left = (fa * fm) <= 0
            b = torch.where(left, m, b)
            a = torch.where(left, a, m)
            fa = torch.where(left, fa, fm)
        t = torch.where(has, 0.5 * (a + b), torch.full_like(a, INF))
        p = o + torch.where(has, t, torch.zeros_like(t))[:, None] * d
        tout[sel] = t
        nout[sel] = self.normal(p)
        return tout, nout


def nearest(prims, o, d, tmin=1e-9):
    """First hit over prims: t (inf: none), prim index (-1), geometric normal."""
    t = torch.full((len(o),), INF, device=G.dev, dtype=DT)
    idx = torch.full((len(o),), -1, device=G.dev, dtype=torch.long)
    n = torch.zeros((len(o), 3), device=G.dev, dtype=DT)
    for i, p in enumerate(prims):
        ti, ni = p.hit(o, d, tmin)
        b = ti < t
        t = torch.where(b, ti, t)
        idx = torch.where(b, torch.full_like(idx, i), idx)
        n = torch.where(b[:, None], ni, n)
    return t, idx, n


def box_exit(lo, hi, o, d):
    """t where a ray from a point in (or on) the box leaves it, and the face (2 axis + high)."""
    inv = 1 / torch.where(d.abs() > 1e-300, d, torch.full_like(d, 1e-300))
    tf = torch.where(d > 0, (hi - o) * inv, (lo - o) * inv)
    tf = torch.where(d.abs() > 1e-300, tf, torch.full_like(tf, INF))
    t, ax = tf.min(1)
    hi_side = d[torch.arange(len(o), device=G.dev), ax] > 0
    return t.clamp(min=0), 2 * ax + hi_side.long()


def box_segment(lo, hi, o, d, tmax):
    """Length of the part of the segment o + [0, tmax] d inside the box, and its start / end t."""
    inv = 1 / torch.where(d.abs() > 1e-300, d, torch.full_like(d, 1e-300))
    ta, tb = (lo - o) * inv, (hi - o) * inv
    t0 = torch.minimum(ta, tb).max(1).values.clamp(min=0)
    t1 = torch.minimum(torch.maximum(ta, tb).min(1).values, tmax)
    return (t1 - t0).clamp(min=0), t0, t1
