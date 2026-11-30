"""Matched random numbers: a counter-based generator keyed by WHAT a number is for, not by when it is drawn.

A number is a hash of (path id, smoothing events so far, sharp events since the last one, purpose, extra, dimension).
Two estimators that make the same decision for the same path (the reference path tracer and K4's cells; or the field
mode and the traced mode) then draw the same number, whatever order, batching or cell split they use, and their
paths coincide until the estimators differ. Russian roulette is off in this mode (paths are cut at a smoothing-event
cap instead), since the two estimators apply it at different places.

Purposes: CAM (camera sample), DIR (continuation at a smoothing event), NEE (the emitter sample of a next-event
estimate), DIEL (the dielectric branch, keyed by the sharp count), FLIGHT (the fog flight in one fog cell, keyed by
the sharp count and the cell)."""

import torch

from bolt.guard import DT, G

CAM, DIR, NEE, DIEL, FLIGHT, RR = 1, 2, 3, 4, 5, 6
_C1 = 0xBF58476D1CE4E5B9 - (1 << 64)
_C2 = 0x94D049BB133111EB - (1 << 64)
_P = [0x9E3779B97F4A7C15 - (1 << 64), 0xC2B2AE3D27D4EB4F - (1 << 64), 0x165667B19E3779F9, 0x27D4EB2F165667C5,
      0x2545F4914F6CDD1D, 0x5851F42D4C957F2D, 0x14057B7EF767814F]  # fmt: skip


def _s64(v):
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= (1 << 63) else v


def _lsr(x, s):
    return (x >> s) & ((1 << (64 - s)) - 1)


def _mix(x):
    x = x ^ _lsr(x, 30)
    x = x * _C1
    x = x ^ _lsr(x, 27)
    x = x * _C2
    return x ^ _lsr(x, 31)


def cell_id(key):
    return key[0] + 10 * key[1] + 100 * key[2] + 1


class KeyRNG:
    """Per-row keys of one query's inputs: path id, ns, sh (sharp events since the last smoothing event)."""

    keyed = True

    def __init__(self, pid, ns, sh):
        self.pid, self.ns, self.sh = pid, ns, sh

    def sub(self, s):
        return KeyRNG(self.pid[s], self.ns[s], self.sh[s])

    def u(self, rows, purpose, k, extra_sh=None, extra=0):
        """(len(rows), k) uniforms in [0, 1). extra_sh: sharp events added inside the query (per row)."""
        sh = self.sh[rows] if extra_sh is None else self.sh[rows] + extra_sh
        x = (
            self.pid[rows] * _P[0]
            + self.ns[rows] * _P[1]
            + sh * _P[2]
            + _s64(purpose * _P[3] + int(extra) * _P[4])
        )
        x = _mix(_mix(x))
        out = []
        for j in range(k):
            y = _mix(x + _s64((j + 1) * _P[5]))
            out.append(_lsr(y, 11).to(DT) * (1.0 / (1 << 53)))
        return torch.stack(out, 1)


def urand(gen, rows_or_n, purpose, k, extra_sh=None, extra=0):
    """A torch.Generator draws fresh numbers; a KeyRNG gives the keyed ones for the given rows."""
    if isinstance(gen, KeyRNG):
        rows = (
            torch.arange(rows_or_n, device=G.dev)
            if isinstance(rows_or_n, int)
            else rows_or_n
        )
        return gen.u(rows, purpose, k, extra_sh, extra)
    n = rows_or_n if isinstance(rows_or_n, int) else len(rows_or_n)
    return torch.rand((n, k), device=G.dev, dtype=DT, generator=gen)


def keyed(gen):
    return isinstance(gen, KeyRNG)
