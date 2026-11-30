"""K5: a cell that keeps only a field form (a table on its face bins), no content at render time; and the binning
of a ray-form cell into a field form (K1's 'field form derived by the system').

Bins: bolt.face_bins.FaceBins (P position bins and D equal-solid-angle direction bins a face).

Backward table (what a walk from the camera samples): for an OUT entry o (out-going light, outward frame) it holds
N samples (in entry i, weight w): rays nu-uniform in o are reversed and walked through the source cell's ray form
(K1's walk); where the walk leaves, the in-ray (exit point, reversed exit direction; inward frame) is entry i.
E over the samples = the radiance-form kernel of P_h M P_h, row o. Entries without an exit (absorbed) have i = -1.

StoredCell.walk answers K1's walk query from the table alone: out entry of the arriving ray -> one stored sample
-> a nu-uniform ray in the in entry, continued backward out of the cell. mode='project' re-walks the source cell
with fresh samples instead (the exact bin projection P_h M P_h in expectation; it touches content, inside the
cell's code): the device that separates the table's own sampling error from the projection's error.

Forward table (check iii): for an IN entry i, rays nu-uniform in i walked forward; tau[o, i] = the fraction of
in-entry i's flux that leaves through out entry o (flux form)."""

import torch

from bolt.cells import DEAD, EXIT, Res
from bolt.face_bins import FaceBins
from bolt.guard import DT, G, enter


def backward_table(src, bins, N, gen, chunk=1 << 19):
    nb = bins.nb
    I = torch.full((nb, N), -1, device=G.dev, dtype=torch.long)
    W = torch.zeros((nb, N, 3), device=G.dev, dtype=DT)
    ent = torch.arange(nb, device=G.dev).repeat_interleave(N)
    for c0 in range(0, len(ent), chunk):
        e = ent[c0 : c0 + chunk]
        p, w, wt, face = bins.sample(e, True, gen)
        r = src.walk(p, -w, gen, face_in=face)
        ok = r.status == EXIT
        i = torch.full_like(e, -1)
        i[ok] = bins.index(r.face[ok], r.o[ok], -r.d[ok], False)
        flat = torch.arange(c0, c0 + len(e), device=G.dev)
        I.view(-1)[flat] = i
        W.view(-1, 3)[flat] = r.w * wt[:, None] * ok[:, None]
    return I, W


def forward_table(src, bins, N, gen, chunk=1 << 19, split=False):
    """tau (nb_out x nb_in) as a dense matrix (one channel: the first), and, with split=True, the free-passage part
    (exits that touched no content: no surface, no fog event)."""
    nb = bins.nb
    tau = torch.zeros((nb, nb), device=G.dev, dtype=DT)
    tau_free = torch.zeros_like(tau) if split else None
    ent = torch.arange(nb, device=G.dev).repeat_interleave(N)
    for c0 in range(0, len(ent), chunk):
        e = ent[c0 : c0 + chunk]
        p, w, wt, face = bins.sample(e, False, gen)
        r = (
            src.walk(p, w, gen, face_in=face, count_scatter=split)
            if split
            else src.walk(p, w, gen, face_in=face)
        )
        ok = r.status == EXIT
        o = bins.index(r.face[ok], r.o[ok], r.d[ok], True)
        val = (r.w[ok, 0] * wt[ok]) / N
        tau.index_put_((o, e[ok]), val, accumulate=True)
        if split:
            fr = r.nevent[ok] == 0
            tau_free.index_put_((o[fr], e[ok][fr]), val[fr], accumulate=True)
    return tau, tau_free


class StoredCell:
    def __init__(self, src, P, D, N, gen, mode="table"):
        self.key, self.lo, self.hi, self.mode = src.key, src.lo, src.hi, mode
        self.bins = FaceBins(src.lo.cpu().numpy(), float(src.hi[0] - src.lo[0]), P, D)
        self.N = N
        self.has_emitter = False
        self._src = src  # used only in mode 'project' and to build the table
        if mode == "table":
            with enter(self.key):
                self.I, self.W = backward_table(src, self.bins, N, gen)
            self.entries = int((self.I >= 0).sum())

    def walk(self, o, d, gen, face_in=None, max_events=None):
        with enter(self.key):
            assert face_in is not None and bool(
                (face_in >= 0).all()
            ), "a stored cell cannot answer a ray that starts inside it"
            G.add("q_stored", len(o))
            n = len(o)
            ob = self.bins.index(face_in, o, -d, True)
            if self.mode == "table":
                j = torch.randint(0, self.N, (n,), device=G.dev, generator=gen)
                i, w = self.I[ob, j], self.W[ob, j]
                G.add("table_reads", n)
            else:
                p, ww, wt, face = self.bins.sample(ob, True, gen)
                r = self._src.walk(p, -ww, gen, face_in=face)
                ok = r.status == EXIT
                i = torch.full_like(ob, -1)
                i[ok] = self.bins.index(r.face[ok], r.o[ok], -r.d[ok], False)
                w = r.w * wt[:, None]
            R = Res(n)
            ok = i >= 0
            p2, w2, wt2, f2 = self.bins.sample(i.clamp(min=0), False, gen)
            R.status = torch.where(ok, EXIT, DEAD)
            R.o, R.d, R.face = p2, -w2, f2
            R.w = w * (wt2 * ok)[:, None]
            return R

    # ---- taking part in the K4 renderer: no vertices, no straight branch of its own
    def _face_of(self, o, d):
        dl = torch.stack(
            [(o - self.lo).abs(), (o - self.hi).abs()], 2
        )  # (n, 3, 2): faces 2a (lo), 2a + 1 (hi)
        inward = torch.stack(
            [d > 0, d < 0], 2
        )  # entering through the lo face needs d_a > 0
        dl = torch.where(inward, dl, torch.full_like(dl, float("inf")))
        f = torch.argmin(dl.reshape(len(o), 6), 1)
        return f  # index a * 2 + side matches the layout 2 a + hi

    def trace(self, o, d, gen, hg):
        """K4's trace answered by the table: the whole binned response as one exit ray. Marked as one sharp vertex
        (nsh = 1): no next-event estimate was taken inside, so an emitter reached after it is counted.
        """
        r = self.walk(o, d, gen, face_in=self._face_of(o, d))
        r.nsh = (r.status == EXIT).long()
        return r

    def transmit(self, o, d):
        """A stored cell has no straight-passage branch of its own: shadow rays through it are blocked (the light
        through it is carried by the continuation, which counts the emitter after it).
        """
        n = len(o)
        z = torch.zeros(n, device=G.dev, dtype=DT)
        return (
            torch.zeros(n, dtype=torch.bool, device=G.dev),
            z,
            o,
            torch.zeros(n, dtype=torch.long, device=G.dev),
        )
