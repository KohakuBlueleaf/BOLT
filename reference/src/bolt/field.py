"""K4's FIELD MODE end to end: consistent field forms, the source by deposit, the solve, the read through handles.

The field u is the light that has met at least one smoothing event (the global label: varsigma >= 1), on the boundary
entries of every cell (bolt.face_bins.FaceBins: P position bins x D direction bins a face; flux form). It is split by class:
u1 = exactly one smoothing event so far, u2 = two or more.

Field form of a cell (`build_field`): F_c = P_h M_c P_h, the bin average of the cell's OWN ray form. For each in-entry,
L = lp^2 ld^2 rays, one in each sub-cell of an lp x lp (position) x ld x ld (direction) lattice of the entry,
nu-uniform, are pushed through the cell's own queries (trace, then sample at every handle, inside the cell, until the
ray leaves): the exit is binned into an out-entry. F0 = exits that met no smoothing event inside the cell, F1 = the
others. The jitter inside the sub-cells and the choices at smoothing events (and the dielectric branch, the fog
flight) come from a generator seeded by the cell's key only, so a cell's field form is a function of its own content
and key: switching another cell cannot change it.

Source (`deposit_source`): lamp-end particles (the lamp cell's emit_rays) followed by `trace` across cells through
sharp branches until their first smoothing event (a handle in cell c); c's `deposit` walks the smoothed continuation
inside c to its exit, binned into c's out-entries: b1 (left c after one smoothing event) and b2 (more).

Solve: u1 = F0 H u1 + b1;  u2 = F H u2 + F1 H u1 + b2  (H: the hand-over, out-entry of c through face f = in-entry of
the neighbour through the same face, same position and direction index).

Read (`render_field`): the camera path is traced; each path is in one of three phases.
  FREE   trace / sample; EMIT counted iff no smoothing event yet or a sharp event since the last one; NEE at every
         handle. A handle in a FIELD cell switches to READ; a handle in a TRACED cell is continued by sample (FREE).
  READ   inside the field cell of the handle: sample at every handle (NEE there), EMIT counted iff a sharp event since
         the last smoothing event. When the walk leaves the cell, it reads the in-field of that cell at the exit entry
         (radiance = flux / nu): u1 -> class ns + 1, u2 -> class >= ns + 2. This is (READ) of docs/formulation.md restricted to smoothed
         light, evaluated by the cell's own walk. Then CHAIN.
  CHAIN  the exit ray continues through sharp branches only (trace across cells): an EMIT reached with a sharp event
         since the last smoothing event is counted (never-smoothed light through sharp branches, which the field does
         not carry); the path stops at the first handle (the light from there on is in the field read at the exit).
All cells traced: FREE everywhere = K4's traced renderer (check i)."""

import torch

from bolt.cells import DEAD, EMIT, EXIT, HANDLE
from bolt.face_bins import FaceBins
from bolt.guard import DT, G
from bolt.keyed_random import RR, KeyRNG, urand
from bolt.path_tracer import camera, stats
from bolt.world import nee_k4

FREE, READ, CHAIN = 0, 1, 2


def cell_seed(key, tag=0):
    i, j, k = key
    return 1_000_003 * (i + 1) + 10_007 * (j + 1) + 101 * (k + 1) + 7_919 * tag


def lattice(lp, ld):
    """(L, 4) offsets in [0, 1): lp x lp positions, ld x ld directions (cell centres of a product grid)."""
    a = (torch.arange(lp, device=G.dev, dtype=DT) + 0.5) / lp
    b = (torch.arange(ld, device=G.dev, dtype=DT) + 0.5) / ld
    g = torch.cartesian_prod(a, a, b, b)
    return g.reshape(-1, 4)


def lattice_rays(bins, ent, li, lat, lp, ld, gen):
    """One ray in each sub-cell of the lattice (stratified, jittered inside the sub-cell by the cell's generator):
    E = the exact bin average, so the field form is P_h M P_h without the lattice's quadrature bias (a fixed
    lattice of sub-cell centres under-counts the light entering near a face's edges: 0.1-0.4 % of a cell's
    energy, measured)."""
    width = torch.tensor([1 / lp, 1 / lp, 1 / ld, 1 / ld], device=G.dev, dtype=DT)
    u = (
        lat[li]
        + (torch.rand((len(ent), 4), device=G.dev, dtype=DT, generator=gen) - 0.5)
        * width
    )
    return bins.sample(ent, False, None, u=u.clamp(0.0, 1.0 - 1e-15))


class Field:
    """Bins of every cell, field forms, hand-over, source, solution."""

    def __init__(self, world, P, D):
        self.w, self.P, self.D = world, P, D
        self.nc = len(world.cells)
        self.bins = [
            FaceBins(c.lo.cpu().numpy(), float(c.hi[0] - c.lo[0]), P, D)
            for c in world.cells
        ]
        self.nb = self.bins[0].nb
        self.nu = self.bins[0].nu  # (D,) the same for every cell, face and position
        # hand-over: for each global in-entry j = c * nb + (f, pos, k), the out-entry of the neighbour feeding it
        e = torch.arange(self.nb, device=G.dev)
        f = e // (P * D)
        rest = e % (P * D)
        src = torch.full((self.nc, self.nb), -1, device=G.dev, dtype=torch.long)
        for c in range(self.nc):
            nbr = world.nb[c, f]
            ok = nbr >= 0
            src[c, ok] = nbr[ok] * self.nb + (f[ok] ^ 1) * (P * D) + rest[ok]
        self.hsrc = src.reshape(-1)
        self.F = (
            {}
        )  # cell index -> dict(rows, cols, val (n, 3), cls (n,) 0: no smoothing inside, 1: some)
        self.counts = {}

    # ------------------------------------------------------------------ field forms
    def build_field(self, ci, lp, ld, chunk=1 << 18):
        cell, bins = self.w.cells[ci], self.bins[ci]
        lat = lattice(lp, ld)
        L = len(lat)
        gen = torch.Generator(device=G.dev)
        gen.manual_seed(cell_seed(cell.key))
        rows, cols, vals, cls = [], [], [], []
        n_all = self.nb * L
        t0 = G.tests
        for c0 in range(0, n_all, chunk):
            r_ = torch.arange(c0, min(c0 + chunk, n_all), device=G.dev)
            ent, li = r_ // L, r_ % L
            p, wdir, wt, face = lattice_rays(bins, ent, li, lat, lp, ld, gen)
            r = cell.walk(p, wdir, gen, face_in=face)
            ok = r.status == EXIT
            o = bins.index(r.face[ok], r.o[ok], r.d[ok], True)
            rows.append(o)
            cols.append(ent[ok])
            vals.append(r.w[ok] * (wt[ok] / L)[:, None])
            cls.append((r.nscat[ok] > 0).long())
        rows, cols, vals, cls = (torch.cat(x) for x in (rows, cols, vals, cls))
        # coalesce (o, i, class) duplicates, on the CPU (sequential, so the sum order and the bits are reproducible;
        # the GPU's atomic adds are not)
        key = ((cls * self.nb + rows) * self.nb + cols).cpu()
        uk, inv = torch.unique(key, return_inverse=True)
        v = torch.zeros((len(uk), 3), dtype=DT).index_add_(0, inv, vals.cpu())
        uk, v = uk.to(G.dev), v.to(G.dev)
        self.F[ci] = dict(
            rows=(uk // self.nb) % self.nb,
            cols=uk % self.nb,
            val=v,
            cls=uk // (self.nb * self.nb),
        )
        self.counts[ci] = dict(rays=n_all, tests=G.tests - t0, nnz=len(uk))
        return self.F[ci]

    def push(self, ci, x_in, lp, ld, chunk=1 << 18):
        """A TRACED cell's exit field without a stored field form: the in-field x_in (nb, 3) pushed through the
        cell's own walk by the same lattice and the same per-cell seed as build_field, binned at its exit. Returns
        (y0, y1): exits that met no smoothing event inside the cell / the others. Equal to F0 x, F1 x up to the order
        of summation; costs nb L walks a call."""
        cell, bins = self.w.cells[ci], self.bins[ci]
        lat = lattice(lp, ld)
        L = len(lat)
        gen = torch.Generator(device=G.dev)
        gen.manual_seed(cell_seed(cell.key))
        y = torch.zeros((2, self.nb, 3), device=G.dev, dtype=DT)
        n_all = self.nb * L
        for c0 in range(0, n_all, chunk):
            r_ = torch.arange(c0, min(c0 + chunk, n_all), device=G.dev)
            ent, li = r_ // L, r_ % L
            p, wdir, wt, face = lattice_rays(bins, ent, li, lat, lp, ld, gen)
            r = cell.walk(p, wdir, gen, face_in=face)
            ok = r.status == EXIT
            o = bins.index(r.face[ok], r.o[ok], r.d[ok], True)
            val = r.w[ok] * (wt[ok] / L)[:, None] * x_in[ent[ok]]
            y.index_put_(((r.nscat[ok] > 0).long(), o), val, accumulate=True)
        G.add("push_calls", 1)
        return y[0], y[1]

    def field_hash(self, ci):
        import hashlib  # noqa: PLC0415

        F = self.F[ci]
        h = hashlib.sha256()
        for k in ("rows", "cols", "cls", "val"):
            h.update(F[k].cpu().numpy().tobytes())
        return h.hexdigest()[:16]

    def apply(self, x_in, part):
        """y_out = F_part x_in (block diagonal over cells); x_in (nc, nb, 3); part 'all' | 0 | 1. Cells in
        self.pushed (traced cells: no stored field form) answer by push."""
        y = torch.zeros_like(x_in)
        for ci, lat in getattr(self, "pushed", {}).items():
            y0, y1 = self.push(ci, x_in[ci], *lat)
            y[ci] = y0 + y1 if part == "all" else (y0 if part == 0 else y1)
        for ci, F in self.F.items():
            if part == "all":
                rows, cols, val = F["rows"], F["cols"], F["val"]
            else:
                s = F["cls"] == part
                rows, cols, val = F["rows"][s], F["cols"][s], F["val"][s]
            y[ci].index_add_(0, rows, val * x_in[ci][cols])
        return y

    def handover(self, x_out):
        flat = x_out.reshape(-1, 3)
        ok = self.hsrc >= 0
        y = torch.zeros_like(flat)
        y[ok] = flat[self.hsrc[ok]]
        return y.reshape(x_out.shape)

    # ------------------------------------------------------------------ source by deposit
    def deposit_source(self, n_particles, seed, chunk=1 << 19, max_it=200):
        w = self.w
        gen = torch.Generator(device=G.dev)
        gen.manual_seed(seed)
        b = torch.zeros((2, self.nc, self.nb, 3), device=G.dev, dtype=DT)
        L = w.cells[w.lamp]
        done = 0
        while done < n_particles:
            n = min(chunk, n_particles - done)
            o, d, thr = L.emit_rays(n, gen)
            thr = thr * (n / n_particles)
            cell = torch.full((n,), w.lamp, device=G.dev, dtype=torch.long)
            for it in range(max_it):
                if len(o) == 0:
                    break
                m = len(o)
                st = torch.full((m,), DEAD, device=G.dev, dtype=torch.long)
                ro, rd, rw = (
                    torch.zeros((m, 3), device=G.dev, dtype=DT) for _ in range(3)
                )
                rf, rh = (
                    torch.zeros(m, device=G.dev, dtype=torch.long) for _ in range(2)
                )
                for ci in torch.unique(cell).tolist():
                    s = torch.nonzero(cell == ci)[:, 0]
                    r = w.cells[ci].trace(o[s], d[s], gen, ("lp", it))
                    st[s], ro[s], rd[s], rw[s], rf[s], rh[s] = (
                        r.status,
                        r.o,
                        r.d,
                        r.w,
                        r.face,
                        r.hid,
                    )
                thr = thr * rw
                hnd = st == HANDLE
                for ci in torch.unique(cell[hnd]).tolist():
                    s = torch.nonzero(hnd & (cell == ci))[:, 0]
                    r = w.cells[ci].deposit(("lp", it), rh[s], gen)
                    ok = r.status == EXIT
                    if ok.any():
                        e = self.bins[ci].index(r.face[ok], r.o[ok], r.d[ok], True)
                        c2 = (r.nscat[ok] >= 2).long()
                        val = thr[s][ok] * r.w[ok]
                        b.view(2, -1, 3).index_put_(
                            (c2, ci * self.nb + e), val, accumulate=True
                        )
                for c in w.cells:
                    if hasattr(c, "drop"):
                        c.drop(("lp", it))
                ex = st == EXIT
                newc = torch.where(ex, w.nb[cell, rf.clamp(min=0)], cell)
                keep = ex & (newc >= 0)
                o, d, thr, cell = ro[keep], rd[keep], thr[keep], newc[keep]
            done += n
        self.b1, self.b2 = b[0], b[1]
        return self.b1, self.b2

    # ------------------------------------------------------------------ solve
    def solve(self, tol=1e-12, max_it=2000):
        u1 = self.b1.clone()
        for it1 in range(max_it):
            nu1 = self.apply(self.handover(u1), 0) + self.b1
            dlt = float((nu1 - u1).abs().max() / nu1.abs().max().clamp(min=1e-300))
            u1 = nu1
            if dlt < tol:
                break
        s2 = self.apply(self.handover(u1), 1) + self.b2
        u2 = s2.clone()
        for it2 in range(max_it):
            nu2 = self.apply(self.handover(u2), "all") + s2
            dlt = float((nu2 - u2).abs().max() / nu2.abs().max().clamp(min=1e-300))
            u2 = nu2
            if dlt < tol:
                break
        self.u1_out, self.u2_out = u1, u2
        self.u1_in, self.u2_in = self.handover(u1), self.handover(u2)
        self.iters = (it1 + 1, it2 + 1)
        return u1, u2

    def solve_next_event_variant(self, T, tol=1e-12, max_it=2000):
        """The alternative for a traced cell T: its exit light is NOT put into the field at T's exit but carried as
        rays (through the other cells' unsmoothed part F0, and T's whole response) until its next smoothing event
        elsewhere, where it is deposited (F1). Returns (uN, r) for the total smoothed light (classes not split):
          r  = E_T (F H (uN + r) + b) + (1 - E_T) F0 H r,   uN = (1 - E_T) (F H uN + b + F1 H r).
        """
        b = self.b1 + self.b2
        ET = torch.zeros((self.nc, 1, 1), device=G.dev, dtype=DT)
        ET[T] = 1.0
        uN, r = torch.zeros_like(b), torch.zeros_like(b)
        for it in range(max_it):
            Hu, Hr = self.handover(uN), self.handover(r)
            FHu, FHr = self.apply(Hu, "all"), self.apply(Hr, "all")
            F0Hr, F1Hr = self.apply(Hr, 0), self.apply(Hr, 1)
            nr = ET * (FHu + FHr + b) + (1 - ET) * F0Hr
            nu = (1 - ET) * (FHu + b + F1Hr)
            dlt = float(((nu - uN).abs().max() + (nr - r).abs().max()) / nu.abs().max())
            uN, r = nu, nr
            if dlt < tol:
                break
        return uN, r

    def read_in(self, ci, face, o, d_out):
        """In-field radiance of cell ci (rgb, class 1 and >= 2 parts) arriving along -d_out at exit point o."""
        bins = self.bins[ci]
        e = bins.index(face, o, -d_out, False)
        k = e % self.D
        return (
            self.u1_in[ci][e] / self.nu[k][:, None],
            self.u2_in[ci][e] / self.nu[k][:, None],
        )


def render_field(
    world,
    fld,
    cam,
    spp,
    traced=(),
    seed=0,
    batch_paths=1 << 19,
    max_it=800,
    rr_after=8,
    matched=False,
    ns_cap=40,
    tag_first=False,
    matched_rr=False,
):
    """The picture in K4's field mode. traced: indices of cells whose handles are continued by sample (FREE); every
    other cell's handles are read through the field. fld=None with all cells traced = the traced renderer.
    matched=True: keyed random numbers (bolt.keyed_random); path ids offset by seed. Without matched_rr: no Russian roulette,
    handles after ns_cap smoothing events end the path (as path_tracer.render(matched=True)); with matched_rr: Russian
    roulette with keyed numbers (keyed by the iteration), so that field / mixed / traced runs stay matched until they
    differ. tag_first: also sum classes >= 2 by the cell of the path's first handle."""
    npx = cam["w"] * cam["h"]
    gen = torch.Generator(device=G.dev)
    gen.manual_seed(seed)
    S = torch.zeros((npx, 4, 3), device=G.dev, dtype=DT)
    Q = torch.zeros_like(S)
    Qt = torch.zeros((npx, 3), device=G.dev, dtype=DT)
    Q23 = torch.zeros(
        (npx, 3), device=G.dev, dtype=DT
    )  # second moment of classes >= 2 together
    is_tr = torch.zeros(len(world.cells), dtype=torch.bool, device=G.dev)
    if traced:
        is_tr[list(traced)] = True
    by_cell = torch.zeros((len(world.cells), 3), device=G.dev, dtype=DT)
    k = max(1, batch_paths // npx)
    done = 0
    while done < spp:
        kk = min(k, spp - done)
        pix = torch.arange(npx, device=G.dev).repeat(kk)
        n = len(pix)
        pid = seed * (1 << 40) + done * npx + torch.arange(n, device=G.dev)
        z = torch.zeros(n, device=G.dev, dtype=torch.long)
        o, d = camera(cam, pix, KeyRNG(pid, z, z) if matched else gen)
        first = torch.full((n,), -1, device=G.dev, dtype=torch.long)
        cell = world.locate(o)
        thr = torch.ones((n, 3), device=G.dev, dtype=DT)
        ns = torch.zeros(n, device=G.dev, dtype=torch.long)
        sh = torch.zeros_like(ns)
        mode = torch.zeros_like(ns)
        phase = torch.full_like(ns, FREE)
        hid = torch.zeros_like(ns)
        idx = torch.arange(n, device=G.dev)
        acc = torch.zeros((n, 4, 3), device=G.dev, dtype=DT)
        for it in range(max_it):
            if len(idx) == 0:
                break
            m = len(idx)
            st = torch.full((m,), DEAD, device=G.dev, dtype=torch.long)
            ro, rd, rw, re = (
                torch.zeros((m, 3), device=G.dev, dtype=DT) for _ in range(4)
            )
            rf, rn, rh = (
                torch.zeros(m, device=G.dev, dtype=torch.long) for _ in range(3)
            )
            krng = KeyRNG(pid[idx], ns, sh) if matched else None
            for ci in torch.unique(cell).tolist():
                c = world.cells[ci]
                for md in (0, 1):
                    s = torch.nonzero((cell == ci) & (mode == md))[:, 0]
                    if len(s) == 0:
                        continue
                    g = krng.sub(s) if matched else gen
                    r = (
                        c.trace(o[s], d[s], g, it)
                        if md == 0
                        else c.sample(it - 1, hid[s], g, it)
                    )
                    st[s], ro[s], rd[s], rw[s], re[s], rf[s], rn[s], rh[s] = (
                        r.status,
                        r.o,
                        r.d,
                        r.w,
                        r.emis,
                        r.face,
                        r.nsh,
                        r.hid,
                    )
            smp = mode == 1
            ns = ns + smp.long()
            sh = torch.where(smp, torch.zeros_like(sh), sh) + rn
            thr_b = thr
            thr = thr * rw
            cls = ns.clamp(max=3)
            # emitters: the classical rule (no smoothing yet, or a sharp event since the last one)
            cnt = (st == EMIT) & ((ns == 0) | (sh >= 1))
            r_ = torch.nonzero(cnt)[:, 0]
            if len(r_):
                acc[idx[r_], cls[r_]] += thr_b[r_] * re[r_]
            hnd = st == HANDLE
            chain_stop = hnd & (phase == CHAIN)
            hn = torch.nonzero(hnd & ~chain_stop)[:, 0]
            if len(hn):
                v, _ = nee_k4(
                    world,
                    cell[hn],
                    rh[hn],
                    it,
                    KeyRNG(pid[idx[hn]], ns[hn], sh[hn]) if matched else gen,
                )
                acc[idx[hn], (ns[hn] + 1).clamp(max=3)] += thr[hn] * v
                if tag_first:
                    f0 = hn[first[idx[hn]] < 0]
                    first[idx[f0]] = cell[f0]
            ex = st == EXIT
            # READ: the walk leaves the field cell -> read its in-field at the exit entry, then CHAIN
            rx = torch.nonzero(ex & (phase == READ))[:, 0]
            if len(rx):
                L1 = torch.zeros((len(rx), 3), device=G.dev, dtype=DT)
                L2 = torch.zeros_like(L1)
                for ci in torch.unique(cell[rx]).tolist():
                    s = torch.nonzero(cell[rx] == ci)[:, 0]
                    a, b = fld.read_in(ci, rf[rx[s]], ro[rx[s]], rd[rx[s]])
                    L1[s], L2[s] = a, b
                acc[idx[rx], (ns[rx] + 1).clamp(max=3)] += thr[rx] * L1
                acc[idx[rx], 3] += thr[rx] * L2
                G.add("reads", len(rx))
            newc = torch.where(ex, world.nb[cell, rf.clamp(min=0)], cell)
            G.add("handover", int(ex.sum()))
            keep = (ex & (newc >= 0)) | (hnd & ~chain_stop)
            # phase changes
            to_read = hnd & (phase == FREE) & ~is_tr[cell]
            phase = torch.where(to_read, torch.full_like(phase, READ), phase)
            phase = torch.where(
                ex & (phase == READ), torch.full_like(phase, CHAIN), phase
            )
            o = torch.where(ex[:, None], ro, o)
            d = torch.where(ex[:, None], rd, d)
            mode = torch.where(hnd, torch.ones_like(mode), torch.zeros_like(mode))
            hid = torch.where(hnd, rh, hid)
            if matched and matched_rr:
                if it >= rr_after:
                    qv = thr.max(1).values.clamp(max=1.0)
                    surv = (
                        urand(KeyRNG(pid[idx], ns, sh), m, RR, 1, extra=it)[:, 0] < qv
                    )
                    thr = thr / qv.clamp(min=1e-12)[:, None]
                    keep &= surv
            elif matched:
                keep &= ~(hnd & (ns >= ns_cap))
            elif it >= rr_after:
                qv = thr.max(1).values.clamp(max=1.0)
                surv = torch.rand(m, device=G.dev, dtype=DT, generator=gen) < qv
                thr = thr / qv.clamp(min=1e-12)[:, None]
                keep &= surv
            idx, cell, o, d, thr, ns, sh, mode, hid, phase = (
                x[keep] for x in (idx, newc, o, d, thr, ns, sh, mode, hid, phase)
            )
            world.drop(it - 1)
        world.drop(it)
        S.index_add_(0, pix, acc)
        Q.index_add_(0, pix, acc * acc)
        tot = acc.sum(1)
        Qt.index_add_(0, pix, tot * tot)
        a23 = acc[:, 2] + acc[:, 3]
        Q23.index_add_(0, pix, a23 * a23)
        if tag_first:
            okf = first >= 0
            by_cell.index_add_(0, first[okf], a23[okf])
        done += kk
    out = stats(S, Q, Qt, spp)
    out["c23_by_first_cell"] = by_cell / (spp * npx)
    m23 = out["cls"][:, 2] + out["cls"][:, 3]
    out["c23_se"] = torch.sqrt((Q23 / spp - m23 * m23).clamp(min=0) / max(spp - 1, 1))
    return out
