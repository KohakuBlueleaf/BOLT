"""The toy room of the cell-contract checks: 1.5 x 1.0 x 1.5 m in cubic cells of 0.5 m (3 x 2 x 3 = 18 cells).

Contents (one kind of cell each):
  (0,0,0) open grey box, a TRIANGLE MESH (10 triangles), floating; plus the wall pieces of that cell
  (2,0,0) flat two-sided MIRROR panel (plane z = 0.25)
  (0,0,1) WATER basin: a sinusoidal height-field dielectric surface (a FORMULA, no triangles) over a diffuse basin
  (2,0,1) GLASS sphere (analytic, ior 1.5)
  (1,0,1) thin homogeneous FOG with a closed grey cube inside it (a medium that contains an object)
  (1,1,2) thin FOG, and the CAMERA inside it
  (1,1,1) the area LAMP (0.3 x 0.3, facing down) under the ceiling
Walls 1 mm inside the room's outer cell faces (left red, right green, the rest white); every wall is split exactly at
the cell faces, so each cell owns its pieces. The global reference uses the same surfaces unsplit.
"""

import math

import numpy as np

from bolt.geometry import HeightField, Mat, Mesh, Rect, Sphere

H = 0.5
N = (3, 2, 3)
EPSW = 1e-3
FOG = dict(sigma_s=0.8, sigma_a=0.2)
FOG_CELLS = [(1, 1, 2), (1, 0, 1)]
LAMP_CELL = (1, 1, 1)
CAMERA = dict(pos=(0.75, 0.62, 1.42), target=(0.75, 0.40, 0.30), fov=80.0, w=32, h=24)

MATS = dict(
    white=Mat("diffuse", (0.75, 0.75, 0.75)),
    red=Mat("diffuse", (0.75, 0.15, 0.12)),
    green=Mat("diffuse", (0.15, 0.70, 0.20)),
    lamp=Mat("emitter", Le=(12.0, 12.0, 12.0)),
    grey=Mat("diffuse", (0.6, 0.6, 0.6)),
    mirror=Mat("mirror", (0.9, 0.9, 0.9)),
    glass=Mat("dielectric", (1, 1, 1), ior=1.5),
    water=Mat("dielectric", (1, 1, 1), ior=1.33),
    basin=Mat("diffuse", (0.25, 0.45, 0.65)),
)


def box_rects(lo, hi, mat, open_top=False):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    r = [
        Rect((x0, y0, z0), (0, 0, z1 - z0), (x1 - x0, 0, 0), mat),  # bottom
        Rect((x0, y0, z0), (0, y1 - y0, 0), (0, 0, z1 - z0), mat),  # x0
        Rect((x1, y0, z0), (0, 0, z1 - z0), (0, y1 - y0, 0), mat),  # x1
        Rect((x0, y0, z0), (x1 - x0, 0, 0), (0, y1 - y0, 0), mat),  # z0
        Rect((x0, y0, z1), (0, y1 - y0, 0), (x1 - x0, 0, 0), mat),  # z1
    ]
    if not open_top:
        r.append(Rect((x0, y1, z0), (x1 - x0, 0, 0), (0, 0, z1 - z0), mat))
    return r


def rect_tris(r):
    c, e1, e2 = (x.cpu().numpy() for x in (r.c, r.e1, r.e2))
    return [[c, c + e1, c + e1 + e2], [c, c + e1 + e2, c + e2]]


def scene(variant="full", epsw=None):
    """Global primitives (owner 'scene'), fog boxes, lamp. variant 'surfaces_only': rectangles and the sphere only
    (no water, no fog, the open box as rectangles), for cross-checks with tracers that handle only those.
    """
    M = MATS
    X, Y, Z = N[0] * H, N[1] * H, N[2] * H
    e = (
        EPSW if epsw is None else epsw
    )  # 'thin' checks: walls 1 micrometre inside the outer faces
    lo, hi = np.array([e, e, e]), np.array([X - e, Y - e, Z - e])
    prims = []
    for a, m_lo, m_hi in (
        (0, M["red"], M["green"]),
        (1, M["white"], M["white"]),
        (2, M["white"], M["white"]),
    ):
        u = np.zeros(3)
        v = np.zeros(3)
        u[(a + 1) % 3] = hi[(a + 1) % 3] - lo[(a + 1) % 3]
        v[(a + 2) % 3] = hi[(a + 2) % 3] - lo[(a + 2) % 3]
        top = lo.copy()
        top[a] = hi[a]
        prims.append(Rect(tuple(lo), tuple(u), tuple(v), m_lo))
        prims.append(Rect(tuple(top), tuple(v), tuple(u), m_hi))
    yl = Y - e - 0.002
    lamp = Rect((0.6, yl, 0.6), (0.3, 0, 0), (0, 0, 0.3), M["lamp"])
    prims.append(lamp)
    # open box as a triangle mesh
    tris = []
    for r in box_rects((0.1, 0.05, 0.1), (0.4, 0.3, 0.4), M["grey"], open_top=True):
        tris += rect_tris(r)
    if variant == "surfaces_only":
        prims += box_rects((0.1, 0.05, 0.1), (0.4, 0.3, 0.4), M["grey"], open_top=True)
    else:
        prims.append(Mesh(tris, M["grey"]))
    prims.append(
        Rect((1.05, 0.05, 0.25), (0.4, 0, 0), (0, 0.4, 0), M["mirror"])
    )  # mirror z = 0.25
    prims.append(Sphere((1.25, 0.2, 0.75), 0.15, M["glass"]))
    fog = []
    if variant != "surfaces_only":
        # water basin (cell (0,0,1)): diffuse basin, water surface as a formula
        b0, b1 = (0.05, 0.02, 0.55), (0.45, 0.20, 0.95)
        prims += box_rects(b0, b1, M["basin"], open_top=True)
        prims.append(HeightField(0.05, 0.45, 0.55, 0.95, 0.13, 0.012, 2 * math.pi / 0.16, 2 * math.pi / 0.13,
                                 0.3, 1.1, M["water"]))  # fmt: skip
        # closed grey cube inside the fog of cell (1,0,1)
        prims += box_rects((0.68, 0.12, 0.68), (0.82, 0.26, 0.82), M["grey"])
        for key in FOG_CELLS:
            fog.append((np.array(key) * H, np.array(key) * H + H))
    return dict(
        prims=prims, lamp=lamp, fog=fog, sigma_s=FOG["sigma_s"], sigma_a=FOG["sigma_a"]
    )


def cell_contents(sc):
    """Each cell's own primitives (owner = its key; axis-aligned rectangles cut exactly at the cell faces), its fog,
    whether it holds the lamp."""
    out = {}
    for k in range(N[2]):
        for j in range(N[1]):
            for i in range(N[0]):
                key = (i, j, k)
                lo, hi = np.array(key) * H, np.array(key) * H + H
                own = []
                for p in sc["prims"]:
                    if isinstance(p, Rect):
                        q = p.clip(lo, hi, key)
                        if q is not None:
                            own.append(q)
                        continue
                    if isinstance(p, Mesh):
                        v = np.concatenate(
                            [
                                p.v0.cpu().numpy(),
                                (p.v0 + p.e1).cpu().numpy(),
                                (p.v0 + p.e2).cpu().numpy(),
                            ]
                        )
                        inside = np.all((v >= lo) & (v <= hi), 1)
                        pts = v
                    elif isinstance(p, Sphere):
                        c = p.c.cpu().numpy()
                        pts = np.stack([c - p.r, c + p.r])
                        inside = np.all((pts >= lo) & (pts <= hi), 1)
                    else:  # HeightField
                        pts = np.stack([p.lo.cpu().numpy(), p.hi.cpu().numpy()])
                        inside = np.all((pts >= lo) & (pts <= hi), 1)
                    if inside.all():
                        q = _copy_owned(p, key)
                        own.append(q)
                    else:
                        assert (
                            not inside.any()
                        ), f"a non-rectangle primitive straddles cell {key}"
                lamp = None
                for q in own:
                    if q.mat.kind == "emitter":
                        lamp = q
                out[key] = dict(
                    lo=lo,
                    hi=hi,
                    prims=own,
                    fog=key in FOG_CELLS and len(sc["fog"]) > 0,
                    lamp=lamp,
                )
    return out


def _copy_owned(p, key):
    import copy  # noqa: PLC0415

    q = copy.copy(p)
    q.owner = key
    return q


def camera_rays(cam, sub_u, sub_v):
    """Directions of camera rays at sub-pixel positions (u, v in [0, 1)) a pixel: (H*W*k, 3) numpy, pixel ids."""
    pos = np.asarray(cam["pos"], float)
    fwd = np.asarray(cam["target"], float) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, (0, 1, 0))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    W, Hh = cam["w"], cam["h"]
    tan = math.tan(math.radians(cam["fov"]) / 2)
    return pos, fwd, right, up, tan, W, Hh
