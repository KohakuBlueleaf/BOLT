#!/usr/bin/env python3
"""The readme's figures, in a light and a dark variant: teaser, operator, light, cell,
frame, shares, check, read, pipeline and compare.

    python3 tools/readme_figures.py RUN_FOLDER [OUT_FOLDER]        (default: docs/images)

The pictures inside the figures are real runs of `read_scene` at 960 x 540, read from RUN_FOLDER:

    read_scene SCENE        960 540 out=RUN_FOLDER tag=_fl                     (enclosure, workshop)
    read_scene enclosure    960 540 out=RUN_FOLDER tag=_raw   reader=field spatial=0
    read_scene --numerics=FILE enclosure 960 540 out=RUN_FOLDER tag=_it1 reader=field spatial=0 order=0
    read_scene blog_spheres 960 540 out=RUN_FOLDER tag=_fl16  g=4 reps=16
    read_scene SCENE        960 540 out=RUN_FOLDER tag=_ray   reader=ray       (enclosure, workshop)
    read_scene SCENE        960 540 out=RUN_FOLDER tag=_field reader=field     (enclosure, workshop)

(FILE holds the line `solve_stop = 1e9`, which ends the solve after its first round) and the pictures of
`blog/res/read-pairs/` and `blog/res/read-parts/`. The matrices of the operator figure are computed here: a two-dimensional
cell, 8 positions by 8 directions on its upper face, its operator counted from rays. Needs NumPy and Pillow.
"""
import base64
import io
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SANS = 'system-ui, -apple-system, Segoe UI, Noto Sans, Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'

THEMES = {
    'light': dict(bg='#ffffff', ink='#1f2328', muted='#59636e', line='#d1d9e0', panel='#f6f8fa', card='#ffffff',
                  grey='#818b98', field='#1a7f37', fieldbg='#dafbe1', ray='#0969da', raybg='#ddf4ff',
                  op='#8250df', opbg='#f3ebff', lamp='#9a6700', lampbg='#fff8c5', event='#bc4c00', eventbg='#fff1e5'),
    'dark': dict(bg='#0d1117', ink='#e6edf3', muted='#9198a1', line='#3d444d', panel='#151b23', card='#0d1117',
                 grey='#6e7681', field='#3fb950', fieldbg='#12341d', ray='#58a6ff', raybg='#0f2c54',
                 op='#bc8cff', opbg='#2b1b4d', lamp='#d29922', lampbg='#3a2c05', event='#f0883e', eventbg='#42210b'),
}


class Svg:
    def __init__(self, theme, w, h):
        self.c, self.w, self.h, self.out = THEMES[theme], w, h, []

    def add(self, s):
        self.out.append(s)

    def col(self, name):
        return self.c.get(name, name)

    def rect(self, x, y, w, h, fill='none', stroke=None, r=6, sw=1.4, dash=None, op=None):
        a = '<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s"' % (x, y, w, h, r, self.col(fill))
        a += ' stroke="%s" stroke-width="%g"' % (self.col(stroke), sw) if stroke else ''
        a += ' stroke-dasharray="%s"' % dash if dash else ''
        self.add(a + (' opacity="%g"' % op if op is not None else '') + '/>')

    def text(self, x, y, s, size=13, fill='ink', anchor='start', bold=False, italic=False, mono=False):
        s = s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        self.add('<text x="%g" y="%g" font-size="%g" fill="%s" text-anchor="%s" font-family="%s"%s%s xml:space="preserve">'
                 '%s</text>' % (x, y, size, self.col(fill), anchor, MONO if mono else SANS,
                                ' font-weight="700"' if bold else '', ' font-style="italic"' if italic else '', s))

    def lines(self, x, y, rows, size=13, fill='muted', step=None, **k):
        for i, s in enumerate(rows):
            self.text(x, y + i * (step or size * 1.42), s, size, fill, **k)

    def line(self, x1, y1, x2, y2, stroke='muted', sw=1.6, dash=None, arrow=False, op=None):
        stroke = self.col(stroke)
        if arrow:
            d = np.hypot(x2 - x1, y2 - y1)
            ux, uy = (x2 - x1) / d, (y2 - y1) / d
            a = 4.2 + 1.9 * sw
            bx, by = x2 - ux * a, y2 - uy * a
            self.add('<polygon points="%.1f,%.1f %.1f,%.1f %.1f,%.1f" fill="%s"/>' % (
                x2, y2, bx - uy * a * .5, by + ux * a * .5, bx + uy * a * .5, by - ux * a * .5, stroke))
            x2, y2 = bx, by
        self.add('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%g"%s%s/>' % (
            x1, y1, x2, y2, stroke, sw, ' stroke-dasharray="%s"' % dash if dash else '',
            ' opacity="%g"' % op if op is not None else ''))

    def dot(self, x, y, r, fill, stroke=None):
        self.add('<circle cx="%g" cy="%g" r="%g" fill="%s"%s/>' % (
            x, y, r, self.col(fill), ' stroke="%s" stroke-width="1.6"' % self.col(stroke) if stroke else ''))

    def picture(self, x, y, w, h, a, frame=True, quality=86, png=False):
        im = Image.fromarray(a) if isinstance(a, np.ndarray) else a
        b = io.BytesIO()
        if png:
            im.save(b, 'PNG', optimize=True)
        else:
            im.resize((int(w * 1.8), int(h * 1.8)), Image.LANCZOS).save(b, 'JPEG', quality=quality)
        self.add('<image x="%g" y="%g" width="%g" height="%g" preserveAspectRatio="none"%s href="data:image/%s;base64,%s"/>' % (
            x, y, w, h, ' style="image-rendering:pixelated"' if png else '', 'png' if png else 'jpeg',
            base64.b64encode(b.getvalue()).decode()))
        if frame:
            self.rect(x, y, w, h, stroke='line', r=0, sw=1)

    def panel(self, x, y, w, h, title=None, colour='ink', right=None, fill='panel', stroke='line', sw=1.4, size=15):
        self.rect(x, y, w, h, fill, stroke, sw=sw)
        if title:
            self.text(x + 14, y + 24, title, size, colour, bold=True)
        if right:
            self.text(x + w - 14, y + 24, right, 12, 'muted', 'end')

    def code(self, x, y, w, rows, size=12.5, step=19):
        """Rows of (text, highlight colour or None, note)."""
        for i, (s, hl, note) in enumerate(rows):
            yy = y + i * step
            if hl:
                self.rect(x, yy - step + 5.5, w, step, hl + 'bg', r=0)
                self.rect(x, yy - step + 5.5, 4, step, hl, r=0)
            self.text(x + 14, yy, s, size, 'ink', mono=True)
            if note:
                self.text(x + w - 10, yy, note, 12, hl or 'muted', 'end', bold=bool(hl))

    def save(self, path):
        s = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">\n' % (self.w, self.h, self.w, self.h)
             + '<rect width="%d" height="%d" fill="%s"/>\n' % (self.w, self.h, self.c['bg']) + '\n'.join(self.out) + '\n</svg>\n')
        with open(path, 'w') as f:
            f.write(s)


# ---- the data -------------------------------------------------------------------------------------------------------

GAIN = {'enclosure': 1.6, 'blog_spheres': 5.0, 'workshop': 1.5}


class Run:
    def __init__(self, folder):
        self.folder = folder

    def load(self, scene, tag, part=''):
        return np.load(os.path.join(self.folder, '%s_lookup_map_%s%s.npy' % (scene, tag, part))).astype('d')

    def tone(self, scene, a):
        return (np.clip(a[:, :, :3] * GAIN[scene], 0, 1) ** (1 / 2.2) * 255 + .5).astype('uint8')

    def pic(self, scene, tag):
        return self.tone(scene, self.load(scene, tag))

    def parts(self, scene, tag):
        """The picture as the light its lines brought (the emission met on the way included) and the light the field held."""
        a, c, v = (self.load(scene, tag, p) for p in ('', '_carried', '_value'))
        return self.tone(scene, c + v), self.tone(scene, np.maximum(a - c - v, 0)), self.tone(scene, a)

    def cells(self, scene, tag):
        ids = self.load(scene, tag, '_cell').astype(int).squeeze()
        pal = np.array([[250, 225, 172], [196, 203, 211], [120, 190, 197], [98, 168, 176], [222, 226, 231], [170, 178, 187],
                        [233, 150, 92], [246, 178, 122], [205, 118, 62], [239, 163, 108], [219, 134, 78], [166, 138, 226]], 'uint8')
        a = pal[np.clip(ids, 0, len(pal) - 1)]
        e = np.zeros(ids.shape, bool)
        e[1:] |= ids[1:] != ids[:-1]
        e[:, 1:] |= ids[:, 1:] != ids[:, :-1]
        a[e] = 60
        return a


def operator_matrix(kind, n=8, m=8, rays=3000, seed=1):
    """M[out, in] of a two-dimensional cell (width 1, height 0.1, its floor the surface), upper face to upper face: n
    positions by m directions (even in the sine), each in-bin's flux counted over `rays` rays; what leaves by a side is
    not shown. `kind`: 'diffuse', 'rough' (microfacets, their normals' angle with a deviation of 5 degrees), 'mirror'."""
    g = np.random.default_rng(seed)
    M = np.zeros((n * m, n * m))
    for i in range(n):
        for k in range(m):
            x = (i + g.random(rays)) / n
            s = -1 + 2 * (k + g.random(rays)) / m
            t = np.arcsin(s)
            x = x + .1 * np.tan(t)
            ok = (x > 0) & (x < 1)
            if kind == 'diffuse':
                so = -1 + 2 * g.random(rays)
            else:
                to = t + (2 * np.deg2rad(5) * g.standard_normal(rays) if kind == 'rough' else 0)
                ok &= np.abs(to) < np.pi / 2
                so = np.sin(to)
            xo = x + .1 * np.tan(np.arcsin(np.clip(so, -1, 1)))
            ok &= (xo > 0) & (xo < 1)
            oi = np.minimum((xo[ok] * n).astype(int), n - 1)
            ok_ = np.minimum(((so[ok] + 1) / 2 * m).astype(int), m - 1)
            np.add.at(M[:, i * m + k], oi * m + ok_, 1 / rays)
    return M


def heat(M, theme, colour):
    c = THEMES[theme]
    lo, hi = (np.array([int(c[k][i:i + 2], 16) for i in (1, 3, 5)]) for k in ('card', colour))
    v = np.clip(M / np.percentile(M[M > 0], 97), 0, 1)[..., None] ** .55
    return Image.fromarray((lo + (hi - lo) * v).astype('uint8'))


# ---- the figures ----------------------------------------------------------------------------------------------------

def arrow_between(s, x, y):
    s.line(x, y, x + 20, y, 'grey', 2.2, arrow=True)


def step(s, x, y, n, title, sub, colour):
    s.dot(x + 13, y - 7, 13, colour)
    s.text(x + 13, y - 1.5, str(n), 15, 'bg', 'middle', bold=True)
    s.text(x + 34, y, title, 19, colour, bold=True)
    s.text(x, y + 24, sub, 14.5, 'muted')


def teaser(theme, run):
    """One scene from the cut to the picture: cells, a cell as an operator, the solve, the read as rays + field."""
    s = Svg(theme, 1080, 772)
    s.text(14, 38, 'Pluma', 30, bold=True)
    s.text(116, 38, 'Composable Blockwise Optical Operators for Unified Ray–Field Light Transport and Measurement', 16)
    s.text(1066, 38, 'light → object → light', 16, 'op', 'end', bold=True)
    s.line(14, 56, 1066, 56, 'line', 1.4)
    lines, field, whole = run.parts('enclosure', '_fl')

    # 1: the scene on the left of a slanted cut, its cells on the right
    x, w, h, y = 14, 300, 169, 90
    step(s, x, y, 1, 'cut the scene into cells', 'a box around every object', 'lamp')
    cells, H, W = run.cells('enclosure', '_fl'), whole.shape[0], whole.shape[1]
    cut = W * .56 - (np.arange(H) - H / 2) * .28
    mask = np.arange(W)[None, :] > cut[:, None]
    both = np.where(mask[..., None], cells, whole)
    both[np.abs(np.arange(W)[None, :] - cut[:, None]) < 3] = 255
    s.picture(x, y + 40, w, h, both)
    s.lines(x, y + 40 + h + 24, ['Cells touch at their faces and trade', 'light there. The empty space between', 'them is a cell too.'], 14.5, 'ink', 21)

    # 2: a cell as an operator, both shares of the light going in and coming out
    x, w = 350, 350
    step(s, x, y, 2, 'a cell is an operator', 'light goes in, light comes out', 'op')
    top, bx, bw, bh = y + 46, x + 103, 144, 158
    s.rect(bx, top, bw, bh, 'opbg', 'op', r=3, sw=2.4)
    s.add('<ellipse cx="%g" cy="%g" rx="40" ry="40" fill="%s" stroke="%s" stroke-width="1.6"/>' % (bx + bw / 2, top + 64, s.c['card'], s.c['grey']))
    s.text(bx + bw / 2, top + 75, 'M', 32, 'op', 'middle', bold=True)
    s.text(bx + bw / 2, top + 130, 'every bounce', 14, 'ink', 'middle')
    s.text(bx + bw / 2, top + 148, 'inside included', 14, 'ink', 'middle')
    n, fh = 6, 96 / 6.
    for i, (vi, vo) in enumerate(zip((10, 16, 50, 34, 14, 8), (20, 25, 29, 28, 24, 19))):
        s.rect(bx - 4 - vi, top + 4 + i * fh, vi, fh - 3, 'field', r=0)
        s.rect(bx + bw + 4, top + 4 + i * fh, vo, fh - 3, 'field', r=0)
        for q in (bx, bx + bw):
            s.line(q - 4, top + 4 + i * fh - 1.5, q + 4, top + 4 + i * fh - 1.5, 'op', 1.2)
    s.line(x + 4, top + 138, bx - 3, top + 124, 'ray', 2.6, arrow=True)
    s.line(bx + bw + 3, top + 124, x + w - 4, top + 138, 'ray', 2.6, arrow=True)
    for q, an in ((x, 'start'), (x + w, 'end')):
        s.text(q, top + 20, 'field', 15, 'field', an, bold=True)
        s.text(q, top + 160, 'rays', 15, 'ray', an, bold=True)
    s.text(x + w / 2, y + 233, 'light out = M × light in + own light', 17, 'op', 'middle', bold=True)
    s.lines(x + w / 2, y + 257, ['How M is found is the cell’s own business:', 'a formula, a table, traced lines.'], 14.5, 'ink', 21, anchor='middle')

    # 3: the solve, by its first round and its last
    x, w = 736, 330
    step(s, x, y, 3, 'solve once, for all pixels', 'every cell at once, only matrices', 'field')
    z, gy = 9.5, y + 42
    for i in range(7):
        for j in range(7):
            on = i == j
            s.rect(x + j * z, gy + i * z, z - 1.5, z - 1.5, 'op' if on else 'field', r=0, op=1 if on else (.55 if (i * 3 + j * 5) % 7 < 3 else .14))
    s.text(x + 84, gy + 27, 'u = A u + b', 19, 'field', bold=True, mono=True)
    s.text(x + 84, gy + 52, 'again, until nothing changes', 14.5, 'ink')
    pw, ph, py = 153, 100, y + 124
    for q, tag, t in ((x, '_it1', 'round 1'), (x + w - pw, '_raw', 'solved')):
        im = Image.fromarray(run.pic('enclosure', tag)).crop((130, 0, 130 + int(540 * pw / ph * .85), int(540 * .85)))
        s.picture(q, py, pw, ph, im)
        s.text(q, py + ph + 20, t, 15, 'field', bold=True)
    s.line(x + pw + 2, py + ph / 2, x + w - pw - 2, py + ph / 2, 'grey', 2.2, arrow=True)
    s.lines(x, py + ph + 41, ['the lamp’s light arrives'], 14.5)
    s.lines(x + w - pw, py + ph + 41, ['every bounce'], 14.5)
    for q in (318, 704):
        s.line(q + 3, y + 125, q + 25, y + 125, 'grey', 2.4, arrow=True)

    # 4: the read
    y = 432
    s.line(14, y - 34, 1066, y - 34, 'line', 1.4)
    step(s, 14, y, 4, 'read a picture: rays + field', 'direct light by a ray to the lamp, bounced light from the field, more rays only for mirrors and glass', 'ray')
    x, yy, ph = 14, y + 42, 140
    fx, fy, px = x + 8, yy + ph - 4, x + 104
    s.line(fx, yy + 4, fx, fy, 'grey', 3)
    s.line(fx, fy, x + 206, fy, 'grey', 3)
    s.rect(x + 108, yy + 4, 44, 8, 'lamp', r=1)
    s.text(x + 158, yy + 13, 'lamp', 14, 'lamp')
    s.add('<path d="M%g %g l24 -10 v20 z" fill="%s"/>' % (x + 180, yy + 60, s.c['ink']))
    s.text(x + 208, yy + 42, 'camera', 14, 'muted', 'end')
    s.line(x + 182, yy + 61, px, fy - 4, 'ink', 1.8)
    for k in range(6):
        s.rect(fx + 3, yy + 8 + k * 20, 9, 18, 'field', r=0, op=.3 + .12 * k)
        s.rect(fx + 18 + k * 30, fy - 12, 28, 9, 'field', r=0, op=(.45, .7, 1, 1, .7, .45)[k])
    s.line(px, fy - 6, x + 128, yy + 14, 'ray', 2.2, arrow=True)
    s.line(px, fy - 6, fx + 14, yy + 66, 'ray', 2.2, arrow=True)
    s.dot(px, fy - 5, 5.5, 'event')
    s.lines(x, yy + ph + 22, ['one pixel, one point'], 15, 'ink', bold=True)
    s.lines(x, yy + ph + 43, ['the field is already there'], 14.5)
    pw = 249
    for q, im, t, d, c in ((248, lines, 'rays', 'the lamp and its sharp shadow', 'ray'), (533, field, 'field', 'the light that has bounced', 'field'),
                           (817, whole, 'the picture', 'no denoiser', 'ink')):
        s.picture(q, yy, pw, ph, im)
        s.text(q, yy + ph + 22, t, 17, c, bold=True)
        s.text(q, yy + ph + 43, d, 14.5, 'muted')
    for q, t in ((515, '+'), (799.5, '=')):
        s.text(q, yy + ph / 2 + 9, t, 27, 'ink', 'middle', bold=True)

    # the three sentences
    y = 684
    s.line(14, y - 12, 1066, y - 12, 'line', 1.4)
    for q, t, d, c in ((14, 'an object is an operator', 'change one, rebuild only that one', 'op'), (350, 'light is rays + field', 'bins hold the smooth, rays the sharp', 'field'),
                       (736, 'no field = path tracing', 'the same method without bins', 'ray')):
        s.text(q, y + 18, t, 18, c, bold=True)
        s.text(q, y + 41, d, 14.5, 'muted')
    s.text(14, 758, 'Every picture comes from the program’s own output for one scene: 13 cells, 960 × 540, 4.2 s from nothing on 24 CPU threads.', 14, 'muted')
    return s


def pair(scene, what):
    return Image.open(os.path.join(ROOT, 'blog/res/read-pairs/%s-%s.png' % (scene, what))).convert('RGB')


def cell_sketch(s, x, y, w, h, kind, label=True):
    """A cell with one line entering at the upper left; what leaves as field (bars on the face) and as rays."""
    s.rect(x, y, w, h, 'card', 'op', r=2, sw=1.8)
    px, py = x + w * .5, y + h * .74
    if kind != 'mirror':
        a = {'diffuse': lambda q: .75, 'rough': lambda q: np.exp(-((q - .74) / .13) ** 2)}[kind]
        for i in range(12):
            q = (i + .5) / 12
            v = 24 * a(q) * (.5 + .5 * np.sin(np.pi * q) if kind == 'diffuse' else 1)
            if v > .8:
                s.rect(x + i * w / 12 + 1, y - v - 1, w / 12 - 2, v, 'field', r=0)
    for i in range(13):
        s.line(x + i * w / 12, y - 2.5, x + i * w / 12, y + 2.5, 'op', 1)
    if kind == 'diffuse':
        for q in (.12, .31, .5, .69, .88):
            s.line(px, py, x + q * w, y + 3, 'field', 1, dash='3 3')
    s.rect(x + w * .2, py, w * .6, h * .13, {'diffuse': 'line', 'rough': 'lampbg', 'mirror': 'raybg'}[kind], 'grey', r=1)
    s.line(x + w * .14, y - 34, px, py, 'ray', 2.2, arrow=True)
    if kind != 'diffuse':
        s.line(px, py, x + w * .86, y - 34, 'ray', 2.2 if kind == 'mirror' else 1.5, arrow=True)
    s.dot(px, py, 4, 'event')


def operator(theme, run):
    s = Svg(theme, 960, 590)
    s.panel(12, 12, 936, 352, 'an object is an operator: the same light goes in, what comes out?', 'op', '8 positions × 8 directions on the upper face')
    specs = [('diffuse', 'a diffuse block', 'field', 'one direction in, all directions out:', 'broad, smooth blocks'),
             ('rough', 'rough metal', 'op', 'one direction in, a lobe out:', 'a blurred mirror'),
             ('mirror', 'a mirror', 'ray', 'one direction in, one out:', 'a few entries, nothing to smooth')]
    for i, (k, name, colour, a, b) in enumerate(specs):
        x = 34 + i * 306
        M = operator_matrix(k)
        sv = np.linalg.svd(M, compute_uv=False)
        rank = int((np.cumsum((sv ** 2)[::-1])[::-1] > (.05 ** 2) * (sv ** 2).sum()).sum())
        s.text(x, 64, name, 15, bold=True)
        cell_sketch(s, x, 116, 112, 92, k)
        s.picture(x + 142, 78, 130, 130, heat(M, theme, colour), png=True)
        s.text(x + 142, 224, 'light in, bin by bin', 11.5, 'muted')
        s.add('<text transform="translate(%g,%g) rotate(-90)" font-size="11.5" fill="%s" font-family="%s">light out</text>' % (x + 136, 208, s.c['muted'], SANS))
        s.lines(x, 252, [a, b], 13, 'ink')
        s.text(x, 296, 'rank %d of 64 within 5 %%' % rank, 13, colour, bold=True)
        s.text(x, 320, {'diffuse': 'cheap as a matrix', 'rough': 'part matrix, part rays', 'mirror': 'cheap as rays'}[k], 13, colour, bold=True)
        print('operator %-8s rank(5%%) %d, column sum %.2f..%.2f' % (k, rank, M.sum(0).min(), M.sum(0).max()))
    s.text(34, 350, 'The matrices are computed from rays through a two-dimensional cell; light that leaves by a side is not drawn.', 12, 'muted')
    y = 378
    s.panel(12, y, 460, 200, 'two objects share a face', 'op')
    s.rect(40, y + 52, 150, 84, 'opbg', 'op')
    s.rect(294, y + 52, 150, 84, 'opbg', 'op')
    s.text(115, y + 78, 'A: has a lamp', 14, 'ink', 'middle', bold=True)
    s.text(115, y + 100, 'sends back 0.5', 13, 'muted', 'middle')
    s.text(115, y + 121, 'y = 0.5 x + 1', 13.5, 'op', 'middle', mono=True)
    s.text(369, y + 78, 'B: no lamp', 14, 'ink', 'middle', bold=True)
    s.text(369, y + 100, 'sends back 0.4', 13, 'muted', 'middle')
    s.text(369, y + 121, 'y = 0.4 x', 13.5, 'op', 'middle', mono=True)
    s.line(194, y + 78, 290, y + 78, 'field', 2.4, arrow=True)
    s.line(290, y + 112, 194, y + 112, 'field', 2.4, arrow=True)
    s.text(242, y + 70, '1.25', 14, 'field', 'middle', bold=True)
    s.text(242, y + 130, '0.50', 14, 'field', 'middle', bold=True)
    s.lines(40, y + 160, ['What leaves one enters the other. The two lines have one', 'solution: A sends 1.25, B sends 0.50.'], 13)
    s.panel(488, y, 460, 200, 'the same number, bounce by bounce', 'field')
    bx, bw, tot = 520, 300, 0
    for i in range(4):
        v = .2 ** i
        s.rect(bx + bw * tot / 1.25, y + 50 + i * 22, max(bw * v / 1.25, 1.5), 15, 'field', r=1)
        tot += v
        s.text(bx + bw + 14, y + 62 + i * 22, '+ %g' % round(v, 3) if i else '1', 13, 'ink', mono=True)
    s.line(bx + bw, y + 44, bx + bw, y + 142, 'op', 1.6, dash='4 3')
    s.text(bx + bw + 14, y + 150, '= 1.25', 13.5, 'op', bold=True, mono=True)
    s.lines(508, y + 164, ['Path tracing adds the bounces one sample at a time.', 'The solve goes straight for the sum.'], 13, step=18)
    return s


def light(theme, run):
    s = Svg(theme, 960, 560)
    lines, field, whole = run.parts('blog_spheres', '_fl16')
    s.panel(12, 12, 936, 250, 'one picture, its two halves as the program writes them', 'ink', 'blog_spheres, 960 × 540')
    w, h = 278, 156
    for x, im, t, d, c in ((28, lines, 'what lines bring', 'the lamp, its shadows, the image in a mirror', 'ray'),
                           (341, field, 'what the field holds', 'light that has bounced, smooth on every face', 'field'),
                           (654, whole, 'the picture', 'their sum, nothing else', 'ink')):
        s.picture(x, 46, w, h, im)
        s.text(x, 46 + h + 22, t, 14.5, c, bold=True)
        s.text(x, 46 + h + 42, d, 12.5, 'muted')
    s.text(323.5, 132, '+', 24, 'ink', 'middle', bold=True)
    s.text(636.5, 132, '=', 24, 'ink', 'middle', bold=True)
    y = 276
    s.panel(12, y, 936, 272, 'how much is field is a choice: the same light on one face, with finer and finer bins', 'ink')
    n = 96
    u, v = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n)
    f = .28 + .5 * np.exp(-((u - .42) / .42) ** 2 - ((v - .45) / .34) ** 2) + 1.1 * np.exp(-((u - .7) ** 2 + (v - .72) ** 2) / .0016)
    g = np.random.default_rng(4)
    card, fc = (np.array([int(s.c[k][i:i + 2], 16) for i in (1, 3, 5)]) for k in ('card', 'field'))
    for i, (b, t, d1, d2) in enumerate(((0, 'no bins', 'all rays:', 'path tracing'), (4, 'coarse', 'the field holds', 'the smooth part'),
                                       (12, 'finer', 'it holds more,', 'fewer rays are left'), (96, 'infinitely fine', 'all field:', 'one big matrix'))):
        x, sz = 44 + i * 232, 128
        if b:
            m = f.reshape(b, n // b, b, n // b).mean((1, 3))
            s.picture(x, y + 46, sz, sz, Image.fromarray((card + (fc - card) * (np.clip(m / 1.1, 0, 1)[..., None] ** .9)).astype('uint8')), png=True)
            rest = np.maximum(f - np.kron(m, np.ones((n // b, n // b))), 0)
        else:
            s.rect(x, y + 46, sz, sz, 'card', 'line', r=0, sw=1)
            rest = f
        k = int(round(95 * rest.sum() / f.sum())) if b < 96 else 0
        if k:
            idx = g.choice(n * n, size=k, p=(rest / rest.sum()).ravel())
            for j in idx:
                s.dot(x + ((j % n) + .5) * sz / n, y + 46 + ((j // n) + .5) * sz / n, 2.5, 'ray')
        s.text(x, y + 196, t, 14.5, 'ink', bold=True)
        s.lines(x, y + 215, [d1, d2], 12.5)
        if i < 3:
            s.line(x + sz + 34, y + 110, x + sz + 70, y + 110, 'grey', 2, arrow=True)
    s.text(932, y + 256, 'across: position on the face; down: direction. Green: the average in each bin. Blue: rays for what the bins miss.', 12, 'muted', 'end')
    return s


def cell(theme, run):
    s = Svg(theme, 960, 566)
    s.panel(12, 12, 936, 246, 'one question: a line comes in, what do you do with it?', 'op', 'unified/ray_part.hpp')
    for i, (k, t, d) in enumerate((('mirror', 'mirror', ['one line goes on,', 'nothing for the bins']),
                                   ('diffuse', 'diffuse block', ['no line; weights on', 'its own bins']),
                                   ('rough', 'rough metal', ['both: a lobe on the', 'bins and a line']))):
        x = 34 + i * 176
        cell_sketch(s, x, 92, 124, 88, k)
        s.text(x, 206, t, 14.5, bold=True)
        s.lines(x, 225, d, 12.5)
    s.line(556, 46, 556, 244, 'line', 1.2)
    s.text(576, 62, 'The answer is one event', 14.5, 'event', bold=True)
    for i, (c, a, b) in enumerate((('field', 'a row', 'weights on the cell’s own face bins'), ('ray', 'lines', 'what goes on, each with its weight'),
                                   ('lamp', 'emission', 'if the cell shines by itself'))):
        yy = 92 + i * 26
        s.dot(584, yy - 5, 5, c)
        s.text(598, yy, a, 13.5, c, bold=True)
        s.text(670, yy, b, 13, 'ink')
    s.lines(576, 186, ['The rest of the program never learns what is inside:', 'no triangle, no normal, no material.',
                       'A better way to compute one object stays', 'inside that object’s cell.'], 13, 'muted', 18)
    y = 272
    s.panel(12, y, 440, 282, 'the heart of a mirror', 'ray', 'frontend/handmade/mirror_slab.cpp')
    s.code(12, y + 52, 440, [
        ('h.cell.rays.answer = [box, k](const Line& line,', None, None),
        ('                              Receiver&) {', None, None),
        ('    ...', None, None),
        ('    Trace out = t;', None, None),
        ('    out.direction = line.direction -', 'ray', None),
        ('        (2.0 * dot(line.direction, b.normal)) * b.normal;', 'ray', None),
        ('    return passed(out, line.weight * k);', 'ray', None),
        ('};', None, None),
    ], 12)
    s.lines(26, y + 222, ['It declares RAYS_ONLY and writes no matrix: where a matrix', 'is needed, the framework builds it from these answers.'], 12.5)
    s.text(26, y + 264, 'A table is the opposite: FIELD_ONLY, a matrix and no line.', 12.5, 'muted')
    s.panel(468, y, 480, 282, 'every kind ends as the same type', 'op', 'unified/unified_cell.hpp')
    kinds = ['triangles', 'formula', 'analytic', 'emitter', 'medium', 'table', 'empty space']
    for i, k in enumerate(kinds):
        s.rect(486, y + 46 + i * 31, 116, 24, 'card', 'line')
        s.text(496, y + 62.5 + i * 31, k, 12.5, mono=True)
        s.line(604, y + 58 + i * 31, 638, y + 151, 'grey', 1.1)
    s.rect(640, y + 92, 132, 118, 'opbg', 'op', sw=2)
    s.text(706, y + 116, 'UnifiedCell', 13.5, 'op', 'middle', bold=True, mono=True)
    for i, t in enumerate(('region and bins', 'field part', 'ray part', 'source')):
        s.text(706, y + 138 + i * 19, t, 12.5, 'ink', 'middle')
    s.line(774, y + 151, 806, y + 151, 'grey', 2, arrow=True)
    s.rect(808, y + 116, 126, 70, 'fieldbg', 'field')
    s.text(871, y + 140, 'solve and read', 13, 'field', 'middle', bold=True)
    s.text(871, y + 160, 'see only this type', 12, 'muted', 'middle')
    s.lines(640, y + 238, ['A new kind is a new folder in the', 'front end; the back end stays as it is.'], 12.5)
    return s


def frame(theme, run):
    s = Svg(theme, 960, 628)
    W = [(12, 300, 'op', 'build', 'once for a scene', '2.5 s'), (330, 300, 'field', 'solve', 'when the light changes', '0.6 s'),
         (648, 300, 'ray', 'read', 'for every camera', '0.7 s')]
    items = [
        [('join the faces', 'which face touches which, and', 'what empty space lies between', '1.0'), ('build the matrices', 'each cell’s operator on its own', 'face bins', '1.5')],
        [('bring in the lamps', 'their light lands on the first', 'faces it meets', '0.2'), ('the loop', 'u = A u + b, only matrices,', 'again, until it stands still', '0.1'),
         ('correct', 'what a bin cannot hold is', 'put back, two small solves', '0.3')],
        [('first hit', 'the faces are rasterised; the', 'cell met answers the line', None), ('gather', 'lines for the sharp part,', 'the field for the rest', None)],
    ]
    for (x, w, c, t, when, sec), its in zip(W, items):
        s.rect(x, 12, w, 322, 'panel', c, sw=2)
        s.text(x + 14, 38, t, 17, c, bold=True)
        s.text(x + 14, 57, when, 13, 'muted')
        s.text(x + w - 14, 38, sec, 17, c, 'end', bold=True)
        for i, (a, b1, b2, q) in enumerate(its):
            y = 72 + i * 86
            s.rect(x + 12, y, w - 24, 76, 'card', 'line')
            s.text(x + 24, y + 23, a, 14, 'ink', bold=True)
            s.lines(x + 24, y + 43, [b1, b2], 12.5, step=18)
            if q:
                s.text(x + w - 24, y + 23, q + ' s', 12.5, 'muted', 'end')
    s.lines(662, 270, ['The solved light is used again for every', 'pixel and every camera.'], 12.5)
    s.lines(26, 270, ['Each cell’s matrix belongs to the object', 'alone: it moves with it.'], 12.5)
    arrow_between(s, 311, 170)
    arrow_between(s, 629, 170)
    y = 350
    s.panel(12, y, 452, 232, 'inside the loop: A, block by block', 'field', 'schematic, 5 cells')
    g = np.random.default_rng(3)
    z, n, k = 34, 5, 6
    gx, gy = 34, y + 44
    for i in range(n):
        for j in range(n):
            s.rect(gx + j * z, gy + i * z, z, z, 'card', 'line', r=0, sw=.8)
            if i == j:
                s.rect(gx + j * z + 1.5, gy + i * z + 1.5, z - 3, z - 3, 'op', r=1, op=.8)
            elif abs(i - j) == 1 or (i + j) % 4 == 0:
                for q in range(k):
                    a, b = g.integers(0, 6, 2)
                    s.rect(gx + j * z + 3 + a * 5, gy + i * z + 3 + b * 5, 4, 4, 'field', r=0)
    s.rect(226, y + 52, 13, 13, 'op', r=2, op=.8)
    s.text(246, y + 63, 'a cell’s own operator', 13, 'ink', bold=True)
    s.text(246, y + 81, 'light in to light out, at its faces', 12.5, 'muted')
    s.rect(226, y + 98, 13, 13, 'field', r=2)
    s.text(246, y + 109, 'from cell to cell', 13, 'ink', bold=True)
    s.text(246, y + 127, 'out of one face, into another', 12.5, 'muted')
    s.lines(226, y + 156, ['75,968 unknowns, the same products', 'every round: no search, no random', 'number, no branch on the scene.'], 12.5, 'ink', 18)
    s.panel(480, y, 468, 232, 'what has to be done again', 'ink', 'by the mathematics')
    for i, (t, c) in enumerate((('matrices', 'op'), ('faces', 'op'), ('solve', 'field'), ('read', 'ray'))):
        s.text(706 + i * 68, y + 54, t, 12.5, c, 'middle', bold=True)
    rows = [('the camera moves', '0001'), ('a lamp changes', '0011'), ('an object moves', '0111'), ('an object itself changes', '1111')]
    for i, (t, d) in enumerate(rows):
        yy = y + 84 + i * 33
        s.line(494, yy + 12, 934, yy + 12, 'line', 1)
        s.text(496, yy, t, 13.5)
        for j, q in enumerate(d):
            if q == '1':
                s.dot(706 + j * 68, yy - 5, 6, ('op', 'op', 'field', 'ray')[j])
            else:
                s.dot(706 + j * 68, yy - 5, 2, 'line')
    s.text(496, y + 217, 'An object that changes rebuilds its own matrix and no other.', 12.5, 'muted')
    s.text(14, 606, 'Seconds: the scene enclosure, 960 × 540, 24 threads of a CPU, one frame from nothing (4.2 s with loading the scene and writing the files).', 12.5, 'muted')
    return s


def read(theme, run):
    s = Svg(theme, 960, 640)
    crop = {'enclosure': (210, 110, 750, 448), 'workshop': (110, 60, 590, 360)}
    for i, (tag, t, c, d) in enumerate((('_ray', 'Ray', 'ray', ['go on: send a few lines further and read', 'the field where they land']),
                                        ('_field', 'Field', 'field', ['stop here: read the field at this point', 'and smooth it over the surface']),
                                        ('_fl', 'Flight', 'op', ['direct light here, bounced light from the', 'field, lines only behind mirrors and glass']))):
        x, w = 12 + i * 316, 304
        s.rect(x, 12, w, 592, 'panel', c, sw=2.4 if tag == '_fl' else 1.4)
        s.text(x + 14, 38, t, 17, c, bold=True)
        s.text(x + w - 14, 38, 'reader=' + {'_ray': 'ray', '_field': 'field', '_fl': 'flight'}[tag], 12.5, 'muted', 'end', mono=True)
        # the point seen by the camera
        fx, fy, px = x + 22, 186, x + 168
        s.line(fx, 62, fx, fy, 'grey', 3)
        s.line(fx, fy, x + w - 18, fy, 'grey', 3)
        s.rect(x + 190, 64, 46, 8, 'lamp', r=1)
        s.add('<path d="M%g %g l22 -9 v18 z" fill="%s"/>' % (x + 262, 112, s.c['ink']))
        s.line(x + 264, 114, px, fy - 2, 'ink', 1.5)
        for k in range(6):
            s.rect(fx + 2.5, 66 + k * 19.5, 8, 17, 'field', r=0, op=.35 + .1 * k)
        for k in range(7):
            s.rect(fx + 16 + k * 33, fy - 10, 30, 8, 'field', r=0, op=(.9 if k in (3, 4) else .35) if tag == '_field' else .35)
        if tag != '_field':
            s.line(px, fy - 4, x + 213, 74, 'lamp', 1.8)
        if tag == '_ray':
            for q in (84, 110, 136, 160):
                s.line(px, fy - 4, fx + 12, q, 'ray', 1.8, arrow=True)
        if tag == '_fl':
            s.add('<ellipse cx="%g" cy="%g" rx="17" ry="17" fill="%s" stroke="%s" stroke-width="1.6"/>' % (x + 96, 120, s.c['card'], s.c['grey']))
            s.line(px, fy - 4, x + 112, 128, 'ray', 1.8)
            s.line(x + 112, 128, x + 187, 72, 'ray', 1.8, arrow=True)
        if tag != '_ray':
            s.add('<path d="M%g %g q52 -34 104 0" fill="none" stroke="%s" stroke-width="2.4"/>' % (px - 52, fy - 14, s.c['field']))
        s.dot(px, fy - 3, 5, 'event')
        s.lines(x + 14, 212, d, 13, 'ink')
        for j, sc in enumerate(('enclosure', 'workshop')):
            im = Image.fromarray(run.pic(sc, tag)).crop(crop[sc])
            s.picture(x + 14, 246 + j * 178, w - 28, 172, im)
    s.text(14, 626, 'Crops of 960 × 540 frames, each reader at its lowest cost, the same solved field under all three; no filter across pixels.', 12.5, 'muted')
    return s


def part(scene, what):
    """A share of the light of one picture, from the pictures of the article."""
    return Image.open(os.path.join(ROOT, 'blog/res/read-parts/%s-%s.jpg' % (scene, what))).convert('RGB')


def shares(theme, run):
    """What the default reader adds at one point: first flight, the rest from the field, turned light."""
    s = Svg(theme, 960, 562)
    s.panel(12, 12, 936, 214, None)
    # the room: lamp, wall, floor, glass ball, one point
    fy, px, x0, x1 = 196, 236, 34, 452
    s.line(x0, 34, x0, fy, 'grey', 3)
    s.line(x0, fy, x1, fy, 'grey', 3)
    s.rect(206, 26, 64, 9, 'lamp', r=1)
    s.text(280, 36, 'lamp', 13.5, 'lamp', bold=True)
    for k in range(7):
        s.rect(x0 + 3, 38 + k * 22, 10, 20, 'field', r=0, op=.3 + .1 * k)
    s.text(x0 + 20, 62, 'wall, with its stored light', 13, 'muted')
    s.add('<circle cx="378" cy="112" r="30" fill="%s" stroke="%s" stroke-width="1.8"/>' % (s.c['card'], s.c['grey']))
    s.text(418, 116, 'glass', 13.5, 'muted')
    s.line(px, fy - 6, 236, 38, 'lamp', 2.6, arrow=True)
    for q in (94, 128, 160):
        s.line(x0 + 14, q, px - 8, fy - 8, 'field', 2, arrow=True)
    s.line(px + 5, fy - 7, 352, 128, 'ray', 2.6)
    s.line(352, 128, 366, 85, 'ray', 2.6)
    s.line(366, 85, 262, 38, 'ray', 2.6, arrow=True)
    s.dot(px, fy - 4, 6, 'event')
    s.text(px + 12, fy + 18, 'the point a pixel sees', 13, 'event', bold=True)
    x = 492
    for i, (t, d, c) in enumerate((('first flight', ['a ray to the lamp; blocked, it is a shadow'], 'lamp'),
                                   ('the rest', ['everything that has bounced, read from the field', 'with the other two shares taken out'], 'field'),
                                   ('turned light', ['rays through glass and mirrors, counted only', 'when they end on a lamp after a turn'], 'ray'))):
        y = 46 + (0, 48, 114)[i]
        s.rect(x, y - 13, 6, 18 + 19 * len(d), c, r=2)
        s.text(x + 18, y + 2, t, 16, c, bold=True)
        s.lines(x + 18, y + 22, d, 13.5, 'ink', 19)
    w, gap = 222, 16
    h = w * 9 / 16.
    for j, sc in enumerate(('blog_spheres', 'arcade')):
        y = 268 + j * (h + 14)
        for i, (k, t, c) in enumerate((('first', 'first flight', 'lamp'), ('complement', 'the rest', 'field'), ('turned', 'turned light', 'ray'), ('sum', 'the picture', 'ink'))):
            xx = 12 + i * (w + gap)
            s.picture(xx, y, w, h, part(sc, k))
            if j == 0:
                s.text(xx, y - 10, t, 15, c, bold=True)
            if i:
                s.text(xx - gap / 2., y + h / 2 + 7, '=' if i == 3 else '+', 19, 'ink', 'middle', bold=True)
    s.text(12, 550, 'Two scenes, 960 × 540, g = 4, reps = 16; one exposure a row, no denoiser.', 12.5, 'muted')
    return s


def check(theme, run):
    """The rays check the field: agreement on one side moves it, scatter around it does not."""
    s = Svg(theme, 960, 612)
    g = np.random.default_rng(5)
    nodes = np.linspace(0, 1, 7)
    for q, (bias, t, d) in enumerate(((0., 'the rays scatter around the field', 'their differences cancel: the field stays'),
                                      (-.3, 'the rays agree that it is too dark', 'their differences add up: the field moves'))):
        x, w, y, h = 12 + q * 476, 460, 12, 262
        s.panel(x, y, w, h, t, 'ink')
        s.text(x + 14, y + 45, d, 13.5, 'muted')
        X, Y = lambda u: x + 18 + u * (w - 36), lambda v: y + h - 16 - v / 2.2 * 180
        true = lambda u: .95 + .4 * np.sin(np.pi * u) * np.exp(-u)
        u = (np.arange(420) + g.random(420)) / 420
        v = true(u) * np.exp(.5 * g.standard_normal(420) - .125)
        for a, b in zip(u, v):
            if b < 2.15:
                s.add('<circle cx="%.1f" cy="%.1f" r="1.7" fill="%s" opacity=".6"/>' % (X(a), Y(b), s.c['ray']))
        f = true(u) * (1 + bias)
        P, Q, F = np.zeros(7), np.zeros(7), np.zeros(7)
        for a, dd, ff in zip(u, v - f, f):
            k = min(int(a * 6), 5)
            for n, e in ((k, 1 - (a * 6 - k)), (k + 1, a * 6 - k)):
                P[n] += e * dd
                Q[n] += (e * dd) ** 2
                F[n] += e * ff
        corr = np.where(P ** 2 > Q, 1 - Q / np.maximum(P ** 2, 1e-12), 0) * P / F
        z = np.linspace(0, 1, 121)
        for fn, c, sw, dash in ((true(z) * (1 + bias), 'field', 3, None), (true(z) * (1 + bias) * (1 + np.interp(z, nodes, corr)), 'op', 3, None), (true(z), 'ink', 1.8, '6 5')):
            s.add('<polyline fill="none" stroke="%s" stroke-width="%g"%s points="%s"/>' % (
                s.c[c], sw, ' stroke-dasharray="%s"' % dash if dash else '', ' '.join('%.1f,%.1f' % (X(a), Y(b)) for a, b in zip(z, fn))))
    y = 296
    for x, t, c in ((14, 'one ray', 'ray'), (112, 'the field', 'field'), (222, 'after the check', 'op'), (366, 'the true light', 'ink')):
        s.rect(x, y - 9, 18, 5, c, r=1)
        s.text(x + 25, y, t, 13.5, 'ink')
    s.text(948, y, 'a wall, seen from the side; made-up data', 13, 'muted', 'end')
    w, h = 304, 218
    for i, (k, t, d) in enumerate((('before', 'the field alone', 'the ceiling is too dark'), ('sum', 'after the check', 'the rays raised its level'), ('reference', 'reference', 'path tracing'))):
        x = 12 + i * 316
        s.picture(x, 318, w, h, part('arcade', k).crop((330, 0, 776, 320)))
        s.text(x, 318 + h + 22, t, 15.5, ('field', 'op', 'ink')[i], bold=True)
        s.text(x, 318 + h + 42, d, 13.5, 'muted')
    s.text(948, 602, 'A crop of the arcade, 960 × 540, g = 4, reps = 16, one exposure.', 12.5, 'muted', 'end')
    return s


def pipeline(theme, run):
    """The program: scene, front end, the unified cell, the stages of the back end, the picture."""
    s = Svg(theme, 960, 470)
    s.panel(12, 12, 170, 300, 'scene', 'lamp')
    for i, (a, b) in enumerate((('surfaces', 'triangles, formulas'), ('materials', 'the glTF model'), ('lamps, sky', 'area, point, sun'), ('regions', 'where to cut'), ('camera', 'where to look from'))):
        s.text(26, 68 + i * 50, a, 14.5, bold=True)
        s.text(26, 86 + i * 50, b, 12.5, 'muted')
    s.panel(214, 12, 214, 300, 'front end', 'op', 'a folder a kind')
    for i, k in enumerate(('triangles', 'formula', 'analytic', 'emitter', 'medium', 'table', 'empty')):
        s.rect(228, 50 + i * 36, 186, 29, 'opbg', 'op', r=5, sw=1)
        s.text(242, 69 + i * 36, 'frontend/' + k, 13, 'ink', mono=True)
    s.panel(460, 12, 152, 300, None, stroke='op', fill='opbg', sw=2.6)
    s.text(536, 46, 'unified cell', 17, 'op', 'middle', bold=True)
    for i, t in enumerate(('its box', 'its bins', 'matrix or rays', 'answer to a line', 'its own light', 'what it allows')):
        s.text(536, 84 + i * 27, t, 14, 'ink', 'middle')
    s.lines(536, 264, ['the only type', 'both sides know'], 13, 'op', 18, anchor='middle', bold=True)
    s.panel(644, 12, 304, 300, 'back end', 'field', 'a folder a stage')
    for i, (f, t, c) in enumerate((('assembly, empty', 'which face meets which', 'op'), ('carry, channels', 'matrices from lines', 'op'), ('lamp', 'light on its first face', 'field'),
                                   ('solve', 'u = A u + b', 'field'), ('read', 'a pixel, from the solution', 'ray'))):
        y = 50 + i * 51
        s.rect(658, y, 276, 43, c + 'bg', c, r=5, sw=1.2)
        s.text(670, y + 18, f, 13.5, c, bold=True, mono=True)
        s.text(670, y + 35, t, 12.5, 'ink')
    for i in range(4):
        s.line(910, 86 + i * 51, 910, 104 + i * 51, 'grey', 2.2, arrow=True)
    for x in (182, 428, 612):
        s.line(x + 5, 162, x + 28, 162, 'grey', 3, arrow=True)
    s.line(796, 314, 796, 338, 'grey', 3, arrow=True)
    h = 112
    w = h * 16 / 9.
    s.picture(696, 342, w, h, run.pic('enclosure', '_fl'))
    s.text(684, 362, 'the picture', 15, 'ink', 'end', bold=True)
    s.lines(684, 382, ['and a file for each stage'], 13, 'muted', anchor='end')
    s.panel(12, 342, 416, 112, 'path tracer', 'ray', 'pathtracer/', sw=1.4)
    s.lines(26, 390, ['Reads the same scene, knows no cells,', 'and makes the references, on the CPU', 'or on an NVIDIA GPU.'], 13.5, 'ink', 20)
    s.line(97, 314, 97, 338, 'grey', 3, arrow=True)
    return s


def compare(theme, path):
    """Path tracing at 4 samples a pixel, Pluma at its lowest cost, the reference: one exposure a row."""
    W, gut, head = 1800, 8, 46
    pw = (W - 4 * gut) // 3
    ph = pw * 9 // 16
    rows = ['enclosure', 'blog_spheres', 'dining_overview']
    im = Image.new('RGB', (W, head + len(rows) * (ph + gut)), THEMES[theme]['bg'])
    d = ImageDraw.Draw(im)
    font = next(p for p in ('/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf') if os.path.exists(p))
    f = ImageFont.truetype(font, 25)
    for c, (k, t) in enumerate((('pt4', 'path tracing, 4 samples a pixel'), ('flight', 'Pluma, lowest cost'), ('reference', 'reference'))):
        d.text((gut + c * (pw + gut), 6), t, font=f, fill=THEMES[theme]['op' if c == 1 else 'ink'])
        for r, sc in enumerate(rows):
            im.paste(pair(sc, k).resize((pw, ph), Image.LANCZOS), (gut + c * (pw + gut), head + r * (ph + gut)))
    im.save(path, quality=90, optimize=True)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = Run(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'docs', 'images')
    os.makedirs(out, exist_ok=True)
    for f in (teaser, operator, light, cell, frame, shares, check, read, pipeline):
        for theme in THEMES:
            f(theme, run).save(os.path.join(out, '%s-%s.svg' % (f.__name__, theme)))
    for theme in THEMES:
        compare(theme, os.path.join(out, 'compare-%s.jpg' % theme))


if __name__ == '__main__':
    main()
