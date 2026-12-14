#!/usr/bin/env python3
"""The teaser figure of the readme: BOLT in one figure, in a light and a dark variant.

    python3 figures/teaser.py [OUT_FOLDER]        (default: docs/images)

writes OUT_FOLDER/teaser-light.svg and OUT_FOLDER/teaser-dark.svg. The figure is a concept drawing: it holds no
measured number. From the numbers of the formulation it draws only the two toy shapes (a smooth curve, its bin
averages and one narrow spike). It needs Python 3 and nothing else.

Top: the chain light -> object -> light. Middle left: one folder of the front end a kind of cell, all handing over
the one unified cell. Middle right: the back end, before the loop, the loop, after the loop, and the read. Bottom:
the field and the rays as one light in two discretisations, how an operator splits its output, and the read.
"""
import math
import os
import sys

W, H = 1280, 780

THEMES = {
    'light': dict(bg='#ffffff', ink='#1f2328', muted='#59636e', line='#c9d1d9', panel='#f6f8fa', card='#ffffff',
                  field='#0969da', fieldbg='#ddf4ff', ray='#bc4c00', raybg='#fff1e5', solve='#1a7f37',
                  solvebg='#dafbe1', read='#8250df', readbg='#f0e8ff', lamp='#9a6700', lampbg='#fff8c5'),
    'dark': dict(bg='#0d1117', ink='#e6edf3', muted='#9198a1', line='#3d444d', panel='#161b22', card='#0d1117',
                 field='#58a6ff', fieldbg='#0c2d6b', ray='#f0883e', raybg='#4a2208', solve='#3fb950',
                 solvebg='#0f3a1c', read='#bc8cff', readbg='#2e1a54', lamp='#d29922', lampbg='#3d2e00'),
}


class Svg:
    def __init__(self, c):
        self.c = c
        self.out = []

    def add(self, s):
        self.out.append(s)

    def rect(self, x, y, w, h, fill=None, stroke=None, r=8, sw=1.5, dash=None):
        a = 'x="%g" y="%g" width="%g" height="%g" rx="%g"' % (x, y, w, h, r)
        a += ' fill="%s"' % (fill or 'none')
        if stroke:
            a += ' stroke="%s" stroke-width="%g"' % (stroke, sw)
        if dash:
            a += ' stroke-dasharray="%s"' % dash
        self.add('<rect %s/>' % a)

    def text(self, x, y, s, size=15, fill=None, anchor='start', weight='400', style='normal', family=None):
        fam = family or 'system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif'
        s = s.replace('&', '&amp;').replace('<', '&lt;')
        self.add('<text x="%g" y="%g" font-size="%g" fill="%s" text-anchor="%s" font-weight="%s" font-style="%s" '
                 'font-family="%s">%s</text>' % (x, y, size, fill or self.c['ink'], anchor, weight, style, fam, s))

    def mono(self, x, y, s, size=14, fill=None, anchor='start'):
        self.text(x, y, s, size, fill, anchor, family='ui-monospace, SFMono-Regular, Menlo, Consolas, monospace')

    def line(self, x1, y1, x2, y2, stroke=None, sw=1.5, dash=None, arrow=None):
        a = 'x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="%g" stroke-linecap="round"' % (
            x1, y1, x2, y2, stroke or self.c['muted'], sw)
        if dash:
            a += ' stroke-dasharray="%s"' % dash
        if arrow:
            a += ' marker-end="url(#arrow-%s)"' % arrow
        self.add('<line %s/>' % a)

    def path(self, d, stroke=None, sw=1.5, fill='none', arrow=None, dash=None):
        a = 'd="%s" fill="%s" stroke="%s" stroke-width="%g" stroke-linecap="round" stroke-linejoin="round"' % (
            d, fill, stroke or self.c['muted'], sw)
        if arrow:
            a += ' marker-end="url(#arrow-%s)"' % arrow
        if dash:
            a += ' stroke-dasharray="%s"' % dash
        self.add('<path %s/>' % a)

    def circle(self, x, y, r, fill=None, stroke=None, sw=1.5):
        a = 'cx="%g" cy="%g" r="%g" fill="%s"' % (x, y, r, fill or 'none')
        if stroke:
            a += ' stroke="%s" stroke-width="%g"' % (stroke, sw)
        self.add('<circle %s/>' % a)

    def heading(self, x, y, s):
        self.text(x, y, s.upper(), 12.5, self.c['muted'], weight='700')

    def document(self):
        c = self.c
        marks = ''.join(
            '<marker id="arrow-%s" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="%s"/></marker>' % (k, c[k])
            for k in ('muted', 'field', 'ray', 'solve', 'read', 'lamp'))
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" role="img">'
                '<title>BOLT in one figure: light, object, light; the kinds of cell and the unified cell; the solve '
                'before the loop, in the loop and after the loop; the read; the field and the rays as one light</title>'
                '<defs>%s</defs><rect width="%d" height="%d" fill="%s"/>%s</svg>\n'
                % (W, H, W, H, marks, W, H, c['bg'], ''.join(self.out)))


def chain(s):
    c = s.c
    s.heading(40, 36, 'An object is an operator of light')
    y = 112
    # the lamp
    s.circle(86, y, 26, c['lampbg'], c['lamp'])
    for k in range(8):
        a = k * math.pi / 4
        s.line(86 + 32 * math.cos(a), y + 32 * math.sin(a), 86 + 42 * math.cos(a), y + 42 * math.sin(a), c['lamp'], 2)
    s.text(86, y + 66, 'lamp', 14, c['muted'], 'middle')
    s.line(134, y, 214, y, c['muted'], 2.5, arrow='muted')
    s.text(174, y - 12, 'light', 14, c['muted'], 'middle', style='italic')
    # two objects
    xs = [226, 556]
    for k, x in enumerate(xs):
        s.rect(x, y - 56, 250, 112, c['card'], c['field'], 12, 2)
        s.text(x + 125, y - 28, 'object = cell', 15, c['ink'], 'middle', '700')
        s.mono(x + 125, y + 2, 'y = M x + s', 20, c['field'], 'middle')
        s.text(x + 125, y + 30, 'light in -> light out, inside included', 13, c['muted'], 'middle')
        s.text(x + 125, y + 48, '', 12, c['muted'], 'middle')
    s.line(476, y, 556, y, c['muted'], 2.5, arrow='muted')
    s.text(516, y - 12, 'light', 14, c['muted'], 'middle', style='italic')
    s.line(806, y, 886, y, c['muted'], 2.5, arrow='muted')
    s.text(846, y - 12, 'light', 14, c['muted'], 'middle', style='italic')
    s.text(886, y + 5, '...', 26, c['muted'], 'start', '700')
    s.line(930, y, 1010, y, c['muted'], 2.5, arrow='muted')
    # the camera
    s.rect(1022, y - 22, 52, 44, c['readbg'], c['read'], 8, 2)
    s.circle(1048, y, 12, c['card'], c['read'], 2)
    s.add('<path d="M1074,%g l16,-10 v40 l-16,-10 z" fill="%s" stroke="%s" stroke-width="2" stroke-linejoin="round"/>'
          % (y - 10, c['readbg'], c['read']))
    s.text(1056, y + 66, 'camera', 14, c['muted'], 'middle')
    # notes
    s.text(40, y + 66, '', 13, c['muted'])
    s.text(640, 196, 'The scene is N operators joined on their faces: never a table of N² pairs of objects.', 15,
           c['ink'], 'middle')
    s.text(640, 218, 'Empty space is an operator too: it carries light from one face to the next.', 14, c['muted'], 'middle')


def kinds(s):
    c = s.c
    x0, y0 = 40, 262
    s.heading(x0, y0, 'Front end: a kind of cell a folder')
    names = ['triangles', 'formula', 'analytic', 'emitter', 'medium', 'table', 'empty space']
    for k, n in enumerate(names):
        col, row = k % 2, k // 2
        x, y = x0 + col * 128, y0 + 18 + row * 40
        s.rect(x, y, 118, 30, c['panel'], c['line'], 8, 1.2)
        s.mono(x + 59, y + 20, n, 13.5, c['ink'], 'middle')
    # arrows to the unified cell
    s.path('M%g,%g C%g,%g %g,%g %g,%g' % (x0 + 256, y0 + 100, x0 + 266, y0 + 100, x0 + 270, y0 + 98, x0 + 288, y0 + 98),
           c['muted'], 2, arrow='muted')
    # the unified cell
    ux, uy = x0 + 290, y0 + 18
    s.rect(ux, uy, 262, 160, c['card'], c['field'], 12, 2)
    s.text(ux + 131, uy + 26, 'the unified cell', 15.5, c['ink'], 'middle', '700')
    # a region with face bins
    rx, ry, rw, rh = ux + 18, uy + 44, 74, 74
    s.rect(rx, ry, rw, rh, c['fieldbg'], c['field'], 3, 1.8)
    for k in range(1, 4):
        t = k * rw / 4
        s.line(rx + t, ry, rx + t, ry - 7, c['field'], 1.4)
        s.line(rx + t, ry + rh, rx + t, ry + rh + 7, c['field'], 1.4)
        s.line(rx, ry + t, rx - 7, ry + t, c['field'], 1.4)
        s.line(rx + rw, ry + t, rx + rw + 7, ry + t, c['field'], 1.4)
    s.text(rx + rw / 2, ry + rh / 2 + 5, 'M, s', 15, c['field'], 'middle', '700', 'italic')
    s.text(rx + rw / 2, ry + rh + 26, 'own face bins', 12.5, c['muted'], 'middle')
    items = ['region, own bins', 'operator: field part', 'operator: line answer', 'sources', 'declarations']
    for k, t in enumerate(items):
        s.text(ux + 108, uy + 56 + k * 21, t, 13.5, c['ink'])
    s.text(ux + 131, uy + 178, 'the only boundary between front and back end', 13, c['muted'], 'middle', style='italic')


def backend(s):
    c = s.c
    x0, y0 = 660, 262
    s.heading(x0, y0, 'Back end: sees only unified cells')
    boxes = [
        ('before the loop', 'once', c['solve'], c['solvebg'],
         ['assembly', 'channels, build', 'lamp end,', 'entry relation']),
        ('the loop', 'only matrices', c['solve'], c['solvebg'], ['u = A u + b', 'cells\' blocks,', 'hand-over,', 'empty space']),
        ('after the loop', 'once', c['solve'], c['solvebg'], ['correction,', 'differences,', 'cells\' own', 'products']),
    ]
    bw, bh, gap = 130, 132, 18
    for k, (t, sub, col, bg, lines) in enumerate(boxes):
        x = x0 + k * (bw + gap)
        s.rect(x, y0 + 18, bw, bh, bg, col, 12, 2)
        s.text(x + bw / 2, y0 + 44, t, 15, c['ink'], 'middle', '700')
        s.text(x + bw / 2, y0 + 62, sub, 12.5, c['muted'], 'middle', style='italic')
        for j, l in enumerate(lines):
            if k == 1 and j == 0:
                s.mono(x + bw / 2, y0 + 88, l, 15, c['ink'], 'middle')
            else:
                s.text(x + bw / 2, y0 + 86 + j * 17, l, 13, c['ink'], 'middle')
        if k < 2:
            s.line(x + bw + 2, y0 + 84, x + bw + gap - 2, y0 + 84, c['muted'], 2, arrow='muted')
    # the read
    rx, ry, rw, rh = x0 + 3 * (bw + gap), y0 + 18, 118, bh
    s.line(x0 + 3 * (bw + gap) - gap + 2, y0 + 84, rx - 2, y0 + 84, c['muted'], 2, arrow='muted')
    s.rect(rx, ry, rw, rh, c['readbg'], c['read'], 12, 2)
    s.text(rx + rw / 2, y0 + 44, 'the read', 15, c['ink'], 'middle', '700')
    s.text(rx + rw / 2, y0 + 62, 'pixels', 12.5, c['muted'], 'middle', style='italic')
    s.text(rx + rw / 2, y0 + 92, 'a linear map', 13, c['ink'], 'middle')
    s.text(rx + rw / 2, y0 + 111, 'of the solved light', 13, c['ink'], 'middle')
    # once-solve service
    s.rect(x0, y0 + 164, 3 * bw + 2 * gap, 30, c['panel'], c['line'], 8, 1.2, '5 4')
    s.text(x0 + (3 * bw + 2 * gap) / 2, y0 + 184,
           'a cell declares where its private method runs', 12.5, c['muted'], 'middle')
    s.text(rx + rw / 2, y0 + 184, 'many cameras', 12.5, c['muted'], 'middle', style='italic')
    ux_end = 40 + 290 + 262 + 4
    # the cell's frontier to the back end
    s.line(ux_end, y0 + 98, x0 - 6, y0 + 98, c['muted'], 2, arrow='muted')


def one_light(s):
    c = s.c
    x0, y0 = 40, 500
    s.heading(x0, y0, 'Field and rays: one light, two discretisations')
    pw, ph = 380, 130
    PH = ph + 52
    px, py = x0, y0 + 20
    s.rect(px, py, pw, PH, c['card'], c['line'], 10, 1.2)
    base = py + ph + 4

    def curve(t):
        return 0.5 + 0.28 * math.sin(2.1 * t * math.pi) * math.exp(-0.4 * t) + 0.12 * math.cos(5.3 * t)
    n = 8
    # bin averages: the field
    for b in range(n):
        a, e = b / n, (b + 1) / n
        m = sum(curve(a + (e - a) * (i + 0.5) / 24) for i in range(24)) / 24
        bx = px + 18 + a * (pw - 36)
        bwid = (pw - 36) / n
        s.rect(bx + 1, base - m * (ph - 46), bwid - 2, m * (ph - 46), c['fieldbg'], c['field'], 2, 1.2)
    # the smooth light itself
    pts = ['%g,%g' % (px + 18 + (i / 80) * (pw - 36), base - curve(i / 80) * (ph - 46)) for i in range(81)]
    s.add('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.6" stroke-dasharray="4 3"/>' % (' '.join(pts), c['muted']))
    # a ray: a narrow spike the bins cannot hold
    sx = px + 18 + 0.62 * (pw - 36)
    s.line(sx, base, sx, base - (ph - 38), c['ray'], 3)
    s.circle(sx, base - (ph - 38), 4, c['ray'], None)
    s.text(px + 24, py + 20, 'field: an average a bin', 13, c['field'], weight='700')
    s.text(px + pw - 14, py + 20, 'rays: the rest', 13, c['ray'], 'end', '700')
    s.text(px + pw / 2, base + 24, 'light on a face (position x direction)', 12.5, c['muted'], 'middle', style='italic')

    # how an operator splits its output
    sx0 = x0 + 410
    s.rect(sx0, py, 410, PH, c['card'], c['line'], 10, 1.2)
    rows = [('diffuse box', 0.94), ('rough metal', 0.55), ('mirror, glass', 0.05), ('no bins: path tracing', 0.0)]
    s.text(sx0 + 18, py + 24, 'the share of an operator\'s output', 13.5, c['ink'], weight='700')
    bx, bw = sx0 + 170, 220
    for k, (name, f) in enumerate(rows):
        y = py + 42 + k * 28
        s.text(bx - 10, y + 14, name, 13, c['ink'], 'end')
        s.rect(bx, y, bw, 20, c['panel'], None, 3)
        if f > 0:
            s.rect(bx, y, bw * f, 20, c['field'], None, 3)
        if f < 1:
            s.rect(bx + bw * f, y, bw * (1 - f), 20, c['ray'], None, 3)
        s.add('<rect x="%g" y="%g" width="%g" height="20" rx="3" fill="none" stroke="%s" stroke-width="1"/>' % (bx, y, bw, c['line']))
    s.text(bx, py + ph + 40, 'field', 13, c['field'], weight='700')
    s.text(bx + bw, py + ph + 40, 'rays', 13, c['ray'], 'end', '700')
    s.text(bx + bw / 2, py + ph + 40, 'no outside threshold', 12, c['muted'], 'middle', style='italic')

    # the read, two algorithms
    rx0 = x0 + 840
    s.rect(rx0, py, 360, PH, c['card'], c['line'], 10, 1.2)
    s.text(rx0 + 18, py + 24, 'the read at a camera event', 13.5, c['ink'], weight='700')
    s.text(rx0 + 18, py + 44, 'one derivation, two algorithms of equal standing', 12.5, c['muted'], style='italic')
    s.rect(rx0 + 18, py + 56, 324, 34, c['readbg'], c['read'], 8, 1.6)
    s.text(rx0 + 30, py + 78, 'rank gather', 14, c['ink'], weight='700')
    s.text(rx0 + 330, py + 78, 'the program\'s default', 12.5, c['muted'], 'end')
    s.rect(rx0 + 18, py + 98, 324, 34, c['card'], c['read'], 8, 1.4, '5 4')
    s.text(rx0 + 30, py + 120, 'finite angular domain', 14, c['ink'], weight='700')
    s.text(rx0 + 330, py + 120, 'a direction under review', 12.5, c['muted'], 'end')


def foot(s):
    c = s.c
    s.text(640, 748, 'BOLT is a matrix-heavy equivalent of path tracing: regular work, known before it runs, aimed at hardware '
           'without a rasterisation or ray-tracing core.', 14.5, c['ink'], 'middle')
    s.text(640, 770, 'With every operator traced by rays, it is path tracing.', 13.5, c['muted'], 'middle', style='italic')


def make(theme):
    s = Svg(THEMES[theme])
    chain(s)
    kinds(s)
    backend(s)
    one_light(s)
    foot(s)
    return s.document()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'images')
    os.makedirs(out, exist_ok=True)
    for theme in THEMES:
        path = os.path.join(out, 'teaser-%s.svg' % theme)
        with open(path, 'w') as f:
            f.write(make(theme))
        print('wrote', os.path.normpath(path))


if __name__ == '__main__':
    main()
