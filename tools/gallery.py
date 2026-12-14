#!/usr/bin/env python3
"""Pictures of a run folder -> JPEG files for the gallery of the readme.

    python3 tools/gallery.py RUN_FOLDER OUT_FOLDER [--reference REF_FOLDER] [--tag TAG]
                             [--names a,b,...] [--also-reference] [--quality 92] [--width W]

For each name (default: the eighteen of the first version, tools/pictures.py) the picture in
RUN_FOLDER/<name>/ is written to OUT_FOLDER/<name>.jpg; `docs/pictures/` is the folder the readme
links. A name with no picture in the run, or a picture with a value that is not finite, is reported and skipped.

THE ONE TONE RULE (the same for every picture and for its reference):
    value = clip(radiance * k, 0, 1) ** (1 / 2.2), stored as 8 bits,
    k = 1 / (the 99.5th percentile of the mean of the three channels of the REFERENCE picture of that
    scene), or of the picture itself when the scene has no reference. A picture and its reference
    therefore have the same exposure; no other correction (no local tone mapping, no saturation,
    no sharpening) is applied. With --also-reference the reference is written to <name>_reference.jpg.
    --into FILE [--marker gallery] [--prefix docs/pictures] puts the pictures as a grid of three columns of
    markdown images, each with its name, between `<!-- BEGIN gallery -->` and `<!-- END gallery -->` of FILE; the
    images are linked as PREFIX/<name>.jpg.
    --width W brings the written picture to W pixels wide (the height in proportion) by a Lanczos filter, after
    the tone rule: the pictures of the readme are 960 wide, small enough to keep in the tree.
"""
import argparse
import os
import re

import numpy as np
from PIL import Image

import pictures as P


def tone(a, k):
    return (np.clip(np.nan_to_num(a) * k, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8)


def save(img, path, quality, width):
    im = Image.fromarray(img)
    if width and width != im.width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.LANCZOS)
    im.save(path, quality=quality, optimize=True)


def exposure(a):
    return 1.0 / max(np.percentile(np.nan_to_num(a).mean(axis=2), 99.5), 1e-12)


def put_grid(path, marker, names, prefix):
    cells = ['![%s](%s/%s.jpg)<br>`%s`' % (n, prefix, n, n) for n in names]
    cells += [''] * (-len(cells) % 3)
    rows = ['| | | |', '| --- | --- | --- |']
    rows += ['| ' + ' | '.join(cells[i:i + 3]) + ' |' for i in range(0, len(cells), 3)]
    src = open(path).read()
    pat = re.compile(r'(<!-- BEGIN %s -->\n).*?(<!-- END %s -->)' % (re.escape(marker), re.escape(marker)), re.S)
    if not pat.search(src):
        raise SystemExit('%s has no <!-- BEGIN %s --> / <!-- END %s --> pair' % (path, marker, marker))
    open(path, 'w').write(pat.sub(lambda m: m.group(1) + '\n'.join(rows) + '\n' + m.group(2), src, count=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('out')
    ap.add_argument('--reference', default='')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--names', default='')
    ap.add_argument('--also-reference', action='store_true')
    ap.add_argument('--quality', type=int, default=92)
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--into', default='')
    ap.add_argument('--marker', default='gallery')
    ap.add_argument('--prefix', default='docs/pictures')
    a = ap.parse_args()
    names = a.names.split(',') if a.names else P.EIGHTEEN
    os.makedirs(a.out, exist_ok=True)
    written = []
    for name in names:
        f = P.main_picture(a.run, name, a.tag)
        if f is None:
            print('%-16s no picture in %s' % (name, os.path.join(a.run, name)))
            continue
        pic = P.load(f)
        if not np.isfinite(pic).all():
            print('%-16s NOT FINITE (%.1f %% of the values): no picture written' % (name, 100 * (~np.isfinite(pic)).mean()))
            continue
        ref = P.reference(a.reference, name)[0]
        k = exposure(ref if ref is not None else pic)
        save(tone(pic, k), os.path.join(a.out, name + '.jpg'), a.quality, a.width)
        written.append(name)
        line = '%-16s %dx%d exposure %.4g (%s)' % (name, pic.shape[1], pic.shape[0], k,
                                                    'of the reference' if ref is not None else 'of the picture: no reference')
        if a.also_reference and ref is not None:
            save(tone(P.resize(ref, pic.shape[1], pic.shape[0]), k), os.path.join(a.out, name + '_reference.jpg'),
                 a.quality, a.width)
            line += ' + reference'
        print(line)
    if a.into:
        put_grid(a.into, a.marker, written, a.prefix)
        print('wrote', a.into)


if __name__ == '__main__':
    main()
