"""What gallery.py and results_table.py share: the eighteen pictures of the first version, how a
run folder and a reference folder are read, and the pictures' own arithmetic.

A RUN FOLDER holds one folder a picture, as tools/render_gallery.sh writes it:
    RUN/<name>/<stem>_lookup_map.npy    (read_scene's main picture; <stem> is the scene's file stem)
    RUN/<name>/<stem>_lookup_map_cost.txt
A tag (read_scene's key `tag=T`) is part of the file name: `<stem>_lookup_map_T.npy`; pass it as `--tag T`.

A REFERENCE FOLDER holds one folder a picture and a size, as the reference store does:
    REF/<name>_<W>x<H>/<name>_ref.npy          the reference picture (batches combined by read_combine)
    REF/<name>_<W>x<H>/<name>_ref_error.npy    its standard error per pixel
    REF/<name>_<W>x<H>/<name>_lines_b*_cost.txt  the cost files of single batches of the reference run
A picture with no reference there has no reference: its columns are left empty, never filled.

Every path is an argument; nothing here names a path of its own.
"""
import glob
import os
import re

import numpy as np
from PIL import Image

EIGHTEEN = ['blog_mirror', 'blog_spheres', 'blog_bleed', 'two_boxes', 'two_lamps', 'steps',
            'enclosure', 'big_lamp', 'small_lamp', 'blog_ladder', 'dining_overview', 'dining_close',
            'slit', 'three_rooms', 'blog_nextroom', 'workshop', 'arcade', 'reading_room']

# read_scene's by-products; the main picture is the .npy that is none of these.
SIDE = ('_error', '_a', '_delta', '_value', '_carried', '_cell', '_path', '_diff', '_sumsq')


def load(path):
    a = np.load(path).astype(np.float64)
    return a.reshape(a.shape[0], a.shape[1], -1)[:, :, :3]


def main_picture(run, name, tag=None):
    """The path of the picture `name` in a run folder, or None."""
    found = []
    for f in sorted(glob.glob(os.path.join(run, name, '*.npy'))):
        base = os.path.basename(f)[:-4]
        if tag is not None:
            if base.endswith('_' + tag) and not base.endswith(SIDE_TAGGED(tag)):
                found.append(f)
        elif not base.endswith(SIDE):
            found.append(f)
    if len(found) > 1:
        raise SystemExit('%s: several pictures %s; say which with --tag' % (os.path.join(run, name), [os.path.basename(f) for f in found]))
    return found[0] if found else None


def SIDE_TAGGED(tag):
    return tuple(s + '_' + tag for s in SIDE)


def cost_of(picture_path):
    """read_scene's <picture>_cost.txt as a dict of numbers, or {}."""
    f = picture_path[:-4] + '_cost.txt'
    out = {}
    if os.path.exists(f):
        for line in open(f):
            k, _, v = line.partition(' ')
            try:
                out[k] = float(v)
            except ValueError:
                pass
    return out


def reference(ref_folder, name):
    """(picture, error, folder) of the reference of `name`, the largest size there is, or (None, None, None).
    The two dining cameras share one scene: `dining_overview` and `dining_close` look for `dining`."""
    if not ref_folder:
        return None, None, None
    for scene in (name, name.split('_')[0]):
        sizes = []
        for d in glob.glob(os.path.join(ref_folder, scene + '_*x*')):
            m = re.fullmatch(re.escape(scene) + r'_(\d+)x(\d+)', os.path.basename(d))
            if m:
                sizes.append((int(m.group(1)), d))
        for _, d in sorted(sizes, reverse=True):
            p = os.path.join(d, scene + '_ref.npy')
            if os.path.exists(p):
                e = os.path.join(d, scene + '_ref_error.npy')
                return load(p), (load(e) if os.path.exists(e) else None), d
    return None, None, None


def reference_segments(folder, scene):
    """The segments a pixel of one batch of the reference run (its cost file's segments_read over its pixels)."""
    files = sorted(glob.glob(os.path.join(folder, scene + '_lines_b*_cost.txt')))
    if not files:
        return None
    values = []
    for f in files:
        c = {}
        for line in open(f):
            k, _, v = line.partition(' ')
            c[k] = v.strip()
        pic = f[:-len('_cost.txt')] + '.npy'
        if os.path.exists(pic):
            h, w = np.load(pic, mmap_mode='r').shape[:2]
            values.append(float(c['segments_read']) / (w * h))
    return float(np.mean(values)) if values else None


def resize(a, w, h):
    """a to w x h by box filter (a mean of the pixels it covers); a no-op at the same size."""
    if a.shape[1] == w and a.shape[0] == h:
        return a
    return np.stack([np.asarray(Image.fromarray(a[:, :, c].astype(np.float32), mode='F').resize((w, h), Image.BOX))
                     for c in range(3)], axis=2).astype(np.float64)


def block_mean(a, f):
    H, W, C = a.shape
    return a[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f, C).mean(axis=(1, 3))
