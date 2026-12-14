#!/usr/bin/env python3
"""The Results table: one row a picture, from a run folder and a reference folder.

    python3 tools/results_table.py RUN_FOLDER REF_FOLDER --into README.md --into docs/results.md
                                   [--segments SEGMENTS_FOLDER] [--marker results] [--tag TAG] [--names a,b,...] [--block 8]

The rows are put between the two comment lines
    <!-- BEGIN results -->      and      <!-- END results -->
of each --into file (`--marker NAME` changes the word `results`); whatever stood between them is
replaced, nothing else of the file is touched. Without --into the table is printed.

Columns (the statistics are those of the acceptance script of the one whole run):
    picture                 the name
    mean against reference  mean(picture) / mean(reference), over the three channels and every pixel
    block error             mean |picture - reference| over blocks of --block x --block pixels (the
                            blocks' means of the difference), as a percentage of mean(reference)
    traced segments a pixel (segments of the frame + segments of the read) / pixels, from the picture's
                            own <picture>_cost.txt (read_scene writes it)
    reference path tracer   the segments a pixel at ONE sample of the cell-free path tracer (path tracing's
                            own cost, what the traced segments a pixel are held against), from the
                            file <name>.txt of --segments (control_segments's output, made by
                            tools/reference_segments.sh)
The reference is brought to the picture's size by a box filter. A picture or a reference that is
missing leaves its cells empty ("-"): no number is made up.
"""
import argparse
import os
import re
import sys

import numpy as np

import pictures as P


def row(run, ref_folder, segments, name, tag, block):
    f = P.main_picture(run, name, tag)
    if f is None:
        return [name, '-', '-', '-', '-']
    pic = P.load(f)
    cost = P.cost_of(f)
    px = pic.shape[0] * pic.shape[1]
    traced = '%.1f' % ((cost.get('segments_frame', 0) + cost.get('segments_read', 0)) / px) if cost else '-'
    seg = P.segments_of(segments, name)
    seg_cell = ('%.1f' % seg) if seg is not None else '-'
    ref, _, d, took = P.reference(ref_folder, name)
    if ref is None:
        return [name, '-', '-', traced, seg_cell]
    print('%-16s reference %s in %s' % (name, took, os.path.basename(d.rstrip('/'))), file=sys.stderr)
    ref = P.resize(ref, pic.shape[1], pic.shape[0])
    if not np.isfinite(pic).all():
        return [name, 'not finite', '-', traced, seg_cell]
    diff = P.block_mean(pic - ref, block)
    return [name,
            '%.3f' % (pic.mean() / ref.mean()),
            '%.1f %%' % (np.abs(diff).mean() / ref.mean() * 100),
            traced,
            seg_cell]


def table(rows):
    out = ['| picture | mean against the reference | block error | traced segments a pixel | the reference path tracer\'s segments a pixel a sample |',
           '| --- | --- | --- | --- | --- |']
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def put(path, marker, text):
    src = open(path).read()
    pat = re.compile(r'(<!-- BEGIN %s -->\n).*?(<!-- END %s -->)' % (re.escape(marker), re.escape(marker)), re.S)
    if not pat.search(src):
        raise SystemExit('%s has no <!-- BEGIN %s --> / <!-- END %s --> pair' % (path, marker, marker))
    open(path, 'w').write(pat.sub(lambda m: m.group(1) + text + '\n' + m.group(2), src, count=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('reference')
    ap.add_argument('--into', action='append', default=[])
    ap.add_argument('--marker', default='results')
    ap.add_argument('--segments', default='')
    ap.add_argument('--tag', default=None)
    ap.add_argument('--names', default='')
    ap.add_argument('--block', type=int, default=8)
    a = ap.parse_args()
    names = a.names.split(',') if a.names else P.EIGHTEEN
    text = table([row(a.run, a.reference, a.segments, n, a.tag, a.block) for n in names])
    if not a.into:
        print(text)
    for f in a.into:
        put(f, a.marker, text)
        print('wrote', f)


if __name__ == '__main__':
    main()
