#!/usr/bin/env python3
"""The toy table of docs/results.md: one row a quantity of a toy scene, the closed form and what the picture gives.

    python3 tools/toy_table.py RUN_FOLDER [--into docs/results.md] [--marker toy] [--names a,b,...]

RUN_FOLDER holds one folder a toy scene with the `run.log` of `read_scene` (tools/render_toys.sh makes it). The
program prints, after the scene is loaded, `expected <label> = <value>` lines (the closed form) and, after the read,
one `measured <label> = <value>  expected <value>  relative difference <r>` (or `abs difference <d>`, where the
expected value is 0) line for each of them, or `n/a` with the reason where the picture cannot give the quantity. A helper value of the closed form that no picture gives (an area fraction) is left out.
The rows are put between the two comment lines
    <!-- BEGIN toy -->      and      <!-- END toy -->
of each --into file; without --into the table is printed. Nothing is made up: a scene with no log, and a quantity the
picture cannot give, are marked so.
"""
import argparse
import os
import re

SCENES = ['toy_uniform', 'toy_ramp', 'toy_narrow_beam', 'toy_identity_10', 'toy_corner_layers', 'toy_two_sheets',
          'toy_two_sheets_mirror', 'toy_occluders_none', 'toy_occluders_slits', 'toy_occluders_overlap',
          'toy_occluders_small_lamp', 'toy_fog_slab', 'toy_fog_sheet', 'toy_black_channel']

MEASURED = re.compile(r'^\s*measured (.*?) = (\S+)\s+expected (\S+)\s+(relative|abs) difference (\S+)')
NOT_AVAILABLE = re.compile(r'^\s*measured (.*?)(?: = |: )?n/a(.*)$')
EXPECTED = re.compile(r'^\s*expected (.*?) = (\S+)\s+\[')


def number(s):
    try:
        return '%.5g' % float(s)
    except ValueError:
        return s


def rows(folder, name):
    log = os.path.join(folder, name, 'run.log')
    if not os.path.exists(log):
        return [[name, '(no run)', '-', '-', '-']]
    out, seen = [], set()
    for line in open(log, errors='replace'):
        m = MEASURED.match(line)
        if m:
            label, value, expected, kind, diff = m.groups()
            d = float(diff)
            shown = ('%+.3g %%' % (100 * d)) if kind == 'relative' else ('%+.2e (absolute)' % d)
            out.append([name, label, number(expected), number(value), shown])
            out[-1].append((float(expected), float(value)))
            seen.add(label)
            continue
        m = NOT_AVAILABLE.match(line)
        if m:
            seen.add(m.group(1))
            rest = m.group(2).strip()
            if 'is not a thing a picture gives' in rest:
                continue  # a helper value of the closed form (an area fraction), not a quantity of the picture
            e = re.search(r'expected (\S+)\s*$', rest)
            why = re.sub(r'\s*expected \S+\s*$', '', rest).strip('() ')
            out.append([name, m.group(1), number(e.group(1)) if e else '-', 'n/a', why or '-'])
    for line in open(log, errors='replace'):
        m = EXPECTED.match(line)
        if m and m.group(1) not in seen:
            out.append([name, m.group(1), number(m.group(2)), 'not measured', '-'])
            seen.add(m.group(1))
    return merge_bounds(out) or [[name, '(no expected line in the log)', '-', '-', '-']]


LOWER = re.compile(r'^(.*)first bounce \(lower end\)(.*)$')
UPPER = re.compile(r'^(.*)all bounces \(upper end\)(.*)$')


def merge_bounds(out):
    """A quantity that the closed form only bounds (a lower end and an upper end) is one row: the picture is
    inside the two or it is not."""
    merged, k = [], 0
    while k < len(out):
        r = out[k]
        lo = LOWER.match(r[1])
        up = UPPER.match(out[k + 1][1]) if lo and k + 1 < len(out) and len(r) > 5 else None
        if lo and up and lo.groups() == up.groups() and len(out[k + 1]) > 5:
            a, b, v = r[5][0], out[k + 1][5][0], r[5][1]
            where = 'inside' if min(a, b) <= v <= max(a, b) else ('below' if v < min(a, b) else 'above')
            merged.append([r[0], lo.group(1) + 'between the first bounce and all bounces' + lo.group(2),
                           '%s to %s' % (number(str(a)), number(str(b))), r[3], where])
            k += 2
        else:
            merged.append(r[:5])
            k += 1
    return merged


def table(folder, names):
    lines = ['| scene | quantity | closed form | picture | difference |', '| --- | --- | --- | --- | --- |']
    for n in names:
        for r in rows(folder, n):
            lines.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(lines)


def put(path, marker, text):
    src = open(path).read()
    pat = re.compile(r'(<!-- BEGIN %s -->\n).*?(<!-- END %s -->)' % (re.escape(marker), re.escape(marker)), re.S)
    if not pat.search(src):
        raise SystemExit('%s has no <!-- BEGIN %s --> / <!-- END %s --> pair' % (path, marker, marker))
    open(path, 'w').write(pat.sub(lambda m: m.group(1) + text + '\n' + m.group(2), src, count=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run')
    ap.add_argument('--into', action='append', default=[])
    ap.add_argument('--marker', default='toy')
    ap.add_argument('--names', default='')
    a = ap.parse_args()
    text = table(a.run, a.names.split(',') if a.names else SCENES)
    if not a.into:
        print(text)
    for f in a.into:
        put(f, a.marker, text)
        print('wrote', f)


if __name__ == '__main__':
    main()
