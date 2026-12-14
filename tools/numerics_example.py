#!/usr/bin/env python3
"""Keeps cpp/configs/numerics_fp32.txt equal to the single-precision defaults of the program.

    python3 tools/numerics_example.py BUILD_FOLDER            # compares: status 0 when the file is the defaults
    python3 tools/numerics_example.py BUILD_FOLDER --write    # writes the file from the defaults

The defaults are read from the program, not from its source: `BUILD_FOLDER/base_colour_view.fp32` is run on a
tiny picture of the scene `room` and the numerics file that every picture carries (`room_base_colour.numerics`,
the thresholds in force, written under cpp/out/) is read. The example file is those lines, preceded by a comment
that says what the file is. A change of a default in cpp/src/core/numerics.cpp is followed by `--write`.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE = os.path.join(ROOT, 'cpp', 'configs', 'numerics_fp32.txt')
HEAD = """# The single-precision defaults of the program as a numerics file (--numerics=THIS FILE): an example to copy and
# edit; a program needs no file to run in single precision, and a line below sets the one threshold it names.
# Made by tools/numerics_example.py from the defaults, which it checks the file against: do not edit this copy.
"""


def defaults(build):
    program = os.path.join(build, 'base_colour_view.fp32')
    run = subprocess.run([program, 'room', '4', '4'], capture_output=True, text=True)
    if run.returncode != 0:
        sys.exit('numerics_example: %s ended with status %d: %s' % (program, run.returncode, run.stderr.strip()))
    path = os.path.join(ROOT, 'cpp', 'out', 'room_base_colour.numerics')
    lines = [l.rstrip('\n') for l in open(path)]
    if not lines or lines[0] != 'dtype = fp32':
        sys.exit('numerics_example: %s does not say `dtype = fp32` first' % path)
    return lines[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('build', help='the build folder (it holds base_colour_view.fp32)')
    ap.add_argument('--write', action='store_true', help='write the example file from the defaults')
    a = ap.parse_args()
    text = HEAD + '\n'.join(defaults(a.build)) + '\n'
    if a.write:
        open(EXAMPLE, 'w').write(text)
        print('wrote', os.path.relpath(EXAMPLE, ROOT))
        return 0
    have = open(EXAMPLE).read() if os.path.exists(EXAMPLE) else ''
    if have == text:
        print('cpp/configs/numerics_fp32.txt is the single-precision defaults')
        return 0
    old = dict(l.split(' = ') for l in have.splitlines() if ' = ' in l)
    new = dict(l.split(' = ') for l in text.splitlines() if ' = ' in l)
    for k in sorted(set(old) | set(new)):
        if old.get(k) != new.get(k):
            print('%s: file %s, default %s' % (k, old.get(k), new.get(k)))
    print('cpp/configs/numerics_fp32.txt differs from the defaults (run with --write)')
    return 1


if __name__ == '__main__':
    sys.exit(main())
