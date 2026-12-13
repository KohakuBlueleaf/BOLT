#!/usr/bin/env python3
"""The layering rule of the back end: it reads nothing of the front end.

    python3 tools/backend_includes.py

No source file of cpp/include/bolt/backend/, cpp/src/backend/, cpp/include/bolt/unified/ or cpp/src/unified/ includes a
header of bolt/frontend/, bolt/scene/, bolt/material/ or bolt/pathtracer/, directly or through the headers it includes
(docs/implementation.md 5, CLAUDE.md). Run it by hand before a commit that touches those folders. It prints each file that
reaches a forbidden header and the counts, and its status is 1 if there is any (and 0 if there is none).
"""
import os
import re
import sys

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cpp'))
QUOTED = re.compile(r'^\s*#\s*include\s*"(bolt/[^"]+)"')
FORBIDDEN = ('bolt/frontend/', 'bolt/scene/', 'bolt/material/', 'bolt/pathtracer/')
FOLDERS = ('include/bolt/backend', 'src/backend', 'include/bolt/unified', 'src/unified')


def main():
    start_files = []
    for folder in FOLDERS:
        top = os.path.join(ROOT, folder)
        for here, _, names in os.walk(top):
            start_files.extend(os.path.join(here, n) for n in sorted(names))
    files = reached = faults = 0
    for start in sorted(start_files):
        files += 1
        seen = set()
        stack = [start]
        while stack:
            current = stack.pop()
            try:
                lines = open(current, encoding='utf-8', errors='replace').read().split('\n')
            except OSError:
                continue
            for line in lines:
                m = QUOTED.match(line)
                if not m:
                    continue
                header = m.group(1)
                if header in seen:
                    continue
                seen.add(header)
                reached += 1
                if header.startswith(FORBIDDEN):
                    faults += 1
                    print('  %s reaches %s' % (os.path.relpath(start, ROOT), header))
                stack.append(os.path.join(ROOT, 'include', header))
    print('files of backend/ and unified/: %d, includes followed: %d, reaching frontend/, scene/, material/ or pathtracer/: %d'
          % (files, reached, faults))
    return 0 if files > 0 and faults == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
