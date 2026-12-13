#!/usr/bin/env python3
"""The key table and the usage column of the programs table of cpp/README.md, made from the programs' own text.

    python3 tools/key_table.py BUILD_FOLDER [--into cpp/README.md] [--marker keys]
    python3 tools/key_table.py BUILD_FOLDER --programs --into cpp/README.md [--marker programs]

`BUILD_FOLDER/read_scene` is run with no scene (it prints its usage and every key with its default as the
parser takes it, and exits with status 2) and once more with `read=lines` (a default can depend on the read:
`push`). The rows are put between the two comment lines
    <!-- BEGIN keys -->      and      <!-- END keys -->
of the file (`--marker NAME` changes the word `keys`); nothing else of the file is touched. Without --into the
table is printed. A default that is an absolute path (the key `out`) is written from the folder `cpp/` down, so
no path of the machine stands in the file. Run it after a key is added or changed.

With --programs the fourth column (the usage) of each row of the programs table between
    <!-- BEGIN programs -->   and   <!-- END programs -->
is replaced by what the program itself prints when it is given an option it does not take (its usage line after
`[--dtype=fp32|fp64] [--numerics=FILE]`); a row whose program is not in BUILD_FOLDER is reported and left.
"""
import argparse
import os
import re
import subprocess

ROW = re.compile(r'^  (\w+)=(\S*)  (.*)$')


def usage_keys(program, *args):
    run = subprocess.run([program] + list(args), capture_output=True, text=True)
    keys = []
    for line in run.stderr.split('\n'):
        m = ROW.match(line)
        if m:
            keys.append(m.groups())
    if not keys:
        raise SystemExit('%s printed no keys (status %d)' % (program, run.returncode))
    return keys


def shown(value):
    if value.startswith('/') and '/cpp/' in value:
        return 'cpp/' + value.split('/cpp/')[-1]
    return value


def table(program):
    lookup = usage_keys(program)
    lines = {k: shown(v) for k, v, _ in usage_keys(program, 'read=lines')}
    out = ['| key | default | meaning |', '| --- | --- | --- |']
    for k, v, doc in lookup:
        v = shown(v)
        if k in lines and lines[k] != v:
            d = '`%s` (`%s` with `read=lines`)' % (v, lines[k])
        else:
            d = '`%s`' % v if v else '(empty)'
        out.append('| `%s` | %s | %s |' % (k, d, doc.replace('|', '\\|')))
    return '\n'.join(out)


def usage_of(program):
    run = subprocess.run([program, '--no-such-option'], capture_output=True, text=True)
    for line in run.stderr.split('\n'):
        m = re.match(r'^usage: \S+ \[--dtype=fp32\|fp64\](?: \[--numerics=FILE\])? (.*)$', line)
        if m:
            return m.group(1)
    return None


def programs_table(build, text):
    rows = []
    for line in text.split('\n'):
        m = re.match(r'^\| `(\w+)` \|', line)
        if m:
            cells = [c.strip() for c in re.split(r'(?<!\\)\|(?=(?:[^`]*`[^`]*`)*[^`]*$)', line.strip()[1:-1])]
            usage = usage_of(os.path.join(build, m.group(1)))
            if usage is None:
                print('no usage from', m.group(1))
            elif len(cells) == 5:
                cells[3] = '`%s`' % usage.replace('|', '\\|')
                line = '| ' + ' | '.join(cells).replace(' |  |', ' | |') + ' |'
                line = line.replace('|  |', '| |')
        rows.append(line)
    return '\n'.join(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('build')
    ap.add_argument('--into', default='')
    ap.add_argument('--marker', default=None)
    ap.add_argument('--programs', action='store_true')
    a = ap.parse_args()
    a.marker = a.marker or ('programs' if a.programs else 'keys')
    if a.programs and not a.into:
        raise SystemExit('--programs rewrites a table in a file: give --into')
    src = open(a.into).read() if a.into else ''
    if a.programs:
        pat = re.compile(r'(<!-- BEGIN %s -->\n)(.*?)(<!-- END %s -->)' % (re.escape(a.marker), re.escape(a.marker)), re.S)
        m = pat.search(src)
        if not m:
            raise SystemExit('%s has no <!-- BEGIN %s --> / <!-- END %s --> pair' % (a.into, a.marker, a.marker))
        open(a.into, 'w').write(src[:m.start(2)] + programs_table(a.build, m.group(2).rstrip('\n')) + '\n' + src[m.start(3):])
        print('wrote', a.into)
        return
    text = table(os.path.join(a.build, 'read_scene'))
    if not a.into:
        print(text)
        return
    pat = re.compile(r'(<!-- BEGIN %s -->\n).*?(<!-- END %s -->)' % (re.escape(a.marker), re.escape(a.marker)), re.S)
    if not pat.search(src):
        raise SystemExit('%s has no <!-- BEGIN %s --> / <!-- END %s --> pair' % (a.into, a.marker, a.marker))
    open(a.into, 'w').write(pat.sub(lambda m: m.group(1) + text + '\n' + m.group(2), src, count=1))
    print('wrote', a.into)


if __name__ == '__main__':
    main()
