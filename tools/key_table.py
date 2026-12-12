#!/usr/bin/env python3
"""The key table of cpp/README.md, made from read_scene's own usage text.

    python3 tools/key_table.py BUILD_FOLDER [--into cpp/README.md] [--marker keys]

`BUILD_FOLDER/read_scene` is run with no scene (it prints its usage and every key with its default as the
parser takes it, and exits with status 2) and once more with `read=lines` (a default can depend on the read:
`push`). The rows are put between the two comment lines
    <!-- BEGIN keys -->      and      <!-- END keys -->
of the file (`--marker NAME` changes the word `keys`); nothing else of the file is touched. Without --into the
table is printed. A default that is an absolute path (the key `out`) is written from the folder `cpp/` down, so
no path of the machine stands in the file. Run it after a key is added or changed.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('build')
    ap.add_argument('--into', default='')
    ap.add_argument('--marker', default='keys')
    a = ap.parse_args()
    text = table(os.path.join(a.build, 'read_scene'))
    if not a.into:
        print(text)
        return
    src = open(a.into).read()
    pat = re.compile(r'(<!-- BEGIN %s -->\n).*?(<!-- END %s -->)' % (re.escape(a.marker), re.escape(a.marker)), re.S)
    if not pat.search(src):
        raise SystemExit('%s has no <!-- BEGIN %s --> / <!-- END %s --> pair' % (a.into, a.marker, a.marker))
    open(a.into, 'w').write(pat.sub(lambda m: m.group(1) + text + '\n' + m.group(2), src, count=1))
    print('wrote', a.into)


if __name__ == '__main__':
    main()
