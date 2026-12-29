#!/usr/bin/env python3
"""Rewrite a production frb_server config's data addresses to loopback.

The production config names the node's physical 10.x data NICs, and a test should
keep its data traffic off the real data network. This copies the config to a NEW
file and rewrites every data_ip_addrs entry to 127.0.0.1 with a unique port -- all receivers now share one IP, so they can no longer share a
port number.

    make-loopback-config.py configs/frb_server/cf05_production.yml OUT.yml

The rewrite is line-based, not a yaml round-trip: everything outside the
rewritten address lines is preserved byte-for-byte, including comments and
formatting. By default nothing else changes -- memory sizes, ssd/nfs dirs,
check_mountpoints and MTU minimums are all left alone (loopback's MTU 65536
clears min_data_mtu on its own).

With --nfs-dir DIR, the acquired files go to DIR (typically on a local disk)
instead of the config's nfs_dir, and the check_mountpoints entries that contain
the config's nfs_dir are dropped, so that the run doesn't depend on that file
system at all. DIR must not be one of the ssd_dirs, where the server keeps its
temporary copies under the same names (a subdirectory is fine).

The output must be an UNTRACKED path (the tracked config is shared with the
real cluster and must not be edited): use the session scratch dir, /tmp, or
plans/. The script refuses to overwrite the input.

rpc_ip_addrs and sifter_ip_addr are left alone by default: their '10.222.3.*'
globs resolve on the cf* nodes. Pass --rpc-loopback if preflight-prod.py reports
that they do not, and then use the loopback addresses for the sifter and in every
rpc command.

Prints the diff it made, so the caller can confirm only the intended lines
changed.
"""

import argparse
import os
import re
import sys

import yaml

# "  - [ '10.0.0.*:5000', '10.0.1.*:5000' ]" or "  - '10.222.3.*:6000'"
RE_ADDR = re.compile(r"'([^']*:\d+)'")


def rewrite_block(lines, key, first_port, host='127.0.0.1'):
    """Rewrite quoted ip:port tokens inside the 'key:' block. Returns
    (new_lines, [(lineno, old, new)], next_port)."""
    out, changes = [], []
    port = first_port
    in_block = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if re.match(rf'^{re.escape(key)}\s*:', stripped):
            in_block = True
            out.append(line)
            continue
        if in_block:
            # The block ends at the first line that is neither a list item nor
            # a blank/comment line.
            if stripped.startswith('-'):
                def sub(m):
                    nonlocal port
                    new = f"{host}:{port}"
                    port += 1
                    return f"'{new}'"
                new_line = RE_ADDR.sub(sub, line)
                if new_line != line:
                    changes.append((i + 1, line.rstrip('\n'), new_line.rstrip('\n')))
                out.append(new_line)
                continue
            if stripped == '' or stripped.startswith('#'):
                out.append(line)
                continue
            in_block = False
        out.append(line)
    return out, changes, port


def rewrite_nfs_dir(lines, new):
    """Point 'nfs_dir' at 'new', and drop the check_mountpoints entries that contain the old one.

    Returns (new_lines, [(lineno, old, new)]). Raises ValueError if that isn't possible."""
    cfg = yaml.safe_load(''.join(lines))
    old = cfg['nfs_dir']
    if not os.path.isabs(new) or "'" in new:
        raise ValueError(f"--nfs-dir must be an absolute path without quotes, got {new!r}")
    if os.path.realpath(new) in [os.path.realpath(d) for d in cfg['ssd_dirs']]:
        raise ValueError(f"--nfs-dir {new} is one of the ssd_dirs; use a subdirectory")
    mounts = [d for d in cfg['check_mountpoints'] if not (old + '/').startswith(d.rstrip('/') + '/')]

    out, changes = list(lines), []
    for key, value in (('nfs_dir', f"'{new}'"),
                       ('check_mountpoints', '[ ' + ', '.join(f"'{d}'" for d in mounts) + ' ]')):
        hits = [i for i, ln in enumerate(lines) if re.match(rf'^{key}\s*:', ln)]
        if len(hits) != 1:
            raise ValueError(f"expected one {key!r} line, found {len(hits)}")
        i = hits[0]
        out[i] = f"{key}: {value}\n"
        if out[i] != lines[i]:
            changes.append((i + 1, lines[i], out[i]))

    # The rewrite is line-based, so check that it changed what it should and nothing else.
    if yaml.safe_load(''.join(out)) != {**cfg, 'nfs_dir': new, 'check_mountpoints': mounts}:
        raise ValueError("the nfs_dir rewrite went wrong -- did the config's format change?")
    return out, changes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', help='the TRACKED production config (read-only)')
    ap.add_argument('dst', help='output path (must be untracked scratch)')
    ap.add_argument('--first-data-port', type=int, default=5000)
    ap.add_argument('--rpc-loopback', action='store_true',
                    help="also rewrite rpc_ip_addrs and sifter_ip_addr to loopback "
                         "(only if their globs do not resolve on this node)")
    ap.add_argument('--first-rpc-port', type=int, default=6000)
    ap.add_argument('--nfs-dir', metavar='DIR',
                    help='write the acquired files here (an absolute path), '
                         'instead of the nfs_dir of the config')
    args = ap.parse_args()

    if os.path.abspath(args.src) == os.path.abspath(args.dst):
        print("make-loopback-config: refusing to overwrite the input "
              "(the tracked config must not be edited)", file=sys.stderr)
        return 2

    with open(args.src) as f:
        lines = f.read().splitlines(keepends=True)

    lines, changes, _ = rewrite_block(lines, 'data_ip_addrs', args.first_data_port)
    if not changes:
        print(f"make-loopback-config: no data_ip_addrs entries rewritten in "
              f"{args.src} -- wrong config, or the format changed?", file=sys.stderr)
        return 2

    if args.rpc_loopback:
        lines, rpc_changes, _ = rewrite_block(lines, 'rpc_ip_addrs',
                                              args.first_rpc_port)
        changes += rpc_changes
        for i, line in enumerate(lines):
            if re.match(r'^sifter_ip_addr\s*:', line):
                lines[i] = re.sub(r"'[^']*:(\d+)'", r"'127.0.0.1:\1'", line)
                changes.append((i + 1, line, lines[i]))

    if args.nfs_dir:
        try:
            lines, nfs_changes = rewrite_nfs_dir(lines, args.nfs_dir)
        except ValueError as e:
            print(f"make-loopback-config: {e}", file=sys.stderr)
            return 2
        changes += nfs_changes

    with open(args.dst, 'w') as f:
        f.writelines(lines)

    print(f"wrote {args.dst} ({len(changes)} line(s) changed):")
    for lineno, old, new in changes:
        print(f"  line {lineno}:")
        print(f"    - {old.strip()}")
        print(f"    + {new.strip()}")
    print("\nEverything else is byte-identical to the source. Pass the new file "
          "to 'pirate_frb run server' in place of the tracked one.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
