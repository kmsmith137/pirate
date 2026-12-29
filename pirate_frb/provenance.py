"""Provenance for the files that pirate_frb writes: which code wrote them, where, when and how."""

import datetime
import functools
import os
import socket
import subprocess
import sys


def file_provenance():
    """A dict describing the writer of a file, for the file's metadata.

    Informational: readers don't interpret it. Its keys:

    - ``pirate_version`` (str or None) -- pirate_frb's installed version.
    - ``pirate_git_commit`` (str or None), ``pirate_git_dirty`` (bool or None) -- the commit of
      the pirate source tree, and whether it has uncommitted changes to tracked files (None if
      pirate_frb is not running from a git clone of pirate).
    - ``host`` (str) -- the host name.
    - ``created_utc`` (str) -- now, as ``YYYY-MM-DDTHH:MM:SSZ``.
    - ``command`` (list of str) -- the writer's ``sys.argv``.

    Returns a new dict on each call, so the caller may add keys.
    """

    prov = dict(_code_provenance())
    prov['created_utc'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    prov['command'] = [str(x) for x in sys.argv]
    return prov


@functools.lru_cache(maxsize=None)
def _code_provenance():
    # pirate_frb's version, git commit and dirty flag (None where unknown), and the host.
    # Cached: computed once per process.
    import importlib.metadata
    try:
        version = importlib.metadata.version('pirate_frb')
    except importlib.metadata.PackageNotFoundError:
        version = None
    (commit, dirty) = (None, None)
    try:
        # The repo is found from this file's own path (pirate_frb/provenance.py; an editable
        # install points into the source tree), not by importing pirate_frb, which may still
        # be initializing when this runs.
        repo = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        # --no-optional-locks: 'git status' would otherwise refresh .git/index under a lock, which
        # two writers starting together (e.g. run_acq on two GPUs) could contend for.
        git = lambda *args: subprocess.run(['git', '--no-optional-locks', '-C', repo] + list(args),
                                           capture_output=True, text=True, timeout=60)
        top = git('rev-parse', '--show-toplevel')
        # The toplevel check matters: a pirate tree that is not itself a git clone, inside one
        # that is (e.g. the ch_top container repo), would otherwise report the outer commit.
        if (top.returncode == 0) and (os.path.realpath(top.stdout.strip()) == repo):
            head = git('rev-parse', 'HEAD')
            st = git('status', '--porcelain', '--untracked-files=no')
            if (head.returncode == 0) and (st.returncode == 0):
                (commit, dirty) = (head.stdout.strip(), bool(st.stdout.strip()))
    except (OSError, subprocess.SubprocessError):
        pass
    return {'pirate_version': version, 'pirate_git_commit': commit, 'pirate_git_dirty': dirty,
            'host': socket.gethostname()}
