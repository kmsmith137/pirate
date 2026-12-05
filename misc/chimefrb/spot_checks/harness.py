"""Shared helpers for the chimefrb spot tests.

A spot test compares pirate against the old CHIME pipeline.  The old side is a
standalone C++ program with one job:

    driver <in_1.npy> ... <in_m.npy> <out_1.npy> ... <out_n.npy> [key=value ...]

Most drivers read one array and write one.  Arrays that share a shape and travel
together, like an (intensity, weights) pair, are stacked along a leading length-2 axis
(see misc/chimefrb/spot_checks/rfi_wi_downsample/driver.cpp); arrays of different shapes travel
separately.  A driver with more than one array on either side parses its command line
with npy::cmdline (npy.hpp), which checks that the test passed the right number.

It links only old libraries, prints nothing on success, and signals failure by exit
status.  It does not know pirate exists, what it is being compared against, or what
counts as agreement.  Everything else -- generating the input, running pirate,
comparing, deciding the tolerance -- belongs to the test's own test.py, which uses
this module.

Nothing is committed to git except source.  Inputs are generated from a seed the test
records, the driver is compiled on demand, and its output is regenerated every run, so
a spot test always needs a built oldpipe (misc/chimefrb/build_oldpipe.sh).  Run
artifacts land under oldpipe/spot_tests/<name>/, which is gitignored and is discarded
whenever the old pipeline is rebuilt -- correct, since a driver links against it.
"""

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))          # misc/chimefrb/spot_checks
OLDPIPE = os.path.join(os.path.dirname(HERE), "oldpipe")   # the build lives beside us, not under us


def _die(msg):
    print("ERROR: " + msg, file=sys.stderr)
    sys.exit(1)


def driver_flags():
    """Compiler flags for building a driver against the old pipeline."""

    path = os.path.join(OLDPIPE, "driver_flags.json")
    if not os.path.exists(path):
        _die("no old-pipeline build found at %s.\n"
             "       Run misc/chimefrb/build_oldpipe.sh first (about a minute)." % OLDPIPE)

    with open(path) as f:
        return json.load(f)


def build_manifest():
    """One-line provenance for the old build, or None if it was not recorded."""

    path = os.path.join(OLDPIPE, "BUILD_MANIFEST.txt")
    if not os.path.exists(path):
        return None

    with open(path) as f:
        return f.read()


def workdir(test_dir):
    """Scratch directory for one test: compiled driver, input and output arrays."""

    d = os.path.join(OLDPIPE, "spot_tests", os.path.basename(os.path.abspath(test_dir)))
    os.makedirs(d, exist_ok=True)
    return d


def _driver_libs(src):
    """Libraries a driver asks for, via a '// LIBS: -lfoo -lbar' line near the top of it.

    driver_flags() carries search paths but no -l flags, because which libraries a driver
    needs is a property of the driver.  (The dispersion_delay example needs none: the
    bonsai function it calls is header-only.)  Keeping the list in driver.cpp keeps a spot
    check to two files.
    """

    with open(src) as f:
        for line in f:
            if line.startswith("// LIBS:"):
                return line.split(":", 1)[1].split()
            if not line.startswith("//") and line.strip():
                break   # past the header comment
    return []


def build_program(src, exe):
    """Compile one C++ source file against the old pipeline into 'exe', unless it is up to date.

    The program is compiled the way a spot-check driver is (driver_flags(), and the libraries
    named on its '// LIBS:' line).  Recompiles when 'src' or npy.hpp is newer than 'exe', or
    when the old pipeline has been rebuilt since (oldpipe/BUILD_MANIFEST.txt is newer).
    """

    src = os.path.abspath(src)
    if not os.path.exists(src):
        _die("no such file: %s" % src)

    deps = [src, os.path.join(HERE, "npy.hpp"), os.path.join(OLDPIPE, "BUILD_MANIFEST.txt")]
    deps = [d for d in deps if os.path.exists(d)]

    if os.path.exists(exe) and all(os.path.getmtime(d) <= os.path.getmtime(exe) for d in deps):
        return exe

    f = driver_flags()
    cmd = ([f["cxx"]] + f["cxxflags"].split() + f["incflags"].split()
           + ["-o", exe, src] + f["libflags"].split() + _driver_libs(src))

    p = subprocess.run(cmd, cwd=os.path.dirname(src), capture_output=True, text=True)
    if p.returncode != 0:
        _die("failed to compile %s:\n%s" % (src, p.stderr.strip()))

    return exe


def build_driver(test_dir):
    """Compile <test_dir>/driver.cpp (see build_program()), and return the path to the executable.

    The executable goes in the test's scratch directory, oldpipe/spot_tests/<name>/.
    """

    test_dir = os.path.abspath(test_dir)
    return build_program(os.path.join(test_dir, "driver.cpp"), os.path.join(workdir(test_dir), "driver"))


def run_driver(test_dir, inputs, params=None, dtype=None, noutputs=None):
    """Run the test's driver on one or more input arrays, and return what it wrote.

    'inputs' is a numpy array, or a list or tuple of them, passed to the driver in order
    as its input files.  'noutputs' is the number of arrays the driver writes: None (the
    default) means one, returned bare; an integer k means k, returned as a list, even
    when k is 1.

    'params' is a dict of scalars, passed to the driver as key=value arguments.
    'dtype' force-casts every input; the default (None) preserves what the caller gave.
    """

    # A list is several inputs, so a nested list meant as ONE array would be misread;
    # require arrays rather than guess.
    if isinstance(inputs, (list, tuple)):
        arrays = list(inputs)
        for i, a in enumerate(arrays):
            if not isinstance(a, np.ndarray):
                raise TypeError("run_driver(): inputs[%d] is a %s, not a numpy array"
                                % (i, type(a).__name__))
    else:
        arrays = [inputs]

    nout = 1 if (noutputs is None) else int(noutputs)
    if nout < 1:
        raise ValueError("run_driver(): expected noutputs >= 1, got %r" % (noutputs,))

    exe = build_driver(test_dir)
    wd = workdir(test_dir)

    # File paths go on the driver's command line, where an '=' would read as key=value.
    if "=" in wd:
        _die("the scratch directory %s contains '=', which a driver would take for a"
             " key=value argument" % wd)

    # Remove every array an earlier run left behind, so that none can be returned as this
    # run's output, or mislead someone inspecting the directory afterwards.
    for f in os.listdir(wd):
        if f.endswith(".npy") and (f.startswith("in") or f.startswith("out")):
            os.remove(os.path.join(wd, f))

    in_paths = [os.path.join(wd, "in%d.npy" % i) for i in range(len(arrays))]
    out_paths = [os.path.join(wd, "out%d.npy" % i) for i in range(nout)]

    # dtype=None preserves the caller's dtype.  Passing one force-casts, which is
    # occasionally what you want and is otherwise a silent-upcast footgun: a caller
    # who passes float32 or uint8 and forgets to say so gets a comparison that
    # quietly measures something else.
    for (path, a) in zip(in_paths, arrays):
        arr = (np.ascontiguousarray(a, dtype=dtype) if dtype is not None
               else np.ascontiguousarray(a))
        np.save(path, arr)

    cmd = [exe] + in_paths + out_paths
    for k, v in sorted((params or {}).items()):
        cmd.append("%s=%s" % (k, v))

    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        _die("driver failed (exit %d)\n  %s\n%s"
             % (p.returncode, " ".join(cmd), (p.stderr or p.stdout).strip()))

    missing = [os.path.basename(q) for q in out_paths if not os.path.exists(q)]
    if missing:
        _die("driver exited 0 but did not write %s:\n  %s" % (", ".join(missing), " ".join(cmd)))

    outs = [np.load(q) for q in out_paths]
    return outs[0] if (noutputs is None) else outs


class Test:
    """Accumulates the checks one spot test makes, and reports at the end.

    Usage:

        t = harness.Test("dispersion_delay")
        t.check_allclose("delay", got, want, rtol=1e-6, why="...")
        sys.exit(t.done())
    """

    def __init__(self, name):
        self.name = name
        self.failures = []
        print("[%s]" % name)

    def note(self, msg):
        print("  %s" % msg)

    def check_allclose(self, label, got, want, rtol, atol=0.0, why=None):
        """Compare two arrays, and say what the observed disagreement actually was.

        'why' should justify the tolerance.  A spot test that just picks a number and
        does not say why cannot be reviewed later, and the tolerances here are rarely
        arbitrary -- they usually encode a specific known difference between the two
        codes.
        """

        got = np.asarray(got, dtype=np.float64)
        want = np.asarray(want, dtype=np.float64)

        if got.shape != want.shape:
            self.failures.append("%s: shape %s vs %s" % (label, got.shape, want.shape))
            print("  FAIL %s: shape %s vs %s" % (label, got.shape, want.shape))
            return False

        denom = np.where(want != 0.0, np.abs(want), 1.0)
        rel = np.abs(got - want) / denom
        worst = float(rel.max()) if rel.size else 0.0

        ok = bool(np.allclose(got, want, rtol=rtol, atol=atol))
        line = ("  %s %-22s max rel diff %.3g   (tolerance %.3g)"
                % ("ok  " if ok else "FAIL", label, worst, rtol))
        if atol != 0.0:
            # The relative figure says little when the tolerance is absolute; add the number
            # np.allclose() actually held against atol.
            worst_abs = float(np.abs(got - want).max()) if got.size else 0.0
            line += "   max abs diff %.3g   (atol %.3g)" % (worst_abs, atol)
        print(line)
        if why:
            print("       %s" % why)

        if not ok:
            i = int(np.argmax(rel))
            print("       worst at flat index %d: got %.17g, want %.17g"
                  % (i, got.flat[i], want.flat[i]))
            self.failures.append("%s: max rel diff %.3g exceeds %.3g" % (label, worst, rtol))

        return ok

    def check_bound(self, label, got, want, bound, why=None):
        """Check |got - want| <= bound elementwise, where 'bound' is an array: a roundoff bound
        derived for each element, when no single rtol/atol describes the error.

        Reports the largest |got - want| / bound (which must be <= 1), and the largest
        relative difference, for comparison with the other checks. Where 'bound' is 0, the two
        must agree exactly.
        """

        got = np.asarray(got, dtype=np.float64)
        want = np.asarray(want, dtype=np.float64)
        bound = np.broadcast_to(np.asarray(bound, dtype=np.float64), want.shape)

        if got.shape != want.shape:
            self.failures.append("%s: shape %s vs %s" % (label, got.shape, want.shape))
            print("  FAIL %s: shape %s vs %s" % (label, got.shape, want.shape))
            return False

        err = np.abs(got - want)
        ratio = np.where(err > 0, err / np.where(bound > 0, bound, 1.0e-300), 0.0)
        worst = float(ratio.max()) if ratio.size else 0.0
        denom = np.where(want != 0.0, np.abs(want), 1.0)
        rel = float((err / denom).max()) if err.size else 0.0

        ok = (worst <= 1.0)
        print("  %s %-22s max |diff|/bound %.3g   (max rel diff %.3g)"
              % ("ok  " if ok else "FAIL", label, worst, rel))
        if why:
            print("       %s" % why)

        if not ok:
            i = int(np.argmax(ratio))
            print("       worst at flat index %d: got %.17g, want %.17g, bound %.3g"
                  % (i, got.flat[i], want.flat[i], bound.flat[i]))
            self.failures.append("%s: |diff| exceeds the bound by a factor %.3g" % (label, worst))

        return ok

    def check_sandwich(self, label, got, lo, hi, why=None):
        """Check lo <= got <= hi elementwise, and say how far outside anything fell.

        A bracket rather than a tolerance. Several of the RFI transforms make a hard
        decision on a floating-point statistic -- clip or do not clip, variance valid or
        not -- and two implementations that sum in different orders will occasionally
        land on opposite sides of it. Running the reference twice with the threshold
        perturbed either way turns "the two disagree" into the reviewable statement
        "the fast code's answer lies between what the reference gives at thresholds
        either side of the real one", which is what a correct implementation must do and
        an incorrect one generally will not.

        This is the tool for that; check_allclose() cannot express it. Booleans work:
        pass 0/1 arrays to bracket a decision rather than a value.
        """

        got = np.asarray(got, dtype=np.float64)
        lo = np.asarray(lo, dtype=np.float64)
        hi = np.asarray(hi, dtype=np.float64)

        if not (got.shape == lo.shape == hi.shape):
            self.failures.append("%s: shape %s vs [%s, %s]"
                                 % (label, got.shape, lo.shape, hi.shape))
            print("  FAIL %s: shape %s vs [%s, %s]"
                  % (label, got.shape, lo.shape, hi.shape))
            return False

        excursion = np.maximum(lo - got, got - hi)
        worst = float(excursion.max()) if excursion.size else 0.0
        nbad = int(np.sum(excursion > 0.0))
        ok = (nbad == 0)

        print("  %s %-22s %d/%d outside bracket   (worst excursion %.3g)"
              % ("ok  " if ok else "FAIL", label, nbad, excursion.size, worst))
        if why:
            print("       %s" % why)

        if not ok:
            i = int(np.argmax(excursion))
            print("       worst at flat index %d: got %.17g, bracket [%.17g, %.17g]"
                  % (i, got.flat[i], lo.flat[i], hi.flat[i]))
            self.failures.append("%s: %d element(s) outside bracket, worst %.3g"
                                 % (label, nbad, worst))

        return ok

    def done(self):
        if self.failures:
            print("  %d check(s) FAILED" % len(self.failures))
            return 1
        print("  ok")
        return 0
