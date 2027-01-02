"""Tests for PipelineContext and PipelineArray, and for the methods of PipelineTransform that declare arrays.

Dispatched from ``python -m pirate_frb test --pipe``.

The random test builds a tree of toy transforms, which declare random arrays, and predicts where each
array is with a python model of the context (_Model). Some globals are persistent, and are attached by transforms before and after their
creator. Some containers give their elements another intensity, as an RfiMaskPipeline does. These elements only have private arrays.

Then it launches the tree for a few chunks, with a random number of beam batches, and a random choice of streams (_Driver).

  - In every batch, each array that isn't persistent gets another value from its creator. A persistent array gets another value
    from random transforms that have declared it, or from none. Each transform checks that it sees what was written last for the same
    batch, or zero if nothing was. And it checks its scratch arrays again at its end, a container after its elements.
  - The driver reads all arrays at the end of the batch. And it keeps those that aren't persistent for as long as it is allowed to, and then checks their values
    again. So arrays that overlap are found, and so is a later batch that overwrites them too early.
  - All of this is queued on the GPU, without waiting for results, and there are slow kernels at random places. So if the context doesn't
    make a batch wait when it should, then another batch is still running, and a check fails.
  - The intensity and the RFI mask get random values from the driver, and from random transforms. Some containers give their elements
    another intensity. Each transform checks that it sees what was written last.
  - Some transforms have memory of their own. The memory comes from pools with the capacity that the context's resource_tracker says, or is allocated
    separately.
  - Sometimes, the test first makes a mistake, such as a wrong stream, or a batch that is skipped, and checks that it is refused before any transform runs. In the end, there is sometimes an exception in a transform or in the driver. After
    that, the context must refuse everything.

_check_tree_arrays() tests the shortcuts for globals with one array per dedispersion tree.

On iteration 0, also the errors: each mistake in declaring or using arrays, and the message that it should give. And
_check_allocate() has allocators with wrong flags, and transforms that don't allocate what they have announced. And
allocate() must wait for what the transforms have queued in their initialization, and the destructor for everything (_check_waits()).
And _check_batch_rules() has a transform that only works with one batch, and everything that is only allowed inside or outside of a batch. And
_check_scopes() has containers that make mistakes. And _check_pool_for_copy_streams() tests the constructor's optional argument.

The containers and transforms of the package are tested in their own files. Several batches with real transforms are tested in
chimefrb/test_pipeline_batches.py.

MEASURED, by planting mistakes in PipelineContext.cpp and PipelineTransform.cpp: the iterations out of 100 in which the random test fails.

  - A batch doesn't wait for the last batch with the same beams: 28. (This only matters if nbatches is not a multiple of num_active_batches,
    there are several streams, and a transform reads or writes a persistent array.)
  - The streams are not checked, and the driver uses one stream too many in rotation: 100.
  - The intensity and the RFI mask have one copy, instead of one per slot: 99. The same for scratch arrays: 81. For globals: 78.
  - The persistent arrays have one copy, instead of one per batch: 100.
  - poison_for_test() fills the memory of all slots: 98.
  - With two or more push_scope() calls, ctx.intensity is the array of the first one: 86.

  - The scratch arrays are missing in resource_tracker; the memory of each transform is counted twice; only the last transform is allocated;
    the globals don't come from the allocator: every iteration (out of 40).

If PipelineTransform::allocate() doesn't check what allocate_inner() has allocated, then only _check_allocate() fails, on iteration 0.

In the first and the second case, the results are only wrong if kernels run at the same time. This needs the slow kernels. And it
needs launches that don't make other streams wait, see _check_overlap() in chimefrb/test_pipeline_batches.py.
"""

import gc

import numpy as np

from ..pipeline import Pipeline, PipelineContext, PythonTransform
from ..core import BumpAllocator, CudaStreamPool
from ..utils import atomic_print
from .utils import SlowKernels, free_stream_memory, random_streams
from .pipeline_testutils import allocate_context, default_rng as _default_rng, init_context, make_params, make_plan, merge_zones, random_batches


# The geometry of every toy, without the number of beams. It doesn't matter, since the arrays have random shapes.
_GEOMETRY = (32, 32, 32, 32)     # nfreq, nfreq_coarse, nt_unpadded, nt_postpadding
(_NFREQ, _NFREQ_COARSE, _, _) = _GEOMETRY
_NT_PADDED = 64

_DTYPES = ('float32', 'float64', 'float16', 'uint32', 'int64', 'uint8', 'complex64')
_ALIGNMENT = 128


# -------------------------------------------------------------------------------------------------
#
# Toy transforms.


def _new_context(t, nbeams=2, beam_ids=None, initial_t0=0, **batches):
    """A PipelineContext for the transform t, at the geometry of our toys. 'batches' has nbatches and num_active_batches, which are 1 by default."""
    return init_context(t, make_plan(nbeams, *_GEOMETRY, **batches), beam_ids, initial_t0)


class _Values:
    """What the arrays of a tree should contain: for each batch and array, the value that was written last.

    All toys of the tree share one. An array is filled with one number. The key is the name of a global, or the pair
    (toy, name) for a private array. 'slow' is a SlowKernels.

    The comparisons are done on the GPU. finish() waits for them, and raises an exception if one has failed."""

    def __init__(self, rng, beam_ids, initial_t0, slow):
        """'beam_ids' has one list for each batch."""
        (self.rng, self.beam_ids, self.initial_t0, self.slow) = (rng, beam_ids, initial_t0, slow)
        self.batches = [{} for _ in beam_ids]
        self.count = 0          # number of values that were written
        self.checks = []

    def write(self, a, batch, key):
        """Fills an array with another number than last time. Every dtype can represent it."""
        self.slow.maybe()
        self.count += 1
        batch[key] = a[...] = (self.count % 100) + 1

    def check(self, a, want, what):
        """All elements of the array 'a' should be equal to 'want'."""
        self.slow.maybe()
        self.checks.append(((a == want).all(), want, what))

    def finish(self):
        import cupy as cp
        cp.cuda.Device().synchronize()      # the results are on several streams
        for (ok, want, what) in self.checks:
            assert ok, f'test_pipeline_context: {what}: expected {want}'
        self.checks = []


class _ToyError(Exception):
    pass


class _Toy(PythonTransform):
    """A transform that declares the arrays in 'decls'.

    'decls' is a list of (method, name, shape_per_beam, dtype, kwargs), where 'method' is 'create_array' or
    'attach_global'. Keeps the PipelineArrays in 'pas', in the same order.

    A launch checks the values of all arrays that are defined at this point, and writes new values to those that the
    toy may write. 'values' is a _Values. The test sets it before the first launch. If 'fails' is True, then a launch raises a _ToyError.

    'own_gpu' and 'own_host' are the sizes of arrays that the toy allocates itself, in bytes."""

    def __init__(self, decls=()):
        super().__init__(make_params(*_GEOMETRY[2:]))
        self.decls = list(decls)
        self.pas = []
        self.values = None
        self.fails = False
        (self.own_gpu, self.own_host) = ([], [])

    def initialize_inner(self, ctx):
        for n in self.own_gpu:
            self.resource_tracker.add_gmem_footprint('toy', n, align=True)
        for n in self.own_host:
            self.resource_tracker.add_hmem_footprint('toy', n, align=True)
        for (method, name, shape, dtype, kwargs) in self.decls:
            self.pas.append(getattr(self, method)(ctx, name, shape, dtype, **kwargs))

    def allocate_inner(self, gpu_allocator, host_allocator):
        self.own_arrays = []
        for (allocator, sizes) in ((gpu_allocator, self.own_gpu), (host_allocator, self.own_host)):
            for n in sizes:
                a = allocator.allocate_array('uint8', (n,))
                assert not a.any(), 'test_pipeline_context: the memory of a transform is not zeroed'
                a[...] = 0xff         # if it overlaps with the context's persistent arrays, then these are not zero in the first chunk
                self.own_arrays.append(a)

    def arrays(self):
        """Yields (PipelineArray, key in _Values, is this its creator?)."""
        for ((method, name, _, _, kwargs), pa) in zip(self.decls, self.pas):
            yield (pa, name if kwargs.get('is_global', True) else (self, name), method == 'create_array')

    def launch_inner(self, ctx):
        if self.values is None:
            return
        (v, batch) = (self.values, self.values.batches[ctx.ibatch])
        where = f'batch (ichunk, ibatch) = ({ctx.ichunk}, {ctx.ibatch})'
        (got, want) = ((ctx.beam_ids, ctx.t0), (v.beam_ids[ctx.ibatch], v.initial_t0 + ctx.ichunk * self.nt_unpadded))
        assert got == want, f'{where}: (beam_ids, t0) = {got}, expected {want}'

        # The intensity and the RFI mask.
        for (a, key) in self.inputs(ctx):
            v.check(a, batch[key], f'{where}: {key} at the start of a transform')
            if v.rng.uniform() < 0.3:
                v.write(a, batch, key)

        for (pa, key, creator) in self.arrays():
            if pa.persistent or not creator:
                v.check(ctx[pa], batch.get(key, 0), f'{where}: {pa.array_name!r}, which this transform has {"created" if creator else "attached"},'
                                                    f' at its start, persistent={pa.persistent}')
            if (v.rng.uniform() < 0.5) if pa.persistent else creator:
                v.write(ctx[pa], batch, key)

        self.run_elements(ctx)

        for (pa, key, _) in self.arrays():
            if _is_scratch(pa):
                v.check(ctx[pa], batch[key], f'{where}: the scratch array {pa.array_name!r} at the end of the transform')
        for (a, key) in self.inputs(ctx):
            v.check(a, batch[key], f'{where}: {key} at the end of a transform')
        if self.fails:
            raise _ToyError

    def inputs(self, ctx):
        """The intensity and the RFI mask, as pairs (array, key in _Values). Each scope has an intensity of its own."""
        return [(ctx.intensity, ('intensity', self.nfreq)), (ctx.rfi_mask, 'rfi_mask')]

    def run_elements(self, ctx):
        pass


class _ToyContainer(_Toy):
    """A toy with elements.

    If 'own_intensity' is false, then they work on the same intensity as the container (as in a Pipeline). Otherwise, they work on
    another one (as in an RfiMaskPipeline), and can't have globals. This intensity is in the PipelineArray 'pa_intensity'. It has _NFREQ_COARSE more channels than
    the one outside."""

    def __init__(self, decls, elements, own_intensity):
        super().__init__(decls)
        self.elements = list(elements)
        self.own_intensity = own_intensity

    def initialize_inner(self, ctx):
        super().initialize_inner(ctx)
        plan = self.dedispersion_plan
        if self.own_intensity:
            nfreq = self.nfreq + _NFREQ_COARSE
            self.pa_intensity = self.create_array(ctx, 'inner_intensity', (nfreq, self.nt_padded), 'float32', is_global=False, persistent=False)
            plan = make_plan(self.nbeams, nfreq, *_GEOMETRY[1:], nbatches=self.nbatches, num_active_batches=self.num_active_batches)
            ctx.push_scope(self.pa_intensity)
        for t in self.elements:
            t.initialize(plan, ctx)
        if self.own_intensity:
            ctx.pop_scope()

    def run_elements(self, ctx):
        if self.own_intensity:
            ctx.push_scope(self.pa_intensity)
            self.values.write(ctx.intensity, self.values.batches[ctx.ibatch], ('intensity', self.nfreq + _NFREQ_COARSE))
        for t in self.elements:
            t.launch(ctx)
        if self.own_intensity:
            ctx.pop_scope()


# -------------------------------------------------------------------------------------------------
#
# The random test.


class _Model:
    """What a PipelineContext should do, in python.

    The method declare() has the arguments of the declaring methods, and returns the expected attributes
    of the PipelineArray."""

    def __init__(self, nbeams):
        self.nbeams = nbeams
        self.scratch_pos = 0
        self.nbytes = {'scratch': 0, 'persistent': 0, 'global': 0}
        self.nscopes = 0          # number of push_scope() without pop_scope()
        self.globals = {}         # name: attributes
        self.waiting = {}         # same, for the globals that were attached with persistent=True, and not created yet

    def declare(self, method, name, shape, dtype, kwargs):
        (created, waiting) = (self.globals, self.waiting)
        creator = (method == 'create_array')
        (is_global, persistent) = (kwargs.get('is_global', True), kwargs.get('persistent', False))
        assert (self.nscopes == 0) or not is_global

        if (not creator) and (name in created):
            return created[name]
        if (not creator) and (name in waiting):
            return waiting[name]
        if creator and is_global and (name in waiting):
            created[name] = waiting.pop(name)
            return created[name]

        block = 'persistent' if persistent else ('global' if is_global else 'scratch')
        pos = self.scratch_pos if (block == 'scratch') else self.nbytes[block]
        n = self.nbeams * int(np.prod(shape)) * np.dtype(dtype).itemsize
        end = pos + _ALIGNMENT * ((n + _ALIGNMENT - 1) // _ALIGNMENT)

        if block == 'scratch':
            self.scratch_pos = end
        self.nbytes[block] = max(self.nbytes[block], end)

        ret = dict(is_global=is_global, persistent=persistent, array_name=name, shape_per_beam=tuple(shape), dtype=np.dtype(dtype),
                   offset=pos)
        if is_global:
            (created if creator else waiting)[name] = ret
        return ret


def _random_decls(rng, model, counter):
    """Random declarations of one toy, as a list of pairs (declaration, expected attributes).

    If a global waits for its creator, then the toy often creates this one. Inside a container with an intensity of its
    own, a toy only has private arrays."""

    ret = []
    used = set()       # globals that this toy has created or attached

    def new_name():
        counter[0] += 1
        return f'g{counter[0]}'

    for i in range(int(rng.integers(0, 5))):
        what = 'private' if (model.nscopes > 0) else str(rng.choice(['private', 'create', 'attach']))
        persistent = bool(rng.uniform() < 0.5)
        shape = tuple(int(n) for n in rng.integers(1, 12, size=int(rng.integers(0, 4))))
        if rng.uniform() < 0.1:
            shape = shape[:-1] + (0,)
        dtype = str(rng.choice(_DTYPES))

        if what == 'private':
            name = f'a{i}'        # different toys use the same names for their private arrays
            kwargs = dict(is_global=False, persistent=persistent)

        elif what == 'create':
            names = sorted(set(model.waiting) - used)
            if names and (rng.uniform() < 0.7):
                name = str(rng.choice(names))
                (shape, dtype, persistent) = (model.waiting[name][k] for k in ('shape_per_beam', 'dtype', 'persistent'))
            else:
                name = new_name()
            kwargs = dict(is_global=True, persistent=persistent)

        elif persistent and (rng.uniform() < 0.5):
            (name, kwargs) = (new_name(), dict(persistent=True))         # a later toy will create it

        else:
            # A global that exists already, or that another toy waits for.
            known = {**model.globals, **model.waiting}
            names = sorted(set(known) - used)
            if not names:
                continue
            name = str(rng.choice(names))
            (shape, dtype) = (known[name]['shape_per_beam'], known[name]['dtype'])
            kwargs = dict(persistent=True) if known[name]['persistent'] else {}
            if not kwargs:
                # The shape and dtype can be omitted.
                shape = shape if (rng.uniform() < 0.5) else None
                dtype = dtype if (rng.uniform() < 0.5) else None

        if what != 'private':
            used.add(name)
        d = ('attach_global' if (what == 'attach') else 'create_array', name, shape, dtype, kwargs)
        ret.append((d, model.declare(*d)))

    return ret


def _toy_from_pairs(pairs):
    """A _Toy with the given pairs (declaration, expected attributes)."""
    t = _Toy([d for (d, _) in pairs])
    t.expected = [e for (_, e) in pairs]
    return t


def _creators_of_waiting_globals(model):
    """A list with one toy, for the end of the chain: it creates the globals that still wait for their creator.

    If there are none, then the list is empty."""
    decls = [('create_array', name, e['shape_per_beam'], e['dtype'], dict(is_global=True, persistent=True))
             for (name, e) in model.waiting.items()]
    return [_toy_from_pairs([(d, model.declare(*d)) for d in decls])] if decls else []


def random_toys(rng, model, counter, depth):
    """A random tree of toys: returns its root.

    Each toy gets an attribute 'expected', with the expected attributes of its PipelineArrays (from
    'model')."""

    pairs = _random_decls(rng, model, counter)
    decls = [d for (d, _) in pairs]

    if (depth == 0) or (rng.uniform() < 0.3):
        t = _Toy(decls)
    else:
        own_intensity = bool(rng.uniform() < (0.7 if (model.nscopes > 0) else 0.3))       # so that they are often nested
        if own_intensity:
            nfreq = _NFREQ + _NFREQ_COARSE * (model.nscopes + 1)
            expected_intensity = model.declare('create_array', 'inner_intensity', (nfreq, _NT_PADDED), 'float32', dict(is_global=False, persistent=False))
            model.nscopes += 1
        pos = model.scratch_pos
        elements = []
        for _ in range(int(rng.integers(1, 5))):
            model.scratch_pos = pos
            elements.append(random_toys(rng, model, counter, depth - 1))
        if own_intensity:
            model.nscopes -= 1
        t = _ToyContainer(decls, elements, own_intensity)
        if own_intensity:
            t.expected_intensity = expected_intensity

    t.expected = [e for (_, e) in pairs]
    return t


def _walk(t):
    """All toys of the tree, in launch order."""
    yield t
    for e in getattr(t, 'elements', []):
        yield from _walk(e)


def _is_scratch(pa):
    return not (pa.is_global or pa.persistent)


class _Driver:
    """Launches a tree of toys, for random numbers of batches and random streams (tests/utils.py)."""

    def __init__(self, cp, rng, root, nbeams, nbatches, num_active_batches):
        (self.cp, self.rng, self.root) = (cp, rng, root)
        (self.nbatches, self.S) = (nbatches, num_active_batches)
        ids = [int(x) for x in rng.choice(1000, size=nbeams * nbatches, replace=False)]
        initial_t0 = int(rng.integers(1 << 40))
        self.ctx = _new_context(root, nbeams, ids, initial_t0, nbatches=nbatches, num_active_batches=num_active_batches)
        (self.streams, names) = random_streams(rng, self.S)
        self.toys = list(_walk(root))

        # Not too many batches, if there are many toys.
        nchunks = int(rng.integers(1, 2 + min(4, 400 // (nbatches * len(self.toys)))))
        self.ntot = nbatches * nchunks
        self.what = f'nbeams={nbeams}, nbatches={nbatches}, num_active_batches={self.S}, {nchunks} chunks, streams: {names}'

        # The expected time in slow kernels is 0.1 seconds.
        slow = SlowKernels(rng, 5 * self.ntot * len(self.toys), 0.1)
        self.values = _Values(rng, [ids[b*nbeams:(b+1)*nbeams] for b in range(nbatches)], initial_t0, slow)
        for t in self.toys:
            t.values = self.values

        self.kept = []       # what is still to be checked: (batch number, arrays, batch number before which this must happen)

    def run_batch(self, n, stream, ids=None):
        """Batch number n. 'ids' is (ichunk, ibatch), if they are wrong."""
        (ichunk, ibatch) = divmod(n, self.nbatches) if (ids is None) else ids
        rng = self.rng
        with self.ctx.batch(ichunk, ibatch, stream):
            assert self.cp.cuda.get_current_stream().ptr == stream.ptr
            self.ctx.poison_for_test()      # the memory of this batch only, and not the persistent arrays
            for (a, key) in self.root.inputs(self.ctx):
                self.values.write(a, self.values.batches[ibatch], key)
            if rng.uniform() < 0.1:
                with self.another_stream(stream):
                    self.check_refused(lambda: self.root.launch(self.ctx), 'not the cuda stream of the batch')
            self.root.launch(self.ctx)
            self.read_arrays(n)

    def make_mistake(self, n):
        """Instead of batch number n, a batch with a mistake."""
        (rng, S, nbatches, stream, ids) = (self.rng, self.S, self.nbatches, self.streams[n % self.S], None)

        if (n < S) or (rng.uniform() < 0.5):
            m = (n + int(rng.choice([-1, 1]))) if (rng.uniform() < 0.5) else int(rng.integers(0, n + 2*nbatches))
            ids = divmod(m + (m == n), nbatches) if (rng.uniform() < 0.8) else (n + nbatches, 0)
            match = f'(ichunk, ibatch) = {divmod(n, nbatches)}, got {ids}'
        else:
            stream = self.another_stream(stream)
            match = f'launch {n} must be on the same cuda stream as launch {n-S}'

        self.check_refused(lambda: self.run_batch(n, stream, ids), match)

    def another_stream(self, stream):
        others = [s for s in self.streams if s.ptr != stream.ptr] + [self.cp.cuda.Stream()]
        return others[int(self.rng.integers(len(others)))]

    def check_refused(self, f, match):
        count = self.values.count
        _expect(f, match)
        assert self.values.count == count, 'test_pipeline_context: a batch or a launch was refused, but a transform has run'

    def read_arrays(self, n):
        """At the end of batch number n: checks its arrays, except scratch. And keeps those that should have their values until batch number n+S."""
        (ctx, batch) = (self.ctx, self.values.batches[n % self.nbatches])
        arrays = []
        for (a, key) in self.root.inputs(ctx):
            arrays.append((a, batch[key], f'after the launch in batch number {n}: {key}'))
            self.values.check(*arrays[-1])
        for t in self.toys:
            for (pa, key, creator) in t.arrays():
                if creator and not _is_scratch(pa):
                    a = ctx[pa]
                    assert isinstance(a, self.cp.ndarray) and (a.shape == (t.nbeams,) + pa.shape_per_beam) and (a.dtype == pa.dtype)
                    assert (a.size == 0) or (a.data.ptr % _ALIGNMENT == 0)
                    if pa.is_global and ctx.has_global(pa.array_name) and (ctx.find_global(pa.array_name).offset == pa.offset):
                        assert ctx.get_global(pa.array_name).data.ptr == a.data.ptr
                    args = (a, batch.get(key, 0), f'after the launch in batch number {n} (nbatches={self.nbatches}): {pa.array_name!r}, persistent={pa.persistent}')
                    self.values.check(*args)
                    if not pa.persistent:
                        arrays.append(args)
        self.kept.append((n, arrays, n + int(self.rng.integers(1, self.S + 1))))

    def check_kept(self, n):
        """Before batch number n: checks some of the arrays that were kept, and all of those that this batch can overwrite."""
        for (m, arrays, _) in [x for x in self.kept if (x[2] <= n)]:
            with self.streams[m % self.S]:
                for args in arrays:
                    self.values.check(*args)
        self.kept = [x for x in self.kept if (x[2] > n)]

    def run(self):
        for n in range(self.ntot):
            self.check_kept(n)
            if self.rng.uniform() < 0.1:
                self.make_mistake(n)
            self.run_batch(n, self.streams[n % self.S])
        self.check_kept(self.ntot + self.S)
        self.values.finish()

        # An exception in the computation, or in the driver.
        u = self.rng.uniform()
        if u < 0.4:
            self.check_exception(self.ntot, in_transform=(u < 0.2))

    def check_exception(self, n, in_transform):
        ctx = self.ctx
        launch = lambda: self.root.launch(ctx)
        broken = 'an earlier launch has thrown an exception'
        bad = self.toys[int(self.rng.integers(len(self.toys)))]
        bad.fails = in_transform
        try:
            with ctx.batch(*divmod(n, self.nbatches), self.streams[n % self.S]):
                if not in_transform:
                    raise _ToyError
                for (a, key) in self.root.inputs(ctx):
                    self.values.write(a, self.values.batches[ctx.ibatch], key)
                if self.rng.uniform() < 0.5:
                    launch()
                # A driver that goes on after the exception: then the end of the batch is refused.
                _expect(launch, exc=_ToyError)
                bad.fails = False
                _expect(launch, broken)
        except _ToyError:
            pass
        except RuntimeError as e:
            assert in_transform and (broken in str(e)), e
        else:
            raise AssertionError('test_pipeline_context: an exception inside a batch was lost')
        bad.fails = False
        for m in (n, n + 1):
            _expect(lambda: self.run_batch(m, self.streams[m % self.S]), broken if in_transform else 'was not ended')


def _check_random_tree(cp, rng):
    nbeams = int(rng.integers(1, 5))
    model = _Model(nbeams)
    root = random_toys(rng, model, [0], depth=3)
    creators = _creators_of_waiting_globals(model)
    if creators:
        root = _ToyContainer([], [root] + creators, own_intensity=False)
        root.expected = []
    assert not model.waiting

    # Some toys have memory of their own.
    for t in _walk(root):
        if rng.uniform() < 0.3:
            (t.own_gpu, t.own_host) = ([int(n) for n in rng.integers(0, 1000, size=int(rng.integers(0, 3)))] for _ in range(2))

    (nbatches, S) = random_batches(rng)
    driver = _Driver(cp, rng, root, nbeams, nbatches, S)
    ctx = driver.ctx

    pas = [pa for t in driver.toys for pa in t.pas]
    expected = [e for t in driver.toys for e in t.expected]
    decls = [d for t in driver.toys for d in t.decls]
    assert len(pas) == len(expected) == len(decls)
    for (pa, e) in zip(pas, expected):
        got = {k: getattr(pa, k) for k in e}
        assert got == e, f'test_pipeline_context: got {got}, expected {e}'
        assert pa.class_name in ('_Toy', '_ToyContainer')
    for t in driver.toys:
        if getattr(t, 'own_intensity', False):
            got = {k: getattr(t.pa_intensity, k) for k in t.expected_intensity}
            assert got == t.expected_intensity, f'test_pipeline_context: got {got}, expected {t.expected_intensity}'
    assert all((t.nbeams, t.nbatches, t.num_active_batches) == (nbeams, nbatches, S) for t in driver.toys)

    assert ctx.input_nbytes == nbeams * _NT_PADDED * (4 * _NFREQ + _NFREQ_COARSE // 8)         # (this is a multiple of 128)
    sizes = {'scratch': ctx.scratch_nbytes, 'persistent': ctx.persistent_nbytes, 'global': ctx.global_nbytes}
    assert sizes == model.nbytes, f'test_pipeline_context: sizes {sizes}, expected {model.nbytes}'

    aligned = lambda sizes: sum(_ALIGNMENT * ((n + _ALIGNMENT - 1) // _ALIGNMENT) for n in sizes)
    want = {'pipeline_input': S * ctx.input_nbytes, 'pipeline_scratch': S * model.nbytes['scratch'], 'pipeline_global': S * model.nbytes['global'],
            'pipeline_persistent': nbatches * model.nbytes['persistent'], 'toy': sum(aligned(t.own_gpu) for t in driver.toys)}
    rt = ctx.resource_tracker
    for (key, n) in want.items():
        assert (n == 0) or (rt.get_gmem_footprint(key) == n), f'test_pipeline_context: {key}: {rt.get_gmem_footprint(key)} bytes, expected {n}'
    got = (rt.get_gmem_footprint(), rt.get_hmem_footprint())
    assert got == (sum(want.values()), sum(aligned(t.own_host) for t in driver.toys)), f'test_pipeline_context: footprint {got}'

    # The driver sees the globals, and no private arrays.
    assert {name for (_, name, _, _, _) in decls if ctx.has_global(name)} == set(model.globals)
    for (name, e) in model.globals.items():
        pa = ctx.find_global(name)
        assert {k: getattr(pa, k) for k in e} == e

    assert not ctx.is_allocated
    allocate_context(ctx, pool=bool(rng.uniform() < 0.5))
    assert ctx.is_allocated and (ctx.cuda_device_id == cp.cuda.Device().id)

    try:
        driver.run()
    except AssertionError as e:
        raise AssertionError(f'{e} ({driver.what})') from e

    cp.cuda.Device().synchronize()
    for t in driver.toys:
        assert all(bool((a == 0xff).all()) for a in t.own_arrays), f'test_pipeline_context: something has written to the memory of a transform ({driver.what})'



# -------------------------------------------------------------------------------------------------
#
# The errors.


class _A(_Toy):
    pass


class _B(_Toy):
    pass


def _expect(f, *matches, exc=RuntimeError):
    """f() must raise an exception of the type 'exc', whose message contains all of 'matches'."""
    try:
        f()
    except exc as e:
        for m in matches:
            assert m in str(e), f'test_pipeline_context: expected {m!r} in the message: {e}'
        return
    raise AssertionError(f'test_pipeline_context: no exception, expected one with {matches}')


def _check_errors(cp):
    S = (4,)
    chain = lambda *elements: _ToyContainer([], elements, own_intensity=False)
    sub = lambda *elements: _ToyContainer([], elements, own_intensity=True)
    array = lambda name='x', shape=S, dtype='float32', **flags: ('create_array', name, shape, dtype, flags)
    create = lambda name='V', persistent=False, **kwargs: array(name, is_global=True, persistent=persistent, **kwargs)
    attach = lambda name='V', shape=S, dtype='float32', **kwargs: ('attach_global', name, shape, dtype, kwargs)
    attachp = lambda **kwargs: attach(persistent=True, **kwargs)
    pstate = array(is_global=False, persistent=True)
    scratch = array(is_global=False, persistent=False)
    context = lambda t: (lambda: _new_context(t))

    # A flag that is missing. Two that are not given by name.
    class _Positional(_Toy):
        def initialize_inner(self, ctx):
            self.create_array(ctx, 'x', S, 'float32', False, True)
    for t in [_A([array(**flags)]) for flags in ({}, dict(is_global=False), dict(persistent=True))] + [_Positional()]:
        _expect(context(t), 'create_array', 'is_global: bool, persistent: bool', exc=TypeError)

    # A name that is declared twice by one transform: two private arrays, or two globals. (A private array and a global
    # can have the same name.)
    for decls in ([scratch]*2, [pstate]*2, [scratch, pstate], [create('x')]*2, [create('x'), create('x', persistent=True)]):
        _expect(context(_A(decls)), '_A', "'x'", 'declared twice')
    _expect(context(chain(_B([create()]), _A([attach(), attach()]))), '_A', "'V'", 'declared twice')
    for a in (scratch, pstate):
        _new_context(_A([a, create('x')]))

    # A transform in two contexts, or twice in one chain.
    for decls in ([pstate], []):
        t = _A(decls)
        _new_context(t)
        _expect(context(t), '_A', 'two PipelineContexts')
        t = _A(decls)
        _expect(context(chain(t, t)), '_A', 'twice in one chain')

    # One whose first initialization has failed.
    t = _A([attach()])
    _expect(context(t), '_A', "'V'", 'no global')
    _expect(context(t), '_A', 'its first initialization has failed')

    # A global that is created twice; that doesn't exist; that has another shape or dtype.
    _expect(context(chain(_A([create()]), _B([create()]))), '_A', '_B', "'V'", 'already created')
    _expect(context(_B([attach()])), '_B', "'V'", 'The globals are: none')
    _expect(context(chain(_B([attach()]), _A([create()]))), '_B', "'V'", 'earlier transform')
    _expect(context(chain(_A([create('U'), create('W')]), _B([attach()]))), '_B', "'V'", "'U' (created by _A), 'W' (created by _A)")
    _expect(context(chain(_A([create()]), _B([attach(shape=(5,))]))), '_A', '_B', "'V'", '{5}', '{4}')
    _expect(context(chain(_A([create()]), _B([attach(shape=(2, 4))]))), '_A', '_B', "'V'", '{2,4}', '{4}')     # with the beam axis
    _expect(context(chain(_A([create()]), _B([attach(dtype='float64')]))), '_A', '_B', "'V'", 'float64', 'float32')
    _expect(context(chain(_A([create()]), _B([attach(shape=None, dtype='float64')]))), '_A', '_B', 'float64')

    # Inside a container with an intensity of its own, at any depth, a transform can't create or attach a global, whether it exists or not. After the
    # container, it can.
    for d in (create(), create(persistent=True), attach(), attachp()):
        for t in (sub(_A([d])), sub(chain(_A([d]))), chain(sub(sub(_A([]), _A([d])))), chain(_B([create(persistent=True)]), sub(_A([d]))),
                  chain(_B([attachp()]), sub(_A([d])))):
            _expect(context(t), "_A: can't create or attach global 'V' inside an RfiMaskPipeline")
    _new_context(chain(_A([create()]), sub(_A([pstate])), _B([attach()])))

    # Persistent globals. All who declare one must agree on the flag, the shape and the dtype, in any order. An attachp()
    # can't omit the shape or the dtype.
    for (a, b) in ((create(), attachp()), (create(persistent=True), attach()), (attachp(), attach()), (attachp(), create())):
        _expect(context(chain(_A([a]), _B([b]))), '_A', '_B', "'V'", 'persistent=True', 'persistent=False')
    for (i, kwargs) in enumerate((dict(shape=(5,)), dict(dtype='float64'))):
        for (a, b) in ((create(persistent=True), attachp(**kwargs)), (attachp(), attachp(**kwargs)), (attachp(), create(persistent=True, **kwargs))):
            _expect(context(chain(_A([a]), _B([b]))), '_A', '_B', "'V'", *[('{4}', '{5}'), ('float32', 'float64')][i])
    for kwargs in (dict(shape=None), dict(dtype=None)):
        _expect(context(_A([attachp(**kwargs)])), '_A', "'V'", 'omitted')
        _expect(context(chain(_A([create(persistent=True)]), _B([attachp(**kwargs)]))), '_B', "'V'", 'omitted')

    # Nobody creates it.
    _expect(context(_A([attachp()])), '_A', "'V'", 'nobody has created')

    # Bad shapes and dtypes.
    _expect(context(_A([create(shape=(1,) * 8)])), '_A', "'V'", 'dimensions')
    _new_context(_A([create(shape=(1,) * 7)]))
    _expect(context(_A([create(shape=(1, -1))])), '_A', "'V'", 'negative')
    _expect(context(_A([create(dtype=None)])), '_A', "'V'", 'dtype')

    # Mistakes of a container.
    class _Bad(_Toy):
        def __init__(self, f):
            super().__init__()
            self.f = f
        def initialize_inner(self, ctx):
            self.f(ctx)
            self.create_array(ctx, 'x', S, 'float32', is_global=False, persistent=False)

    # A container that declares an array after its element was initialized. This is only wrong for a scratch array. The element has a scratch
    # array, or none, or is itself a container.
    class _Late(_Toy):
        def __init__(self, element, flags):
            super().__init__()
            (self.element, self.flags) = (element, flags)
        def initialize_inner(self, ctx):
            self.element.initialize(self.dedispersion_plan, ctx)
            self.create_array(ctx, 'y', S, 'float32', **self.flags)

    for element in (lambda: _A([scratch]), lambda: _A([]), lambda: chain(_A([scratch]))):
        _expect(context(_Late(element(), scratch[-1])), "_Late: array 'y'", 'declared after the transforms inside _Late were initialized')
        for (_, _, _, _, flags) in (pstate, create()):
            _new_context(_Late(element(), flags))
    for (args, batches, match) in ((3, {}, 'got beams_per_batch=3'), (2, dict(nbatches=2), 'beams_per_gpu=4 and'), (1, dict(nbatches=2), 'got beams_per_batch=1')):
        plan = make_plan(args, *_GEOMETRY, **batches)
        _expect(context(_Bad(lambda ctx: _B().initialize(plan, ctx))), '_B', 'expected a dedispersion plan with beams_per_batch=2, beams_per_gpu=2', match)

    # A python exception in initialize_inner() comes out unchanged.
    def fail(ctx):
        raise KeyError('hello')
    try:
        _new_context(_Bad(fail))
    except KeyError as e:
        assert e.args == ('hello',)
    else:
        raise AssertionError('test_pipeline_context: an exception in initialize_inner() was lost')

    # Declaring, and initializing, after the constructor.
    (a, b) = (_A([create(), scratch]), _B())
    ctx = _new_context(a)
    for (method, name, shape, dtype, kwargs) in (scratch, pstate, create(), attach()):
        _expect(lambda: getattr(b, method)(ctx, name, shape, dtype, **kwargs), '_B', 'only initialized')
    _expect(lambda: b.initialize(make_plan(2, *_GEOMETRY), ctx), '_B', 'only initialized')

    # Using an array before allocate(), or one from another context; and a second allocate().
    other = _A([create()])
    _new_context(other)
    _expect(lambda: ctx[a.pas[0]], '_A', "'V'", 'allocate()')
    _expect(lambda: ctx.get_global('V'), 'allocate()')
    allocate_context(ctx)
    with ctx.batch(0, 0):
        _expect(lambda: ctx[other.pas[0]], '_A', "'V'", 'another PipelineContext')
        _expect(lambda: ctx.get_global('W'), "'W'", "'V' (created by _A)")
    _expect(lambda: ctx.find_global('W'), "'W'", "'V' (created by _A)")
    _expect(lambda: allocate_context(ctx), 'twice')

    # allocate() on another device.
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev > 1:
        ctx = _new_context(_A([create()]))
        with cp.cuda.Device((ctx.cuda_device_id + 1) % ndev):
            _expect(lambda: allocate_context(ctx), f'device {ctx.cuda_device_id}')
        allocate_context(ctx)       # the context can still be used

    # A transform that declares nothing, and a context without memory.
    ctx = _new_context(PythonTransform(make_params(*_GEOMETRY[2:])))
    allocate_context(ctx)
    with ctx.batch(0, 0):
        ctx.poison_for_test()
    assert (ctx.scratch_nbytes, ctx.persistent_nbytes, ctx.global_nbytes) == (0, 0, 0)

    # The beam ids: one for each beam of the GPU, all different, in [0, 2^32). And initial_t0 >= 0.
    for (beam_ids, t0, match) in (([0], 0, 'got 1 beam ids'), ([0, 1], 0, 'got 2 beam ids'), (list(range(7)), 0, 'got 7 beam ids'), ([0, 1, 2, 3, -1, 5], 0, '[0, 2^32), got -1'),
                                  ([1 << 32, 1, 2, 3, 4, 5], 0, '[0, 2^32), got 4294967296'), ([5, 1, 2, 3, 4, 5], 0, '5 comes twice'), (None, -1, 'got -1')):
        _expect(lambda: _new_context(_A(), 2, beam_ids, t0, nbatches=3), match)
    ctx = _new_context(_A(), 2, [7, 3, (1 << 32) - 1, 0, 1, 2], 1 << 60, nbatches=3)
    assert (ctx.beam_ids_per_gpu, ctx.initial_t0) == ([7, 3, (1 << 32) - 1, 0, 1, 2], 1 << 60)


def _check_allocate(cp):
    """What PipelineContext.allocate() refuses, besides the device and a second call (_check_errors())."""

    (GPU, HOST) = ('af_gpu | af_zero', 'af_rhost | af_zero')
    allocate = lambda ctx, gpu=GPU, host=HOST: ctx.allocate(BumpAllocator(gpu, -1), BumpAllocator(host, -1))

    # The flags. Afterwards, the context can still be used.
    ctx = _new_context(_A())
    for (kw, match) in ((dict(gpu='af_gpu'), 'gpu_allocator'), (dict(gpu=HOST), 'gpu_allocator'), (dict(host='af_rhost'), 'host_allocator'),
                        (dict(host='af_uhost | af_zero'), 'host_allocator')):
        _expect(lambda: allocate(ctx, **kw), match)
    allocate(ctx)

    class _Wrong(_A):
        """Announces 1000 bytes on the GPU and the host, and allocates (ngpu, nhost)."""
        def __init__(self, ngpu, nhost):
            super().__init__()
            self.n = (ngpu, nhost)

        def initialize_inner(self, ctx):
            self.resource_tracker.add_gmem_footprint('x', 1000, align=True)
            self.resource_tracker.add_hmem_footprint('x', 1000, align=True)

        def allocate_inner(self, *allocators):
            for (a, n) in zip(allocators, self.n):
                a.allocate_array('uint8', (n,))

    # On the host, more is allowed, since another thread can use the allocator at the same time.
    allocate(_new_context(_Wrong(1000, 1000)))
    allocate(_new_context(_Wrong(1000, 5000)))
    for (ngpu, nhost) in ((0, 1000), (5000, 1000), (1000, 0)):
        ctx = _new_context(_ToyContainer([], [_A(), _Wrong(ngpu, nhost)], own_intensity=False))
        _expect(lambda: allocate(ctx), '_Wrong.allocate_inner()', 'resource_tracker')
        _expect(lambda: allocate(ctx), 'twice', "can't be used any more")
        _expect(lambda: ctx._begin_batch(0, 0, 0), 'no memory')
        assert not ctx.is_allocated

    # A pool on another device.
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev > 1:
        ctx = _new_context(_A())
        (rt, dev) = (ctx.resource_tracker, (ctx.cuda_device_id + 1) % ndev)
        _expect(lambda: ctx.allocate(BumpAllocator(GPU, rt.get_gmem_footprint(), cuda_device=dev), BumpAllocator(HOST, -1)), 'the memory of gpu_allocator')

    # A pool that is too small.
    ctx = _new_context(_A())
    _expect(lambda: ctx.allocate(BumpAllocator(GPU, 128, cuda_device=ctx.cuda_device_id), BumpAllocator(HOST, -1)), 'capacity')
    _expect(lambda: allocate(ctx), 'twice')


def _check_batch_rules(cp):
    """A transform that only works with one batch. And what is only allowed inside a batch, or outside of one."""

    class _Single(_Toy):
        def initialize_inner(self, ctx):
            if self.nbatches > 1:
                raise ValueError(f'_Single: nbatches={self.nbatches}')

    _new_context(_Single())
    _expect(lambda: _new_context(_Single(), nbatches=3), '_Single: nbatches=3', exc=ValueError)

    for (nbatches, S) in ((1, 1), (2, 1), (3, 2)):
        decls = [('create_array', f'V{i}', (4,), 'float32', dict(is_global=True, persistent=p)) for (i, p) in enumerate((False, True))]
        element = _A(decls)
        ctx = _new_context(_ToyContainer([], [element], own_intensity=False), nbatches=nbatches, num_active_batches=S)
        arrays = [lambda: ctx.get_global('V0'), lambda: ctx[element.pas[1]], lambda: ctx.intensity, lambda: ctx.rfi_mask]
        outside = arrays + [lambda: element.launch(ctx), ctx.poison_for_test, ctx._end_batch]

        def begin(n):
            with ctx.batch(*divmod(n, nbatches)):
                pass

        for f in outside + [lambda: begin(0)]:
            _expect(f, 'allocate()')
        allocate_context(ctx)

        for n in range(2 * nbatches):
            for f in outside:
                _expect(f, 'only be used inside a batch' if (f in arrays) else 'batch in progress')
            with ctx.batch(*divmod(n, nbatches)):
                _expect(lambda: begin(n + 1), f'the last batch, (ichunk, ibatch) = {divmod(n, nbatches)}, was not ended')
                # The driver can launch the elements of a chain one by one.
                element.launch(ctx)
                element.launch(ctx)
                assert ctx.get_global('V0').shape == (2, 4)
                assert (ctx.get_global('V1') == n // nbatches).all()       # persistent
                ctx.get_global('V1')[...] += 1

        # A transform of another context.
        other = _A()
        _new_context(other)
        with ctx.batch(2, 0):
            _expect(lambda: other.launch(ctx), '_A', 'another PipelineContext')

    # The default stream has two handles. They count as the same stream.
    t = _A()
    ctx = _new_context(t)
    allocate_context(ctx)
    with ctx.batch(0, 0, cp.cuda.ExternalStream(1)):
        with cp.cuda.ExternalStream(0):
            t.launch(ctx)
    with ctx.batch(1, 0, cp.cuda.ExternalStream(0)):
        t.launch(ctx)

    # begin_batch() on another device.
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev > 1:
        with cp.cuda.Device((ctx.cuda_device_id + 1) % ndev):
            _expect(lambda: ctx._begin_batch(2, 0, 0), f'the context is on device {ctx.cuda_device_id}')


def _check_scopes(cp):
    """Mistakes with push_scope() and pop_scope(), and the names of arrays that are reserved."""

    class _Container(_Toy):
        """Runs an _A on another intensity. 'skip' is a set with the calls that are left out."""

        def __init__(self, skip=(), nfreq=2*_NFREQ, nt=_NT_PADDED, plan_nfreq=2*_NFREQ, f=None):
            super().__init__()
            (self.skip, self.shape, self.plan_nfreq, self.f) = (skip, (nfreq, nt), plan_nfreq, f)
            self.element = _A([])

        def initialize_inner(self, ctx):
            _expect(lambda: ctx.intensity, 'allocate()')
            (self.pa, self.pa2) = (self.create_array(ctx, name, self.shape, 'float32', is_global=False, persistent=False) for name in ('x', 'x2'))
            self.create_array(ctx, 'V', (4,), 'float32', is_global=True, persistent=False)
            if 'push' not in self.skip:
                ctx.push_scope(self.pa)
            self.element.initialize(make_plan(2, self.plan_nfreq, *_GEOMETRY[1:]), ctx)
            if 'pop' not in self.skip:
                ctx.pop_scope()

        def launch_inner(self, ctx):
            if 'launch push' not in self.skip:
                ctx.push_scope(self.pa)
                assert (ctx.intensity.shape == (2,) + self.shape) and (ctx.rfi_mask.shape == (2, _NFREQ_COARSE, _NT_PADDED // 32))
                assert ctx.intensity.data.ptr == ctx[self.pa].data.ptr
                _expect(lambda: ctx.get_global('V'), 'this is for the driver')
            if self.f is not None:
                self.f(ctx)
            self.element.launch(ctx)
            if 'launch pop' not in self.skip:
                ctx.pop_scope()

    # In the constructor of the context.
    for (kwargs, *match) in ((dict(skip=('pop',)), '_Container.initialize_inner()', 'push_scope() without pop_scope()'),
                             (dict(skip=('push',)), '_A', f'nfreq={_NFREQ}', f'got nfreq={2*_NFREQ}'),
                             (dict(skip=('push',), plan_nfreq=_NFREQ), 'there was no push_scope()'),
                             (dict(plan_nfreq=_NFREQ), '_A', f'nfreq={2*_NFREQ}', f'got nfreq={_NFREQ}'),
                             (dict(nt=32), f'nt_padded={_NT_PADDED}', "'x'")):
        _expect(lambda: _new_context(_Container(**kwargs)), *match)

    # In a launch. Then the context can't be used any more.
    def launch(t):
        ctx = _new_context(t)
        allocate_context(ctx)
        with ctx.batch(0, 0):
            t.launch(ctx)
            assert ctx.intensity.shape == (2, _NFREQ, _NT_PADDED)
            assert ctx.get_global('V').shape == (2, 4)
        return ctx

    ctx = launch(_Container())
    _expect(lambda: ctx.push_scope(ctx.find_global('V')), 'launch_inner()')
    _expect(ctx.pop_scope, 'there was no push_scope()')
    with ctx.batch(1, 0):
        _expect(lambda: ctx.push_scope(ctx.find_global('V')), "'V'", 'number of channels')

    same_shape = dict(nfreq=_NFREQ, plan_nfreq=_NFREQ)
    for (kwargs, *match) in ((dict(same_shape, skip=('launch push', 'launch pop')), "array 'x' of _Container, got that of the chain"),
                             (dict(f=lambda ctx: ctx.push_scope(t.pa2)), "array 'x' of _Container, got array 'x2' of _Container"),
                             (dict(skip=('launch push', 'launch pop')), '_A.launch()', "array 'x' of _Container, got that of the chain", 'push_scope() in its initialize_inner() AND'),
                             (dict(skip=('launch pop',)), '_Container.launch_inner()', 'push_scope() without pop_scope()')):
        t = _Container(**kwargs)
        ctx = _new_context(t)
        allocate_context(ctx)
        def one_batch():
            with ctx.batch(0, 0):
                t.launch(ctx)
        _expect(one_batch, *match)
        _expect(one_batch, 'an earlier launch has thrown an exception')

    # prelude_timescale can't be changed in the second stage.
    class _Late(_Toy):
        def initialize_inner(self, ctx):
            self.prelude_timescale = 60.0
    _expect(lambda: _new_context(_Late()), '_Late', 'prelude_timescale', 'in the constructor')

    # The driver forgets the pop.
    t = _Container()
    ctx = _new_context(t)
    allocate_context(ctx)
    def one_batch():
        with ctx.batch(0, 0):
            ctx.push_scope(t.pa)
    _expect(one_batch, 'end_batch()', 'push_scope() without pop_scope()')

    # Reserved names.
    for name in ('intensity', 'rfi_mask'):
        for (persistent, is_global) in ((False, False), (False, True), (True, False), (True, True)):
            _expect(lambda: _new_context(_A([('create_array', name, (4,), 'float32', dict(is_global=is_global, persistent=persistent))])), '_A', f'use ctx.{name}')
            if is_global:
                _expect(lambda: _new_context(_A([('attach_global', name, (4,), 'float32', dict(persistent=persistent))])), '_A', f'use ctx.{name}')
        assert not ctx.has_global(name)
        _expect(lambda: ctx.find_global(name), f'use ctx.{name}')
        _expect(lambda: ctx.get_global(name), '')


def _check_pool_for_copy_streams():
    """The constructor's argument pool_for_copy_streams is ctx.pool_for_copy_streams, also for a transform that is being initialized."""

    class _KeepPool(_Toy):
        def initialize_inner(self, ctx):
            self.pool = ctx.pool_for_copy_streams

    plan = make_plan(2, *_GEOMETRY)
    for kwargs in ({}, dict(pool_for_copy_streams=None), dict(pool_for_copy_streams=CudaStreamPool(num_compute_streams=2))):
        t = _KeepPool()
        ctx = PipelineContext(t, plan, [0, 1], 0, **kwargs)
        want = kwargs.get('pool_for_copy_streams')
        for got in (t.pool, ctx.pool_for_copy_streams):
            assert (got is None) if (want is None) else (got.pool_id == want.pool_id)

    # It must be given by name.
    _expect(lambda: PipelineContext(_Toy(), plan, [0, 1], 0, CudaStreamPool(num_compute_streams=2)), 'pool_for_copy_streams', exc=TypeError)


def _check_waits(cp):
    """After allocate(), everything that a transform has queued in its initialization is finished, whatever stream it was on. And the destructor
    waits for all launches, since it frees the memory. The chain exists until then, since its memory may be in use too."""
    import time
    import weakref
    stream = cp.cuda.Stream(non_blocking=True)

    class _SlowUpload(_Toy):
        def initialize_inner(self, ctx):
            stream.launch_host_func(lambda _: time.sleep(0.1), None)
            with stream:
                self.table = cp.asarray(np.arange(1000))

    chain = _SlowUpload()
    ctx = _new_context(chain)
    allocate_context(ctx)
    assert stream.done, 'test_pipeline_context: allocate() has not waited for an upload'

    with stream:
        SlowKernels(np.random.default_rng(0), 1, 1).launch(100.0)
    chain = weakref.ref(chain)
    assert (chain() is not None) and not stream.done
    del ctx
    gc.collect()
    assert (chain() is None) and stream.done, 'test_pipeline_context: the destructor of PipelineContext has not waited for the GPU'


class _TreeArrays(_Toy):
    """Calls create_tree_arrays() or attach_tree_arrays(), which is 'method', for the given names."""

    def __init__(self, params, method, names, flag=True):
        PythonTransform.__init__(self, params)
        (self.method, self.names, self.uses_dedispersion_weights) = (method, names, flag)

    def initialize_inner(self, ctx):
        self.pas = {name: getattr(self, self.method)(ctx, name) for name in self.names}

    def allocate_inner(self, gpu_allocator, host_allocator):
        pass

    def launch_inner(self, ctx):
        if self.method == 'create_tree_arrays':
            for (k, pas) in enumerate(self.pas.values()):
                for (i, pa) in enumerate(pas):
                    ctx[pa][...] = 10*k + i


def _check_tree_arrays(rng):
    """create_tree_arrays(), attach_tree_arrays() and get_tree_arrays(), for a random dedispersion config (also float16)."""
    from ..pirate_pybind11 import DedispersionConfig

    config = merge_zones(DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=3))
    (B, nfreq, nt) = (int(rng.integers(1, 4)), int(config.zone_nfreq[0]), int(config.time_samples_per_chunk))
    plan = make_plan(B, nfreq, nfreq, nt, config=config)
    params = make_params(nt, 0)
    names = ('snrmap_weights', 'coarse_snr', 'argmax_token', 'unweighted_dd_variance')

    # Only the persistent globals can be attached before they are created.
    (early, creator, late) = (_TreeArrays(params, 'attach_tree_arrays', names[3:]), _TreeArrays(params, 'create_tree_arrays', names),
                              _TreeArrays(params, 'attach_tree_arrays', names))
    ctx = init_context(Pipeline([early, creator, late]), plan)

    for t in (early, creator, late):
        for (name, pas) in t.pas.items():
            assert len(pas) == len(plan.trees)
            for (i, (pa, tree)) in enumerate(zip(pas, plan.trees)):
                wt = (tree.ndm_wt, tree.nt_wt, tree.frequency_subbands.N, tree.nprofiles)
                out = (tree.ndm_out, tree.nt_out)
                (shape, dtype, persistent) = {'snrmap_weights': (wt, 'float32', False), 'coarse_snr': (out, config.dtype, False),
                                              'argmax_token': (out, 'uint32', False), 'unweighted_dd_variance': (wt, 'float32', True)}[name]
                got = (pa.array_name, pa.shape_per_beam, pa.dtype, pa.is_global, pa.persistent)
                assert got == (f'{name}_{i}', shape, np.dtype(dtype), True, persistent), f'test_pipeline_context: {got} for the config\n{config.to_yaml_string()}'

    allocate_context(ctx)
    with ctx.batch(0, 0):
        creator.launch(ctx)
        for (k, name) in enumerate(names):
            arrays = ctx.get_tree_arrays(name)
            assert len(arrays) == len(plan.trees)
            for (i, (a, pa)) in enumerate(zip(arrays, creator.pas[name])):
                assert (a.shape, a.dtype) == ((B,) + pa.shape_per_beam, pa.dtype) and bool((a == 10*k + i).all())
        _expect(lambda: ctx.get_tree_arrays('V'), "'V_0'")

    # An unknown name, and a transform without the flag.
    _expect(lambda: init_context(_TreeArrays(params, 'create_tree_arrays', ['V']), plan), '_TreeArrays.create_tree_arrays()', "got 'V'")
    _expect(lambda: init_context(_TreeArrays(params, 'create_tree_arrays', names, flag=False), plan), 'uses_dedispersion_weights=false')
    _expect(lambda: init_context(_TreeArrays(params, 'attach_tree_arrays', names[:1]), plan), "'snrmap_weights_0'")


def test_pipeline_context(iteration=0, rng=None, verbose=False):
    """A few random trees of toy transforms, and on iteration 0 the errors (see the module docstring)."""

    try:
        import cupy as cp
    except ImportError:
        if verbose:
            atomic_print('    test_pipeline_context: cupy not available, skipped')
        return

    rng = _default_rng(rng)
    if iteration == 0:
        _check_errors(cp)
        _check_allocate(cp)
        _check_batch_rules(cp)
        _check_scopes(cp)
        _check_pool_for_copy_streams()
        _check_waits(cp)
    for _ in range(5):
        _check_random_tree(cp, rng)
    _check_tree_arrays(rng)
    free_stream_memory()
