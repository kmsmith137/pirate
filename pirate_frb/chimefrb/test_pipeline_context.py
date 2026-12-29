"""Tests for PipelineContext and PipelineArray, and for the methods of GpuTransform that declare arrays.

Dispatched from ``python -m pirate_frb test --cfrb``.

The random test builds a tree of toy transforms, which declare random arrays, and predicts where each
array is with a python model of the context (_Model). Some globals are exported from a sub-pipeline, and some
are read before they are created, with previous_launch=True. Some of the latter are created by the test
itself, in the role of the driver.

The tree is launched a few times. In every launch, each global gets another value from its creator, and each
reader checks that it sees the right one: this launch's, or the previous one's (zero in the first launch).
After that, the test writes a different value to each array, and checks that arrays with different memory keep
their values.

On iteration 0, also the errors: each mistake in declaring or using arrays, and the message that it should give.

The containers and transforms of the package are tested in their own files.
"""

import numpy as np

from . import GpuPythonTransform, PipelineContext
from ..utils import atomic_print
from .testutils import default_rng as _default_rng


# The geometry of every toy. It doesn't matter, since the arrays have random shapes.
_GEOMETRY = (1, 32, 32, 32, 0)     # nbeams, nfreq, nfreq_rfi, nt_unpadded, nt_postpadding

_DTYPES = ('float32', 'float64', 'float16', 'uint32', 'int64', 'uint8', 'complex64')
_ALIGNMENT = 128


# -------------------------------------------------------------------------------------------------
#
# Toy transforms.


def _global_value(name, iblock):
    """The test value of a global in one launch.

    This is the value that the creator of a global 'g<n>' writes in launch 'iblock' (>= 0), and what a
    reader of the previous launch's values sees in the first launch (iblock = -1). Every dtype can
    represent it, and it differs between consecutive launches."""
    return 0 if (iblock < 0) else 1 + (int(name[1:]) + 7*iblock) % 100


class _Toy(GpuPythonTransform):
    """A transform that declares the arrays in 'decls'.

    'decls' is a list of (method, name, shape, dtype, kwargs), where 'method' is the name of one of
    GpuTransform's four declaring methods. Keeps the PipelineArrays in 'pas', in the same order.

    A launch writes _global_value() to the globals that the toy has created, and checks the values of those that
    it has attached."""

    def __init__(self, decls=()):
        super().__init__(*_GEOMETRY)
        self.decls = list(decls)
        self.pas = []

    def declare_arrays(self, ctx):
        for (method, name, shape, dtype, kwargs) in self.decls:
            self.pas.append(getattr(self, method)(ctx, name, shape, dtype, **kwargs))

    def launch_checked(self, intensity, rfi_mask, ctx):
        for ((method, name, _, _, kwargs), pa) in zip(self.decls, self.pas):
            if method == 'create_global':
                ctx[pa][...] = _global_value(name, ctx.iblock)
            elif method == 'attach_global':
                previous = kwargs.get('previous_launch', False)
                want = _global_value(name, ctx.iblock - (1 if previous else 0))
                assert (ctx[pa] == want).all(), \
                    f'test_pipeline_context: launch {ctx.iblock}: global {name!r} ({kwargs}): expected {want}, got {ctx[pa]}'


class _ToyContainer(_Toy):
    """A toy with elements.

    They share their parent's globals if 'own_globals' is false (as in a Pipeline), and otherwise they
    have globals of their own (as in an RfiMaskPipeline)."""

    def __init__(self, decls, elements, own_globals):
        super().__init__(decls)
        self.elements = list(elements)
        self.own_globals = own_globals

    def declare_arrays(self, ctx):
        super().declare_arrays(ctx)
        if self.own_globals:
            ctx.push_globals()
        pos = ctx.scratch_pos
        for t in self.elements:
            ctx.scratch_pos = pos
            t.declare_arrays(ctx)
        if self.own_globals:
            ctx.pop_globals()

    def launch_checked(self, intensity, rfi_mask, ctx):
        super().launch_checked(intensity, rfi_mask, ctx)
        for t in self.elements:
            t.launch(intensity, rfi_mask, ctx)


# -------------------------------------------------------------------------------------------------
#
# The random test.


class _Model:
    """What a PipelineContext should do, in python.

    The method declare() has the arguments of the declaring methods, and returns the expected attributes
    of the PipelineArray."""

    def __init__(self):
        self.scratch_pos = 0
        self.nbytes = {'scratch': 0, 'pstate': 0, 'global': 0}
        self.globals = [{}]       # a stack of {name: attributes}
        self.waiting = [{}]       # same, for the globals that were attached with previous_launch=True, and not created yet

    def declare(self, method, name, shape, dtype, kwargs):
        level = 0 if kwargs.get('export', False) else -1
        (created, waiting) = (self.globals[level], self.waiting[level])

        if (method == 'attach_global') and not kwargs.get('previous_launch', False):
            return created[name]
        if (method == 'attach_global') and (name in waiting):
            return waiting[name]
        if (method == 'create_global') and (name in waiting):
            created[name] = waiting.pop(name)
            return created[name]

        # An array that is read before it is created must be persistent.
        kind = {'add_scratch': 'scratch', 'add_pstate': 'pstate', 'create_global': 'global', 'attach_global': 'pstate'}[method]
        pos = self.scratch_pos if (kind == 'scratch') else self.nbytes[kind]
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        end = pos + _ALIGNMENT * ((n + _ALIGNMENT - 1) // _ALIGNMENT)

        if kind == 'scratch':
            self.scratch_pos = end
        self.nbytes[kind] = max(self.nbytes[kind], end)

        ret = dict(kind=kind, array_name=name, shape=tuple(shape), dtype=np.dtype(dtype), offset=pos)
        if method == 'create_global':
            created[name] = ret
        elif method == 'attach_global':
            waiting[name] = ret
        return ret


def _random_decls(rng, model, counter):
    """Random declarations of one toy, as a list of pairs (declaration, expected attributes).

    A toy can attach a global of its own pipeline, and create one in its own or (exported) in the outermost
    pipeline. If a global of that pipeline waits for its creator, then the toy often creates this one."""

    ret = []
    used = set()       # globals that this toy has created or attached

    for i in range(int(rng.integers(0, 5))):
        method = str(rng.choice(['add_scratch', 'add_pstate', 'create_global', 'attach_global']))
        shape = tuple(int(n) for n in rng.integers(1, 12, size=int(rng.integers(1, 5))))
        if rng.uniform() < 0.1:
            shape = shape[:-1] + (0,)
        dtype = str(rng.choice(_DTYPES))
        kwargs = {}

        if (method == 'attach_global') and (rng.uniform() < 0.3):
            # Reads a global that doesn't exist yet: a new one, or one that another toy already waits for.
            kwargs = dict(previous_launch=True)
            names = sorted(set(model.waiting[-1]) - used)
            if names and (rng.uniform() < 0.5):
                name = str(rng.choice(names))
                (shape, dtype) = (model.waiting[-1][name][k] for k in ('shape', 'dtype'))
            else:
                counter[0] += 1
                name = f'g{counter[0]}'
        elif method == 'attach_global':
            names = sorted(set(model.globals[-1]) - used)
            if not names:
                continue
            name = str(rng.choice(names))
            g = model.globals[-1][name]
            # The shape and dtype can be omitted.
            shape = g['shape'] if (rng.uniform() < 0.5) else None
            dtype = g['dtype'] if (rng.uniform() < 0.5) else None
        elif method == 'create_global':
            kwargs = dict(export=True) if (rng.uniform() < 0.3) else {}
            waiting = model.waiting[0 if kwargs else -1]
            names = sorted(set(waiting) - used)
            if names and (rng.uniform() < 0.7):
                name = str(rng.choice(names))
                (shape, dtype) = (waiting[name][k] for k in ('shape', 'dtype'))
            else:
                counter[0] += 1
                name = f'g{counter[0]}'
        else:
            name = f'a{i}'        # different toys use the same names for their private arrays

        if method in ('create_global', 'attach_global'):
            used.add(name)
        d = (method, name, shape, dtype, kwargs)
        ret.append((d, model.declare(*d)))

    return ret


def _toy_from_pairs(pairs):
    """A _Toy with the given pairs (declaration, expected attributes)."""
    t = _Toy([d for (d, _) in pairs])
    t.expected = [e for (_, e) in pairs]
    return t


def random_toys(rng, model, counter, depth):
    """A random tree of toys: returns its root.

    Each toy gets an attribute 'expected', with the expected attributes of its PipelineArrays (from
    'model')."""

    pairs = _random_decls(rng, model, counter)
    decls = [d for (d, _) in pairs]

    if (depth == 0) or (rng.uniform() < 0.3):
        t = _Toy(decls)
    else:
        own_globals = bool(rng.uniform() < 0.5)
        if own_globals:
            model.globals.append({})
            model.waiting.append({})
        pos = model.scratch_pos
        elements = []
        for _ in range(int(rng.integers(1, 5))):
            model.scratch_pos = pos
            elements.append(random_toys(rng, model, counter, depth - 1))
        if own_globals:
            # A last element creates the globals that are still waiting for their creator. (For the outermost
            # pipeline, _check_random_tree() does this in the role of the driver.)
            decls_w = [('create_global', name, e['shape'], e['dtype'], {}) for (name, e) in model.waiting[-1].items()]
            if decls_w:
                elements.append(_toy_from_pairs([(d, model.declare(*d)) for d in decls_w]))
            assert not model.waiting.pop()
            model.globals.pop()
        t = _ToyContainer(decls, elements, own_globals)

    t.expected = [e for (_, e) in pairs]
    return t


def _walk(t):
    """All toys of the tree, in launch order."""
    yield t
    for e in getattr(t, 'elements', []):
        yield from _walk(e)


def _check_values(ctx, arrays, what):
    """'arrays' is a list of (PipelineArray, value): all elements of the array should have this value."""
    for (pa, value) in arrays:
        a = ctx[pa]
        assert (a == value).all(), f'test_pipeline_context: {what}: {pa.kind} array {pa.array_name!r} was overwritten'


def _check_scratch(ctx, t, parents, next_value):
    """Fills the scratch arrays of 't', and then those of its elements, one after the other.

    After each, the scratch arrays of 't' and of the containers around it ('parents', a list as in
    _check_values()) should have kept their values."""
    mine = []
    for pa in t.pas:
        if pa.kind == 'scratch':
            mine.append((pa, next_value()))
            ctx[pa][...] = mine[-1][1]
    _check_values(ctx, parents + mine, 'scratch')
    for e in getattr(t, 'elements', []):
        _check_scratch(ctx, e, parents + mine, next_value)
    _check_values(ctx, mine, 'scratch, after the elements')


def _check_launches(cp, rng, ctx, root, drivers):
    """Launches the tree a few times.

    The toys check the values of the globals that they read (_Toy). 'drivers' is the list of
    PipelineArrays that the driver has created, and writes after each launch."""
    (nbeams, nfreq, nfreq_rfi, nt, _) = _GEOMETRY
    intensity = cp.zeros((nbeams, nfreq, nt), dtype=cp.float32)
    rfi_mask = cp.zeros((nbeams, nfreq_rfi, nt // 32), dtype=cp.uint32)

    for i in range(int(rng.integers(1, 4))):
        ctx.poison_for_test()        # must not touch the values of the previous launch
        ctx.iblock = i
        root.launch(intensity, rfi_mask, ctx)
        for pa in drivers:
            ctx[pa][...] = _global_value(pa.array_name, i)


def _check_random_tree(cp, rng):
    model = _Model()
    root = random_toys(rng, model, [0], depth=3)
    ctx = PipelineContext(root)

    # The driver creates the outermost pipeline's globals that no toy has created.
    decls = [('create_global', name, e['shape'], e['dtype'], {}) for (name, e) in model.waiting[0].items()]
    if decls:
        _expect(ctx.allocate, 'nobody has created', 'previous_launch')
    driver_expected = [model.declare(*d) for d in decls]
    drivers = [ctx.create_global(name, shape, dtype) for (_, name, shape, dtype, _) in decls]
    assert not model.waiting[0]

    toys = list(_walk(root))
    pas = [pa for t in toys for pa in t.pas] + drivers
    expected = [e for t in toys for e in t.expected] + driver_expected
    decls = [d for t in toys for d in t.decls] + decls
    assert len(pas) == len(expected) == len(decls)
    for (pa, e) in zip(pas, expected):
        got = {k: getattr(pa, k) for k in e}
        assert got == e, f'test_pipeline_context: got {got}, expected {e}'
        assert pa.class_name in ('_Toy', '_ToyContainer') + (('the driver',) if drivers else ())

    sizes = {'scratch': ctx.scratch_nbytes, 'pstate': ctx.pstate_nbytes, 'global': ctx.global_nbytes}
    assert sizes == model.nbytes, f'test_pipeline_context: sizes {sizes}, expected {model.nbytes}'

    # The caller sees the globals of the outermost pipeline only, exported ones included.
    names = {name for (method, name, *_) in decls if method == 'create_global'}
    assert {n for n in names if ctx.has_global(n)} == set(model.globals[0])

    assert not ctx.is_allocated
    ctx.allocate()
    assert ctx.is_allocated and (ctx.cuda_device_id == cp.cuda.Device().id)

    for (pa, e) in zip(pas, expected):
        a = ctx[pa]
        assert isinstance(a, cp.ndarray) and (a.shape == e['shape']) and (a.dtype == e['dtype'])
        assert (a.size == 0) or (a.data.ptr % _ALIGNMENT == 0)
    _check_values(ctx, [(pa, 0) for pa in pas if pa.kind == 'pstate'], 'after allocate()')

    _check_launches(cp, rng, ctx, root, drivers)

    # Values that every dtype can represent.
    count = [0]
    def next_value():
        count[0] = (count[0] % 100) + 1
        return count[0]

    # Pstate arrays and globals each have memory of their own. An attached global is the creator's array.
    owners = [pa for ((method, *_), pa) in zip(decls, pas) if method in ('add_pstate', 'create_global')]
    kept = [(pa, next_value()) for pa in owners]
    for (pa, value) in kept:
        ctx[pa][...] = value
    _check_scratch(ctx, root, [], next_value)
    _check_values(ctx, kept, 'after writing scratch')

    value = {pa.array_name: v for (pa, v) in kept if pa.array_name in names}
    _check_values(ctx, [(pa, value[d[1]]) for (d, pa) in zip(decls, pas) if d[0] == 'attach_global'], 'an attached global')
    for name in model.globals[0]:
        a = ctx.get_global(name)
        assert (a.shape == model.globals[0][name]['shape']) and (a == value[name]).all()

    # poison_for_test(): scratch and globals become NaN (or the largest unsigned integer), pstate is unchanged.
    ctx.poison_for_test()
    _check_values(ctx, [(pa, v) for (pa, v) in kept if pa.kind == 'pstate'], 'after poison_for_test()')
    for pa in pas:
        if (pa.kind != 'pstate') and (pa.dtype.kind in 'fc'):
            assert cp.isnan(ctx[pa]).all()
        elif (pa.kind != 'pstate') and (pa.dtype.kind == 'u'):
            assert (ctx[pa] == np.iinfo(pa.dtype).max).all()


# -------------------------------------------------------------------------------------------------
#
# The errors.


class _A(_Toy):
    pass


class _B(_Toy):
    pass


def _expect(f, *matches):
    """f() must raise a RuntimeError, whose message contains all of 'matches'."""
    try:
        f()
    except RuntimeError as e:
        for m in matches:
            assert m in str(e), f'test_pipeline_context: expected {m!r} in the message: {e}'
        return
    raise AssertionError(f'test_pipeline_context: no exception, expected one with {matches}')


def _check_errors(cp):
    S = (1, 4)
    chain = lambda *elements: _ToyContainer([], elements, own_globals=False)
    sub = lambda *elements: _ToyContainer([], elements, own_globals=True)
    create = lambda name='V', shape=S, dtype='float32', **kwargs: ('create_global', name, shape, dtype, kwargs)
    attach = lambda name='V', shape=S, dtype='float32', **kwargs: ('attach_global', name, shape, dtype, kwargs)
    previous = lambda **kwargs: attach(previous_launch=True, **kwargs)
    pstate = ('add_pstate', 'x', S, 'float32', {})
    scratch = ('add_scratch', 'x', S, 'float32', {})
    context = lambda t: (lambda: PipelineContext(t))

    # A name that is declared twice by one transform, in each kind of array. (In different kinds it's fine.)
    for method in ('add_scratch', 'add_pstate', 'create_global'):
        _expect(context(_A([(method, 'x', S, 'float32', {})] * 2)), '_A', "'x'", 'declared twice')
    _expect(context(chain(_B([create()]), _A([attach(), attach()]))), '_A', "'V'", 'declared twice')
    PipelineContext(_A([scratch, pstate, create('x')]))

    # A transform in two contexts, or twice in one chain.
    t = _A([pstate])
    PipelineContext(t)
    _expect(context(t), '_A', "'x'", 'two PipelineContexts')
    t = _A([pstate])
    _expect(context(chain(t, t)), '_A', "'x'", 'twice in one chain')

    # A global that is created twice; that doesn't exist; that has another shape or dtype.
    _expect(context(chain(_A([create()]), _B([create()]))), '_A', '_B', "'V'", 'already created')
    _expect(context(_B([attach()])), '_B', "'V'", 'The globals are: none')
    _expect(context(chain(_B([attach()]), _A([create()]))), '_B', "'V'", 'earlier transform')
    _expect(context(chain(_A([create('U'), create('W')]), _B([attach()]))), '_B', "'V'", "'U' (created by _A), 'W' (created by _A)")
    _expect(context(chain(_A([create()]), _B([attach(shape=(1, 5))]))), '_A', '_B', "'V'", '{1,5}', '{1,4}')
    _expect(context(chain(_A([create()]), _B([attach(dtype='float64')]))), '_A', '_B', "'V'", 'float64', 'float32')
    _expect(context(chain(_A([create()]), _B([attach(shape=None, dtype='float64')]))), '_A', '_B', 'float64')

    # Globals don't pass between a pipeline and a sub-pipeline, in either direction.
    _expect(context(chain(_A([create()]), sub(_B([attach()])))), '_B', "'V'", 'no global')
    _expect(context(chain(sub(_A([create()])), _B([attach()]))), '_B', "'V'", 'no global')
    ctx = PipelineContext(chain(sub(_A([create()])), _B([create()])))
    assert ctx.has_global('V') and not ctx.has_global('W')

    # An exported global: visible to later transforms of the outermost pipeline, from any depth, but not inside
    # the sub-pipeline, where the name is still free. In the outermost pipeline, the name can be used only once.
    t = _B([attach()])
    assert PipelineContext(chain(sub(sub(_A([create(export=True)]))), t)).has_global('V') and (t.pas[0].class_name == '_A')
    _expect(context(sub(_A([create(export=True)]), _B([attach()]))), '_B', "'V'", 'no global')
    PipelineContext(sub(_A([create(export=True)]), _B([create()])))
    _expect(context(chain(_A([create()]), sub(_B([create(export=True)])))), '_A', '_B', "'V'", 'already created')
    _expect(context(chain(sub(_A([create(export=True)])), _B([create()]))), '_A', '_B', "'V'", 'already created')

    # previous_launch=True. The creator comes earlier; another transform reads the array without the flag, before
    # it is created; the shape or dtype is omitted, or differs, between two readers or between reader and creator.
    _expect(context(chain(_A([create()]), _B([previous()]))), '_A', '_B', "'V'", 'already been created', 'previous_launch')
    _expect(context(chain(_A([previous()]), _B([attach()]))), '_A', '_B', "'V'", 'not been created yet', 'previous_launch')
    _expect(context(_A([previous(shape=None)])), '_A', "'V'", 'omitted')
    _expect(context(_A([previous(dtype=None)])), '_A', "'V'", 'omitted')
    for kwargs in (dict(shape=(1, 5)), dict(dtype='float64')):
        _expect(context(chain(_A([previous()]), _B([previous(**kwargs)]))), '_A', '_B', "'V'", '{1,4}', 'float32')
        _expect(context(chain(_A([previous()]), _B([create(**kwargs)]))), '_A', '_B', "'V'", '{1,4}', 'float32')
        ctx = PipelineContext(_A([previous()]))
        _expect(lambda: ctx.create_global('V', kwargs.get('shape', S), kwargs.get('dtype', 'float32')), '_A', 'the driver', "'V'")

    # Nobody creates it: noticed at the end of a sub-pipeline, and in allocate() for the outermost pipeline. A
    # reader inside a sub-pipeline and a creator outside don't match, exported or not. But a reader in the
    # outermost pipeline matches an exported global.
    _expect(PipelineContext(_A([previous()])).allocate, '_A', "'V'", 'nobody has created')
    _expect(context(chain(sub(_A([previous()])), _B([create()]))), '_A', "'V'", 'nobody has created')
    _expect(context(sub(_A([previous()]), _B([create(export=True)]))), '_A', "'V'", 'nobody has created')
    _expect(PipelineContext(chain(_A([previous()]), sub(_B([create()])))).allocate, '_A', "'V'", 'nobody has created')
    PipelineContext(chain(_A([previous()]), sub(_B([create(export=True)])))).allocate()

    # Globals of the driver: not in declare_arrays(), not after allocate(), and not a name that is taken.
    class _Early(_Toy):
        def declare_arrays(self, ctx):
            ctx.create_global('V', S, 'float32')

    _expect(context(_Early()), 'PipelineContext.create_global()', 'declare_arrays()')
    ctx = PipelineContext(_A([create()]))
    _expect(lambda: ctx.create_global('V', S, 'float32'), '_A', 'the driver', "'V'", 'already created')
    assert ctx.create_global('W', S, 'float32').class_name == 'the driver'
    ctx.allocate()
    _expect(lambda: ctx.create_global('X', S, 'float32'), "'X'", 'after allocate()')
    assert ctx.has_global('W') and not ctx.has_global('X')

    # Bad shapes and dtypes.
    _expect(context(_A([create(shape=())])), '_A', "'V'", 'dimensions')
    _expect(context(_A([create(shape=(1,) * 9)])), '_A', "'V'", 'dimensions')
    _expect(context(_A([create(shape=(1, -1))])), '_A', "'V'", 'negative')
    _expect(context(_A([create(dtype=None)])), '_A', "'V'", 'dtype')

    # Mistakes of a container.
    class _Bad(_Toy):
        def __init__(self, f):
            super().__init__()
            self.f = f
        def declare_arrays(self, ctx):
            self.f(ctx)
            self.add_scratch(ctx, 'x', S, 'float32')

    def set_pos(pos):
        def f(ctx):
            ctx.scratch_pos = pos
        return f

    _expect(context(_Bad(lambda ctx: ctx.pop_globals())), 'pop_globals')
    _expect(context(_Bad(lambda ctx: ctx.push_globals())), 'without pop_globals')
    for pos in (-128, 64):
        _expect(context(_Bad(set_pos(pos))), '_Bad', "'x'", f'scratch_pos={pos}')
    PipelineContext(_Bad(set_pos(256)))

    # A python exception in declare_arrays() comes out unchanged.
    def fail(ctx):
        raise KeyError('hello')
    try:
        PipelineContext(_Bad(fail))
    except KeyError as e:
        assert e.args == ('hello',)
    else:
        raise AssertionError('test_pipeline_context: an exception in declare_arrays() was lost')

    # Declaring after the constructor.
    (a, b) = (_A([create(), scratch]), _B())
    ctx = PipelineContext(a)
    for method in ('add_scratch', 'add_pstate', 'create_global', 'attach_global'):
        _expect(lambda: getattr(b, method)(ctx, 'V', S, 'float32'), '_B', 'declare_arrays()')
    _expect(ctx.push_globals, 'declare_arrays()')
    _expect(ctx.pop_globals, 'declare_arrays()')

    # Using an array before allocate(), or one from another context; and a second allocate().
    other = _A([create()])
    PipelineContext(other)
    _expect(lambda: ctx[a.pas[0]], '_A', "'V'", 'allocate()')
    _expect(lambda: ctx.get_global('V'), 'allocate()')
    _expect(ctx.poison_for_test, 'allocate()')
    ctx.allocate()
    _expect(lambda: ctx[other.pas[0]], '_A', "'V'", 'another PipelineContext')
    _expect(lambda: ctx.get_global('W'), "'W'", "'V' (created by _A)")
    _expect(ctx.allocate, 'twice')

    # allocate() on another device.
    ndev = cp.cuda.runtime.getDeviceCount()
    if ndev > 1:
        ctx = PipelineContext(_A([create()]))
        with cp.cuda.Device((ctx.cuda_device_id + 1) % ndev):
            _expect(ctx.allocate, f'device {ctx.cuda_device_id}')

    # A transform that declares nothing, and a context without memory.
    ctx = PipelineContext(GpuPythonTransform(*_GEOMETRY))
    ctx.allocate()
    ctx.poison_for_test()
    assert (ctx.scratch_nbytes, ctx.pstate_nbytes, ctx.global_nbytes) == (0, 0, 0)

    # What the caller sets for each block.
    assert (ctx.t0, ctx.beam_ids) == (-1, [])
    (ctx.t0, ctx.beam_ids) = (1 << 40, [3, 7])
    assert (ctx.t0, ctx.beam_ids) == (1 << 40, [3, 7])
    assert (ctx.is_prelude, ctx.iblock) == (False, -1)
    (ctx.is_prelude, ctx.iblock) = (True, 1 << 40)
    assert (ctx.is_prelude, ctx.iblock) == (True, 1 << 40)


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
    for _ in range(5):
        _check_random_tree(cp, rng)
