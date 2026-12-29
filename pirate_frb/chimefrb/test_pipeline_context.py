"""Tests for PipelineContext and PipelineArray, and for the methods of GpuTransform that declare arrays.

Dispatched from ``python -m pirate_frb test --cfrb``.

The random test builds a tree of toy transforms, which declare random arrays, and predicts where each
array is with a python model of the context (_Model). Then it writes a different value to each array, and
checks that arrays with different memory keep their values. On iteration 0, also the errors: each mistake
in declaring or using arrays, and the message that it should give.

Nothing is launched here. The containers and transforms of the package are tested in their own files.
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


class _Toy(GpuPythonTransform):
    """Declares the arrays in 'decls', a list of (method, name, shape, dtype), where 'method' is the name of
    one of GpuTransform's four declaring methods. Keeps the PipelineArrays in 'pas', in the same order."""

    def __init__(self, decls=()):
        super().__init__(*_GEOMETRY)
        self.decls = list(decls)
        self.pas = []

    def declare_arrays(self, ctx):
        for (method, name, shape, dtype) in self.decls:
            self.pas.append(getattr(self, method)(ctx, name, shape, dtype))


class _ToyContainer(_Toy):
    """A toy with elements. They share their parent's globals if 'own_globals' is false (as in a Pipeline),
    and otherwise they have globals of their own (as in an RfiMaskPipeline)."""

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


# -------------------------------------------------------------------------------------------------
#
# The random test.


class _Model:
    """What a PipelineContext should do, in python. The method declare() has the arguments of the
    declaring methods, and returns the expected attributes of the PipelineArray."""

    def __init__(self):
        self.scratch_pos = 0
        self.nbytes = {'scratch': 0, 'pstate': 0, 'global': 0}
        self.globals = [{}]       # a stack of {name: attributes}

    def declare(self, method, name, shape, dtype):
        if method == 'attach_global':
            return self.globals[-1][name]

        kind = {'add_scratch': 'scratch', 'add_pstate': 'pstate', 'create_global': 'global'}[method]
        pos = self.scratch_pos if (kind == 'scratch') else self.nbytes[kind]
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        end = pos + _ALIGNMENT * ((n + _ALIGNMENT - 1) // _ALIGNMENT)

        if kind == 'scratch':
            self.scratch_pos = end
        self.nbytes[kind] = max(self.nbytes[kind], end)

        ret = dict(kind=kind, array_name=name, shape=tuple(shape), dtype=np.dtype(dtype), offset=pos)
        if kind == 'global':
            self.globals[-1][name] = ret
        return ret


def _random_decls(rng, model, counter):
    """Random declarations of one toy, as a list of pairs (declaration, expected attributes)."""

    ret = []
    used = set()       # globals that this toy has created or attached

    for i in range(int(rng.integers(0, 5))):
        method = str(rng.choice(['add_scratch', 'add_pstate', 'create_global', 'attach_global']))
        shape = tuple(int(n) for n in rng.integers(1, 12, size=int(rng.integers(1, 5))))
        if rng.uniform() < 0.1:
            shape = shape[:-1] + (0,)
        dtype = str(rng.choice(_DTYPES))

        if method == 'attach_global':
            names = sorted(set(model.globals[-1]) - used)
            if not names:
                continue
            name = str(rng.choice(names))
            g = model.globals[-1][name]
            # The shape and dtype can be omitted.
            shape = g['shape'] if (rng.uniform() < 0.5) else None
            dtype = g['dtype'] if (rng.uniform() < 0.5) else None
        elif method == 'create_global':
            counter[0] += 1
            name = f'g{counter[0]}'
        else:
            name = f'a{i}'        # different toys use the same names for their private arrays

        if method in ('create_global', 'attach_global'):
            used.add(name)
        d = (method, name, shape, dtype)
        ret.append((d, model.declare(*d)))

    return ret


def random_toys(rng, model, counter, depth):
    """A random tree of toys: returns its root. Each toy gets an attribute 'expected', with the expected
    attributes of its PipelineArrays (from 'model')."""

    pairs = _random_decls(rng, model, counter)
    decls = [d for (d, _) in pairs]

    if (depth == 0) or (rng.uniform() < 0.3):
        t = _Toy(decls)
    else:
        own_globals = bool(rng.uniform() < 0.5)
        if own_globals:
            model.globals.append({})
        pos = model.scratch_pos
        elements = []
        for _ in range(int(rng.integers(1, 5))):
            model.scratch_pos = pos
            elements.append(random_toys(rng, model, counter, depth - 1))
        if own_globals:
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
    """Fills the scratch arrays of 't', and then those of its elements, one after the other. After each, the
    scratch arrays of 't' and of the containers around it ('parents', a list as in _check_values()) should have
    kept their values."""
    mine = []
    for pa in t.pas:
        if pa.kind == 'scratch':
            mine.append((pa, next_value()))
            ctx[pa][...] = mine[-1][1]
    _check_values(ctx, parents + mine, 'scratch')
    for e in getattr(t, 'elements', []):
        _check_scratch(ctx, e, parents + mine, next_value)
    _check_values(ctx, mine, 'scratch, after the elements')


def _check_random_tree(cp, rng):
    model = _Model()
    root = random_toys(rng, model, [0], depth=3)
    ctx = PipelineContext(root)

    toys = list(_walk(root))
    pas = [pa for t in toys for pa in t.pas]
    expected = [e for t in toys for e in t.expected]
    assert len(pas) == len(expected)
    for (pa, e) in zip(pas, expected):
        got = {k: getattr(pa, k) for k in e}
        assert got == e, f'test_pipeline_context: got {got}, expected {e}'
        assert pa.class_name in ('_Toy', '_ToyContainer')

    sizes = {'scratch': ctx.scratch_nbytes, 'pstate': ctx.pstate_nbytes, 'global': ctx.global_nbytes}
    assert sizes == model.nbytes, f'test_pipeline_context: sizes {sizes}, expected {model.nbytes}'

    # The caller sees the globals of the outermost pipeline only.
    names = {pa.array_name for pa in pas if pa.kind == 'global'}
    assert {n for n in names if ctx.has_global(n)} == set(model.globals[0])

    assert not ctx.is_allocated
    ctx.allocate()
    assert ctx.is_allocated and (ctx.cuda_device_id == cp.cuda.Device().id)

    for (pa, e) in zip(pas, expected):
        a = ctx[pa]
        assert isinstance(a, cp.ndarray) and (a.shape == e['shape']) and (a.dtype == e['dtype'])
        assert (a.size == 0) or (a.data.ptr % _ALIGNMENT == 0)
    _check_values(ctx, [(pa, 0) for pa in pas if pa.kind == 'pstate'], 'after allocate()')

    # Values that every dtype can represent.
    count = [0]
    def next_value():
        count[0] = (count[0] % 100) + 1
        return count[0]

    # Pstate arrays and globals each have memory of their own. An attached global is the creator's array.
    owners = [pa for t in toys for ((method, *_), pa) in zip(t.decls, t.pas) if method in ('add_pstate', 'create_global')]
    kept = [(pa, next_value()) for pa in owners]
    for (pa, value) in kept:
        ctx[pa][...] = value
    _check_scratch(ctx, root, [], next_value)
    _check_values(ctx, kept, 'after writing scratch')

    value = {pa.array_name: v for (pa, v) in kept if pa.kind == 'global'}
    _check_values(ctx, [(pa, value[pa.array_name]) for pa in pas if pa.kind == 'global'], 'an attached global')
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
    create = lambda name='V', shape=S, dtype='float32': ('create_global', name, shape, dtype)
    attach = lambda name='V', shape=S, dtype='float32': ('attach_global', name, shape, dtype)
    context = lambda t: (lambda: PipelineContext(t))

    # A name that is declared twice by one transform, in each kind of array. (In different kinds it's fine.)
    for method in ('add_scratch', 'add_pstate', 'create_global'):
        _expect(context(_A([(method, 'x', S, 'float32')] * 2)), '_A', "'x'", 'declared twice')
    _expect(context(chain(_B([create()]), _A([attach(), attach()]))), '_A', "'V'", 'declared twice')
    PipelineContext(_A([('add_scratch', 'x', S, 'float32'), ('add_pstate', 'x', S, 'float32'), create('x')]))

    # A transform in two contexts, or twice in one chain.
    t = _A([('add_pstate', 'x', S, 'float32')])
    PipelineContext(t)
    _expect(context(t), '_A', "'x'", 'two PipelineContexts')
    t = _A([('add_pstate', 'x', S, 'float32')])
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
    (a, b) = (_A([create(), ('add_scratch', 'x', S, 'float32')]), _B())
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
