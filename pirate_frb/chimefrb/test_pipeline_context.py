"""Tests for PipelineContext and PipelineArray, and for the methods of PipelineTransform that declare arrays.

Dispatched from ``python -m pirate_frb test --cfrb``.

The random test builds a tree of toy transforms, which declare random arrays, and predicts where each
array is with a python model of the context (_Model). Some globals are exported from a sub-pipeline, and some
are persistent, and are attached by transforms before and after their creator.

The tree is launched a few times. In every launch, each array that isn't persistent gets another value from its
creator. A persistent array gets another value from random transforms that have declared it, or from none. Each
transform checks that it sees what was written last, or zero if nothing was. Sometimes, the test first makes a mistake, such as another
stream or a chunk that is skipped, which must be refused before any transform runs. After that, the test writes a different
value to each array, and checks that arrays with different memory keep their values.

On iteration 0, also the errors: each mistake in declaring or using arrays, and the message that it should give. After an exception in a transform, the
context must refuse all launches. And allocate() must wait for what the transforms have queued in their initialization, and the destructor for everything
(_check_waits()).

The containers and transforms of the package are tested in their own files.
"""

import gc

import numpy as np

from . import PythonTransform, PipelineContext
from ..utils import atomic_print
from .testutils import default_rng as _default_rng, make_params, make_plan


# The geometry of every toy, without the number of beams. It doesn't matter, since the arrays have random shapes.
_GEOMETRY = (32, 32, 32, 0)     # nfreq, nfreq_coarse, nt_unpadded, nt_postpadding

_DTYPES = ('float32', 'float64', 'float16', 'uint32', 'int64', 'uint8', 'complex64')
_ALIGNMENT = 128


# -------------------------------------------------------------------------------------------------
#
# Toy transforms.


def _new_context(t, nbeams=2):
    """A PipelineContext for the transform t, at the geometry of our toys."""
    return PipelineContext(t, make_plan(nbeams, *_GEOMETRY))


class _Values:
    """What the arrays of a tree should contain: for each, the value that was written last.

    All toys of the tree share one. An array is filled with one number. The key is the name of a global, or the pair
    (toy, name) for a private array."""

    def __init__(self, rng):
        self.rng = rng
        self.values = {}
        self.count = 0

    def new(self):
        """Another value than last time. Every dtype can represent it."""
        self.count = (self.count % 100) + 1
        return self.count


class _Toy(PythonTransform):
    """A transform that declares the arrays in 'decls'.

    'decls' is a list of (method, name, shape_per_beam, dtype, kwargs), where 'method' is 'create_array' or
    'attach_global'. Keeps the PipelineArrays in 'pas', in the same order.

    A launch checks the values of all arrays that are defined at this point, and writes new values to those that the
    toy may write. 'values' is a _Values. The test sets it before the first launch."""

    def __init__(self, decls=()):
        super().__init__(make_params(*_GEOMETRY[2:]))
        self.decls = list(decls)
        self.pas = []
        self.values = None

    def initialize_checked(self, ctx):
        for (method, name, shape, dtype, kwargs) in self.decls:
            self.pas.append(getattr(self, method)(ctx, name, shape, dtype, **kwargs))

    def launch_checked(self, intensity, rfi_mask, ctx):
        v = self.values
        for ((method, name, _, _, kwargs), pa) in zip(self.decls, self.pas):
            creator = (method == 'create_array')
            persistent = kwargs.get('persistent', False)
            key = name if kwargs.get('is_global', True) else (self, name)

            if persistent or not creator:
                want = v.values.get(key, 0)
                assert (ctx[pa] == want).all(), \
                    f'test_pipeline_context: launch {ctx.ichunk}: {method}({name!r}, {kwargs}): expected {want}, got {ctx[pa]}'

            if (v.rng.uniform() < 0.5) if persistent else creator:
                v.values[key] = v.new()
                ctx[pa][...] = v.values[key]


class _ToyContainer(_Toy):
    """A toy with elements.

    They share their parent's globals if 'own_globals' is false (as in a Pipeline), and otherwise they
    have globals of their own (as in an RfiMaskPipeline)."""

    def __init__(self, decls, elements, own_globals):
        super().__init__(decls)
        self.elements = list(elements)
        self.own_globals = own_globals

    def initialize_checked(self, ctx):
        super().initialize_checked(ctx)
        if self.own_globals:
            ctx.push_globals()
        pos = ctx.scratch_pos
        for t in self.elements:
            ctx.scratch_pos = pos
            t.initialize(self.dedispersion_plan, ctx)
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

    def __init__(self, nbeams):
        self.nbeams = nbeams
        self.scratch_pos = 0
        self.nbytes = {'scratch': 0, 'persistent': 0, 'global': 0}
        self.globals = [{}]       # a stack of {name: attributes}
        self.waiting = [{}]       # same, for the globals that were attached with persistent=True, and not created yet

    def declare(self, method, name, shape, dtype, kwargs):
        level = 0 if kwargs.get('export', False) else -1
        (created, waiting) = (self.globals[level], self.waiting[level])

        creator = (method == 'create_array')
        (is_global, persistent) = (kwargs.get('is_global', True), kwargs.get('persistent', False))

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

    A toy can attach a global of its own pipeline, and create one in its own or (exported) in the outermost
    pipeline. If a global of that pipeline waits for its creator, then the toy often creates this one."""

    ret = []
    used = set()       # globals that this toy has created or attached

    def new_name():
        counter[0] += 1
        return f'g{counter[0]}'

    for i in range(int(rng.integers(0, 5))):
        what = str(rng.choice(['private', 'create', 'attach']))
        persistent = bool(rng.uniform() < 0.5)
        shape = tuple(int(n) for n in rng.integers(1, 12, size=int(rng.integers(0, 4))))
        if rng.uniform() < 0.1:
            shape = shape[:-1] + (0,)
        dtype = str(rng.choice(_DTYPES))

        if what == 'private':
            name = f'a{i}'        # different toys use the same names for their private arrays
            kwargs = dict(is_global=False, persistent=persistent)

        elif what == 'create':
            kwargs = dict(export=True) if (rng.uniform() < 0.3) else {}
            waiting = model.waiting[0 if kwargs else -1]
            names = sorted(set(waiting) - used)
            if names and (rng.uniform() < 0.7):
                name = str(rng.choice(names))
                (shape, dtype, persistent) = (waiting[name][k] for k in ('shape_per_beam', 'dtype', 'persistent'))
            else:
                name = new_name()
            kwargs.update(is_global=True, persistent=persistent)

        elif persistent and (rng.uniform() < 0.5):
            (name, kwargs) = (new_name(), dict(persistent=True))         # a later toy will create it

        else:
            # A global that exists already, or that another toy waits for.
            known = {**model.globals[-1], **model.waiting[-1]}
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
    """A list with one toy, for the end of a pipeline: it creates the globals that still wait for their creator.

    If there are none, then the list is empty."""
    decls = [('create_array', name, e['shape_per_beam'], e['dtype'], dict(is_global=True, persistent=True))
             for (name, e) in model.waiting[-1].items()]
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
            # For the outermost pipeline, _check_random_tree() does this.
            elements += _creators_of_waiting_globals(model)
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


def _is_scratch(pa):
    return not (pa.is_global or pa.persistent)


def _check_values(ctx, arrays, what):
    """'arrays' is a list of (PipelineArray, value): all elements of the array should have this value."""
    for (pa, value) in arrays:
        a = ctx[pa]
        assert (a == value).all(), (f'test_pipeline_context: {what}: array {pa.array_name!r} (is_global={pa.is_global},'
                                    f' persistent={pa.persistent}) was overwritten')


def _check_scratch(ctx, t, parents, next_value):
    """Fills the scratch arrays of 't', and then those of its elements, one after the other.

    After each, the scratch arrays of 't' and of the containers around it ('parents', a list as in
    _check_values()) should have kept their values."""
    mine = []
    for pa in t.pas:
        if _is_scratch(pa):
            mine.append((pa, next_value()))
            ctx[pa][...] = mine[-1][1]
    _check_values(ctx, parents + mine, 'scratch')
    for e in getattr(t, 'elements', []):
        _check_scratch(ctx, e, parents + mine, next_value)
    _check_values(ctx, mine, 'scratch, after the elements')


def _check_launches(cp, rng, ctx, root, nbeams):
    """Launches the tree a few times. The toys check the values of their arrays (_Toy)."""
    (nfreq, nfreq_coarse, nt, _) = _GEOMETRY
    intensity = cp.zeros((nbeams, nfreq, nt), dtype=cp.float32)
    rfi_mask = cp.zeros((nbeams, nfreq_coarse, nt // 32), dtype=cp.uint32)

    values = _Values(rng)
    for t in _walk(root):
        t.values = values

    (stream, other) = (cp.cuda.Stream(), cp.cuda.Stream())
    beam_ids = list(range(nbeams)) if (rng.uniform() < 0.5) else []

    for i in range(int(rng.integers(1, 5))):
        ctx.poison_for_test(stream)        # must not touch the persistent arrays
        (ctx.ichunk, ctx.beam_ids) = (i, beam_ids)

        # A launch with a mistake, which must be refused.
        mistake = str(rng.choice(['none', 'chunk', 'stream', 'beams']))
        s = stream
        if mistake == 'chunk':
            ctx.ichunk = i + int(rng.choice([-1, 1]))
            match = f'expected ctx.ichunk={i}, got {ctx.ichunk}'
        elif (mistake == 'stream') and (i > 0):
            (s, match) = (other, f'launch {i} must be on the same cuda stream as launch {i-1}')
        elif (mistake == 'beams') and (i > 0) and beam_ids:
            ctx.beam_ids = [x + 1 for x in beam_ids]
            match = 'as in the previous launch'
        else:
            match = None
        if match is not None:
            count = values.count
            _expect(lambda: root.launch(intensity, rfi_mask, ctx, stream=s), match)
            assert values.count == count
            (ctx.ichunk, ctx.beam_ids) = (i, beam_ids)

        root.launch(intensity, rfi_mask, ctx, stream=stream)
    stream.synchronize()


def _check_random_tree(cp, rng):
    nbeams = int(rng.integers(1, 5))
    model = _Model(nbeams)
    root = random_toys(rng, model, [0], depth=3)
    creators = _creators_of_waiting_globals(model)
    if creators:
        root = _ToyContainer([], [root] + creators, own_globals=False)
        root.expected = []
    assert not model.waiting[0]
    ctx = _new_context(root, nbeams)

    toys = list(_walk(root))
    pas = [pa for t in toys for pa in t.pas]
    expected = [e for t in toys for e in t.expected]
    decls = [d for t in toys for d in t.decls]
    assert len(pas) == len(expected) == len(decls)
    for (pa, e) in zip(pas, expected):
        got = {k: getattr(pa, k) for k in e}
        assert got == e, f'test_pipeline_context: got {got}, expected {e}'
        assert pa.class_name in ('_Toy', '_ToyContainer')

    sizes = {'scratch': ctx.scratch_nbytes, 'persistent': ctx.persistent_nbytes, 'global': ctx.global_nbytes}
    assert sizes == model.nbytes, f'test_pipeline_context: sizes {sizes}, expected {model.nbytes}'

    # The caller sees the globals of the outermost pipeline only, exported ones included.
    names = {name for (method, name, _, _, kwargs) in decls if (method == 'create_array') and kwargs['is_global']}
    assert {n for n in names if ctx.has_global(n)} == set(model.globals[0])

    assert not ctx.is_allocated
    ctx.allocate()
    assert ctx.is_allocated and (ctx.cuda_device_id == cp.cuda.Device().id)

    for (pa, e) in zip(pas, expected):
        a = ctx[pa]
        assert isinstance(a, cp.ndarray) and (a.shape == (nbeams,) + e['shape_per_beam']) and (a.dtype == e['dtype'])
        assert (a.size == 0) or (a.data.ptr % _ALIGNMENT == 0)
    _check_values(ctx, [(pa, 0) for pa in pas if pa.persistent], 'after allocate()')

    _check_launches(cp, rng, ctx, root, nbeams)

    # Every array has memory of its own, except the scratch arrays. An attached global is the creator's array.
    next_value = _Values(rng).new
    owners = [pa for ((method, *_), pa) in zip(decls, pas) if (method == 'create_array') and not _is_scratch(pa)]
    kept = [(pa, next_value()) for pa in owners]
    for (pa, value) in kept:
        ctx[pa][...] = value
    _check_scratch(ctx, root, [], next_value)
    _check_values(ctx, kept, 'after writing scratch')

    value = {pa.array_name: v for (pa, v) in kept if pa.is_global}
    _check_values(ctx, [(pa, value[d[1]]) for (d, pa) in zip(decls, pas) if d[0] == 'attach_global'], 'an attached global')
    for name in model.globals[0]:
        a = ctx.get_global(name)
        assert (a.shape == (nbeams,) + model.globals[0][name]['shape_per_beam']) and (a == value[name]).all()

    # poison_for_test(): all arrays that aren't persistent become NaN (or the largest unsigned integer).
    ctx.poison_for_test()
    _check_values(ctx, [(pa, v) for (pa, v) in kept if pa.persistent], 'after poison_for_test()')
    for pa in pas:
        if (not pa.persistent) and (pa.dtype.kind in 'fc'):
            assert cp.isnan(ctx[pa]).all()
        elif (not pa.persistent) and (pa.dtype.kind == 'u'):
            assert (ctx[pa] == np.iinfo(pa.dtype).max).all()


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
    chain = lambda *elements: _ToyContainer([], elements, own_globals=False)
    sub = lambda *elements: _ToyContainer([], elements, own_globals=True)
    array = lambda name='x', shape=S, dtype='float32', **flags: ('create_array', name, shape, dtype, flags)
    create = lambda name='V', persistent=False, **kwargs: array(name, is_global=True, persistent=persistent, **kwargs)
    attach = lambda name='V', shape=S, dtype='float32', **kwargs: ('attach_global', name, shape, dtype, kwargs)
    attachp = lambda **kwargs: attach(persistent=True, **kwargs)
    pstate = array(is_global=False, persistent=True)
    scratch = array(is_global=False, persistent=False)
    context = lambda t: (lambda: _new_context(t))

    # A flag that is missing. Two that are not given by name. An array that is exported, but not global.
    class _Positional(_Toy):
        def initialize_checked(self, ctx):
            self.create_array(ctx, 'x', S, 'float32', False, True)
    for t in [_A([array(**flags)]) for flags in ({}, dict(is_global=False), dict(persistent=True))] + [_Positional()]:
        _expect(context(t), 'create_array', 'is_global: bool, persistent: bool', exc=TypeError)
    _expect(context(_A([array(is_global=False, persistent=False, export=True)])), '_A', "'x'", 'export=True', 'is_global=False')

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

    # Globals don't pass between a pipeline and a sub-pipeline, in either direction.
    _expect(context(chain(_A([create()]), sub(_B([attach()])))), '_B', "'V'", 'no global')
    _expect(context(chain(sub(_A([create()])), _B([attach()]))), '_B', "'V'", 'no global')
    ctx = _new_context(chain(sub(_A([create()])), _B([create()])))
    assert ctx.has_global('V') and not ctx.has_global('W')

    # An exported global: visible to later transforms of the outermost pipeline, from any depth, but not inside
    # the sub-pipeline, where the name is still free. In the outermost pipeline, the name can be used only once.
    t = _B([attach()])
    assert _new_context(chain(sub(sub(_A([create(export=True)]))), t)).has_global('V') and (t.pas[0].class_name == '_A')
    _expect(context(sub(_A([create(export=True)]), _B([attach()]))), '_B', "'V'", 'no global')
    _new_context(sub(_A([create(export=True)]), _B([create()])))
    _expect(context(chain(_A([create()]), sub(_B([create(export=True)])))), '_A', '_B', "'V'", 'already created')
    _expect(context(chain(sub(_A([create(export=True)])), _B([create()]))), '_A', '_B', "'V'", 'already created')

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

    # Nobody creates it: noticed at the end of the pipeline that the reader is in. A
    # reader inside a sub-pipeline and a creator outside don't match, exported or not. But a reader in the
    # outermost pipeline matches an exported global.
    _expect(context(_A([attachp()])), '_A', "'V'", 'nobody has created')
    _expect(context(chain(sub(_A([attachp()])), _B([create(persistent=True)]))), '_A', "'V'", 'nobody has created')
    _expect(context(sub(_A([attachp()]), _B([create(persistent=True, export=True)]))), '_A', "'V'", 'nobody has created')
    _expect(context(chain(_A([attachp()]), sub(_B([create(persistent=True)])))), '_A', "'V'", 'nobody has created')
    _new_context(chain(_A([attachp()]), sub(_B([create(persistent=True, export=True)]))))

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
        def initialize_checked(self, ctx):
            self.f(ctx)
            self.create_array(ctx, 'x', S, 'float32', is_global=False, persistent=False)

    def set_pos(pos):
        def f(ctx):
            ctx.scratch_pos = pos
        return f

    _expect(context(_Bad(lambda ctx: ctx.pop_globals())), 'pop_globals')
    _expect(context(_Bad(lambda ctx: ctx.push_globals())), 'without pop_globals')
    for pos in (-128, 64):
        _expect(context(_Bad(set_pos(pos))), '_Bad', "'x'", f'scratch_pos={pos}')
    _new_context(_Bad(set_pos(256)))
    _expect(context(_Bad(lambda ctx: _B().initialize(make_plan(3, *_GEOMETRY), ctx))), '_B', 'beams_per_batch=2', 'beams_per_batch=3')

    # A python exception in initialize_checked() comes out unchanged.
    def fail(ctx):
        raise KeyError('hello')
    try:
        _new_context(_Bad(fail))
    except KeyError as e:
        assert e.args == ('hello',)
    else:
        raise AssertionError('test_pipeline_context: an exception in initialize_checked() was lost')

    # Declaring, and initializing, after the constructor.
    (a, b) = (_A([create(), scratch]), _B())
    ctx = _new_context(a)
    for (method, name, shape, dtype, kwargs) in (scratch, pstate, create(), attach()):
        _expect(lambda: getattr(b, method)(ctx, name, shape, dtype, **kwargs), '_B', 'only initialized')
    _expect(lambda: b.initialize(make_plan(2, *_GEOMETRY), ctx), '_B', 'only initialized')
    _expect(ctx.push_globals, 'only initialized')
    _expect(ctx.pop_globals, 'only initialized')

    # Using an array before allocate(), or one from another context; and a second allocate().
    other = _A([create()])
    _new_context(other)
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
        ctx = _new_context(_A([create()]))
        with cp.cuda.Device((ctx.cuda_device_id + 1) % ndev):
            _expect(ctx.allocate, f'device {ctx.cuda_device_id}')

    # A transform that declares nothing, and a context without memory.
    ctx = _new_context(PythonTransform(make_params(*_GEOMETRY[2:])))
    ctx.allocate()
    ctx.poison_for_test()
    assert (ctx.scratch_nbytes, ctx.persistent_nbytes, ctx.global_nbytes) == (0, 0, 0)

    # What the caller sets for each chunk.
    assert (ctx.t0, ctx.beam_ids) == (-1, [])
    (ctx.t0, ctx.beam_ids) = (1 << 40, [3, 7])
    assert (ctx.t0, ctx.beam_ids) == (1 << 40, [3, 7])
    assert ctx.ichunk == 0
    ctx.ichunk = 1 << 40
    assert ctx.ichunk == 1 << 40


def _check_waits(cp):
    """After allocate(), everything that a transform has queued in its initialization is finished, whatever stream it was on. And the destructor
    waits for all launches, since it frees the memory."""
    import time
    from ksgpu.tests import launch_busy_wait_kernel
    stream = cp.cuda.Stream(non_blocking=True)

    class _SlowUpload(_Toy):
        def initialize_checked(self, ctx):
            stream.launch_host_func(lambda _: time.sleep(0.1), None)
            with stream:
                self.table = cp.asarray(np.arange(1000))

    ctx = _new_context(_SlowUpload())
    ctx.allocate()
    assert stream.done, 'test_pipeline_context: allocate() has not waited for an upload'

    with stream:
        launch_busy_wait_kernel(cp.zeros(32, dtype=cp.uint32), 0.1)
    was_done = stream.done
    del ctx
    gc.collect()
    assert stream.done and not was_done, 'test_pipeline_context: the destructor of PipelineContext has not waited for the GPU'


def _check_exception(cp):
    """After an exception in the computation, the context can't be used any more."""
    (nfreq, nfreq_coarse, nt, _) = _GEOMETRY
    (intensity, rfi_mask) = (cp.zeros((2, nfreq, nt), dtype=cp.float32), cp.zeros((2, nfreq_coarse, nt // 32), dtype=cp.uint32))

    class _Fails(PythonTransform):
        def launch_checked(self, intensity, rfi_mask, ctx):
            if ctx.ichunk == 1:
                raise KeyError('hello')

    t = _Fails(make_params(*_GEOMETRY[2:]))
    ctx = _new_context(t)
    ctx.allocate()
    t.launch(intensity, rfi_mask, ctx)
    ctx.ichunk = 1
    _expect(lambda: t.launch(intensity, rfi_mask, ctx), 'hello', exc=KeyError)
    for ctx.ichunk in (1, 2):
        _expect(lambda: t.launch(intensity, rfi_mask, ctx), '_Fails', 'an earlier launch has thrown an exception')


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
        _check_waits(cp)
        _check_exception(cp)
    for _ in range(5):
        _check_random_tree(cp, rng)
