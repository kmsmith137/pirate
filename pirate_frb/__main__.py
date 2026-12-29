import os
import re
import sys
import time
import itertools
import shlex
import random
import textwrap
import argparse
import threading
import traceback

# BLAS THREAD COUNT, for 'pirate_frb test' only, and set HERE because OpenBLAS reads these
# once, when numpy is first imported -- which the next line does, transitively. Several unit
# tests do many SMALL linear-algebra calls, and an unbounded thread pool spends more time
# synchronizing than computing: measured on this 64-core host, 'test --dtl2 -n 3' takes 28.0 s
# at the default and 23.4 s at 4 threads. The PRODUCTION paths want the full pool -- e.g.
# VarianceMap.factorize() at CHIME scale factors matrices of a billion entries -- so this is
# scoped to the 'test' command, and it is a setdefault, so 'OMP_NUM_THREADS=64 pirate_frb test
# ...' still gets the full pool.
if (len(sys.argv) > 1) and (sys.argv[1] == 'test'):
    for _blas_var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_blas_var, '4')

import argcomplete
import ksgpu

from . import pirate_pybind11
from . import casm
from . import chime
from .chimefrb import test_assembled_chunk as chimefrb_tests
from .chimefrb import test_assembled_chunk_reader as chimefrb_acr_tests
from .chimefrb import test_wi_downsampling_kernel as chimefrb_wi_tests
from .chimefrb import test_wrms_kernel as chimefrb_wrms_tests
from .chimefrb import test_intensity_clipper as chimefrb_ic_tests
from .chimefrb import test_std_dev_clipper as chimefrb_sd_tests
from .chimefrb import test_nested_box_clipper as chimefrb_nb_tests
from .chimefrb import test_badchannel_mask as chimefrb_bcm_tests
from .chimefrb import test_spline_detrender as chimefrb_spd_tests
from .chimefrb import test_polynomial_detrender as chimefrb_pd_tests
from .chimefrb import test_joint_detrender as chimefrb_jd_tests
from .chimefrb import test_mask_filling_joint_detrender as chimefrb_mfjd_tests
from .chimefrb import test_chime_dequantization_kernel as chimefrb_cdq_tests
from .chimefrb import test_rfi_mask as chimefrb_rm_tests
from .chimefrb import test_bonsai_mask_filling_kernel as chimefrb_mf_tests
from .chimefrb import test_bonsai_mask_filler as chimefrb_bmf_tests
from .chimefrb import test_acquisition as chimefrb_acq_tests
from .chimefrb import test_pipeline_context as chimefrb_ctx_tests
from .chimefrb import test_pipeline as chimefrb_pipe_tests
from .chimefrb import test_rfi_mask_extractor as chimefrb_rme_tests
from .chimefrb import test_transform_geometry as chimefrb_geom_tests
from .chimefrb import test_chime_pre_dedisperser as chimefrb_cpd_tests
from .chimefrb import test_chime_dedisperser_kernels as chimefrb_cdk_tests
from .chimefrb import test_chime_variance_estimator as chimefrb_cve_tests
from .chimefrb import test_chime_transfer_matrix as chimefrb_ctm_tests
from .chimefrb import test_chime_dedisperser as chimefrb_cdd_tests
from .chimefrb import test_chime_tree_adapter as chimefrb_cta_tests
from .chimefrb import test_chime_offline_dedisperser as chimefrb_cod_tests
from .chimefrb import test_chime_running_weights as chimefrb_crw_tests
from .chimefrb import test_compare_runs as chimefrb_cmp_tests
from .chimefrb import test_show_run as chimefrb_show_tests
from . import kernels
from . import loose_ends
from . import core
from . import tests
from . import varmap
from .fast_varmap import compute_detrender_free_varcoarse


from . import (
    DedispersionConfig,
    DedispersionPlan,
    GpuDedisperser,
)

from .Hardware import Hardware
from .Hwtest import Hwtest
from .HwtestSender import HwtestSender
from .yaml_utils import indent_dedispersion_plan_comments, align_inline_comments
from . import utils
from .utils import atomic_print, print_separator


############################################   seeding   ###########################################


# Master seed for every RNG the tests draw from. Override with 'pirate_frb test --seed N',
# or draw one from OS entropy with 'pirate_frb test -r'.
DEFAULT_SEED = 137


def seed_rngs(seed):
    """Seeds every RNG the tests draw from, from one master seed.

    THREE STREAMS, ONE NUMBER:

      - ksgpu::default_rng(), the C++ side. Note this covers
        DedispersionConfig::make_random(), which draws through ksgpu::rand_int(), and
        avx2_simulate_4bit_noise(), whose per-thread xoshiro is seeded from it on first use.
      - numpy's global RandomState (np.random.uniform() and friends).
      - python's stdlib 'random', which tests/test_network.py and tests/test_server.py use.

    The three are seeded from independent children of one SeedSequence rather than from the
    master directly, so the streams are uncorrelated but the whole run replays from a single
    pasteable integer.

    NOTHING DRAWS FROM A FOURTH, UNSEEDED STREAM, and that is a rule rather than an accident.
    A numpy Generator (np.random.default_rng) built with no argument seeds itself from OS
    entropy and is therefore outside all of this; the suites that want one -- varmap, the
    three detrending packages and the chimefrb port -- derive its seed from the global
    RandomState above, so successive calls still differ while the run as a whole replays.
    See varmap/tests.py's _rng(), detrending.testutils.default_rng() (shared by the three
    detrending suites) and chimefrb.testutils.default_rng().

    SEEDED ONCE PER PROCESS, NOT PER TEST, and that is the point: iteration i of the 'test
    -n' loop draws different values from iteration j (so a long run explores the parameter
    space), while rerunning the same command replays the same sequence (so a failure at
    iteration 700 is reproducible). Seeding per test would give up the first property, and
    not seeding at all gives up the second.

    WHAT IT DOES NOT BUY is anything drawn on a thread other than this one:
    ksgpu::seed_default_rng() reseeds only the CALLING thread, so any C++ thread spawned
    later self-seeds from std::random_device; and in python a seeded RNG fixes the sequence
    of values drawn but not which thread draws which. That affects --net and --serv only, and
    test() prints exactly which parts of those two replay and which do not.
    """

    import numpy as np

    s_np, s_ks, s_py = np.random.SeedSequence(seed).spawn(3)
    np.random.seed(s_np.generate_state(4))
    ksgpu.seed_default_rng(int(s_ks.generate_state(1, dtype=np.uint32)[0]))
    random.seed(int(s_py.generate_state(1, dtype=np.uint32)[0]))


def draw_random_seed():
    """A master seed from OS entropy, for 'pirate_frb test -r'.

    Printed by the caller, since a randomized run that does not say what it drew cannot be
    replayed."""

    return int.from_bytes(os.urandom(4), 'little')


#########################################   test command  ##########################################


def parse_test(subparsers):
    help_text = "Run unit tests (use flags to select specific tests)"
    parser = subparsers.add_parser("test", help=help_text, description=help_text)
    parser.set_defaults(func=test)
    parser.add_argument('-g', '--gpu', type=int, default=0, help="GPU to use for tests (default 0)")
    stop_group = parser.add_mutually_exclusive_group()
    stop_group.add_argument('-n', '--niter', type=int, default=100,
                            help="Number of unit test iterations (default 100)")
    stop_group.add_argument('-t', '--time', type=float, metavar='SECONDS',
                            help="Run for at least SECONDS instead of a fixed iteration count. The check is at the BOTTOM of the loop, so at least one FULL iteration always runs and the elapsed time will overshoot by up to one iteration. Note a -t run is not directly replayable, since the iteration count depends on machine speed; the count to replay with -n is printed at the end.")

    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument('-s', '--seed', type=int, default=DEFAULT_SEED, metavar='N',
                            help=f"Master RNG seed (default {DEFAULT_SEED}). Seeds the ksgpu (C++), numpy and stdlib-random generators. Replaying a run needs the same seed AND the same test flags AND the same -n, since the streams are shared and consumed in test order.")
    seed_group.add_argument('-r', '--randomize-seed', action='store_true',
                            help="Draw the master RNG seed from OS entropy instead of using the default. The seed is printed, so a failing run can be replayed with --seed.")

    parser.add_argument('--rt', action='store_true', help='Runs ReferenceTree and ReferenceLagbuf tests')
    parser.add_argument('--pfwr', action='store_true', help='Runs PfWeightReaderMicrokernel.test_random()')
    parser.add_argument('--pfom', action='store_true', help='Runs PfOutputMicrokernel.test_random()')
    parser.add_argument('--pfsq', action='store_true', help='Runs the PfSquare tests (GpuPfSquare + ReferencePfSquare)')
    parser.add_argument('--gldk', action='store_true', help='Runs GpuLaggedDownsamplingKernel.test_random()')
    parser.add_argument('--gddk', action='store_true', help='Runs GpuDedispersionKernel.test_random()')
    parser.add_argument('--gpfk', action='store_true', help='Runs GpuPeakFindingKernel.test_random(), and a test of its python bindings')
    parser.add_argument('--grck', action='store_true', help='Runs GpuRingbufCopyKernel.test_random()')
    parser.add_argument('--gbg', action='store_true', help='Runs GpuBowtieGrouper.test_random() (the GPU against ReferenceBowtieGrouper, and the reference, streamed, against an offline brute-force search)')
    parser.add_argument('--pyg', action='store_true', help="Runs the grouper framework tests: PythonGrouper (a recording python subclass, fed random batches and flushed: the hook's calls, streams and inputs, the event lists and their coverage, create_events() with numpy or cupy inputs, assigning flush_nchunks, the chunk lines of print_chunks, the steady-state helpers, and the errors from bad hook return values, hook exceptions, KeyboardInterrupt and misordered lists), the grouper choice (make_grouper(), register_grouper_class(), and the checks of 'run server' and 'run grouper'), and the 'grouper:' block (GrouperConfig: round trips, grouper-only files, and refusals)")
    parser.add_argument('--tsg', action='store_true', help='Runs the TwoStageGrouper tests (Matteo Trudu\'s two-stage grouper: random streams with planted peaks through process_batch() and flush(), and sometimes run_segment(), against a reference built from his pieces; his clustering kernel against his serial oracle; his updated argmax decoder against the C++ one; the timeout policies; and validate_config())')
    parser.add_argument('--gtgk', action='store_true', help='Runs GpuTreeGriddingKernel.test_random()')
    parser.add_argument('--gdqk', action='store_true', help='Runs GpuDequantizationKernel.test_random()')
    parser.add_argument('--cdd2', action='store_true', help='Runs CoalescedDdKernel2.test_random()')
    parser.add_argument('--sbdd', action='store_true', help='Runs GpuSbDedispersionKernel.test_random()')
    parser.add_argument('--casm', action='store_true', help='Runs some casm tests')
    parser.add_argument('--zomb', action='store_true', help='Runs "zombie" tests (code that I wrote during protoyping that may never get used)')
    parser.add_argument('--dd', action='store_true', help='Runs GpuDedisperser.test_random()')
    parser.add_argument('--varmap', action='store_true', help="pirate_frb.varmap. Two halves, both run by this flag: everything checkable WITHOUT a dedisperser (VarianceMap's index arithmetic, row tables and factorization, the SparseTile and PfVarianceConvolver primitives, and the C++ ports against the python), and the brute-force sweep, which pushes a one-hot through the REAL dedisperser once per input channel and checks the analytic map against what comes out. Needs a DedispersionPlan and a GPU for the second half.")
    parser.add_argument('--chime', action='store_true', help='Runs test_chime_frb_{beamform,upchan}()')
    parser.add_argument('--cfrb', action='store_true',
                        help='Runs the chimefrb port tests (reading old CHIME FRB msgpack files, the GPU ports of its RFI transforms and mask filler against their numpy references, the nested-box clipper GpuNestedBoxClipper against its numpy reference, and the statistical properties of that reference, the mask filler as a transform (BonsaiMaskFiller) against its kernel and the chain reader\'s context (dt_sample, the root seed) at any depth, the joint detrender\'s numpy reference ReferenceJointDetrender against an independent dense solve, GpuJointDetrender\'s yaml, arguments, convergence flag and containers, GpuJointDetrender\'s CUDA kernels against the reference (chains of blocks, within a tolerance derived from their stopping rule) and their properties on hard masks (leak, variance, idempotence), the same kernels with random weights and in one pass, the conversion of a chain\'s detrender pairs to GpuJointDetrender (cfrb joint_chain), the exact covariance of the mask-filling joint detrender\'s numpy reference against the theory, MaskFillingJointDetrender\'s CUDA kernels against that reference stage by stage, its failed fits, a Monte Carlo test that the mask is invisible in its output, its yaml and refusals and the conversion of a chain to it (cfrb mask_filling_chain), PipelineContext, which owns the arrays that transforms declare, the Pipeline/RfiMaskPipeline containers, cfrb json2yaml (with and without its mask filler) and the committed chains in configs/chimefrb/, the time geometry every transform shares (nt_unpadded, nt_postpadding), a check that every GPU kernel of its dedispersion chain is compiled, bonsai\'s running variance estimator, ChimeVarianceRingbuf and ChimeVarianceEstimator, a noise test of the transfer matrix ChimeTransferMatrix, ChimeDedisperser against GpuDedisperser and ReferenceDedisperser, and its normalized_mean_square() against a loop over acc, ChimeTreeAdapter, which connects the estimator to pirate\'s trees, ChimeRunningWeights against its pieces and on noise, ChimeOfflineDedisperser against its pieces run by hand, the run readers ChimeRunReader and BonsaiRunReader, compare_runs, and show_run)')
    parser.add_argument('--net', action='store_true', help='Runs network/allocator tests (AssembledFrameAllocator, etc.)')
    parser.add_argument('--serv', action='store_true', help='Runs end-to-end FakeXEngine -> FrbServer -> GpuDedisperser -> grouper test (randomly, an external grouper process -- a PythonGrouper run by FrbGrouper.run() -- with SNR maps checked against a reference, or the in-process bowtie grouper with events sent to a sifter), and the grouper process\'s refusal of a bad handshake (a random defect, from a fake producer)')
    parser.add_argument('--sifter', action='store_true', help='Runs FrbEventList tests (including coverage) and FrbSifterClient tests (the client against an in-process python sifter: merging of beam ranges, merge errors, configuration, and every 5th iteration ping, failed or rejected messages, and shutdown)')
    parser.add_argument('--sim', action='store_true', help='Runs avx2_simulate_4bit_noise() distribution test + AssembledFrame pulse-injection and pulse-invariants tests')
    parser.add_argument('--amax', action='store_true', help='Runs DedispersionPlan.decode_argmax() tests (black-box probe arrays)')
    parser.add_argument('--snrmap', action='store_true', help="Runs the tests of the offline tools and their files: the snrmap file format (SnrMapWriter/SnrMapFile round trip, python-asdf compatibility, partial reads, interrupted writes, version checks), 'run offline_grouper' (random snrmap files, replayed through the python-bound GpuBowtieGrouper against the python-bound ReferenceBowtieGrouper, or through ToyGrouper against a numpy version of its rule, with the grouper from the files or -c, and --snr-threshold, the bowtie's get_num_events_dropped(), the chunk lines and the -e event file), 'run offline_dedisperser' (a random acqdir of noise frames, dedispersed and grouped, against the replay of its snrmap files by 'run offline_grouper': the same chunk lines and event file; and -G), and event files (the write_event_lists() / read_event_lists() round trip, with the standard metadata entries, the writer's refusals, and reading version 2 files)")
    parser.add_argument('--chord', action='store_true', help='Runs the CHORD incoherent-beam file reader tests (ChordIncoherentFile: round trip, header validation, find_segments). Skipped, with a message, if the optional packages h5py and hdf5plugin are missing.')
    parser.add_argument('--sb', action='store_true', help='Runs frequency-subband tests (C++/python parity of the two FrequencySubbands implementations, and the per-tree subband-set property)')
    parser.add_argument('--aout', action='store_true', help='Runs the serialized-output test (atomic_print/AtomicPrint, C++ and python threads)')
    parser.add_argument('--util', action='store_true', help='Runs test_utils() (integer/bit helpers in inlines.hpp, plus bit_reverse_slow())')
    parser.add_argument('--dtl1', action='store_true', help='Runs pirate_frb.detrending.lps1d tests (1-d local-polynomial detrender: the numpy reference, plus GpuDetrenderLps1d against it)')
    parser.add_argument('--dtk1', action='store_true', help='Runs pirate_frb.detrending.kf1d tests (fixed-lag Kalman detrender; numpy only, there is no GPU kernel yet)')
    parser.add_argument('--dtl2', action='store_true', help='Runs pirate_frb.detrending.lps2d tests (2-d spline detrender: the numpy reference, plus GpuDetrenderLps2d against it)')


def rrange(registry_class):
    """Repeat-range helper for iterating over a kernel registry.

    This function is used to iterate over a kernel registry, for an appropriate number
    of iterations, so that every kernel is tested a few times. See usage in test() below.
    """

    n = registry_class.registry_size()

    if n == 0:
        atomic_print(f'{registry_class.__name__}: no kernels were registered, associated unit test will be skipped.')
        return
    
    for i in range((n+9)//10):
        yield i


def test(args):
    test_flags = [ 'rt', 'pfwr', 'pfom', 'pfsq', 'gldk', 'gddk', 'gpfk', 'grck', 'gbg', 'pyg', 'tsg', 'gtgk', 'gdqk', 'cdd2', 'sbdd', 'casm', 'chime', 'cfrb', 'zomb', 'dd', 'varmap', 'net', 'serv', 'sifter', 'sim', 'amax', 'snrmap', 'chord', 'sb', 'aout', 'util', 'dtl1', 'dtk1', 'dtl2' ]
    run_all_tests = not any(getattr(args,x) for x in test_flags)

    seed = draw_random_seed() if args.randomize_seed else args.seed
    seed_rngs(seed)
    atomic_print(f'RNG seed {seed} (replay with: --seed {seed}, the same test flags, and the'
                 f' same iteration count)')

    if run_all_tests or args.net or args.serv:
        # Said out loud rather than left to be rediscovered, and split into what replays and
        # what does not, because "not reproducible" is too blunt to act on -- a --net failure
        # IS worth rerunning at the same seed, since the config and the frame data come back.
        #
        # What replays: the config and every drawn parameter (python's global RandomState,
        # stdlib random, and ksgpu::default_rng() are all pinned on the main thread), and
        # --net's frame data -- randomize(normalize=False, gaussian=False) at
        # test_network.py:501,766 runs on the main thread and takes AssembledFrame::randomize's
        # seeded mt19937 branch, not avx2_simulate_4bit_noise().
        #
        # What does not, in rough order of how much it matters:
        #   - The SCRIPT --net issues. _maybe_issue_write() reads live rb_start/rb_processed/
        #     rb_streamed and can return without drawing, so how many values the seeded python
        #     RNG is asked for depends on server timing, and the stream diverges from turn one.
        #     Pre-drawing the script would fix it.
        #   - --serv's frame data, from FakeXEngine's two randomizer threads
        #     (test_server.py:481). ksgpu::seed_default_rng() reseeds only the CALLING thread,
        #     so a thread spawned later self-seeds from std::random_device.
        #   - The short-read pattern in Socket::_misbehave_maxbytes() (network_utils.cpp:609),
        #     drawn on the reader thread, same reason.
        atomic_print('NOTE: --net and --serv replay only PARTLY from the seed. The config, all'
                     ' drawn parameters, and --net\'s frame data do replay; the sequence of'
                     ' operations --net issues does not (it depends on live server state), nor'
                     ' does anything drawn on a spawned thread (--serv\'s frame data, the'
                     ' short-read pattern). Every other test replays in full.')

    ksgpu.set_cuda_device(args.gpu)

    t_start = time.time()

    for i in itertools.count():
        if args.time is not None:
            atomic_print(f'\nIteration {i+1} ({time.time()-t_start:.0f} of {args.time:g} s)'
                         f'\n\n')
        else:
            atomic_print(f'\nIteration {i+1}/{args.niter}\n\n')
        
        if run_all_tests or args.dtl1:
            from .detrending.lps1d import tests as lps1d_tests
            lps1d_tests.run_all()

        if run_all_tests or args.dtk1:
            from .detrending.kf1d import tests as kf1d_tests
            kf1d_tests.run_all(iteration=i)

        if run_all_tests or args.dtl2:
            from .detrending.lps2d import tests as lps2d_tests
            lps2d_tests.run_all(iteration=i)

        if run_all_tests or args.rt:
            kernels.ReferenceLagbuf.test_random()
            kernels.ReferenceTree.test_basics()
            kernels.ReferenceTree.test_subbands()
        
        if run_all_tests or args.pfwr:
            for _ in rrange(kernels.PfWeightReaderMicrokernel):
                kernels.PfWeightReaderMicrokernel.test_random()
        
        if run_all_tests or args.pfom:
            for _ in rrange(kernels.PfOutputMicrokernel):
                kernels.PfOutputMicrokernel.test_random()
        
        if run_all_tests or args.pfsq:
            # test_vs_peak_finder() is the only link between the peak-finding kernels and
            # the squaring kernels, which --gpfk and GpuPfSquare.test_random() each cover only
            # one side of. What it uniquely protects is the STREAMING comparison -- chunk
            # boundaries, tpad history, batch ordering, and (dpf, m) row order. (The
            # peak-finder's h_p coefficients are also reached from the other side by
            # PfVarianceConvolver.test_kernels_match_reference(), one impulse at a time.)
            kernels.ReferencePfSquare.test_vs_peak_finder()
            kernels.GpuPfSquare.test_random()
        
        if run_all_tests or args.gldk:
            kernels.GpuLaggedDownsamplingKernel.test_random()
        
        if run_all_tests or args.gddk:
            for _ in rrange(kernels.GpuDedispersionKernel):
                kernels.GpuDedispersionKernel.test_random()
        
        if run_all_tests or args.gpfk:
            for _ in rrange(kernels.GpuPeakFindingKernel):
                kernels.GpuPeakFindingKernel.test_random()
            tests.test_gpu_pf_kernel_bindings()
        
        if run_all_tests or args.grck:
            kernels.GpuRingbufCopyKernel.test_random()

        if run_all_tests or args.gbg:
            kernels.GpuBowtieGrouper.test_random()

        if run_all_tests or args.pyg:
            # The grouper framework: python groupers, choosing a grouper, and its config block
            # (cheap and CPU-only, so ten draws an iteration).
            tests.test_python_grouper(i)
            tests.test_grouper_selection()
            for j in range(10):
                tests.test_grouper_config()

        if run_all_tests or args.tsg:
            tests.test_two_stage_grouper(i)
        
        if run_all_tests or args.gtgk:
            kernels.GpuTreeGriddingKernel.test_random()
        
        if run_all_tests or args.gdqk:
            kernels.GpuDequantizationKernel.test_random()

        if run_all_tests or args.sim:
            utils.test_avx2_simulate_4bit_noise()
            tests.test_pulse_injection()
            tests.test_pulse_invariants()

        if run_all_tests or args.cdd2:
            for _ in rrange(kernels.CoalescedDdKernel2):
                kernels.CoalescedDdKernel2.test_random()

        if run_all_tests or args.sbdd:
            for _ in rrange(kernels.GpuSbDedispersionKernel):
                kernels.GpuSbDedispersionKernel.test_random()
        
        if run_all_tests or args.casm:
            atomic_print("\n")
            if i == 0:
                # This test is slower than the others, but I don't think we need it more than once.
                casm.CasmReferenceBeamformer.test_interpolative_beamforming()
            
            casm.CasmBeamformer.test_microkernels()
            casm.CasmReferenceBeamformer.test_cuda_python_equivalence(linkage='pybind11')
            
        if run_all_tests or args.chime:
            # test_chime_frb_beamform()'s CPU reference is a brute-force 512-point DFT per
            # (time, freq, pol, ew), which is ~1.7 s on an average draw and the most
            # expensive thing under --chime by a wide margin. Every tenth iteration keeps it
            # randomized (its shape is drawn) without paying for it every time.
            if (i % 10) == 0:
                chime.test_chime_frb_beamform()
            chime.test_chime_frb_upchan()

        if run_all_tests or args.cfrb:
            chimefrb_tests.test_assembled_chunk(i)
            chimefrb_acr_tests.test_assembled_chunk_reader(i)
            chimefrb_acq_tests.test_acquisition(i)
            chimefrb_cdq_tests.test_chime_dequantization_kernel(i)
            chimefrb_rm_tests.test_rfi_mask(i)
            chimefrb_mf_tests.test_bonsai_mask_filling_kernel(i)
            chimefrb_bmf_tests.test_bonsai_mask_filler(i)
            chimefrb_wi_tests.test_wi_downsampling_kernel(i)
            chimefrb_wi_tests.test_wi_downsampling_kernel_masked(i)
            chimefrb_wrms_tests.test_wrms_kernel(i)
            chimefrb_wrms_tests.test_wrms_kernel_masked(i)
            chimefrb_ic_tests.test_intensity_clipper(i)
            chimefrb_sd_tests.test_std_dev_clipper(i)
            chimefrb_nb_tests.test_reference_nested_box_clipper(i)
            chimefrb_nb_tests.test_gpu_nested_box_clipper(i)
            chimefrb_nb_tests.test_insert_transforms(i)
            chimefrb_bcm_tests.test_badchannel_mask(i)
            chimefrb_spd_tests.test_spline_detrender(i)
            chimefrb_pd_tests.test_polynomial_detrender(i)
            chimefrb_jd_tests.test_reference_joint_detrender(i)
            chimefrb_jd_tests.test_gpu_joint_detrender(i)
            chimefrb_jd_tests.test_joint_detrender_kernels(i)
            chimefrb_jd_tests.test_weighted_joint_fits(i)
            chimefrb_jd_tests.test_joint_detrender_large(i)
            chimefrb_jd_tests.test_joint_chain(i)
            chimefrb_mfjd_tests.test_mask_filling_chain(i)
            chimefrb_mfjd_tests.test_mask_filling_recipe(i)
            chimefrb_mfjd_tests.test_mask_filling_kernels(i)
            chimefrb_mfjd_tests.test_mask_filling_large(i)
            chimefrb_mfjd_tests.test_mask_filling_properties(i)
            chimefrb_ctx_tests.test_pipeline_context(i)
            chimefrb_pipe_tests.test_pipeline(i)
            chimefrb_rme_tests.test_rfi_mask_extractor(i)
            chimefrb_geom_tests.test_transform_geometry(i)
            chimefrb_cpd_tests.test_chime_pre_dedisperser(i)
            chimefrb_cpd_tests.test_reproduce_rfimask(i)
            chimefrb_cdk_tests.test_chime_dedisperser_kernels(i)
            chimefrb_cve_tests.test_chime_variance_estimator(i)
            chimefrb_ctm_tests.test_chime_transfer_matrix(i)
            chimefrb_cdd_tests.test_chime_dedisperser_random(i)
            chimefrb_cdd_tests.test_normalized_mean_square(i)
            chimefrb_cta_tests.test_chime_tree_adapter(i)
            chimefrb_crw_tests.test_chime_running_weights(i)
            chimefrb_cod_tests.test_chime_offline_dedisperser(i)
            chimefrb_cmp_tests.test_compare_runs(i)
            chimefrb_show_tests.test_show_run(i)

        if run_all_tests or args.zomb:
            loose_ends.test_avx2_m64_outbuf()
            loose_ends.test_cpu_downsampler()
            loose_ends.test_gpu_downsample()
            loose_ends.test_gpu_transpose()
            loose_ends.test_gpu_reduce2()
            
        if run_all_tests or args.dd:
            if i == 0:
                # Catches errors in DedispersionConfig::make_random() or validate().
                tests.test_primary_tree_chains()

            # BOTH OF THESE ARE RANDOMIZED, so they run every iteration rather than once:
            # pinned to i == 0, a 1000-iteration overnight run saw exactly the same draws as
            # a 5-iteration smoke test. Ten configs an iteration reaches 500 by '-n 50' and
            # keeps going.
            #
            # The loop is really two checks. make_random() re-derives validate()'s rules in
            # three places, so "make_random() never emits a config validate() rejects" is
            # the one with content; config.test() adds the frequency_to_index round trip on
            # top of it. gpu_valid alternates because the True path has a key chain to get
            # right (DedispersionConfig.cpp) and the False path is the only one this loop
            # ever exercised.
            tests.test_random_args_flags()
            for j in range(10):
                c = DedispersionConfig.make_random(max_toplevel_rank=8, max_early_triggers=4,
                                                   gpu_valid=bool(j % 2))
                c.test()

            for _ in rrange(kernels.CoalescedDdKernel2):
                GpuDedisperser.test_random()
        
        if run_all_tests or args.varmap:
            # run_tests() owns the cadences -- which group runs once per invocation, which
            # every iteration, which every tenth. That is a property of the tests, so it
            # lives with them rather than here.
            from .varmap import tests as varmap_tests
            varmap_tests.run_tests(i)

        if run_all_tests or args.amax:
            tests.test_decode_argmax()

        if run_all_tests or args.snrmap:
            # The offline tools and their files: snrmap files, the offline grouper and
            # dedisperser, and event files.
            tests.test_snrmap_file(i)
            tests.test_offline_grouper(i)
            tests.test_offline_dedisperser(i)
            tests.test_event_file()

        if run_all_tests or args.chord:
            tests.test_chord_incoherent_file(i)

        if run_all_tests or args.sb:
            # Each of these has a deterministic half that says the same thing every time --
            # the exhaustive pf_rank <= 3 sweep, and the shipped-config re-parses -- and a
            # randomized half. Run the deterministic halves once and the randomized halves
            # every iteration; see each test's docstring.
            tests.test_frequency_subbands_parity(sweep_low_ranks=(i == 0))
            tests.test_subband_property(shipped=(i == 0))

        if run_all_tests or args.aout:
            # NOT deterministic: it is a concurrency test, and one call samples one thread
            # schedule. It draws its own thread counts, line counts and line length, and
            # costs 5-20 ms, so it runs every iteration.
            tests.test_atomic_out()

        if run_all_tests or args.util:
            # Integer/bit helpers: one call exhausts the interesting inputs, so once
            # is enough (see notes/unit_tests.md, "exhaust the parameter space").
            if i == 0:
                utils.test_utils()

        if run_all_tests or args.net:
            # Every one of its seven tests draws nfreq, time_samples_per_chunk, the beam
            # ids and the consumer count, so a multi-iteration run covers more than a single
            # one; it is host memory only and costs ~50 ms.
            tests.test_assembled_frame_allocator()
            # test_slow_subscriber() DOES draw its parameters (NetworkTester), so pinning it
            # to i == 0 meant a 1000-iteration run tested one draw. It is ~1 s, which is
            # most of a --net iteration, so every tenth rather than every one.
            if (i % 10) == 0:
                tests.test_slow_subscriber()
            tests.test_assembled_frame_asdf()
            tests.test_network()

        if run_all_tests or args.serv:
            tests.test_server()
            tests.test_grouper_handshake()

        if run_all_tests or args.sifter:
            tests.test_sifter_client(i)

        # AT THE BOTTOM OF THE LOOP, so that '-t' always runs at least one FULL iteration.
        # Two things follow, and both are deliberate: 'test -t 1' is a smoke test rather than
        # a no-op, and the elapsed time overshoots the budget by up to one iteration -- which
        # for a slow flag combination can be a lot, so -t bounds the START of the last
        # iteration, not the end of the run.
        if args.time is not None:
            if (time.time() - t_start) >= args.time:
                break
        elif (i + 1) >= args.niter:
            break

    if args.time is not None:
        # A -t run cannot be replayed with -t: the iteration count it reached depends on how
        # fast this machine is. Print the count, so that the seed printed above is actually
        # usable.
        atomic_print(f'\nRan {i+1} iterations in {time.time()-t_start:.1f} s.'
                     f' Replay with: --seed {seed} -n {i+1}\n')


######################################   dev test_simpulse command  #####################################


def parse_test_simpulse(subparsers):
    help_text = "Run simpulse tests (pulse-upsampling self-consistency) and write example plots to cwd"
    parser = subparsers.add_parser("test_simpulse", help=help_text, description=help_text)
    parser.set_defaults(func=test_simpulse)
    parser.add_argument('-n', '--niter', type=int, default=100, help="Number of upsampling-test iterations (default 100)")


def test_simpulse(args):
    # Import lazily so matplotlib (needed by plot_pulses) is only required for this command.
    from .simpulse import test_pulse_upsampling, plot_pulses
    test_pulse_upsampling.run_tests(args.niter)
    plot_pulses.make_plots()


####################################   varmap subcommands  ##########################################


def parse_varmap(subparsers):
    """The 'varmap' group: the analytic variance map against two independent computations.

    Both subcommands take a config, compute the analytic map from it (pirate_frb.varmap's
    VarianceMap), and compare it with a computation through the real dedisperser: 'bf' channel
    by channel against the brute-force sweep, 'mc' against the variance of simulated noise.
    Neither reads or writes a file. They are how the fast map is checked on real configs,
    which the unit tests (small random configs) do not reach.
    """
    help_text = "Check the analytic variance map against brute force or Monte Carlo (see varmap --help)"
    sub = _add_group(subparsers, "varmap", help_text)
    parse_varmap_bf(sub)
    parse_varmap_mc(sub)


# Config fields the varmap tools override, because the GPU sweep and the Monte Carlo require
# them (see varmap.brute_force._SweepGeometry and _GpuPipeline). All but the last are safe
# because none can change A: the analytic map never reads a beam count or a ring-buffer
# placement. 'dtype' is the exception: no sweep or Monte-Carlo path implements float16, on
# either device, so this is a conversion rather than a choice -- and it is announced in the log
# like the rest.
#
# The peak-finder's Dcore is not among them, and could not be: it is a property of a
# peak-finding kernel, not of the config. Neither tool sees it -- both end in a PfSquare,
# which evaluates every time sample.
def _varmap_override_config(config):
    import numpy as np

    overrides = []

    def _set(obj, field, want, label):
        got = getattr(obj, field)
        if int(got) != int(want):
            setattr(obj, field, want)
            overrides.append(f'{label}: {int(got)} -> {int(want)}')

    # One beam. The beam axis is a pure spectator, and measurement showed that batching beams
    # does not speed up a full sweep.
    _set(config, 'beams_per_gpu', 1, 'beams_per_gpu')
    _set(config, 'beams_per_batch', 1, 'beams_per_batch')
    _set(config, 'num_active_batches', 1, 'num_active_batches')

    # A pure-GPU MegaRingbuf, which the GPU pipeline requires. A ring-buffer PLACEMENT
    # decision, so it cannot change A.
    _set(config, 'max_gpu_clag', 10000, 'max_gpu_clag')

    # GpuSbDedispersionKernel is float32-only, and ReferenceDedispersionKernel "uses float32,
    # regardless of what dtype is specified". config.dtype also drives the stage-1 kernel and
    # the MegaRingbuf layout, so a float16 config would produce a ring buffer the float32-only
    # stage-2 kernel cannot read.
    if np.dtype(config.dtype) != np.float32:
        overrides.append(f'dtype: {np.dtype(config.dtype)} -> float32'
                         ' (no sweep or Monte-Carlo path implements float16)')
        config.dtype = np.float32

    return overrides


########################################   varmap bf command  #######################################


def parse_varmap_bf(subparsers):
    help_text = ("Compare the analytic variance map with the brute-force sweep, channel by"
                 " channel, at both granularities")
    parser = subparsers.add_parser("bf", help=help_text, description=help_text)
    parser.set_defaults(func=varmap_bf)
    parser.add_argument('config_file', help="Path to dedispersion YAML config file")
    parser.add_argument('--channels', default=None, metavar='SPEC',
                        help="Sweep only these input channels, as a comma-separated list of"
                             " indices or LO:HI[:STEP] slices, e.g. 0:28160:100 for every"
                             " hundredth channel (default: all). On one GPU the sweep costs"
                             " about 8 seconds per channel at chord_sb2_et.yml and 2 at"
                             " chime_sb2_et.yml.")
    parser.add_argument('--cpu', action='store_true',
                        help="Use the CPU sweep (ReferenceDedisperser) instead of the GPU one."
                             " Much slower; for a config the GPU pipeline refuses.")
    parser.add_argument('-g', '--gpu', type=int, default=0,
                        help="GPU to use (default 0). Needed with --cpu too: DedispersionPlan"
                             " allocates through cudaHostAlloc.")


def _parse_channel_spec(spec, nfreq):
    """A 'varmap bf --channels' argument as a sorted list of input channel indices.

    Accepts a comma-separated mix of bare indices and LO:HI[:STEP] slices."""

    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if ':' in part:
            f = part.split(':')
            if len(f) > 3:
                raise RuntimeError(f"varmap bf: --channels: '{part}' has too many colons")
            lo = int(f[0]) if f[0] else 0
            hi = int(f[1]) if (len(f) > 1 and f[1]) else nfreq
            step = int(f[2]) if (len(f) > 2 and f[2]) else 1
            out.extend(range(lo, hi, step))
        else:
            out.append(int(part))
    if not out:
        raise RuntimeError(f"varmap bf: --channels={spec!r} selects no channels")
    return sorted(set(out))


def _column_errors(got, ref):
    """(on-support error, off-support value) of one column against the sweep's 'ref'.

    The same measures as varmap/tests.py's test_varmap_vs_sweep(), applied per column. On the
    sweep's support the error is |got - ref| / max(|ref|, 1e-2 * max|ref|): relative on the
    entries that carry the column, and absolute in units of its max below that, since a
    float32 sweep does not resolve an entry at 1e-7 of the max to any relative precision. Off
    the support (ref exactly zero) the map must be exactly zero too; the value reported is
    max|got| there, relative to max|ref| when the column is not all zero.
    """
    import numpy as np

    nz = (ref != 0.0)
    scale = float(np.abs(ref).max())
    e = 0.0
    if np.any(nz):
        e = float((np.abs(got[nz] - ref[nz]) / np.maximum(np.abs(ref[nz]), 1.0e-2 * scale)).max())
    e0 = float(np.abs(got[~nz]).max()) if np.any(~nz) else 0.0
    return e, (e0 / scale if (scale > 0.0) else e0)


def varmap_bf(args):
    """Compare VarianceMap with the brute-force sweep, one input channel at a time.

    Each swept channel gives one column of every tree's map. It is compared with the fine
    VarianceMap's column(), and, max-reduced to the weights array's granularity with
    coarse_grain_vector(), with the coarse VarianceMap's column(); then discarded, so memory is
    a few columns whatever the config's size. Reports the worst error per tree and
    granularity, and exits nonzero if any is over the unit test's bars (1e-5 on support,
    exactly zero off it).
    """

    import numpy as np
    from .utils import integer_log2
    from .varmap.VarianceMap import VarianceMap, coarse_grain_vector
    from .varmap.brute_force import _SweepGeometry, _CpuSweep, _GpuSweep

    config = DedispersionConfig.from_yaml(args.config_file)
    overrides = _varmap_override_config(config)
    for o in overrides:
        atomic_print(f"varmap bf: overriding {o}")
    config.validate()

    nfreq = int(config.get_total_nfreq())
    channels = (_parse_channel_spec(args.channels, nfreq) if (args.channels is not None)
                else list(range(nfreq)))

    # Before constructing the plan, not just before the GPU sweep: DedispersionPlan allocates
    # through cudaHostAlloc, so even the CPU path needs a cuda device selected.
    ksgpu.set_cuda_device(args.gpu)

    t0 = time.time()
    fine = VarianceMap(config, coarse=False)
    coarse = VarianceMap(config, coarse=True)
    trees = fine.plan.trees
    ntrees = fine.ntrees
    Ls = [integer_log2(int(t.primary_tree.wt_dm_downsampling)) for t in trees]
    atomic_print(f"varmap bf: built the fine and coarse maps in {time.time() - t0:.1f} s;"
                 f" sweeping {len(channels)} of {nfreq} channels"
                 f" ({'cpu' if args.cpu else 'gpu'}), {ntrees} tree(s)")

    geom = _SweepGeometry(config)
    sweep = _CpuSweep(geom) if args.cpu else _GpuSweep(geom)

    # worst[gran][itree] = [error, channel, off-support value, channel]
    worst = {g: [[0.0, None, 0.0, None] for _ in range(ntrees)] for g in ('fine', 'coarse')}
    t_cmp = 0.0
    for (ifreq, cols) in sweep.columns(channels=channels, progress=True):
        t1 = time.time()
        ff, cc = fine.column(ifreq), coarse.column(ifreq)
        for itree in range(ntrees):
            col = cols[itree]
            cg = coarse_grain_vector(trees[itree], col, Ls[itree])
            for (gran, got, ref) in [('fine', ff[itree].reshape(-1), col),
                                     ('coarse', cc[itree].reshape(-1), cg)]:
                e, e0 = _column_errors(got, ref)
                w = worst[gran][itree]
                if (w[1] is None) or (e > w[0]):
                    w[0], w[1] = e, ifreq
                if (w[3] is None) or (e0 > w[2]):
                    w[2], w[3] = e0, ifreq
        t_cmp += time.time() - t1

    atomic_print(f"varmap bf: swept {len(channels)} channel(s) in {sweep.seconds:.1f} s,"
                 f" compared in {t_cmp:.1f} s. Per tree, the worst floored-relative error"
                 " (bar 1e-5) and the worst value off the sweep's support (must be 0):")
    bad = []
    for itree in range(ntrees):
        t = trees[itree]
        tag = f"tree {itree} (gamma={int(t.primary_tree_index)}, e={int(t.early_trigger_level)})"
        for gran in ('fine', 'coarse'):
            e, fe, e0, fe0 = worst[gran][itree]
            atomic_print(f"  {tag:<22} {gran:<6}  error {e:.3g} (channel {fe}),  off-support"
                         + (f" {e0:.3g} (channel {fe0})" if (e0 != 0.0) else " 0"))
            if (e >= 1.0e-5) or (e0 != 0.0):
                bad.append(f"{tag} {gran}")

    if bad:
        atomic_print(f"varmap bf: FAILED: over the bar in {', '.join(bad)}")
        raise SystemExit(1)
    atomic_print("varmap bf: pass")


########################################   varmap mc command  #######################################


def parse_varmap_mc(subparsers):
    help_text = "Compare the analytic variance map with Monte-Carlo simulations of noise"
    parser = subparsers.add_parser("mc", help=help_text, description=help_text)
    parser.set_defaults(func=varmap_mc)
    parser.add_argument('config_file', help="Path to dedispersion YAML config file")
    parser.add_argument('-v', '--freq-variances', default=None, metavar='PATH',
                        help="Length-nfreq input-channel variances, nonnegative: a .npy file,"
                             " or a text file of whitespace-separated floats. Default all ones."
                             " NOTE the result is a statement about THIS v.")
    parser.add_argument('-n', '--nchunks', type=int, default=None, metavar='N',
                        help="Stop after N chunks (default: run until Ctrl-C)")
    parser.add_argument('--report-every', type=int, default=1, metavar='N',
                        help="Print the summary every N chunks (default 1)")
    parser.add_argument('--cpu', action='store_true',
                        help="Use ReferenceDedisperser instead of the GPU pipeline. Orders of"
                             " magnitude slower; the path for a config the GPU pipeline"
                             " refuses (stage-2 dd_rank < 3, or a missing sbdd kernel).")
    parser.add_argument('-s', '--sophistication', type=int, default=1, metavar='N',
                        help="ReferenceDedisperser sophistication (0, 1 or 2; default 1)."
                             " --cpu only.")
    parser.add_argument('-g', '--gpu', type=int, default=0,
                        help="GPU to use (default 0). Needed on BOTH paths: DedispersionPlan"
                             " allocates through cudaHostAlloc.")


def _read_freq_variances(path, nfreq):
    """A '-v' argument as a length-nfreq float64 array. .npy, else whitespace-separated text."""

    import numpy as np

    if path.endswith('.npy'):
        v = np.load(path)
    else:
        v = np.loadtxt(path)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size != nfreq:
        raise RuntimeError(f"varmap mc: {path}: got {v.size} variances, config has"
                           f" nfreq={nfreq}")
    return v


def varmap_mc(args):
    """Monte-Carlo check of the analytic variance map. See pirate_frb/varmap/mc.py."""

    import numpy as np

    if args.sophistication != 1 and not args.cpu:
        raise RuntimeError("varmap mc: -s/--sophistication applies to ReferenceDedisperser,"
                           " so it is meaningful only with --cpu.")

    config = DedispersionConfig.from_yaml(args.config_file)
    nfreq = int(config.get_total_nfreq())
    v = (np.ones(nfreq) if (args.freq_variances is None)
         else _read_freq_variances(args.freq_variances, nfreq))

    overrides = _varmap_override_config(config)
    config.validate()

    atomic_print(f"varmap mc: {args.config_file}")
    atomic_print(f"  freq_variances: {'all ones (pass -v to override)' if args.freq_variances is None else args.freq_variances}")
    for o in overrides:
        atomic_print(f"  overriding {o}")
    if any(o.startswith('dtype:') for o in overrides):
        atomic_print("  NOTE: stage-1 dedispersion therefore runs in float32, where production"
                     " would use\n        float16. Stages 2 and 3 are float32 either way, so"
                     " that is the only\n        arithmetic that differs from production.")
    atomic_print("  eps = MC/prediction - 1;  eps > 0 means the prediction UNDERESTIMATES")

    # Before the plan is built, and needed even for --cpu: DedispersionPlan allocates through
    # cudaHostAlloc.
    ksgpu.set_cuda_device(args.gpu)

    from .varmap.mc import run_mc
    run_mc(config, v, device=('cpu' if args.cpu else 'gpu'), nchunks=args.nchunks,
           report_every=args.report_every, sophistication=args.sophistication)


#########################################   time command  ##########################################


def parse_time(subparsers):
    help_text = "Run timings (use flags to select specific timings)"
    parser = subparsers.add_parser("time", help=help_text, description=help_text)
    parser.set_defaults(func=time_command)
    parser.add_argument('-g', '--gpu', type=int, default=0, help="GPU to use for timing (default 0)")
    parser.add_argument('-t', '--nthreads', type=int, default=0, help="number of CPU threads (for time_cpu_downsample and time_avx2_simulate_4bit_noise)")
    parser.add_argument('--ncu', action='store_true', help="Just run a single kernel (intended for profiling with nvidia 'ncu')")
    parser.add_argument('--gldk', action='store_true', help='Runs GpuLaggedDownsamplingKernel.time_selected()')
    parser.add_argument('--gddk', action='store_true', help='Runs GpuDedispersionKernel.time_selected()')
    parser.add_argument('--casm', action='store_true', help='Runs CasmBeamformer.run_timings()')
    parser.add_argument('--chime', action='store_true', help='Runs time_chime_frb_{beamform,upchan}()')
    parser.add_argument('--zomb', action='store_true', help='Runs "zombie" timings (code that I wrote during protoyping that may never get used)')
    parser.add_argument('--cdd2', action='store_true', help='Runs CoalescedDdKernel2.time_selected()')
    parser.add_argument('--gdqk', action='store_true', help='Runs GpuDequantizationKernel.time_selected()')
    parser.add_argument('--gtgk', action='store_true', help='Runs GpuTreeGriddingKernel.time_selected()')
    parser.add_argument('--gbg', action='store_true', help='Runs GpuBowtieGrouper.time_selected() (the bowtie grouper on a CHORD config, for several kinds of input)')
    parser.add_argument('--sim', action='store_true', help='Runs avx2_simulate_4bit_noise() timing')
    parser.add_argument('--dtl1', action='store_true', help='Runs GpuDetrenderLps1d.time_selected() (1-d local-polynomial detrender kernel)')
    parser.add_argument('--dtl2', action='store_true', help='Runs GpuDetrenderLps2d.time_selected() (2-d spline detrender kernel)')
    parser.add_argument('--cfrb', action='store_true', help='Runs time_selected() for the chimefrb port\'s kernels (GpuWiDownsamplingKernel, GpuWrmsKernel, GpuIntensityClipper, GpuStdDevClipper, GpuNestedBoxClipper, GpuBadChannelMask, GpuSplineDetrender, GpuPolynomialDetrender, ChimeDequantizationKernel, BonsaiMaskFillingKernel, GpuJointDetrender, MaskFillingJointDetrender)')

def time_command(args):
    timing_flags = [ 'gldk', 'gddk', 'casm', 'chime', 'cfrb', 'zomb', 'cdd2', 'gdqk', 'gtgk', 'gbg', 'sim', 'dtl1', 'dtl2' ]
    run_all_timings = not any(getattr(args,x) for x in timing_flags)

    if args.ncu:
        nflags = sum((1 if getattr(args,x) else 0) for x in timing_flags)
        if nflags != 1:
            raise RuntimeError(f'If --ncu is specified, then precisely one of {timing_flags} must be specified')
        if not args.casm:
            raise RuntimeError(f'Currently, the --ncu flag is only supported with --casm (FIXME)')
        
    ksgpu.set_cuda_device(args.gpu)
    nthreads = args.nthreads if (args.nthreads > 0) else os.cpu_count()

    if run_all_timings or args.gldk:
        kernels.GpuLaggedDownsamplingKernel.time_selected()
    if run_all_timings or args.gddk:
        kernels.GpuDedispersionKernel.time_selected()
    if run_all_timings or args.casm:
        casm.CasmBeamformer.run_timings(args.ncu)
    if run_all_timings or args.chime:
        chime.time_chime_frb_beamform()
        chime.time_chime_frb_upchan()
    if run_all_timings or args.zomb:
        loose_ends.time_cpu_downsample(nthreads)
        loose_ends.time_gpu_downsample()
        loose_ends.time_gpu_transpose()
    if run_all_timings or args.cdd2:
        kernels.CoalescedDdKernel2.time_selected()
    if run_all_timings or args.gdqk:
        kernels.GpuDequantizationKernel.time_selected()
    if run_all_timings or args.gtgk:
        kernels.GpuTreeGriddingKernel.time_selected()
    if run_all_timings or args.gbg:
        kernels.GpuBowtieGrouper.time_selected()
    if run_all_timings or args.cfrb:
        chimefrb_wi_tests.GpuWiDownsamplingKernel.time_selected()
        chimefrb_wrms_tests.GpuWrmsKernel.time_selected()
        chimefrb_ic_tests.GpuIntensityClipper.time_selected()
        chimefrb_sd_tests.GpuStdDevClipper.time_selected()
        chimefrb_nb_tests.GpuNestedBoxClipper.time_selected()
        chimefrb_bcm_tests.GpuBadChannelMask.time_selected()
        chimefrb_spd_tests.GpuSplineDetrender.time_selected()
        chimefrb_pd_tests.GpuPolynomialDetrender.time_selected()
        chimefrb_cdq_tests.ChimeDequantizationKernel.time_selected()
        chimefrb_mf_tests.BonsaiMaskFillingKernel.time_selected()
        from .chimefrb import GpuJointDetrender, MaskFillingJointDetrender
        GpuJointDetrender.time_selected()
        MaskFillingJointDetrender.time_selected()
    if run_all_timings or args.dtl1:
        kernels.GpuDetrenderLps1d.time_selected()
    if run_all_timings or args.dtl2:
        kernels.GpuDetrenderLps2d.time_selected()
    if run_all_timings or args.sim:
        utils.time_avx2_simulate_4bit_noise(nthreads)


#####################################   show hardware command  #####################################


def parse_show_hardware(subparsers):
    help_text = "Show hardware information, including cpu affinity"
    parser = subparsers.add_parser("hardware", help=help_text, description=help_text)
    parser.set_defaults(func=show_hardware)
    
def show_hardware(args):
    h = Hardware()
    h.show()


######################################   show kernels command  #####################################


def parse_show_kernels(subparsers):
    help_text = "Show registered cuda kernels (use flags to select specific registries)"
    parser = subparsers.add_parser("kernels", help=help_text, description=help_text)
    parser.set_defaults(func=show_kernels)
    parser.add_argument('--pfom', action='store_true', help='Show PfOutputMicrokernel registry')
    parser.add_argument('--pfwr', action='store_true', help='Show PfWeightReaderMicrokernel registry')
    parser.add_argument('--gddk', action='store_true', help='Show GpuDedispersionKernel registry')
    parser.add_argument('--gpfk', action='store_true', help='Show GpuPeakFindingKernel registry')
    parser.add_argument('--cdd2', action='store_true', help='Show CoalescedDdKernel2 registry')
    parser.add_argument('--sbdd', action='store_true', help='Show GpuSbDedispersionKernel registry')
    
def show_kernels(args):
    show_flags = [ 'pfom', 'pfwr', 'gddk', 'gpfk', 'cdd2', 'sbdd' ]
    show_all = not any(getattr(args, x) for x in show_flags)
    first = True

    if show_all or args.cdd2:
        if not first:
            atomic_print("\n")
        first = False
        n = kernels.CoalescedDdKernel2.registry_size()
        atomic_print(f"CoalescedDdKernel2 registry ({n} entries):")
        kernels.CoalescedDdKernel2.show_registry()

    if show_all or args.sbdd:
        if not first:
            atomic_print("\n")
        first = False
        n = kernels.GpuSbDedispersionKernel.registry_size()
        atomic_print(f"GpuSbDedispersionKernel registry ({n} entries):")
        kernels.GpuSbDedispersionKernel.show_registry()

    if show_all or args.pfom:
        if not first:
            atomic_print("\n")
        first = False
        n = kernels.PfOutputMicrokernel.registry_size()
        atomic_print(f"PfOutput microkernel registry ({n} entries):")
        kernels.PfOutputMicrokernel.show_registry()

    if show_all or args.pfwr:
        if not first:
            atomic_print("\n")
        first = False
        n = kernels.PfWeightReaderMicrokernel.registry_size()
        atomic_print(f"PfWeightReader microkernel registry ({n} entries):")
        kernels.PfWeightReaderMicrokernel.show_registry()

    if show_all or args.gddk:
        if not first:
            atomic_print("\n")
        first = False
        n = kernels.GpuDedispersionKernel.registry_size()
        atomic_print(f"Dedispersion kernel registry ({n} entries):")
        kernels.GpuDedispersionKernel.show_registry()
    
    if show_all or args.gpfk:
        if not first:
            atomic_print("\n")
        first = False
        n = kernels.GpuPeakFindingKernel.registry_size()
        atomic_print(f"Peak-finding kernel registry ({n} entries):")
        kernels.GpuPeakFindingKernel.show_registry()


######################################   dev make_subbands command  #####################################


def parse_make_subbands(subparsers):
    help_text = "A utility for maintaining makefile_helper.py"
    description = textwrap.dedent("""\
        A utility for maintaining makefile_helper.py.

        The 'threshold' argument is a "target" fractional bandwidth. For example, if threshold=0.2,
        then the make_subbands command will try to make bands whose fractional bandwidth is <= 20%.
        However, some subbands may be wider than the threshold, due to technical constraints.

        Example usage::

           # Specify frequency min, max, and threshold
           python -m pirate_frb dev make_subbands 300 1500 0.2
           python -m pirate_frb dev make_subbands 400 800 0.1 -r 4""")
    parser = subparsers.add_parser(
        "make_subbands",
        help = help_text,
        description = description,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    parser.set_defaults(func=make_subbands)

    parser.add_argument('fmin', type=float, help='Minimum frequency (MHz)')
    parser.add_argument('fmax', type=float, help='Maximum frequency (MHz)')
    parser.add_argument('threshold', type=float, help='Threshold for fmin/fmax')
    parser.add_argument('-r', '--pf-rank', type=int, default=4, help='Peak finding rank (default: 4)')


def make_subbands(args):
    atomic_print(f'Constructing FrequencySubbands(pf_rank={args.pf_rank}, fmin={args.fmin}, fmax={args.fmax}, threshold={args.threshold})')

    # These asserts detect out-of-order positional arguments.
    assert args.fmin > 99.0
    assert args.fmin < args.fmax
    assert args.threshold <= 10.0
    
    fs = core.FrequencySubbands.from_threshold(args.fmin, args.fmax, args.threshold, args.pf_rank)
    atomic_print(fs.show())


########################################   dev hwtest command  #########################################


def parse_hwtest(subparsers):
    help_text = "Run hardware test from a hwtest YAML config file (use -s to send data instead of receiving)"
    description = textwrap.dedent("""\
        Run hardware test using YAML config file (use -s to send data instead of receiving).

        Runs and times parallel synthetic loads: network IO, disk IO, PCIe transfers
        between GPU and host, GPU compute kernels, CPU compute kernels, and host and
        GPU memory bandwidth.

        Example networking-only run::

          # On cf00. The test will pause after "listening for TCP connections".
          python -m pirate_frb dev hwtest configs/hwtest/cf00_net64.yml

          # On cf05. Send to all four IP addresses on cf00.
          python -m pirate_frb dev hwtest -s configs/hwtest/cf00_net64.yml

        See configs/hwtest/*.yml for more examples.""")
    parser = subparsers.add_parser(
        "hwtest", help=help_text, description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.set_defaults(func=hwtest)
    parser.add_argument('config_file', help='Path to YAML config file')
    parser.add_argument('-t', '--time', type=float, default=20, help='Number of seconds to run test (default 20)')
    parser.add_argument('-s', '--send', action='store_true', help='Send data to test server (uses ip_addrs from config file)')


def parse_hwtest_config(filename):
    """Parse and validate a hwtest YAML config file. Returns a dict."""

    import yaml

    with open(filename) as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise RuntimeError(f"{filename}: expected YAML mapping at top level, got {type(config).__name__}")

    # Define all valid keys, grouped by type.
    bool_keys = ['dedisperse', 'h2g_bw', 'g2h_bw', 'gmem_bw', 'hmem_bw', 'write_asdf']
    int_keys = ['tcp_connections_per_ip_address', 'write_threads_per_ssd', 'downsampling_threads_per_cpu']
    list_of_str_keys = ['ip_addrs', 'ssd_dirs', 'ssd_devices']
    all_valid_keys = set(bool_keys + int_keys + list_of_str_keys)

    # These keys must always be present. The remaining keys (tcp_connections_per_ip_address,
    # write_threads_per_ssd, ssd_devices) are conditionally required -- see below.
    always_required = set(bool_keys + ['ip_addrs', 'ssd_dirs', 'downsampling_threads_per_cpu']) - {'write_asdf'}

    # Check for unknown keys.
    unknown = set(config.keys()) - all_valid_keys
    if unknown:
        raise RuntimeError(f"{filename}: unrecognized key(s): {', '.join(sorted(unknown))}")

    # Check required keys are present.
    missing = always_required - set(config.keys())
    if missing:
        raise RuntimeError(f"{filename}: missing required key(s): {', '.join(sorted(missing))}")

    # Type-check booleans.
    for key in bool_keys:
        if key in config and not isinstance(config[key], bool):
            raise RuntimeError(f"{filename}: '{key}' must be true or false, got {repr(config[key])}")

    # Type-check integers (note: in Python, bool is a subclass of int, so we must exclude it).
    for key in int_keys:
        if key in config:
            if isinstance(config[key], bool) or not isinstance(config[key], int):
                raise RuntimeError(f"{filename}: '{key}' must be an integer, got {repr(config[key])}")

    # Type-check lists of strings.
    for key in list_of_str_keys:
        if key in config:
            if not isinstance(config[key], list):
                raise RuntimeError(f"{filename}: '{key}' must be a list, got {repr(config[key])}")
            for i, elem in enumerate(config[key]):
                if not isinstance(elem, str):
                    raise RuntimeError(f"{filename}: {key}[{i}] must be a string, got {repr(elem)}")

    # Range-check integers.
    if config['downsampling_threads_per_cpu'] < 0:
        raise RuntimeError(f"{filename}: 'downsampling_threads_per_cpu' must be >= 0, got {config['downsampling_threads_per_cpu']}")
    if 'tcp_connections_per_ip_address' in config and config['tcp_connections_per_ip_address'] < 1:
        raise RuntimeError(f"{filename}: 'tcp_connections_per_ip_address' must be >= 1, got {config['tcp_connections_per_ip_address']}")
    if 'write_threads_per_ssd' in config and config['write_threads_per_ssd'] < 1:
        raise RuntimeError(f"{filename}: 'write_threads_per_ssd' must be >= 1, got {config['write_threads_per_ssd']}")

    # Conditionally required: tcp_connections_per_ip_address (when ip_addrs is non-empty).
    if len(config['ip_addrs']) > 0 and 'tcp_connections_per_ip_address' not in config:
        raise RuntimeError(f"{filename}: 'tcp_connections_per_ip_address' is required when 'ip_addrs' is non-empty")

    # Conditionally required: ssd_devices, write_threads_per_ssd, write_asdf (when ssd_dirs is non-empty).
    if len(config['ssd_dirs']) > 0:
        if 'ssd_devices' not in config:
            raise RuntimeError(f"{filename}: 'ssd_devices' is required when 'ssd_dirs' is non-empty")
        if 'write_threads_per_ssd' not in config:
            raise RuntimeError(f"{filename}: 'write_threads_per_ssd' is required when 'ssd_dirs' is non-empty")
        if 'write_asdf' not in config:
            raise RuntimeError(f"{filename}: 'write_asdf' is required when 'ssd_dirs' is non-empty")
        if len(config['ssd_devices']) != len(config['ssd_dirs']):
            raise RuntimeError(
                f"{filename}: 'ssd_devices' has length {len(config['ssd_devices'])}, "
                f"but 'ssd_dirs' has length {len(config['ssd_dirs'])} (must be equal)"
            )

    return config


def hwtest(args):
    config = parse_hwtest_config(args.config_file)

    if args.send:
        hwtest_send_from_config(config)
        return

    server = Hwtest('Node test')
    hw = server.hardware

    # Validate IP addresses (checks that each IP is associated with a known NIC).
    for ip in config['ip_addrs']:
        hw.vcpu_list_from_ip_addr(ip)

    # Validate SSD dirs (checks that each dir is a known mount point).
    for ssd_dir in config['ssd_dirs']:
        hw.vcpu_list_from_dirname(ssd_dir)

    # Validate ssd_devices: check that each ssd_dir is backed by the corresponding ssd_device.
    if len(config['ssd_dirs']) > 0:
        for i, (ssd_dir, ssd_dev) in enumerate(zip(config['ssd_dirs'], config['ssd_devices'])):
            actual_dev = hw.disk_from_dirname(ssd_dir)
            if os.path.basename(actual_dev) != os.path.basename(ssd_dev):
                raise RuntimeError(
                    f"ssd_dirs[{i}]={ssd_dir!r} is backed by device {actual_dev!r}, "
                    f"but ssd_devices[{i}]={ssd_dev!r} (mismatch)"
                )

    # Add workers to server.

    if config['hmem_bw']:
        for icpu in range(hw.num_cpus):
            for v in hw.vcpu_list_from_cpu(icpu):
                server.add_memcpy_thread(-1, -1, cpu=icpu)

    if config['gmem_bw']:
        for gpu in range(hw.num_gpus):
            server.add_memcpy_thread(gpu, gpu, use_copy_engine=False)

    if config['downsampling_threads_per_cpu'] > 0:
        for icpu in range(hw.num_cpus):
            for _ in range(config['downsampling_threads_per_cpu']):
                server.add_downsampling_thread(icpu)

    if len(config['ssd_dirs']) > 0:
        for issd, ssd_dir in enumerate(config['ssd_dirs']):
            for thread in range(config['write_threads_per_ssd']):
                server.add_ssd_writer(f'{ssd_dir}/thread{thread}', issd, write_asdf=config['write_asdf'])

    if config['h2g_bw']:
        for gpu in range(hw.num_gpus):
            server.add_memcpy_thread(-1, gpu)

    if config['g2h_bw']:
        for gpu in range(hw.num_gpus):
            server.add_memcpy_thread(gpu, -1)

    if config['dedisperse']:
        for gpu in range(hw.num_gpus):
            server.add_chime_dedisperser(gpu)

    if len(config['ip_addrs']) > 0:
        for ip_addr in config['ip_addrs']:
            server.add_tcp_receiver(ip_addr, config['tcp_connections_per_ip_address'])

    server.run(args.time)


def hwtest_send_from_config(config):
    """Send data using ip_addrs/tcp_connections_per_ip_address from a hwtest config."""

    ip_addrs = config['ip_addrs']
    if len(ip_addrs) == 0:
        raise RuntimeError("hwtest --send: 'ip_addrs' must be non-empty")

    tcp_connections_per_ip_address = config['tcp_connections_per_ip_address']

    with HwtestSender(send_bufsize=65536, use_zerocopy=True, use_mmap=False, use_hugepages=True) as sender:
        for ip_addr in ip_addrs:
            sender.add_endpoint(ip_addr, tcp_connections_per_ip_address, 0)

        sender.start()

        try:
            while not sender.wait(pirate_pybind11.constants.default_poll_cadence_ms):
                pass
        except KeyboardInterrupt:
            atomic_print("\nInterrupted, stopping...")


######################################   dev scratch command  #######################################


def parse_scratch(subparsers):
    help_text = "For debugging: run whatever code is currently in src_lib/scratch.cu"
    parser = subparsers.add_parser("scratch", help=help_text, description=help_text)
    parser.set_defaults(func=scratch)

def scratch(args):
    # The scratch() function is defined in src_lib/scratch.cu.
    pirate_pybind11.scratch()


####################################   dev revisit_512gb command  ####################################


def parse_revisit_512gb(subparsers):
    help_text = "Re-test the ~511 GiB cudaHostRegister cap (failure expected)."
    description = (
        "Re-test the ~511 GiB single-call cudaHostRegister() cap on the current "
        "CUDA / driver version. The cap is an undocumented driver limit that "
        "currently forces pirate's BumpAllocator to register memory in chunks "
        "(see comments in BumpAllocator.hpp and constants.hpp). If this command "
        "starts succeeding on some future CUDA / driver release, the chunked-"
        "register workaround could potentially be simplified or removed.\n\n"
        "Test: mmap 550 GiB (hugepages with -H, 4 KiB pages otherwise), "
        "prefault, then attempt a single cudaHostRegister() over the entire "
        "region. Cleans up either way.\n\n"
        "Requires ~600 GiB of free memory of the requested type."
    )
    parser = subparsers.add_parser(
        "revisit_512gb", help=help_text, description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.set_defaults(func=revisit_512gb)
    parser.add_argument('-H', '--hugepages', action='store_true',
                        help='Use 2 MiB hugepages (default: 4 KiB regular pages).')


def revisit_512gb(args):
    # Test parameters.
    test_gib = 550
    need_gib = 600
    test_nbytes = test_gib * (1 << 30)
    hp2m = 2 * (1 << 20)

    # Force line-buffered stdout so Python prints + the C++-helper prints
    # appear in source order when the output is piped or redirected.
    sys.stdout.reconfigure(line_buffering=True)

    # Pin process (and any child threads) to CPU 0.
    os.sched_setaffinity(0, {0})
    atomic_print('Pinned process to CPU 0.')

    h = Hardware()
    atomic_print('\nHardware:')
    for gpu in range(h.num_gpus):
        bus_id = h._pcie_bus_id_from_gpu(gpu)
        desc = h._description_from_pcie_bus_id(bus_id)
        atomic_print(f'  GPU {gpu}: pcie={bus_id}  ({desc})')

    # Check memory availability.
    atomic_print("\n")
    if args.hugepages:
        if hp2m not in h.hugepage_sizes:
            raise RuntimeError(
                "2 MiB hugepages are not configured on this system. Allocate at\n"
                f"least {need_gib} GiB ({need_gib * 1024 // 2} pages) before re-running, e.g.:\n"
                f"  sudo bash -c 'echo {need_gib * 1024 // 2} > "
                f"/sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages'\n"
                "(or set per-NUMA-node nr_hugepages files.)")
        pool = h.hugepage_pool(hp2m)
        free_gib = pool['free'] * hp2m / (1 << 30)
        if free_gib < need_gib:
            raise RuntimeError(
                f"Need >= {need_gib} GiB of 2 MiB hugepages free; only {free_gib:.1f} GiB free.\n"
                "Free up hugepages or allocate more before re-running.")
        atomic_print(f'  2 MiB hugepages free: {free_gib:.1f} GiB (test needs {need_gib} GiB)')
    else:
        # MemAvailable from /proc/meminfo (the kernel's estimate of how much
        # we can allocate without swapping). Note: this is for regular RAM;
        # hugepage-reserved memory is excluded.
        with open('/proc/meminfo') as f:
            mem_avail_kb = next(int(line.split()[1]) for line in f
                                if line.startswith('MemAvailable:'))
        avail_gib = mem_avail_kb / (1 << 20)
        if avail_gib < need_gib:
            raise RuntimeError(
                f"Need >= {need_gib} GiB MemAvailable for 4 KiB-paged test; "
                f"got {avail_gib:.1f} GiB.\nFree up memory (or reduce hugepage "
                "reservations) before re-running.")
        atomic_print(f'  MemAvailable: {avail_gib:.1f} GiB (test needs {need_gib} GiB)')

    page_label = 'hugepages' if args.hugepages else '4 KiB pages'
    atomic_print(f'\nAllocating + registering {test_gib} GiB ({page_label})...')
    success = pirate_pybind11.revisit_512gb_inner(test_nbytes, args.hugepages)

    bar = '=' * 64
    atomic_print("\n")
    atomic_print(bar)
    if success:
        atomic_print(f'cudaHostRegister({test_gib} GiB) SUCCEEDED.')
        atomic_print(f'On this CUDA / driver version, the ~511 GiB single-call cap')
        atomic_print(f'appears to have been LIFTED. Pirate\'s chunked-register workaround')
        atomic_print(f'in BumpAllocator could potentially be simplified or removed --')
        atomic_print(f'verify on multiple hardware/driver combinations before doing so.')
    else:
        atomic_print(f'cudaHostRegister({test_gib} GiB) FAILED (this is the expected outcome).')
        atomic_print(f'The ~511 GiB single-call cap is still in effect on this CUDA / driver')
        atomic_print(f'version. Pirate\'s chunked-register workaround in BumpAllocator')
        atomic_print(f'remains necessary.')
    atomic_print(bar)


################################   show xengine_metadata command  ##################################


def parse_show_xengine_metadata(subparsers):
    help_text = "Parse xengine_metadata yml file and write info to stdout"
    parser = subparsers.add_parser("xengine_metadata", help=help_text, description=help_text)
    parser.set_defaults(func=show_xengine_metadata)
    parser.add_argument('config_file', help="Path to YAML config file")
    parser.add_argument('-v', '--verbose', action='store_true', help="Include comments explaining the meaning of each field")


def show_xengine_metadata(args):
    metadata = core.XEngineMetadata.from_yaml_file(args.config_file)
    yaml_str = metadata.to_yaml_string(args.verbose)
    atomic_print(yaml_str)


###################################   show dedisperser command  ###################################


def parse_show_dedisperser(subparsers):
    help_text = "Parse a dedisperser .yml file and write info to stdout"
    parser = subparsers.add_parser("dedisperser", help=help_text, description=help_text)
    parser.set_defaults(func=show_dedisperser)
    parser.add_argument('config_file', help="Path to YAML config file")
    parser.add_argument('-v', '--verbose', action='store_true', help="Include comments explaining the meaning of each field")
    parser.add_argument('-c', '--config', action='store_true', help="Also print the DedispersionConfig, with a separator, before the plan (by default only the plan is printed, matching the dedispersion_plan_yaml sent to the grouper)")
    parser.add_argument('-t', '--time', action='store_true', help="Also print how long DedispersionPlan construction and the C++ compute_detrender_free_varcoarse() took (non-deterministic lines; off by default so the output is reproducible)")
    parser.add_argument('-z', '--zones', action='store_true', help="Include the per-clag mega_ringbuf host/gpu zone breakdown (independent of -v, which controls comments)")
    parser.add_argument('-s', '--streams', type=int, help="Override config.num_active_batches with specified value")
    parser.add_argument('-b', '--beams', type=int, help="Override config.beams_per_gpu with specified value")
    parser.add_argument('-g', '--max-gpu-clag', type=int, help="Override config.max_gpu_clag with specified value")
    parser.add_argument('--channel-map', action='store_true', help="Show channel map tree->freq (warning: produces long output!)")
    parser.add_argument('-r', '--resources', action='store_true', help="Show resource tracking (all kernels must be precompiled)")
    parser.add_argument('-R', '--fine-grained-resources', action='store_true', help="Like -r, but shows fine-grained per-kernel info")
    parser.add_argument('--test', action='store_true', help="Run GpuDedisperser.test_one() with config")


def show_dedisperser(args):
    config = DedispersionConfig.from_yaml(args.config_file)
    
    # Override config members if command-line flags were specified
    if args.streams is not None:
        config.num_active_batches = args.streams
    if args.beams is not None:
        config.beams_per_gpu = args.beams
    if args.max_gpu_clag is not None:
        config.max_gpu_clag = args.max_gpu_clag
        
    config.validate()
    config.test()   # I decided to run the unit tests here, since they're very fast!

    # Header line (verbose only, like all other comments): record the exact command line,
    # so readers of a generated yaml file know how to regenerate it. Reconstructed from
    # sys.argv[1:] with a literal 'pirate_frb' prefix (argv[0] is the __main__.py path
    # under 'python -m pirate_frb'). Deterministic, so generated files (e.g.
    # configs/example_dedispersion_plan.yml) stay reproducible.
    if args.verbose:
        cmdline = ' '.join(shlex.quote(a) for a in sys.argv[1:])
        atomic_print(f'# Created with: pirate_frb {cmdline}\n\n')

    # By default print only the DedispersionPlan, with no separator, so that the
    # output matches the dedispersion_plan_yaml that the FRB search sends to the
    # grouper (see FrbServer / frb_grouper.proto). With -c, also print the
    # DedispersionConfig (the dedispersion_config_yaml wire field) first, with a
    # human-readable separator before the plan.
    if args.config:
        config_yaml = config.to_yaml_string(args.verbose)
        if args.verbose:
            config_yaml = align_inline_comments(config_yaml)
        atomic_print(config_yaml)
        print_separator('DedispersionPlan starts here')

    t0 = time.time()
    plan = DedispersionPlan(config)
    plan_dt = time.time() - t0
    if args.time:
        atomic_print(f'# DedispersionPlan construction took {plan_dt:.3f} seconds\n\n')
        # Also time the C++ compute_detrender_free_varcoarse(). This is what the real-time
        # server pays on every weight update: GpuDedisperser::_fill_analytic_weights() calls
        # it, so the number below is the one that matters operationally. (Uses unit input
        # variances -- the running time does not depend on the values.)
        import numpy as np
        freq_variances = np.ones(int(plan.nfreq), dtype=np.float64)
        t0 = time.time()
        compute_detrender_free_varcoarse(plan, freq_variances)
        avar_dt = time.time() - t0
        atomic_print(f'# C++ compute_detrender_free_varcoarse() took {avar_dt:.3f} seconds\n\n')
    plan_yaml = plan.to_yaml_string(args.verbose, args.zones)
    if args.verbose:
        plan_yaml = indent_dedispersion_plan_comments(plan_yaml)
        plan_yaml = align_inline_comments(plan_yaml)
    atomic_print(plan_yaml)

    if args.channel_map:
        print_separator('Channel map starts here')
        channel_map = config.make_channel_map()
        
        atomic_print("\n")
        atomic_print('Channel map (tree_index -> freq_index -> frequency)')
        for i in range(len(channel_map)):
            # delay_to_frequency(i), not index_to_frequency(channel_map[i]): within a channel
            # the map's fractional part is placed in freq^(-2), not in frequency (see
            # DedispersionConfig::make_channel_map()), so the round trip would be off by
            # ~1e-5 of a channel.
            freq_index = channel_map[i]
            freq = config.delay_to_frequency(i)
            atomic_print(f'  tree_index={i}  freq_index={freq_index:.4f}  freq={freq:.2f}')

    if args.resources or args.fine_grained_resources:
        print_separator('Resource tracking starts here (assumes 4-bit raw data)')
        nin = plan.beams_per_batch * plan.nfreq * plan.nt_in
        nbits = plan.nbits

        # Add a dequantizer and h2g copies (raw_data + scales_offsets), to give
        # a more realistic accounting of cost. Matches GpuDedisperser::time().
        raw_bytes   = (nin * 4) // 8      # int4 input
        out_bytes   = (nin * nbits) // 8  # fp16/fp32 output
        scoff_bytes = nin // 64           # 4 bytes per (scale, offset) pair, one pair per 256 samples
        stream_pool = core.CudaStreamPool(plan.num_active_batches)
        dedisperser = GpuDedisperser(plan, stream_pool, cuda_device_id=0, num_consumers=1)
        rt = dedisperser.resource_tracker.clone()
        rt.add_kernel('dequantizer',        raw_bytes + scoff_bytes + out_bytes)
        rt.add_memcpy_h2g('raw_data',       raw_bytes)
        rt.add_memcpy_h2g('scales_offsets', scoff_bytes)

        multiplier = (config.beams_per_gpu / config.beams_per_batch) / (1.0e-3 * config.time_samples_per_chunk * config.time_sample_ms)
        fine_grained = args.fine_grained_resources
        atomic_print(rt.to_yaml_string(multiplier, fine_grained))

    if args.test:
        print_separator('Testing GpuDedisperser')
        nchunks = (2**(config.toplevel_tree_rank + config.num_primary_trees - 1)) // config.time_samples_per_chunk + 10
        atomic_print(f'Running GpuDedisperser.test_one(config, nchunks={nchunks})')
        GpuDedisperser.test_one(config, nchunks)
        atomic_print('Test passed!')


###################################   show random_config command  ###################################


def parse_show_random_config(subparsers):
    help_text = "For debugging: generate random DedispersionConfig(s) and print as YAML"
    parser = subparsers.add_parser("random_config", help=help_text, description=help_text)
    parser.set_defaults(func=show_random_config)
    parser.add_argument('-n', type=int, default=1, metavar='NCONFIG', help='generate multiple random configs')
    parser.add_argument('-a', action='store_true', help='generate arbitrary random config, without restricting to precompiled kernels')
    parser.add_argument('-v', action='store_true', help='verbose')


def show_random_config(args):
    gpu_valid = not args.a
    
    for i in range(args.n):
        if args.n > 1:
            print_separator(f'iteration {i+1}/{args.n}', filler='#')
        
        config = DedispersionConfig.make_random(gpu_valid=gpu_valid)
        yaml_str = config.to_yaml_string(verbose=args.v)
        atomic_print(yaml_str)


######################################   dev coverage command  ######################################


def parse_coverage(subparsers):
    help_text = "Coverage analysis of randomization utils in unit tests"
    parser = subparsers.add_parser("coverage", help=help_text, description=help_text)
    parser.set_defaults(func=coverage)
    parser.add_argument('--config', action='store_true',
                        help='DedispersionConfig::make_random(), at each setting its callers use')
    parser.add_argument('--reg', action='store_true',
                        help='Kernel registry marginals (what this build compiled, not a draw)')
    parser.add_argument('--varmap', action='store_true',
                        help='varmap draws: _random_config(), the sweep loops')
    parser.add_argument('--dt', action='store_true',
                        help='Detrending draws: random_knots(), random_nfreq(), the 2-d masks')
    parser.add_argument('--cfrb', action='store_true',
                        help='chimefrb draws: the GpuWiDownsamplingKernel test config, geometry and arrays')
    parser.add_argument('-s', '--scale', type=float, default=1.0, metavar='X',
                        help='Multiply every draw count by X (default 1). Scale up when a rate'
                             ' is near a band edge and you want to know whether it moved.')


def coverage(args):
    flags = [f for f in ('config', 'reg', 'varmap', 'dt', 'cfrb') if getattr(args, f)]
    tests.report_coverage(select=flags, scale=args.scale)


###################################   time_dedisperser command  ###################################


def parse_time_dedisperser(subparsers):
    help_text = "Run timing benchmarks from a dedisperser .yml file"
    parser = subparsers.add_parser("time_dedisperser", help=help_text, description=help_text)
    parser.set_defaults(func=time_dedisperser)
    parser.add_argument('config_file', help="Path to YAML config file")
    parser.add_argument('-n', '--niter', type=int, default=1000, help="Number of iterations for timing (default 1000)")
    parser.add_argument('-b', '--beams', type=int, help="Override config.beams_per_gpu with specified value")
    parser.add_argument('-g', '--max-gpu-clag', type=int, help="Override config.max_gpu_clag with specified value")
    parser.add_argument('-H', '--no-hugepages', action='store_true', help="Disable hugepages")
    parser.add_argument('--python', action='store_true', help="Use Python/cupy timing instead of C++ (for testing pybind11 interface)")


def time_dedisperser(args):
    from .run_server import compute_async_bump_nthreads

    # Pin thread to first CPU (for consistent timing on dual-CPU systems)
    hw = Hardware()
    vcpu_list = hw.vcpu_list_from_cpu(0)
    core.set_thread_affinity(vcpu_list)
    atomic_print(f'Pinned thread to CPU 0 (vcpus {vcpu_list})')
    
    config = DedispersionConfig.from_yaml(args.config_file)

    # Override config members if command-line flags were specified
    if args.beams is not None:
        config.beams_per_gpu = args.beams
    if args.max_gpu_clag is not None:
        config.max_gpu_clag = args.max_gpu_clag

    plan = DedispersionPlan(config)
    
    niterations = args.niter
    use_hugepages = not args.no_hugepages
    use_python = args.python
    
    # Set up allocator flags
    gpu_aflags = 'af_gpu | af_zero'
    cpu_aflags = 'af_rhost | af_zero'
    if use_hugepages:
        cpu_aflags += ' | af_mmap_huge'
    
    # Create GpuDedisperser (unallocated, to get resource tracking)
    atomic_print(f'Creating GpuDedisperser...')
    stream_pool = core.CudaStreamPool(plan.num_active_batches)
    dedisperser = GpuDedisperser(plan, stream_pool, cuda_device_id=0,
                                 num_consumers=1)
    
    # Calculate total memory needed. Dedisperser footprints come from
    # resource tracking and already include BumpAllocator's 128-byte
    # alignment. The timing loop additionally allocates four user-side
    # arrays (matching the layouts in GpuDedisperser::time() and
    # pirate_frb.utils.time_cupy_dedisperser()):
    #   multi_raw_{cpu,gpu}:   (S, B, F, T) int4   ->  S*B*F*T/2 bytes each
    #   multi_scoff_{cpu,gpu}: (S, B, F, T//256, 2) fp16 -> S*B*F*T/64 bytes each
    # Both raw and scoff are needed on each side (cpu_allocator and
    # gpu_allocator) -- the timing loop copies them h2g.
    S = plan.num_active_batches
    B = plan.beams_per_batch
    F = plan.nfreq
    T = plan.nt_in
    raw_nbytes   = S * B * F * (T // 2)
    scoff_nbytes = S * B * F * (T // 256) * 2 * 2     # 2 fp16 entries per minichunk
    alignment_margin = 256                            # 128 bytes per user-side allocation (raw + scoff)

    gpu_nbytes = dedisperser.resource_tracker.get_gmem_footprint() + raw_nbytes + scoff_nbytes + alignment_margin
    cpu_nbytes = dedisperser.resource_tracker.get_hmem_footprint() + raw_nbytes + scoff_nbytes + alignment_margin
    
    # Create allocators with pre-computed capacities and allocate. The
    # cpu allocator runs in async mode so its (slow) cudaHostRegister +
    # zeroing overlaps with the gpu allocator's cudaMalloc + cudaMemset;
    # nthreads uses the same formula as run_server. The gpu allocator
    # stays sync (gpu init is fast enough that the async machinery
    # isn't worth it here).
    nthreads = compute_async_bump_nthreads(vcpu_list, cpu_nbytes)
    atomic_print(f'Allocating (gpu={gpu_nbytes/1e9:.3f} GB sync, '
                 f'cpu={cpu_nbytes/1e9:.3f} GB async, nthreads={nthreads})...')
    gpu_allocator = core.BumpAllocator(gpu_aflags, gpu_nbytes, cuda_device=0)
    cpu_allocator = core.BumpAllocator(cpu_aflags, cpu_nbytes,
                                       is_async=True, nthreads=nthreads,
                                       cuda_device=0)
    cpu_allocator.wait_until_initialized()
    dedisperser.allocate(gpu_allocator, cpu_allocator)
    
    # Run timing
    atomic_print(f'Running timing (niterations={niterations}, use_hugepages={use_hugepages}, python={use_python})...')
    if use_python:
        # Python version of timing code: pirate_frb.utils.time_cupy_dedisperser().
        utils.time_cupy_dedisperser(dedisperser, gpu_allocator, cpu_allocator, niterations)
    else:
        # C++ version of timing code: GpuDedisperser::time().
        dedisperser.time(gpu_allocator, cpu_allocator, niterations)
    
    atomic_print('Timing complete!')


###################################   show asdf command  ###################################


def parse_show_asdf(subparsers):
    help_text = "Print the YAML header of an ASDF file. (Note: 'asdftool --info' is also useful)"
    parser = subparsers.add_parser("asdf", help=help_text, description=help_text)
    parser.set_defaults(func=show_asdf)
    parser.add_argument('asdf_file', help="Path to ASDF file")


def show_asdf(args):
    from .utils import show_asdf as _show_asdf
    _show_asdf(args.asdf_file)


######################################   show file_format command  ##################################


def parse_show_file_format(subparsers):
    help_text = "Make an asdf file from an xengine_metadata YAML file, and write the header to stdout."
    parser = subparsers.add_parser("file_format", help=help_text, description=help_text)
    parser.set_defaults(func=show_file_format)
    parser.add_argument('metadata_yaml', help="Path to xengine_metadata YAML file")
    parser.add_argument('-n', '--non-verbose', action='store_true',
                        help="Emit the YAML header without the documentation comments (verbose=False).")


def show_file_format(args):
    # NOTE: the 'configs/example_asdf_header.yml' Makefile rule depends on
    # this command defaulting to verbose=True (no -n flag).
    # Do not flip that default without updating the Makefile rule.
    import tempfile
    from .utils import show_asdf as _show_asdf

    xmd = core.XEngineMetadata.from_yaml_file(args.metadata_yaml)
    if not xmd.beam_ids:
        raise RuntimeError(f"{args.metadata_yaml}: xengine_metadata has no beam_ids; "
                           f"cannot construct an AssembledFrame")

    # ntime=256 (one minichunk) is the smallest valid value -- keeps the binary
    # blob small since we don't actually look at it.
    #
    # We only read back the YAML header, so the data contents are irrelevant:
    # make_uninitialized() (no fill) is enough -- no need to randomize.

    frame = core.AssembledFrame.make_uninitialized(
        xmd, ntime=256, beam_id=xmd.beam_ids[0], time_chunk_index=0)

    # Random filename + try/finally so concurrent invocations don't race on
    # the same path and so we don't leave the binary blob behind on /dev/shm.
    fd, filename = tempfile.mkstemp(
        dir='/dev/shm', prefix='pirate_show_file_format_', suffix='.asdf')
    os.close(fd)
    try:
        frame.write_asdf(filename, verbose=not args.non_verbose)
        _show_asdf(filename)
    finally:
        os.remove(filename)


####################################   subcommand groups   ##########################################
#
# Five groups -- rpc, varmap, run, show, dev -- each a NESTED subparser level, so a command is
# 'pirate_frb run server' rather than a flat 'run_server'. _add_group() is the one place that
# knows how to make one; each parse_<group>() below just names its leaves.
#
# EVERY LEAF CARRIES ITS OWN HANDLER, via parser.set_defaults(func=...), and main() ends in a
# single args.func(args). That replaces what used to be a top-level if/elif chain over
# args.command plus one hand-written dispatch function per group -- which the old code already
# flagged as not scaling past three groups. The win is not brevity: a leaf's parser and its
# handler are now named in the SAME place, so adding a subcommand cannot half-land.


def _add_group(subparsers, name, help_text):
    """Add a group parser and return the subparsers object its leaves attach to.

    parser_class=_PirateParser propagates the terse invalid-choice errors down to the leaves;
    without it the leaves revert to argparse's default '(choose from ...)' wording. dest is
    per-group ('<name>_command') rather than shared, so a future group that wants to read its
    own subcommand name still can, and two groups can never collide.
    """
    parser = subparsers.add_parser(name, help=help_text, description=help_text)
    return parser.add_subparsers(dest=f"{name}_command", required=True, metavar="subcommand",
                                 parser_class=_PirateParser)


def parse_run(subparsers):
    """The 'run' group: long-running processes -- the real server, and the toy/offline rigs."""
    help_text = "Subcommand for running server/grouper/fake-xengine/etc (see run --help)"
    sub = _add_group(subparsers, "run", help_text)
    parse_run_server(sub)
    parse_run_grouper(sub)
    parse_run_offline_dedisperser(sub)
    parse_run_offline_grouper(sub)
    parse_run_toy_sifter(sub)
    parse_run_fake_xengine(sub)


def parse_show(subparsers):
    """The 'show' group: print something and exit.

    No side effects. 'show dedisperser' is the one that touches the GPU: building a
    DedispersionPlan needs a CUDA device, and -r/--resources and --test build a
    GpuDedisperser on top of that.
    """
    help_text = "Subcommand for printing information about config files or kernel registry (see show --help)"
    sub = _add_group(subparsers, "show", help_text)
    parse_show_asdf(sub)
    parse_show_file_format(sub)
    parse_show_dedisperser(sub)
    parse_show_hardware(sub)
    parse_show_kernels(sub)
    parse_show_random_config(sub)
    parse_show_xengine_metadata(sub)


def parse_dev(subparsers):
    """The 'dev' group: tools for working ON pirate, rather than for running it.

    The membership rule is "would an operator ever type this?" -- if not, it belongs here.
    That covers the makefile_helper.py maintenance utilities (make_subbands,
    random_kernels), the scratch/hardware-probe entry points (scratch, revisit_512gb,
    hwtest), the unit-test coverage report, and test_simpulse, which is a plotting rig
    rather than part of 'pirate_frb test'.

    'pirate_frb test' is deliberately NOT here: it is the one thing in this list that a
    non-developer is told to run, and it is the entry point every notes/*.md points at.
    """
    help_text = "Subcommand for developer utils: coverage, hardware probes, makefile helpers, scratch (see dev --help)"
    sub = _add_group(subparsers, "dev", help_text)
    parse_coverage(sub)
    parse_hwtest(sub)
    parse_scratch(sub)
    parse_make_subbands(sub)
    parse_random_kernels(sub)
    parse_test_simpulse(sub)
    parse_revisit_512gb(sub)


########################################   cfrb subcommands  ########################################


# The channels of the RFI mask in CHIME's data: one per coarse channel (16 fine channels).
CHIME_NFREQ_RFI = 1024


def parse_cfrb(subparsers):
    """The 'cfrb' group: the CHIME FRB port (pirate_frb.chimefrb).

    Tools for the ported RFI chain itself -- converting the old rf_pipelines json configs,
    deriving the chains with the joint detrenders from one, timing a chain on the GPU, and
    surveying a directory of old data files. The port's unit tests are 'pirate_frb test
    --cfrb' and its per-kernel timings are 'pirate_frb time --cfrb'; neither belongs here.
    """
    help_text = "Subcommand for the chimefrb port: check an acqdir, time a chain, reproduce a saved RFI mask, etc. (see cfrb --help)"
    sub = _add_group(subparsers, "cfrb", help_text)
    parse_cfrb_check_acq(sub)
    parse_cfrb_json2yaml(sub)
    parse_cfrb_joint_chain(sub)
    parse_cfrb_mask_filling_chain(sub)
    parse_cfrb_insert_transforms(sub)
    parse_cfrb_time_pipeline(sub)
    parse_cfrb_reproduce_rfimask(sub)
    parse_cfrb_run_acq(sub)
    parse_cfrb_compare_runs(sub)
    parse_cfrb_show_run(sub)


######################################   cfrb check_acq command  ####################################


def parse_cfrb_check_acq(subparsers):
    help_text = "Split a directory of chimefrb data files into its largest valid subacquisitions"
    parser = subparsers.add_parser("check_acq", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_check_acq)
    parser.add_argument('acqdir', metavar='ACQDIR',
                        help='a directory of chunk_NNNNNNNN.msg files'
                             ' (e.g. /scratch/tweiss_rfi/incoherent_2026-05-22)')
    parser.add_argument('-j', '--nthreads', type=int, default=16, metavar='N',
                        help='files to read at once (default 16). The scan is IO-bound (four'
                             ' small reads per file), and on local NVMe 16 threads read a'
                             ' cold file in 0.035 ms against 0.32 ms single-threaded.')
    parser.add_argument('-s', '--split', action='store_true',
                        help='MOVES FILES: split the acquisition, putting each subacquisition'
                             " in a directory of its own next to ACQDIR ('<ACQDIR>_sub1',"
                             " '_sub2', ...). Does nothing if the acquisition is already"
                             ' valid. Files belonging to no subacquisition (unreadable ones,'
                             ' and anything not named chunk_NNNNNNNN.msg) stay in ACQDIR.')


def cfrb_check_acq(args):
    """Report the largest valid subacquisitions of one acqdir, and optionally split it.

    An acquisition is valid if its chunk indices are consecutive and every file agrees on
    (beam_id, nupfreq, nt_per_packet, fpga_counts_per_sample, nrfifreq). Some of ours are
    not, which is what this exists to find: the report is one line per subacquisition, with
    the reason for each break -- a gap, a changed field, an unreadable file -- on an indented
    line between the two rows it separates.

    With -s the report is printed FIRST and the files are moved after, so that the record of
    what was done is on stdout even if a move fails partway.

    Exits 0 whether or not the acquisition is valid; only an unusable ACQDIR, or a split that
    could not be carried out, is an error. The summary line starts with VALID or INVALID, for
    a caller looping over directories.
    """
    from .chimefrb.acquisition import check_acq, split_into_dirs, subacquisition_dirs

    if args.nthreads < 1:
        sys.exit(f'pirate_frb cfrb check_acq: expected -j/--nthreads >= 1, got {args.nthreads}')

    # Absolute, because the split names its output directories after this string and moves
    # files into them: a reader of the output should not have to know the cwd.
    acqdir = os.path.abspath(args.acqdir)

    try:
        (report, entries, subacqs) = check_acq(acqdir, nthreads=args.nthreads)
    except ValueError as e:
        sys.exit(f'pirate_frb cfrb check_acq: {e}')

    sys.stdout.write(report)

    if len(subacqs) < 2:
        if args.split:
            print(f'\n-s/--split: nothing to split ({len(subacqs)} subacquisition).')
        return

    if not args.split:
        dirs = subacquisition_dirs(acqdir, len(subacqs))
        print(f'\nPass -s/--split to move each subacquisition into a directory of its own'
              f' ({os.path.basename(dirs[0])}, ..., {os.path.basename(dirs[-1])}).')
        return

    try:
        moved = split_into_dirs(acqdir, entries, subacqs)
    except ValueError as e:
        sys.exit(f'pirate_frb cfrb check_acq --split: {e}')

    print(f'\nSplit into {len(moved)} directories:')
    for (d, n) in moved:
        print(f'    {d}  ({n} files)')

    left = sorted(os.listdir(acqdir))
    if left:
        print(f'    {len(left)} file(s) left in {acqdir}: '
              + ', '.join(left[:4]) + (', ...' if len(left) > 4 else ''))


######################################   cfrb json2yaml command  ####################################


def parse_cfrb_json2yaml(subparsers):
    from .chimefrb.utils import CHIME_DT_SAMPLE, YAML_WIDTH   # the defaults, so there is one source of truth

    help_text = "Convert a legacy rf_pipelines json RFI chain to the chimefrb yaml format (on stdout)"
    parser = subparsers.add_parser("json2yaml", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_json2yaml)
    parser.add_argument('json_file', metavar='PIPELINE_JSON',
                        help='a legacy rf_pipelines chain (e.g. misc/chimefrb/configs/21-03-07-low-latency-uniform-badchannel-mask-noplot.json)')
    parser.add_argument('--nbeams', type=int, default=1, help='beams the chain is BUILT at (default 1)')
    parser.add_argument('--nfreq', type=int, default=16384, help='channels the chain is BUILT at (default 16384, the full CHIME band)')
    parser.add_argument('--nfreq-rfi', type=int, default=CHIME_NFREQ_RFI,
                        help=f'channels of the RFI mask the chain is BUILT at (default {CHIME_NFREQ_RFI}, the coarse'
                             f' channels of CHIME\'s data)')
    parser.add_argument('--nt-unpadded', type=int, default=None, metavar='N',
                        help='the block length the chain is BUILT at, and the root key nt_unpadded of the yaml'
                             ' (default: the nt_chunk the legacy clippers agree on; required if they all have 0;'
                             ' if given, it must equal theirs)')
    parser.add_argument('--nt-postpadding', type=int, default=0, metavar='P',
                        help='the samples after each block that the chain also sees, the root key nt_postpadding'
                             ' of the yaml (default 0, as in the old code)')
    parser.add_argument('--dt-sample', type=float, default=CHIME_DT_SAMPLE, metavar='SEC',
                        help=f'the length of a time sample in seconds, which the mask filler is BUILT at (default'
                             f' {CHIME_DT_SAMPLE}, CHIME\'s); not recorded in the yaml, since it is a property of'
                             f' the data')
    parser.add_argument('--no-mask-filler', action='store_true',
                        help='do not append the mask filler (BonsaiMaskFiller, with bonsai\'s production timescales)'
                             ' to the chain, nor write the root key seed')
    parser.add_argument('-w', '--width', type=int, default=YAML_WIDTH, metavar='COLS',
                        help=f"wrap each transform's parameters at COLS columns (default {YAML_WIDTH});"
                             f" a soft target, since the break falls at the last comma that fits, and a"
                             f" COLS larger than the longest transform puts every transform on one line")


def cfrb_json2yaml(args):
    """A legacy rf_pipelines json chain -> chimefrb yaml, written to stdout.

    The geometry flags are needed to BUILD the chain -- every transform is constructed for a
    block shape. The yaml records the time geometry (the root keys nt_unpadded and
    nt_postpadding, which the readers can override) but not the channel counts, and can be read
    back at any channel count the transforms accept. The block length defaults to the legacy
    clippers' common nt_chunk (chimefrb.utils.legacy_chain_from_json, which also refuses
    clippers that disagree). The chain's last mask_counter becomes an RfiMaskExtractor and the
    others are skipped (chimefrb.utils.legacy_chain_from_json). Notes from the conversion
    (elements skipped because they have no pirate counterpart, the CHIME band assumed for
    badchannel_mask, a clipper after the extraction point) go to stderr, so that stdout is
    clean yaml.

    The legacy json has no mask filler (in the old code it was bonsai's), so unless
    --no-mask-filler is given, a BonsaiMaskFiller with bonsai's production timescales is
    appended (chimefrb.utils.append_bonsai_mask_filler), and the root key 'seed' is 0. The
    filler is built at --dt-sample, which the yaml does not record.
    """
    from .chimefrb.utils import (append_bonsai_mask_filler, chain_yaml_file_dict, legacy_chain_from_json,
                                 pipeline_yaml_header, read_json, yaml_string)

    # Below 40, every parameter wraps (a transform's opening '- {class_name: ...,' is
    # already ~38 columns) and the inline form buys nothing; pyyaml would also silently
    # substitute 80 for a width of 4 or less.
    if args.width < 40:
        sys.exit(f'pirate_frb cfrb json2yaml: expected -w/--width >= 40, got {args.width}')

    try:
        chain = legacy_chain_from_json(read_json(args.json_file), args.nbeams, args.nfreq, args.nfreq_rfi,
                                       nt_unpadded=args.nt_unpadded, nt_postpadding=args.nt_postpadding)
        if (chain is not None) and not args.no_mask_filler:
            chain = append_bonsai_mask_filler(chain, args.dt_sample, seed=0)
    except (ValueError, RuntimeError) as e:
        sys.exit(f'pirate_frb cfrb json2yaml: {args.json_file}: {e}')
    if chain is None:
        sys.exit(f'{args.json_file}: the top-level element has no pirate counterpart')

    # First header line: a command line that regenerates this file, so that a reader knows
    # the geometry the chain was built at and can reproduce the layout. Built from the parsed
    # arguments and the chain rather than sys.argv, so that every flag appears with the value
    # used even when it was left at its default (the block length then comes from the
    # clippers). The 'pirate_frb' prefix is literal (argv[0] is the __main__.py path under
    # 'python -m pirate_frb').
    cmdline = (f'pirate_frb cfrb json2yaml {shlex.quote(args.json_file)}'
               f' --nbeams {args.nbeams} --nfreq {args.nfreq} --nfreq-rfi {args.nfreq_rfi}'
               f' --nt-unpadded {chain.nt_unpadded} --nt-postpadding {chain.nt_postpadding}'
               f' --dt-sample {args.dt_sample!r}' + (' --no-mask-filler' if args.no_mask_filler else '')
               + f' -w {args.width}')
    header = (f'# Created with: {cmdline}\n\n'
              + pipeline_yaml_header(type(chain).__name__, from_json=True))
    sys.stdout.write(yaml_string(chain_yaml_file_dict(chain), header=header, width=args.width))


####################################   cfrb joint_chain command  ####################################


def _add_derived_chain_args(parser):
    """The flags that joint_chain, mask_filling_chain and insert_transforms share: what the output chain is
    built at, to validate it, and the width of the text."""
    from .chimefrb.utils import CHIME_DT_SAMPLE, YAML_WIDTH

    parser.add_argument('--nbeams', type=int, default=1, help='beams the output chain is BUILT at, to validate it (default 1)')
    parser.add_argument('--nfreq', type=int, default=16384,
                        help='channels the output chain is BUILT at (default 16384, the full CHIME band)')
    parser.add_argument('--nfreq-rfi', type=int, default=CHIME_NFREQ_RFI,
                        help=f'channels of the RFI mask the output chain is BUILT at (default {CHIME_NFREQ_RFI})')
    parser.add_argument('--dt-sample', type=float, default=CHIME_DT_SAMPLE, metavar='SEC',
                        help=f'the length of a time sample in seconds, which a mask filler in the chain is BUILT at'
                             f' (default {CHIME_DT_SAMPLE}, CHIME\'s; see json2yaml)')
    parser.add_argument('-w', '--width', type=int, default=YAML_WIDTH, metavar='COLS',
                        help=f"wrap each transform's parameters at COLS columns (default {YAML_WIDTH}; see json2yaml)")


def _write_derived_chain(args, command, flags, convert, derived):
    """The common part of joint_chain, mask_filling_chain and insert_transforms: read args.yaml_file, convert(dict) -> dict,
    BUILD the result at the flags of _add_derived_chain_args() and the file's time geometry, so that a
    chain that a transform's rules refuse never gets written, and write the built chain's own yaml to
    stdout, as json2yaml does. The first header line regenerates the file: 'command', the file, 'flags'
    (the subcommand's own, as text), and every shared flag with the value used. 'derived' is the header
    comment on what was changed."""
    from .chimefrb.utils import (chain_from_yaml_file_dict, chain_yaml_file_dict, pipeline_yaml_header, read_yaml,
                                 yaml_string)

    if args.width < 40:
        sys.exit(f'pirate_frb cfrb {command}: expected -w/--width >= 40, got {args.width} (see json2yaml)')
    try:
        chain = chain_from_yaml_file_dict(convert(read_yaml(args.yaml_file)), args.nbeams, args.nfreq, args.nfreq_rfi,
                                          dt_sample=args.dt_sample, where=args.yaml_file)
    except (ValueError, RuntimeError) as e:
        sys.exit(f'pirate_frb cfrb {command}: {args.yaml_file}: {e}')

    cmdline = (f'pirate_frb cfrb {command} {shlex.quote(args.yaml_file)} {flags}'
               f' --nbeams {args.nbeams} --nfreq {args.nfreq} --nfreq-rfi {args.nfreq_rfi}'
               f' --dt-sample {args.dt_sample!r} -w {args.width}')
    header = f'# Created with: {cmdline}\n\n' + derived + '\n' + pipeline_yaml_header(type(chain).__name__)
    sys.stdout.write(yaml_string(chain_yaml_file_dict(chain), header=header, width=args.width))


def parse_cfrb_joint_chain(subparsers):
    help_text = ("Derive a chimefrb yaml chain in which each (GpuPolynomialDetrender, GpuSplineDetrender) pair"
                 " is replaced by one GpuJointDetrender (on stdout)")
    parser = subparsers.add_parser("joint_chain", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_joint_chain)
    parser.add_argument('yaml_file', metavar='PIPELINE_YML',
                        help='a chain in the chimefrb yaml format (e.g. configs/chimefrb/rfi_21_03_07.yml)')
    parser.add_argument('--nt-postpadding', type=int, required=True, metavar='P',
                        help='the root key nt_postpadding of the output: the samples after each block that the'
                             ' chain also sees (GpuJointDetrender needs at least --nt-node)')
    parser.add_argument('--nt-node', type=int, required=True, metavar='N',
                        help="GpuJointDetrender's time node spacing, in samples")
    parser.add_argument('--nfreq-intervals', type=int, required=True, metavar='N',
                        help="GpuJointDetrender's number of equal frequency intervals")
    parser.add_argument('--mask-if-unconverged', required=True, choices=['true', 'false'],
                        help="GpuJointDetrender's mask_if_unconverged (clear a beam's mask for the block if its"
                             " solve fails: a relative residual above 1e-2, or a numerical breakdown)")
    _add_derived_chain_args(parser)


def cfrb_joint_chain(args):
    """A chain file -> the same chain with GpuJointDetrender, written to stdout.

    chimefrb.utils.joint_chain_file_dict() does the conversion: each adjacent pair
    (GpuPolynomialDetrender axis time, GpuSplineDetrender axis freq), at any depth, becomes one
    GpuJointDetrender with the given parameters, a detrender in no such pair is refused, and
    the root's nt_postpadding is set. The block length nt_unpadded and the other root keys (the
    seed) are the input file's, and every other element (the mask filler) is copied as it is.
    """
    from .chimefrb.utils import joint_chain_file_dict

    mask_if_unconverged = (args.mask_if_unconverged == 'true')
    flags = (f'--nt-postpadding {args.nt_postpadding} --nt-node {args.nt_node}'
             f' --nfreq-intervals {args.nfreq_intervals} --mask-if-unconverged {args.mask_if_unconverged}')
    derived = (f'# Derived from {args.yaml_file}: the same chain, with each adjacent (GpuPolynomialDetrender'
               f' axis time,\n# GpuSplineDetrender axis freq) pair replaced by one GpuJointDetrender, and'
               f' nt_postpadding {args.nt_postpadding}.\n')
    convert = lambda d: joint_chain_file_dict(d, args.nt_postpadding, args.nt_node, args.nfreq_intervals, mask_if_unconverged)
    _write_derived_chain(args, 'joint_chain', flags, convert, derived)


#################################   cfrb mask_filling_chain command  ###############################


def parse_cfrb_mask_filling_chain(subparsers):
    help_text = ("Derive a chimefrb yaml chain in which the last two elements, a GpuJointDetrender and a BonsaiMaskFiller,"
                 " are replaced by one MaskFillingJointDetrender (on stdout)")
    parser = subparsers.add_parser("mask_filling_chain", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_mask_filling_chain)
    parser.add_argument('yaml_file', metavar='PIPELINE_YML',
                        help='a chain in the chimefrb yaml format (e.g. configs/chimefrb/rfi_21_03_07b.yml)')
    parser.add_argument('--mask-fill-variance-floor', type=float, required=True, metavar='X',
                        help="MaskFillingJointDetrender's mask_fill_variance_floor: the smallest variance that the fit"
                             " believes, as a fraction of the median over channels, in (0, 1]")
    parser.add_argument('--mask-if-unconverged', required=True, choices=['true', 'false'],
                        help="MaskFillingJointDetrender's mask_if_unconverged (treat a beam's block as fully masked if"
                             " one of its fits fails)")
    _add_derived_chain_args(parser)


def cfrb_mask_filling_chain(args):
    """A chain file -> the same chain with MaskFillingJointDetrender, written to stdout.

    chimefrb.utils.mask_filling_chain_file_dict() does the conversion: the splines and the timescales
    are those of the two elements that are replaced. Any other chain is refused.
    """
    from .chimefrb.utils import mask_filling_chain_file_dict

    mask_if_unconverged = (args.mask_if_unconverged == 'true')
    flags = f'--mask-fill-variance-floor {args.mask_fill_variance_floor!r} --mask-if-unconverged {args.mask_if_unconverged}'
    derived = (f'# Derived from {args.yaml_file}: the same chain, with its last two elements,\n# GpuJointDetrender and'
               f' BonsaiMaskFiller, replaced by one MaskFillingJointDetrender.\n')
    convert = lambda d: mask_filling_chain_file_dict(d, args.mask_fill_variance_floor, mask_if_unconverged)
    _write_derived_chain(args, 'mask_filling_chain', flags, convert, derived)


#################################   cfrb insert_transforms command  ################################


def parse_cfrb_insert_transforms(subparsers):
    help_text = "Derive a chimefrb yaml chain with extra transforms, inserted before a given element (on stdout)"
    parser = subparsers.add_parser("insert_transforms", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_insert_transforms)
    parser.add_argument('yaml_file', metavar='PIPELINE_YML',
                        help='a chain in the chimefrb yaml format (e.g. configs/chimefrb/rfi_21_03_07c.yml)')
    parser.add_argument('--before', required=True, metavar='CLASS_NAME',
                        help='insert before the element of this class (there must be exactly one, at any depth)')
    parser.add_argument('--transform', required=True, action='append', metavar='YAML', dest='transforms',
                        help="a transform in yaml form, on one line: '{class_name: ..., ...}'. Repeat the flag to insert"
                             " several, in this order")
    _add_derived_chain_args(parser)


def cfrb_insert_transforms(args):
    """A chain file -> the same chain with extra transforms, written to stdout.

    chimefrb.utils.insert_transforms_file_dict() does the conversion.
    """
    import yaml
    from .chimefrb.utils import insert_transforms_file_dict

    try:
        new = [yaml.safe_load(t) for t in args.transforms]
    except yaml.YAMLError as e:
        sys.exit(f'pirate_frb cfrb insert_transforms: --transform is not valid yaml: {e}')

    flags = f'--before {shlex.quote(args.before)} ' + ' '.join(f'--transform {shlex.quote(t)}' for t in args.transforms)
    derived = (f'# Derived from {args.yaml_file}: the same chain, with the {len(new)} transform(s) above inserted'
               f' before the {args.before}.\n')
    convert = lambda d: insert_transforms_file_dict(d, args.before, new)
    _write_derived_chain(args, 'insert_transforms', flags, convert, derived)


####################################   cfrb time_pipeline command  ##################################


# CHIME's sampling time in milliseconds -- the stream duration one time sample covers (384
# FPGA counts of 2.56 us). Used to turn a measured launch time into "how many beams could this
# GPU keep up with", and as the mask filler's sample length.
CHIME_TSAMP_MS = 0.98304


def parse_cfrb_time_pipeline(subparsers):
    help_text = "Time a chimefrb transform chain on the GPU, and report real-time beams per GPU"
    parser = subparsers.add_parser("time_pipeline", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_time_pipeline)
    parser.add_argument('yaml_file', metavar='PIPELINE_YML',
                        help='a chain in the chimefrb yaml format (see "pirate_frb cfrb json2yaml")')
    parser.add_argument('-g', '--gpu', type=int, default=0, help='GPU to use (default 0)')
    parser.add_argument('--nbeams', type=int, nargs='+', default=[1], metavar='N',
                        help='beam counts to time, one run each (default: 1)')
    parser.add_argument('--nfreq', type=int, default=16384, help='channels (default 16384, the full CHIME band)')
    parser.add_argument('--nfreq-rfi', type=int, default=CHIME_NFREQ_RFI,
                        help=f'channels of the RFI mask (default {CHIME_NFREQ_RFI}, the coarse channels of CHIME\'s data)')
    parser.add_argument('--nt-unpadded', type=int, default=None, metavar='N',
                        help='time samples per chunk, overriding the root key nt_unpadded of the file')
    parser.add_argument('--nt-postpadding', type=int, default=None, metavar='P',
                        help='samples after each chunk that the chain also sees, overriding the root key'
                             ' nt_postpadding of the file (0 if the file has none)')
    parser.add_argument('--nchunks', type=int, default=32, help='chunks per timed run (default 32)')
    parser.add_argument('--tsamp', type=float, default=CHIME_TSAMP_MS,
                        help=f'sampling time in ms (default {CHIME_TSAMP_MS}, as in CHIME); a mask filler in the'
                             f' chain is built at it')


def cfrb_time_pipeline(args):
    """Time one chain at each beam count, and report the beams a GPU could keep up with.

    Every chunk copies a pristine (intensity, rfi_mask) pair over the working arrays before
    launching: random intensity, and a mask in which every sample is good. Without the copy,
    each chunk would start from the previous chunk's output -- and since the transforms only
    ever MASK samples, the chain would get cheaper, and less realistic, chunk by chunk. The
    copy is inside the timed loop because a real pipeline also pays to get its data into place.

    "Real-time beams per GPU" is the headline number: one chunk holds nt_unpadded*tsamp
    seconds of one beam's data, so a run that processes nbeams*nchunks chunk-beams in 'dt'
    seconds keeps up with nbeams*nchunks*nt_unpadded*tsamp/dt beams of a live stream. Note
    nt_unpadded, not nt_padded: with postpadding, each launch processes nt_padded samples, but
    the stream advances by nt_unpadded per launch.

    A chain with a mask filler (uses_variance_estimates) gets one bonsai_varest array, carried from
    chunk to chunk as in a stream, and is built with dt_sample = --tsamp * 1e-3 s and the file's seed.
    """
    import cupy as cp
    from .chimefrb.utils import chain_from_yaml_file_dict, read_yaml, yaml_root_geometry

    ksgpu.set_cuda_device(args.gpu)

    def build(nbeams):
        # The chain at 'nbeams' beams; a refusal is a one-line message, not a traceback.
        try:
            return chain_from_yaml_file_dict(d, nbeams, nfreq, nfreq_rfi, nt_unpadded=nt_unpadded,
                                             nt_postpadding=nt_postpadding, dt_sample=args.tsamp * 1.0e-3,
                                             where=args.yaml_file)
        except (ValueError, RuntimeError) as e:
            sys.exit(f'pirate_frb cfrb time_pipeline: {e}')

    (nfreq, nfreq_rfi, nchunks) = (args.nfreq, args.nfreq_rfi, args.nchunks)
    try:
        d = read_yaml(args.yaml_file)
        # The time geometry, for the header below; each chain is built from 'd' in the loop.
        (_, nt_unpadded, nt_postpadding, _) = yaml_root_geometry(d, args.nt_unpadded, args.nt_postpadding,
                                                                 where=args.yaml_file)
    except ValueError as e:
        sys.exit(f'pirate_frb cfrb time_pipeline: {e}')
    nt_padded = nt_unpadded + nt_postpadding
    chunk_sec = nt_unpadded * args.tsamp * 1.0e-3      # stream seconds in one chunk, for one beam

    print(f'{args.yaml_file}: nfreq={nfreq}, nfreq_rfi={nfreq_rfi}, nt_unpadded={nt_unpadded},'
          f' nt_postpadding={nt_postpadding}, {nchunks} chunks per run, tsamp={args.tsamp} ms')
    print(f'One chunk is {chunk_sec:.3f} s of one beam\'s data.'
          f' Each run is preceded by one untimed chunk (kernel load + autotune).\n')
    print(f'{"nbeams":>7} {"scratch":>10} {"total":>9} {"per chunk":>11} {"real-time beams/GPU":>21}')

    d2d = cp.cuda.runtime.memcpyDeviceToDevice
    stream = cp.cuda.get_current_stream()

    for nbeams in args.nbeams:
        chain = build(nbeams)
        shape = (nbeams, nfreq, nt_padded)
        mask_shape = (nbeams, nfreq_rfi, nt_padded // 32)

        # A chain with an RfiMaskExtractor refuses to launch with nothing planted, so plant a
        # whole-block mask nobody reads: the copy is part of what is being timed.
        ext = chain.get_mask_extractor()
        if ext is not None:
            ext.set_dst_rfi_mask(cp.empty((1, nbeams, ext.nfreq_rfi, ext.nt_unpadded // 8), dtype=cp.uint8))

        intensity0 = cp.random.standard_normal(shape, dtype=cp.float32)
        rfi_mask0 = cp.full(mask_shape, 0xffffffff, dtype=cp.uint32)
        intensity = cp.empty(shape, dtype=cp.float32)
        rfi_mask = cp.empty(mask_shape, dtype=cp.uint32)
        scratch = cp.empty(int(chain.scratch_nelts), dtype=cp.float32)
        # Every launch is given the same pstate (and bonsai_varest, if the chain uses it), as a stream
        # of blocks would be. The blocks here are unrelated, so a stateful transform's history
        # means nothing, but costs the same.
        pstate = cp.zeros(int(chain.pstate_nelts), dtype=cp.float32)
        bonsai_varest = cp.zeros((nbeams, 3, nfreq), dtype=cp.float32) if chain.uses_variance_estimates else None
        # Likewise the block's beam_id and t0 (see GpuTransform): beam 0, and a t0 that advances
        # by nt_unpadded per chunk, as in a stream of consecutive blocks.
        clock = [0]

        def one_chunk():
            cp.cuda.runtime.memcpyAsync(intensity.data.ptr, intensity0.data.ptr,
                                        intensity0.nbytes, d2d, stream.ptr)
            cp.cuda.runtime.memcpyAsync(rfi_mask.data.ptr, rfi_mask0.data.ptr,
                                        rfi_mask0.nbytes, d2d, stream.ptr)
            chain.launch(intensity, rfi_mask, scratch=scratch, pstate=pstate, bonsai_varest=bonsai_varest, beam_id=0, t0=clock[0],
                         stream=stream)
            clock[0] += nt_unpadded

        one_chunk()
        stream.synchronize()

        t0 = time.time()
        for _ in range(nchunks):
            one_chunk()
        stream.synchronize()
        dt = time.time() - t0

        rt_beams = nbeams * nchunks * chunk_sec / dt
        print(f'{nbeams:7d} {scratch.nbytes/2**20:9.1f}M {dt:8.3f}s'
              f' {dt/nchunks*1e3:10.1f}ms {rt_beams:21.1f}')

        del intensity0, rfi_mask0, intensity, rfi_mask, scratch, pstate, bonsai_varest, chain
        cp.get_default_memory_pool().free_all_blocks()


##################################   cfrb reproduce_rfimask command  ###############################


def parse_cfrb_reproduce_rfimask(subparsers):
    from .chimefrb.reproduce_rfimask import REALTIME_PRESCALE

    help_text = "Rerun an acquisition's RFI chain on the GPU and compare the mask with the one saved in real time"
    parser = subparsers.add_parser("reproduce_rfimask", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_reproduce_rfimask)
    parser.add_argument('acqdir', metavar='ACQDIR',
                        help='directory of chunk_NNNNNNNN.msg files written by the CHIME L1 server'
                             ' (e.g. /scratch/tweiss_rfi/frb_B0037+56_down3_2026-05-22-09-26/beam_3146)')
    parser.add_argument('yaml_file', metavar='PIPELINE_YML',
                        help='the chain in the chimefrb yaml format, containing an RfiMaskExtractor'
                             ' (e.g. configs/chimefrb/rfi_21_03_07.yml; see "pirate_frb cfrb json2yaml")')
    parser.add_argument('-p', '--prescale', type=float, default=1.0,
                        help=f'multiply the intensity by this at decode time (default 1; the real-time'
                             f' pipeline used {REALTIME_PRESCALE:g})')
    parser.add_argument('--nt-unpadded', type=int, default=None, metavar='N',
                        help='the block length the chain is built at, overriding the root key nt_unpadded of the'
                             ' file (the L1 server ran 4096)')
    parser.add_argument('--nt-postpadding', type=int, default=None, metavar='P',
                        help='the samples after each block that the chain also sees, overriding the root key'
                             ' nt_postpadding of the file')
    parser.add_argument('--nfiles', type=int, default=0, metavar='N',
                        help='after trimming, use only the first N files (a multiple of the chunks per block), for a quick run')
    parser.add_argument('--nthreads', type=int, default=4, help='file-reading threads (default 4)')
    parser.add_argument('--pinned', action='store_true',
                        help='read the chunks into pinned host memory (a dummy-mode SlabAllocator), so their copies to the GPU are DMAs')
    parser.add_argument('-g', '--gpu', type=int, default=0, help='GPU to use (default 0)')
    parser.add_argument('-v', '--verbose', action='store_true', help='one line per file')


def cfrb_reproduce_rfimask(args):
    """The GPU counterpart of misc/chimefrb/01-reproduce-rfimask.py: the same file rules and
    the same report, with pirate's transforms driven by ChimePreDedisperser. Exit status 0 if
    the masks are identical, 2 if they differ, 1 on an error."""
    from .chimefrb.reproduce_rfimask import reproduce_rfimask

    try:
        status = reproduce_rfimask(args.acqdir, args.yaml_file, prescale=args.prescale,
                                   nt_unpadded=args.nt_unpadded, nt_postpadding=args.nt_postpadding,
                                   nfiles=args.nfiles, nthreads=args.nthreads, gpu=args.gpu,
                                   pinned=args.pinned, verbose=args.verbose)
    except (ValueError, RuntimeError) as e:
        sys.exit(f'pirate_frb cfrb reproduce_rfimask: {e}')
    sys.exit(status)


######################################   cfrb run_acq command  ######################################


def _chimefrb_config_path(name):
    """configs/chimefrb/<name> in the source tree (configs/ is not packaged, but the install is
    editable)."""
    from .chimefrb.utils import source_configs_dir
    return os.path.join(source_configs_dir(), name)


def parse_cfrb_run_acq(subparsers):
    help_text = ("Search one or more beams of CHIME's saved data with pirate (ChimeOfflineDedisperser),"
                 " writing a run directory per beam")
    parser = subparsers.add_parser("run_acq", help=help_text, description=help_text)
    parser.set_defaults(func=cfrb_run_acq)
    parser.add_argument('acqdirs', nargs='+', metavar='ACQDIR',
                        help="one beam's directory of chunk_NNNNNNNN.msg files (e.g."
                             " /scratch/tweiss_rfi/frb_B0458+46_2026-07-08-10-56/beam_2121). The files are"
                             " chosen as misc/chimefrb/02-run-oldpipe.py chooses them (acquisition.select_files())")
    parser.add_argument('--outdir', required=True,
                        help='each run goes in OUTDIR/<ACQDIR name>, which must not exist or be empty')
    parser.add_argument('--config', default=_chimefrb_config_path('dedisperser_nosb.yml'),
                        help='the dedispersion config (default %(default)s)')
    parser.add_argument('--rfi', default=_chimefrb_config_path('rfi_21_03_07.yml'),
                        help='the RFI chain in the chimefrb yaml format (default %(default)s)')
    parser.add_argument('--seed', type=int, default=None,
                        help="the mask filler's seed, overriding the root key 'seed' of the RFI chain file (default:"
                             " the file's, 0 in configs/chimefrb/; refused for a chain without a mask filler)")
    parser.add_argument('--no-prelude', action='store_true',
                        help='start the front end from zero at the first data block, as bonsai did, instead of'
                             ' after the time-reversed prelude')
    parser.add_argument('--max-blocks', type=int, default=0, metavar='N',
                        help="use only the first N blocks, of the config's time_samples_per_chunk (the chain's"
                             " nt_unpadded; 4096 for CHIME) samples each (default: all)")
    parser.add_argument('--nt-postpadding', type=int, default=None, metavar='P',
                        help='the samples after each block that the chain also sees, overriding the root key'
                             ' nt_postpadding of the RFI chain file (a multiple of the files\' 1024 samples, at'
                             ' most one block). With P > 0 the last block, which has no postpadding, is not'
                             ' processed (see ChimeOfflineDedisperser)')
    parser.add_argument('--no-rfimask', action='store_true',
                        help='do not save the RFI chain\'s mask of every file (rfimask.npy, about 100 MB for a'
                             ' 13-minute beam)')
    parser.add_argument('-g', '--gpu', type=int, default=0, help='GPU to use (default 0)')
    parser.add_argument('-j', '--nthreads', type=int, default=4, help='file-reading threads (default 4)')
    parser.add_argument('-v', '--verbose', action='store_true', help='progress every 50 blocks')


def cfrb_run_acq(args):
    """One ChimeOfflineDedisperser for all the acqdirs, run on each in turn, with a summary line
    per beam."""
    from .chimefrb import ChimeOfflineDedisperser, ChimeRunReader, Pipeline
    from .chimefrb.acquisition import select_files

    import cupy as cp

    try:
        config = DedispersionConfig.from_yaml(args.config)
        nfreq = int(config.get_total_nfreq())
        ntime = int(config.time_samples_per_chunk)
        # The chain's transforms keep GPU memory from their construction, on the current
        # device, so the chain is built on the GPU it will run on. Its mask filler gets the
        # config's sample time, and the seed is the file's unless --seed is given.
        with cp.cuda.Device(args.gpu):
            chain = Pipeline.read_yaml_file(args.rfi, nbeams=1, nfreq=nfreq, nfreq_rfi=CHIME_NFREQ_RFI,
                                            nt_postpadding=args.nt_postpadding,
                                            dt_sample=config.time_sample_ms * 1e-3, seed=args.seed)
        # The block length is the dedisperser's chunk; the chain file must have been written for it.
        if chain.nt_unpadded != ntime:
            raise ValueError(f'{args.rfi} has nt_unpadded={chain.nt_unpadded}, but {args.config} has'
                             f' time_samples_per_chunk={ntime}; the RFI chain runs on the dedisperser\'s chunks')
        s = ChimeOfflineDedisperser(config, chain, prelude=not args.no_prelude,
                                    save_rfimask=not args.no_rfimask, nthreads=args.nthreads, cuda_device_id=args.gpu,
                                    verbose=args.verbose)
    except (ValueError, RuntimeError, OSError) as e:
        sys.exit(f'pirate_frb cfrb run_acq: {e}')

    names = [os.path.basename(os.path.abspath(a.rstrip('/'))) for a in args.acqdirs]
    if len(set(names)) != len(names):
        sys.exit('pirate_frb cfrb run_acq: two acqdirs have the same name, so their runs would share a directory')

    for (acqdir, name) in zip(args.acqdirs, names):
        try:
            # Every CHIME file is 1024 samples (ch_frb_io's nt_per_assembled_chunk); run()
            # checks the files against the block length.
            sel = select_files(acqdir, max_blocks=args.max_blocks, files_per_block=ntime // 1024)
            if sel.report is not None:
                atomic_print(f'{acqdir}: not one valid subacquisition; using the largest\n{sel.report}')
            m = s.run(sel, os.path.join(args.outdir, name))
        except (ValueError, RuntimeError, OSError) as e:
            sys.exit(f'pirate_frb cfrb run_acq: {acqdir}: {e}')

        run = ChimeRunReader(os.path.join(args.outdir, name))
        g = run.global_max()
        p = m['prelude'] or {'nblocks': 0, 'wall_time': 0.0, 'mask_mismatch_samples': []}
        (pm, dm) = (p['mask_mismatch_samples'], m['data']['mask_mismatch_samples'])
        nbad = lambda x: sum(1 for v in x if v)                  # None: no saved masks to compare
        nnone = sum(1 for v in pm + dm if v is None)
        if g is None:
            gmax = 'no steady trigger above zero (every trigger masked, e.g. a run shorter than the startup)'
        else:
            gmax = (f"steady masked global max"
                    f" SNR {g['snr']:.2f} in tree {g['tree']} at DM {g['dm']:.2f},"
                    f" t = {g['time'] - run.t0:.3f} s, width {1000 * g['width']:.1f} ms")
        tmp = m.get('trigger_mask_percentage')
        tm = '' if (tmp is None) else ('; trigger mask after the burn-in: ' + ('no live rows' if tmp['all'] is None else f"{tmp['all']:.3f}%"))
        nw = len(m['inputs'].get('files_without_postpadding') or [])
        dropped = f" (and {nw} files without postpadding, not processed)" if nw else ''
        atomic_print(f"{name}: {m['nchunks']} blocks{dropped} after a prelude of {p['nblocks']},"
                     f" {p['wall_time']:.1f} + {m['data']['wall_time']:.1f} s; masks differ from"
                     f" the saved ones in {nbad(pm)} prelude and {nbad(dm)} data blocks"
                     + (f" ({nnone} blocks had no saved masks to compare);" if nnone else ";")
                     + f" {gmax}{tm}")


####################################   cfrb compare_runs command  ###################################


def parse_cfrb_compare_runs(subparsers):
    from .chimefrb.run_helpers import DEFAULT_THRESHOLDS

    help_text = "Compare two runs of the same data, by pirate ('cfrb run_acq') or the old pipeline (02-run-oldpipe.py)"
    description = """Compares two searches of the same data, beam by beam, and prints one fixed report.

A and B are run directories, or directories of them (one per beam, paired by name). Each is
pirate's ('pirate_frb cfrb run_acq') or the old CHIME pipeline's (misc/chimefrb/02-run-oldpipe.py),
and any pair works: the old pipeline against pirate, pirate against pirate (other configs, flags
or seeds), the old pipeline against itself. Differences are information, not failures: the exit
status is 1 only if the runs cannot be compared (not of the same files, or trees that do not nest
in a common grid).

Two runs of the same files can differ in length: a pirate run whose RFI chain has postpadding
('run_acq --nt-postpadding') does not process the last block of its files, so it has one chunk
fewer than a run without. If the shorter run's files are the first files of the longer one's,
the runs are compared over the chunks both have, and the report's header says how many chunks
were left out.

The report:
  - what each side is, and the trees of each;
  - identity: two pirate runs of the same config, flags, seed and files are identical (their
    files byte for byte, apart from snrmap.asdf's provenance), and the report then says so and
    stops (unless -v);
  - the front end: the RFI masks (rfimask.npy), the mask filler's state W_f and V_f (filler.npy),
    and the variance record;
  - startup: per DM bin, the first chunk from which each run is live;
  - triggers, cell by cell: each run's live triggers are reduced to a common grid (the coarsest
    DM and time cells of any tree, into which every tree's coarse cells nest), compared over the
    cells live in both;
  - triggers, event by event: connected groups of grid cells above each threshold, matched
    between the runs, and each unmatched event given the first cause that applies:
      near threshold  the event exceeds the other run's maximum nearby by less than the floor
                      (needs --floor);
      startup         the other run has no live trial of the winning width at the event's DM yet;
      trigger mask    it has started there, but is not live for that width in the event's chunk;
      normalization   the two runs' weights for the winning trial differ from their usual ratio
                      (their running median) by more than the weight floor of the band compared,
                      in the direction that explains the miss (needs --floor);
      front end       the RFI masks differ in a chunk under the event's dispersion sweep;
      band            the winning trial's band (a subband) is one the other run does not search;
      unexplained;
  - the weights: the ratio of the two runs' weights for the same trial, over its running median;
  - the trigger mask: each run's own measure, and a common one on the grid (each trial counted
    from its own first live chunk);
  - with --pulsar, its pulses, matched between the runs.

--floor A1 B1 (repeatable) names two runs of one code that differ only in the random numbers the
mask filler puts under the mask (e.g. two seeds of pirate, or two runs of the old pipeline): the
95th percentiles of their events' SNR difference (each event of either run against the other's
maximum nearby, per threshold) and of their weights' normalized ratio (per band) are the floors
of the causes above, the larger over the pairs.
To print one pair's floors, give it as its own floor pair: compare_runs A1 B1 --floor A1 B1."""
    parser = subparsers.add_parser("compare_runs", help=help_text, description=description,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.set_defaults(func=cfrb_compare_runs)
    parser.add_argument('a', metavar='A', help='a run directory, or a directory of run directories (one per beam)')
    parser.add_argument('b', metavar='B', help='the same, for the other side')
    parser.add_argument('--floor', nargs=2, action='append', default=[], metavar=('A1', 'B1'),
                        help='two run sets of one code that differ only in their random fill (repeatable; the larger floor is used)')
    parser.add_argument('--thresholds', type=float, nargs='+', default=list(DEFAULT_THRESHOLDS), metavar='T',
                        help='event thresholds (default: %(default)s)')
    parser.add_argument('--pulsar', type=float, nargs=2, default=None, metavar=('DM', 'PERIOD'),
                        help='compare the pulses of a pulsar of this DM and period (seconds)')
    parser.add_argument('--beams', nargs='+', default=None, metavar='NAME', help='only these beams (e.g. beam_2121)')
    parser.add_argument('-j', '--nproc', type=int, default=4, help='beams compared in parallel processes (default 4)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='more detail: the largest unmatched events with both runs\' winners, chunk lists, matched pulses;'
                             ' and the whole report for identical runs')


def cfrb_compare_runs(args):
    """A thin layer over pirate_frb.chimefrb.compare_runs.compare_runs()."""
    from .chimefrb.compare_runs import compare_runs
    from .chimefrb.run_helpers import RunError

    try:
        status = compare_runs(args.a, args.b, floors=[tuple(x) for x in args.floor], thresholds=args.thresholds,
                              pulsar=(tuple(args.pulsar) if args.pulsar else None), beams=args.beams,
                              nproc=args.nproc, verbose=args.verbose)
    except RunError as e:
        sys.exit(f'pirate_frb cfrb compare_runs: {e}')
    sys.exit(status)


#####################################   cfrb show_run command  #####################################


def parse_cfrb_show_run(subparsers):
    from .chimefrb.run_helpers import DEFAULT_THRESHOLDS

    help_text = "Report on one run (or one per beam) of pirate ('cfrb run_acq') or the old pipeline (02-run-oldpipe.py)"
    description = """Reports on one run (or one run per beam) of either code, in one fixed report.

RUNSET is a run directory, or a directory of them (one per beam, all of one code and config):
pirate's ('pirate_frb cfrb run_acq') or the old CHIME pipeline's (misc/chimefrb/02-run-oldpipe.py).
It is the one-run counterpart of 'pirate_frb cfrb compare_runs A B', and what both report (the grid,
startup, the trigger mask on the grid, events, a pulsar's pulses) has the same definition in both.
Numbers are reported, not judged: the exit status is 1 only if the runs cannot be read, or the
beams are not of one code and config.

Each section gives the totals over beams first, then a line per beam:
  - what the run is, its trees, the grid (the coarsest DM and time cells of its trees, into which
    every tree's coarse cells nest), the data, and for pirate with postpadding, the files not
    processed (the last block, which has no data after it);
  - cost, from the manifest: pirate's wall time of the prelude and of the data, per block against
    the block's duration, the running estimator's time per block, GPU memory and disk; bonsai's
    wall time, time per chunk and peak RSS;
  - the front end: the percentage of mask samples that the RFI chain masks (rfimask.npy), and for
    pirate, the blocks where its mask differs from the one saved in the files;
  - startup: per DM bin (8 per DM range of the grid), the first chunk in which the run is live at
    the bin's grid rows, for every trial ("fully live") or some trial; for pirate, also the running
    estimator's first prediction and first estimate per estimator DM bin;
  - normalization (pirate): nmsq, the variance of the SNR per weight element (1 = normalized on
    noise), per tree, DM bin, subband and profile, from each weight cell's first live chunk on and
    where its outputs are steady; the scatter of the estimator's bin weights Omega over chunks, and
    how often ChimeTreeAdapter.weights() set a negative extrapolation to 0;
  - the trigger mask: the code's own trigger_mask_percentage(), and the common measure on the grid
    (each trial counted from its own first live chunk at a grid row);
  - triggers: events (connected groups of grid cells at or above a threshold) per hour of live data
    (the time in which some trial is live at a grid row), per DM range; each beam's global maximum,
    with its winning trial decoded;
  - with --pulsar, its pulses: the count, the brightest, the median SNR, and the median DM of the
    winning triggers minus the pulsar's."""
    parser = subparsers.add_parser("show_run", help=help_text, description=description,
                                   formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.set_defaults(func=cfrb_show_run)
    parser.add_argument('runset', metavar='RUNSET', help='a run directory, or a directory of run directories (one per beam)')
    parser.add_argument('--thresholds', type=float, nargs='+', default=list(DEFAULT_THRESHOLDS), metavar='T',
                        help='event thresholds (default: %(default)s)')
    parser.add_argument('--pulsar', type=float, nargs=2, default=None, metavar=('DM', 'PERIOD'),
                        help='report the pulses of a pulsar of this DM and period (seconds)')
    parser.add_argument('--beams', nargs='+', default=None, metavar='NAME', help='only these beams (e.g. beam_2121)')
    parser.add_argument('-j', '--nproc', type=int, default=4, help='beams read in parallel processes (default 4)')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='more detail: the 10th and 90th percentiles of nmsq, the blocks where the masks differ, the'
                             ' estimator\'s startup per beam, the largest events with their winners, every pulse')


def cfrb_show_run(args):
    """A thin layer over pirate_frb.chimefrb.show_run.show_run()."""
    from .chimefrb.run_helpers import RunError
    from .chimefrb.show_run import show_run

    try:
        status = show_run(args.runset, thresholds=args.thresholds, pulsar=(tuple(args.pulsar) if args.pulsar else None),
                          beams=args.beams, nproc=args.nproc, verbose=args.verbose)
    except RunError as e:
        sys.exit(f'pirate_frb cfrb show_run: {e}')
    sys.exit(status)


#########################################   rpc subcommands  ########################################


def parse_rpc(subparsers):
    """The 'rpc' group: clients that talk to a running FrbServer over gRPC."""
    help_text = "Subcommand for sending RPCs (e.g. status, file-writes) to a running FrbServer (see rpc --help)"
    sub = _add_group(subparsers, "rpc", help_text)
    parse_rpc_status(sub)
    parse_rpc_rand_write(sub)
    parse_rpc_start_stream(sub)
    parse_rpc_cancel_stream(sub)
    parse_rpc_show_streams(sub)


########################################   rpc status command  ######################################


def parse_rpc_status(subparsers):
    help_text = "Connect to FrbServer(s) and stream status + filenames"
    parser = subparsers.add_parser("status", help=help_text, description=help_text)
    parser.set_defaults(func=rpc_status)
    parser.add_argument('server_addresses', nargs='+', metavar='ADDRESS', help='Server address(es) (e.g. 127.0.0.1:6000)')


def rpc_status(args):
    from .run_rpc_status import run_rpc_status
    run_rpc_status(args.server_addresses)


######################################   rpc rand_write command  ####################################


def parse_rpc_rand_write(subparsers):
    help_text = "Send write_files RPC to FrbServer(s) with random beams/time range"
    parser = subparsers.add_parser("rand_write", help=help_text, description=help_text)
    parser.set_defaults(func=rpc_rand_write)
    parser.add_argument('server_addresses', nargs='+', metavar='ADDRESS', help='Server address(es) (e.g. 127.0.0.1:6000)')


def _rpc_rand_write_one(addr):
    """Send a write_files RPC to a single FrbServer."""

    import datetime
    from .rpc import FrbSearchClient

    client = FrbSearchClient(addr)
    atomic_print(f"[{addr}] Connected")

    try:
        # Get XEngine metadata to obtain beam IDs. client.beam_ids / xengine_metadata_yaml
        # raise RuntimeError until the server has received metadata.
        try:
            beam_ids = list(client.beam_ids)
        except RuntimeError:
            atomic_print(f"[{addr}] Error: metadata not yet available")
            return

        nbeams = len(beam_ids)
        atomic_print(f"[{addr}] Got metadata: {nbeams} beams, beam_ids={beam_ids}")

        # seq_per_chunk (fpga seqs per time chunk) = time_samples_per_chunk *
        # seq_per_frb_time_sample. The former comes from GetConfig, the latter
        # from the X-engine metadata. Used to convert our chunk range (derived
        # from the ring-buffer frame-id counters below) into the fpga-seq range
        # that write_files expects.
        seq_per_chunk = client.config.time_samples_per_chunk * client.xengine_metadata_yaml['seq_per_frb_time_sample']

        # Select random subset of beam IDs (1 to min(nbeams, 3)).
        n = random.randint(1, min(nbeams, 3))
        selected_beams = random.sample(beam_ids, n)
        atomic_print(f"[{addr}] Selected {n} beams: {selected_beams}")

        # Loop until we have frames available.
        while True:
            status = client.get_status()
            rb_reaped    = status.rb_reaped
            rb_processed = status.rb_processed

            # Convert frame IDs to time_chunk_index range.
            # frame_id = time_chunk_index * nbeams + beam_index
            # So time_chunk_index = frame_id // nbeams
            # rb_t0: first fully available time chunk (round up)
            # rb_t1: last available time chunk + 1 (round down)
            # Upper bound is rb_processed (not rb_end): frames in
            # [rb_processed, rb_end) are not rpc-writeable.
            rb_t0 = (rb_reaped    + nbeams - 1) // nbeams  # round up
            rb_t1 =  rb_processed // nbeams                # round down

            atomic_print(f"[{addr}] Status: rb_reaped={rb_reaped}, rb_processed={rb_processed} -> time_chunk_index range [{rb_t0}, {rb_t1})")

            if rb_t0 >= rb_t1:
                dt = pirate_pybind11.constants.default_print_cadence_sec
                atomic_print(f"[{addr}] No frames available yet, sleeping {dt}s...")
                time.sleep(dt)
                continue

            break

        # Choose random time range: rb_t0 <= t0 < t1 <= rb_t1, with 1 <= (t1-t0) <= 3.
        max_range = min(3, rb_t1 - rb_t0)
        range_size = random.randint(1, max_range)
        t0 = random.randint(rb_t0, rb_t1 - range_size)
        t1 = t0 + range_size

        atomic_print(f"[{addr}] Requesting time_chunk_index range [{t0}, {t1})")

        # Send write_files RPC. Convert the chunk range [t0, t1) to the
        # half-open fpga-seq range [t0*seq_per_chunk, t1*seq_per_chunk) that
        # write_files expects. Files land in {nfs_root}/rand_write_{date}_{time}/.
        acqdir = 'rand_write_' + datetime.datetime.now().strftime('%y_%m_%d_%H%M%S')
        filenames = client.write_files(
            beams=selected_beams,
            fpga_seq_start=t0 * seq_per_chunk,
            fpga_seq_end=t1 * seq_per_chunk,
            acqdir=acqdir
        )

        atomic_print(f"[{addr}] write_files returned {len(filenames)} filenames:")
        for fn in filenames:
            atomic_print(f"[{addr}]   {fn}")

    finally:
        client.close()


def rpc_rand_write(args):
    for addr in args.server_addresses:
        _rpc_rand_write_one(addr)


##############################   multi-server stream commands  ######################################
#
# rpc_start_stream / rpc_show_streams / rpc_cancel_stream each take one or more server
# addresses and treat the collection as a single "super-server": each FrbServer processes
# a DISJOINT set of beams, and the CLI routes (-b) / fans out (-B, -A) / loops so the user
# sees one logical stream namespace across all servers.


def _stream_clients(addresses):
    """Open an FrbSearchClient per address; returns a list of (addr, client).

    The caller is responsible for closing them (see the finally blocks below)."""
    from .rpc import FrbSearchClient
    return [(addr, FrbSearchClient(addr)) for addr in addresses]


def _rpc_error_str(e):
    """Human-readable message from a grpc.RpcError.

    Unary-call errors are grpc.Call and carry the server's message in .details();
    fall back to str()."""
    details = getattr(e, "details", None)
    return details() if callable(details) else str(e)


def parse_rpc_start_stream(subparsers):
    help_text = ("Send StartStream RPC to one or more FrbServers (write data to disk as it is "
                 "received). Multiple addresses act as one 'super-server'.")
    parser = subparsers.add_parser("start_stream", help=help_text, description=help_text)
    parser.set_defaults(func=rpc_start_stream)
    parser.add_argument('server_addresses', nargs='+', metavar='ADDRESS',
                        help='Server address(es) (e.g. 127.0.0.1:6000); multiple = one super-server')
    parser.add_argument('-s', '--stem', default='stream',
                        help='Filename stem; the CLI sets stream_name == acqdir == '
                             '"{stem}_{date}_{time}", shared across all servers '
                             '(default stem "stream", e.g. stream_26_07_07_143052)')
    parser.add_argument('-b', '--beam-id', type=int, action='append', metavar='BEAM_ID',
                        help='Beam id to stream (repeatable), routed to the server that owns it; '
                             'either -b or -B must be specified')
    parser.add_argument('-B', '--all-beams', action='store_true',
                        help='Stream all beams; starts a stream on every server with its full beam list')
    parser.add_argument('-d', type=float, default=None, metavar='DURATION_SECONDS', dest='duration',
                        help='Stream duration in seconds; either -d or -D must be specified')
    parser.add_argument('-D', '--no-duration', action='store_true',
                        help='Run indefinitely (fpga_seq_end = 2^63 - 1)')


def rpc_start_stream(args):
    import datetime
    import grpc

    if bool(args.beam_id) == bool(args.all_beams):
        raise RuntimeError("rpc_start_stream: specify exactly one of -b/--beam-id or -B/--all-beams")
    if (args.duration is not None) == bool(args.no_duration):
        raise RuntimeError("rpc_start_stream: specify exactly one of -d or -D/--no-duration")
    if (args.duration is not None) and (args.duration <= 0):
        raise RuntimeError(f"rpc_start_stream: duration must be positive (got {args.duration})")

    clients = _stream_clients(args.server_addresses)

    try:
        # Phase 1: query every server up front. show_streams() fails cleanly if a
        # server hasn't locked onto the X-engine stream yet, and returns its
        # current fpga position (for -d) and its beam list (for -B / routing). We
        # need ALL beam lists before routing -b, so any failure here is fatal --
        # nothing has been started, so no partial super-server stream is left behind.
        infos = []   # list of (addr, client, show_streams_response)
        for addr, client in clients:
            try:
                infos.append((addr, client, client.show_streams()))
            except grpc.RpcError as e:
                raise RuntimeError(
                    f"rpc_start_stream: server {addr} is not ready ({_rpc_error_str(e)}); "
                    "no streams were started") from e

        # Phase 2: decide each target server's beam subset -> list of (addr, client, ss, beams).
        if args.all_beams:
            # -B: every server streams its own full beam list.
            targets = [(addr, client, ss, list(ss.beam_ids)) for (addr, client, ss) in infos]
        else:
            # -b: route each requested beam to the server that owns it (servers
            # process disjoint beam sets), then group by owning server preserving
            # the order beams were given on the command line.
            beam_to_server = {b: (addr, client, ss)
                              for (addr, client, ss) in infos for b in ss.beam_ids}
            missing = [b for b in args.beam_id if b not in beam_to_server]
            if missing:
                raise RuntimeError(
                    f"rpc_start_stream: beam id(s) {missing} are not processed by any of the given "
                    f"servers (available beams: {sorted(beam_to_server)})")
            grouped = {}   # addr -> (addr, client, ss, [beams])
            for b in args.beam_id:
                addr, client, ss = beam_to_server[b]
                grouped.setdefault(addr, (addr, client, ss, []))[3].append(b)
            targets = list(grouped.values())

        # Generate ONE stream_name/acqdir, shared across all target servers, so a
        # multi-server event lands in a single acqdir. (If each server defaulted
        # stream_name=None, each would generate a different timestamp.) The CLI
        # keeps stream_name == acqdir == "{stem}_{date}_{time}"; the date format
        # mirrors FrbSearchClient.start_stream's default (with a caller-chosen stem).
        stream_name = args.stem + '_' + datetime.datetime.now().strftime('%y_%m_%d_%H%M%S')

        # Phase 3: start one stream per target server (fpga_seq_end is per-server,
        # since each server has its own current_fpga_seq).
        had_error = False
        for (addr, client, ss, beams) in targets:
            if args.no_duration:
                fpga_seq_end, end_str = None, "indefinite"     # "run indefinitely"
            else:
                dt_ns_per_seq = client.xengine_metadata_yaml['dt_ns_per_seq']
                fpga_seq_end = ss.current_fpga_seq + round(args.duration * 1.0e9 / dt_ns_per_seq)
                end_str = str(fpga_seq_end)
            try:
                sn, acqdir = client.start_stream(
                    beams, stream_name=stream_name, acqdir=stream_name,
                    fpga_seq_end=fpga_seq_end,   # fpga_seq_start defaults to 0 ("start asap")
                )
            except grpc.RpcError as e:
                had_error = True
                atomic_print(f"[{addr}] ERROR: {_rpc_error_str(e)}", fd=2)
                continue
            atomic_print(f"[{addr}] started stream stream_name={sn!r}")
            atomic_print(f"[{addr}]   acqdir = {acqdir!r}")
            atomic_print(f"[{addr}]   beam_ids = {beams}")
            atomic_print(f"[{addr}]   fpga_seq range = [0, {end_str})")

        if had_error:
            sys.exit(1)
    finally:
        for _, client in clients:
            client.close()


##################################   rpc cancel_stream command  #####################################


def parse_rpc_cancel_stream(subparsers):
    help_text = ("Send CancelStream RPC to one or more FrbServers. Multiple addresses act as one "
                 "'super-server' (cancels loop over all servers).")
    parser = subparsers.add_parser("cancel_stream", help=help_text, description=help_text)
    parser.set_defaults(func=rpc_cancel_stream)
    parser.add_argument('server_addresses', nargs='+', metavar='ADDRESS',
                        help='Server address(es) (e.g. 127.0.0.1:6000); multiple = one super-server')
    parser.add_argument('-a', '--stream-name', default=None, metavar='STREAM_NAME',
                        help='Cancel the stream with this stream_name, on every server that has it')
    parser.add_argument('-A', '--all', action='store_true', dest='cancel_all',
                        help='Cancel all active streams on every server')


def rpc_cancel_stream(args):
    import grpc
    from .rpc.grpc import frb_search_pb2

    if bool(args.stream_name) == bool(args.cancel_all):
        raise RuntimeError("rpc_cancel_stream: specify exactly one of -a/--stream-name or -A/--all")

    clients = _stream_clients(args.server_addresses)
    had_error = False

    try:
        if args.cancel_all:
            # -A: cancel every active stream on every server.
            for addr, client in clients:
                try:
                    n = client.cancel_stream(cancel_all=True)
                    atomic_print(f"[{addr}] cancelled {n} stream(s)")
                except grpc.RpcError as e:
                    had_error = True
                    atomic_print(f"[{addr}] ERROR: {_rpc_error_str(e)}", fd=2)
        else:
            # -a NAME: cancel the named stream wherever it is ACTIVE. We check
            # show_streams() first (rather than catching a per-server "not found"
            # error) so a name that exists on no server is a single clear error
            # rather than a pile of per-server failures.
            name = args.stream_name
            found = False
            for addr, client in clients:
                try:
                    ss = client.show_streams()
                except grpc.RpcError as e:
                    had_error = True
                    atomic_print(f"[{addr}] ERROR: {_rpc_error_str(e)}", fd=2)
                    continue
                if not any(i.args.stream_name == name and
                           i.status == frb_search_pb2.STREAM_STATUS_ACTIVE
                           for i in ss.streams):
                    continue
                found = True
                try:
                    n = client.cancel_stream(stream_name=name)
                    atomic_print(f"[{addr}] cancelled {n} stream(s) named {name!r}")
                except grpc.RpcError as e:
                    had_error = True
                    atomic_print(f"[{addr}] ERROR: {_rpc_error_str(e)}", fd=2)
            if not found and not had_error:
                raise RuntimeError(
                    f"rpc_cancel_stream: no server has an active stream named {name!r} "
                    f"(servers: {', '.join(args.server_addresses)})")
    finally:
        for _, client in clients:
            client.close()

    if had_error:
        sys.exit(1)


###################################   rpc show_streams command  #####################################


def parse_rpc_show_streams(subparsers):
    help_text = ("Send ShowStreams RPC to one or more FrbServers and print the responses. "
                 "Multiple addresses act as one 'super-server' (loops over all servers).")
    parser = subparsers.add_parser("show_streams", help=help_text, description=help_text)
    parser.set_defaults(func=rpc_show_streams)
    parser.add_argument('server_addresses', nargs='+', metavar='ADDRESS',
                        help='Server address(es) (e.g. 127.0.0.1:6000); multiple = one super-server')


def rpc_show_streams(args):
    import datetime
    import grpc
    from .rpc.grpc import frb_search_pb2

    ACTIVE = frb_search_pb2.STREAM_STATUS_ACTIVE
    INDEF = 2**63 - 1   # fpga_seq_end sentinel for "run indefinitely"

    def fmt_time(unix_ns):
        if unix_ns == 0:
            return "-"
        return datetime.datetime.fromtimestamp(unix_ns * 1.0e-9).strftime('%Y-%m-%d %H:%M:%S')

    def fmt_duration(sec):
        sec = max(0, int(round(sec)))
        if sec < 60:
            return f"{sec}s"
        m, s = divmod(sec, 60)
        if m < 60:
            return f"{m}m{s:02d}s"
        h, m = divmod(m, 60)
        return f"{h}h{m:02d}m"

    def print_server(addr, ss, dt_ns_per_seq):
        n_listed_inactive = sum(1 for i in ss.streams if i.status != ACTIVE)
        atomic_print(f"[{addr}] current_fpga_seq = {ss.current_fpga_seq}")
        atomic_print(f"[{addr}] beam_ids = {list(ss.beam_ids)}")
        atomic_print(f"[{addr}] num_deactivated_streams = {ss.num_deactivated_streams}"
                     f" ({n_listed_inactive} retained in history)")

        if not ss.streams:
            atomic_print(f"[{addr}] no active or recently-deactivated streams")

        for info in ss.streams:
            a = info.args
            # "STREAM_STATUS_ACTIVE" -> "active", etc.
            status = frb_search_pb2.StreamStatus.Name(info.status)
            status = status.removeprefix('STREAM_STATUS_').lower()
            if (info.status != ACTIVE) and info.cancelled:
                status += " (cancelled)"
            end_str = "indefinite" if (a.fpga_seq_end == INDEF) else str(a.fpga_seq_end)
            # For an active, finite-duration stream, show the estimated wall-clock
            # time until its end fpga_seq is processed. Data flows in real time, so
            # (remaining fpga-seqs) * dt_ns_per_seq ~= seconds left. This is
            # independent of fpga_seq_start, so it makes no assumption about how
            # the caller set the range's start.
            remaining = ""
            if (info.status == ACTIVE) and (a.fpga_seq_end != INDEF):
                remaining_sec = (a.fpga_seq_end - ss.current_fpga_seq) * dt_ns_per_seq * 1.0e-9
                remaining = f" (~{fmt_duration(remaining_sec)} remaining)"
            atomic_print(f"[{addr}] stream stream_name={a.stream_name!r}:")
            atomic_print(f"[{addr}]   status = {status}")
            atomic_print(f"[{addr}]   acqdir = {a.acqdir!r}")
            atomic_print(f"[{addr}]   beam_ids = {list(a.beam_ids)}")
            atomic_print(f"[{addr}]   fpga_seq range = [{a.fpga_seq_start}, {end_str}){remaining}")
            atomic_print(f"[{addr}]   started = {fmt_time(info.started_at_unix_ns)}, "
                         f"deactivated = {fmt_time(info.deactivated_at_unix_ns)}")
            atomic_print(f"[{addr}]   files: queued = {info.num_files_queued}, "
                         f"written = {info.num_files_written}, errored = {info.num_files_errored}")

    clients = _stream_clients(args.server_addresses)
    had_error = False

    try:
        for i, (addr, client) in enumerate(clients):
            if i > 0:
                atomic_print("\n")   # blank line between per-server blocks
            try:
                ss = client.show_streams()
                # dt_ns_per_seq (for "time remaining") is only needed when some
                # active stream has a finite end; fetch it lazily to skip an extra
                # RPC otherwise. client.xengine_metadata_yaml is cached and is
                # available here -- show_streams() and the metadata both require
                # the server to have received X-engine metadata.
                need_dt = any((s.status == ACTIVE) and (s.args.fpga_seq_end != INDEF)
                              for s in ss.streams)
                dt = client.xengine_metadata_yaml['dt_ns_per_seq'] if need_dt else None
                print_server(addr, ss, dt)
            except grpc.RpcError as e:
                had_error = True
                atomic_print(f"[{addr}] ERROR: {_rpc_error_str(e)}", fd=2)
    finally:
        for _, client in clients:
            client.close()

    if had_error:
        sys.exit(1)


#####################################   dev random_kernels command  #####################################


def parse_random_kernels(subparsers):
    help_text = "A utility for maintaining makefile_helper.py"
    parser = subparsers.add_parser("random_kernels", help=help_text, description=help_text)
    parser.set_defaults(func=random_kernels)
    parser.add_argument('-n', type=int, default=20, help='Number of random kernels to print (default 20)')
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument('--pf', action='store_true', help='Print random PeakFinder kernel params')
    kind.add_argument('--cdd2', action='store_true', help='Print random CoalescedDdKernel2 kernel params')
    kind.add_argument('--pfwr', action='store_true', help='Print random PfWeightReader kernel params')


def random_kernels(args):
    import numpy

    randi = lambda *a: int(numpy.random.randint(*a))

    if args.pf:
        atomic_print('# (dtype, subband_counts, K, Wmax, Dcore, Dout, Tinner)')

        for _ in range(args.n):
            nbits = 32 // randi(1,3)
            Dcore = 32 // nbits
            Dout = Dcore
            Tinner = 1

            for _ in range(5):
                n = randi(4)
                if n == 0:
                    Tinner *= 2
                if n == 1:
                    Dcore *= 2
                if 1 <= n <= 2:
                    Dout *= 2
            
            Wmax = 2**randi(5)
            subband_counts = core.FrequencySubbands.make_random_subband_counts()
            K = randi(5)   # extra-DM bits; the standalone kernel accepts any K >= 0
            atomic_print(f"('fp{nbits}', {list(subband_counts)}, {K}, {Wmax}, {Dcore}, {Dout}, {Tinner})")

    if args.cdd2:
        # NOTE no Dcore/Dout: a cdd2 kernel's Dout is pinned to 2^dd_rank1 and its Dcore to
        # min(Dout,8). See cuda_generator.cdd2_dout(). (The --pf branch above still prints
        # both, since standalone PeakFinder kernels have an independent Dout.)
        #
        # EVERY ROW PRINTED HERE IS BUILDABLE. A cdd2 row has to satisfy constraints that
        # live in three different places -- the Dedisperser/PeakFinder constructors,
        # FrequencySubbands.restrict_subband_counts(), and the Dout invariant -- so this
        # draws within cuda_generator's bounds and then checks the result with
        # cuda_generator.check_cdd2_row(), the same function makefile_helper.py calls on the
        # rows it consumes. Do not re-derive a bound here; ask cuda_generator for it.
        from .cuda_generator import max_cdd2_tinner, check_cdd2_row

        atomic_print("# (dtype, dd_rank, Wmax, Tinner, subband_counts, num_early_triggers)")

        for _ in range(args.n):
            nbits = 32 // randi(1,3)
            dtype = f'fp{nbits}'
            Wmax = 2**randi(5)

            # Currently, cdd2 assumes dd_rank >= 3
            dd_rank_max = randi(3,9)
            dd_rank_min = max(dd_rank_max-1, 3)

            # PeakFinder requires Dout*Tinner <= 32*SW, and Dout follows dd_rank, so the
            # bound is tightest at the LARGEST dd_rank in the row (fp32 dd_rank 8 admits
            # only Tinner <= 2).
            # max_cdd2_tinner() returns a power of two, so bit_length() is log2 + 1.
            Tinner = 2**randi(max_cdd2_tinner(dtype, dd_rank_max).bit_length())

            # subband_counts is a CONFIG's frequency_subband_counts, so it must satisfy
            # pf_rank <= dd_rank1 at the SMALLEST dd_rank of the row (every larger one is
            # implied), and must survive restriction by every et_level emitted.
            #
            # DRAW pf_rank, rather than always taking the maximum. A kernel with
            # pf_rank < dd_rank1 emits (dd_rank1 - pf_rank) "extra DM" bits per warp, and
            # taking the maximum here means that code path is only ever reached via early
            # triggers -- so xdm_rank 3 and 4 were unreachable, and half the kernels drawn
            # had xdm_rank 0. (Short subband_counts became legal after this function was
            # written, and it was never updated.)
            #
            # Safe at every early-trigger level: restrict_subband_counts() drops pf_rank by
            # one per level while dd_rank1 = ceil(dd_rank/2) drops by one every OTHER level,
            # so pf_rank <= dd_rank1 at et_level 0 implies it everywhere above.
            dd_rank1_min = (dd_rank_min + 1) // 2
            subband_counts = core.FrequencySubbands.make_random_subband_counts(randi(0, dd_rank1_min + 1))

            for dd_rank in range(dd_rank_min, dd_rank_max+1):
                # The early-trigger levels of a row are 0..num_early_triggers, CONTIGUOUS,
                # exactly as for a DedispersionConfig primary tree. So find the largest N
                # for which every level up to N is usable, by walking up and stopping at the
                # first failure -- the same thing DedispersionConfig::make_random() does.
                # (restrict_subband_counts() is not monotone in et_level, so this is not the
                # same as the largest individually-usable level.)
                net_max = 0
                while (net_max + 1 <= dd_rank - 3) and \
                      core.FrequencySubbands.can_early_trigger(list(subband_counts), net_max + 1):
                    net_max += 1

                num_early_triggers = randi(0, net_max + 1)

                # Belt and braces: the draws above are meant to guarantee this, so a failure
                # here is a bug in them rather than a bad roll.
                err = check_cdd2_row(dtype, dd_rank, Wmax, Tinner, list(subband_counts),
                                     num_early_triggers)
                assert err is None, f'random_kernels --cdd2 generated an unbuildable row: {err}'

                s = '     # continuation' if (dd_rank > dd_rank_min) else ''
                atomic_print(f"('{dtype}', {dd_rank}, {Wmax}, {Tinner}, {list(subband_counts)},"
                             f" {num_early_triggers}),{s}")

    if args.pfwr:
        atomic_print('# (dtype, subband_counts, K, Dcore, P, Tinner)')
        
        for _ in range(args.n):
            nbits = 32 // randi(1,3)
            rank = randi(2,5)
            Tinner_log = randi(6)
            Dcore_log = randi(6-Tinner_log) + (32//nbits) - 1
            P = randi(1,15)
            subband_counts = core.FrequencySubbands.make_random_subband_counts()
            K = randi(5)   # extra-DM bits
            atomic_print(f"('fp{nbits}', {tuple(subband_counts)}, {K}, {2**Dcore_log}, {P}, {2**Tinner_log})")


######################################  run server command  #####################################


def parse_run_server(subparsers):
    help_text = "Start FRB server(s) from an frb_server .yml file and a dedispersion .yml file"
    description = (help_text + ". By default, each server runs the bowtie grouper in-process, "
                   "and sends its events to the sifter at the server yaml's sifter_ip_addr.")
    parser = subparsers.add_parser("server", help=help_text, description=description)
    parser.set_defaults(func=run_server_command)
    parser.add_argument('server_config', help='Path to FrbServer YAML config file')
    parser.add_argument('dedispersion_config', help='Path to DedispersionConfig YAML file')
    parser.add_argument('-p', '--processing-delay', type=float, default=0.0, metavar='SECONDS',
                        help='Artificial per-frame delay in the processing thread '
                             '(seconds; default 0). Used to simulate slow GPU work '
                             'for testing FakeXEngine pacing.')
    parser.add_argument('-w', '--write-delay', type=float, default=0.0, metavar='SECONDS',
                        help='Artificial delay (seconds; default 0) applied by the '
                             'FileWriter to every SSD->NFS copy. Used to simulate a '
                             'slow NFS mount, for testing the file-writing backlog '
                             'seen by write_files / start_stream.')
    grouper_group = parser.add_mutually_exclusive_group()
    grouper_group.add_argument('-G', '--no-grouper', action='store_true',
                               help='Run without a grouper.')
    grouper_group.add_argument('-x', '--external-grouper', action='store_true',
                               help="Use an external grouper process ('pirate_frb run grouper', "
                                    "which runs the dedispersion config's grouper, or e.g. with "
                                    "-c configs/grouper/toy.yml another one) at the server yaml's "
                                    "grouper_ip_addrs, instead of the in-process grouper. Needed "
                                    "for a python grouper (e.g. 'toy', 'two_stage').")
    parser.add_argument('-D', '--no-dedispersion', action='store_true',
                        help='Skip ALL GPU work in the processing thread: data '
                             'is not even copied host->GPU, and no dequantization '
                             'or dedispersion kernels run. The '
                             'receive/assemble/ringbuf path still runs in full '
                             '(the dedisperser is still built, just never fed). '
                             "Implies -G; can't be combined with -x. Infrequently "
                             'used corner case.')
    parser.add_argument('-q', '--quiet', action='store_true',
                        help='Suppress the per-chunk "FrbServer: beamset=..." line '
                             '(printed once per fully-processed time chunk).')


def run_server_command(args):
    from .run_server import run_server
    if args.no_grouper:
        grouper = 'none'
    elif args.external_grouper:
        grouper = 'external'
    else:
        grouper = 'in_process'
    run_server(args.server_config, args.dedispersion_config,
               processing_delay_sec=args.processing_delay,
               write_delay_sec=args.write_delay,
               grouper=grouper,
               no_dedispersion=args.no_dedispersion,
               quiet=args.quiet)


######################################  run grouper command  #####################################


def parse_run_grouper(subparsers):
    help_text = ("Grouper process(es): receive an FrbServer's S/N maps (from 'run server -x'), run a grouper"
                 " on them (the FrbServer's, or with -c another one), and send the events to a sifter; the"
                 " grouper prints one line per chunk")
    parser = subparsers.add_parser("grouper", help=help_text, description=help_text)
    parser.set_defaults(func=run_grouper_command)
    parser.add_argument('grouper_addrs', nargs='+', metavar='grouper_addr',
                        help="FrbGrouper listen address(es) 'ip:port' (e.g. 127.0.0.1:7000). "
                             "With more than one, each grouper runs in its own child "
                             "subprocess; if any child exits, the parent and all siblings exit.")
    parser.add_argument('-c', '--grouper', metavar='YAML',
                        help="The grouper to run: any yaml file with a 'grouper:' block, e.g. "
                             "configs/grouper/toy.yml or a dedispersion config. Default: the server's "
                             "grouper (the 'grouper:' block of its dedispersion config).")
    parser.add_argument('-t', '--snr-threshold', type=float, default=None, metavar='SNR_THRESHOLD',
                        help="Override the grouper's S/N threshold (any grouper).")
    parser.add_argument('-d', '--delay', type=float, default=0.0, metavar='SECONDS',
                        help="Toy only: artificial per-chunk delay (seconds) in the grouper, e.g. "
                             "-d 0.001 for a 1 ms delay (default: 0, no delay).")
    parser.add_argument('--histogram', metavar='STEM',
                        help="Toy only: write histograms of steady-state SNR values (all values, plus "
                             "per-(beam, chunk) maxes; warmup values are excluded) to 'STEM.pkl', "
                             "plus a plot 'STEM.pdf', upon termination. With multiple groupers, "
                             "the i-th grouper writes 'STEM<i>.pkl' / 'STEM<i>.pdf' (e.g. "
                             "hist1.pkl, hist2.pkl, ...) so the filenames don't collide.")
    # Exactly one of -s/-S is required.
    sifter_group = parser.add_mutually_exclusive_group(required=True)
    sifter_group.add_argument('-s', '--sifter', metavar='SIFTER_ADDR',
                              help="Report to the FrbSifter at this 'ip:port' (e.g. 127.0.0.1:7500).")
    sifter_group.add_argument('-S', '--no-sifter', action='store_true',
                              help="Run without a sifter (don't send any sifter RPCs).")


def run_grouper_command(args):
    from .run_grouper import run_grouper, select_file_grouper

    # Fail fast (before launching anything), once in the parent rather than once per child: a
    # -c file, and the toy-only flags against it. (Without -c, each grouper checks the
    # producer's grouper after its handshake.)
    if args.grouper is not None:
        select_file_grouper(args.grouper, args.snr_threshold, args.delay, args.histogram)
    # A '.' in the stem means the caller almost certainly passed a filename. (Checked here, not
    # just in run_grouper(), so that a multi-grouper run errors with the original stem, rather
    # than once per child with an index-mangled one.)
    if args.histogram and ('.' in args.histogram):
        raise ValueError(f"run grouper: --histogram takes a filename STEM, got {args.histogram!r} "
                         f"(contains a '.', looks like a full filename). The '.pkl' suffix is appended "
                         f"automatically, with a per-grouper index if there are multiple groupers.")
    # A single grouper runs in this process (no subprocess indirection). With more
    # than one, launch each in its own child process (re-invoking this CLI with a
    # single address), and fail-fast: if any child exits, run_processes() stops the
    # rest. A fresh process (not fork) avoids CUDA-after-fork hazards.
    if len(args.grouper_addrs) == 1:
        run_grouper(args.grouper_addrs[0], grouper_file=args.grouper, sifter_addr=args.sifter,
                    snr_threshold=args.snr_threshold, delay=args.delay, histogram_stem=args.histogram)
        return
    from .utils import run_processes
    # Re-pass exactly one of the (mutually-exclusive, required) sifter flags, and the other flags.
    sifter_flag = ['--sifter', args.sifter] if (args.sifter is not None) else ['--no-sifter']
    base = [sys.executable, '-m', 'pirate_frb', 'run', 'grouper', *sifter_flag, '--delay', str(args.delay)]
    if args.grouper is not None:
        base += ['--grouper', args.grouper]
    if args.snr_threshold is not None:
        base += ['--snr-threshold', str(args.snr_threshold)]
    # Each child gets a distinct histogram stem (STEM1, STEM2, ...), so the
    # '<stem>.pkl' output filenames don't collide.
    cmds = []
    for i, addr in enumerate(args.grouper_addrs, start=1):
        hist_flag = ['--histogram', f'{args.histogram}{i}'] if args.histogram else []
        cmds.append(base + hist_flag + [addr])
    rc = run_processes(cmds)
    if rc:
        sys.exit(rc)


######################################  run offline_dedisperser command  #####################################


def parse_run_offline_dedisperser(subparsers):
    help_text = ("Offline dedispersion of an acqdir of .asdf frames, beam by beam, followed by a grouper (the"
                 " config's, or with -c another one), which prints one line per beam and chunk")
    parser = subparsers.add_parser("offline_dedisperser", help=help_text, description=help_text)
    parser.set_defaults(func=run_offline_dedisperser_command)
    parser.add_argument("acqdir",
                        help="acqdir of frame_b(BEAM)_t(CHUNK).asdf files")
    parser.add_argument("dedispersion_config",
                        help="dedispersion config yaml")
    grouper_group = parser.add_mutually_exclusive_group()
    grouper_group.add_argument("-c", "--grouper", metavar="YAML",
                               help="the grouper to run: any yaml file with a 'grouper:' block, e.g."
                                    " configs/grouper/two_stage.yml (default: the 'grouper:' block of"
                                    " DEDISPERSION_CONFIG)")
    grouper_group.add_argument("-G", "--no-grouper", action="store_true",
                               help="run no grouper: print each chunk's largest coarse_snr ('snr_max') instead")
    parser.add_argument("-t", "--snr-threshold", type=float, default=None, metavar="X",
                        help="override the grouper's S/N threshold (any grouper)")
    parser.add_argument("-e", "--event-file", default=None, metavar="NPZ",
                        help="write every grouper event list to this event file (pirate_frb.event_file), at"
                             " the end. It must not exist, nor be inside ACQDIR")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="also print one line per event, after each chunk line")
    parser.add_argument("--max-chunks", type=int, default=None,
                        help="only process the first N chunks of each beam (default: all)")
    parser.add_argument("--snrmap-dir", default=None, metavar="DIR",
                        help="also write each beam's SNR maps to DIR/snrmap_beam<BEAM>_chunk<FIRST>.asdf"
                             " (format: notes/snrmap_format.md). DIR is created if needed; it must not"
                             " be ACQDIR or inside it")
    parser.add_argument("-g", "--gpu", type=int, default=0, help="GPU to use (default 0)")


def run_offline_dedisperser_command(args):
    from .run_offline_dedisperser import run_offline_dedisperser
    ksgpu.set_cuda_device(args.gpu)
    run_offline_dedisperser(args.acqdir, args.dedispersion_config, max_chunks=args.max_chunks, snrmap_dir=args.snrmap_dir,
                            grouper_file=args.grouper, snr_threshold=args.snr_threshold,
                            no_grouper=args.no_grouper, event_file=args.event_file, verbose=args.verbose)


######################################  run offline_grouper command  #####################################


def parse_run_offline_grouper(subparsers):
    help_text = ("Replay snrmap files through a grouper (the files' own, or with -c another one), which prints"
                 " one line per beam and chunk")
    parser = subparsers.add_parser("offline_grouper", help=help_text, description=help_text)
    parser.set_defaults(func=run_offline_grouper_command)
    parser.add_argument("paths", nargs="+", metavar="PATH",
                        help="a snrmap file, or a directory searched recursively for snrmap*.asdf"
                             " (e.g. a --snrmap-dir of 'run offline_dedisperser', or a CHIME run)")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="also print one line per event, after each chunk line")
    parser.add_argument("-g", "--gpu", type=int, default=0, help="GPU to use (default 0)")
    parser.add_argument("-c", "--grouper", metavar="YAML",
                        help="the grouper to run: any yaml file with a 'grouper:' block, e.g."
                             " configs/grouper/bowtie.yml or configs/grouper/toy.yml (default: the files'"
                             " own grouper; an error if they have none, as CHIME runs don't)")
    parser.add_argument("-t", "--snr-threshold", type=float, default=None, metavar="X",
                        help="override the grouper's S/N threshold (any grouper)")
    parser.add_argument("-e", "--event-file", default=None, metavar="NPZ",
                        help="write every grouper event list to this event file (pirate_frb.event_file), at"
                             " the end. It must not exist")


def run_offline_grouper_command(args):
    from .run_offline_grouper import run_offline_grouper
    ksgpu.set_cuda_device(args.gpu)
    run_offline_grouper(args.paths, grouper_file=args.grouper, snr_threshold=args.snr_threshold,
                        verbose=args.verbose, event_file=args.event_file)


######################################  run toy_sifter command  #####################################


def parse_run_toy_sifter(subparsers):
    help_text = "Toy FrbSifter gRPC server: print a one-line summary of each received message"
    parser = subparsers.add_parser("toy_sifter", help=help_text, description=help_text)
    parser.set_defaults(func=run_toy_sifter_command)
    parser.add_argument('addr', metavar='ADDR',
                        help="Listen address 'ip:port' for the sifter gRPC server "
                             "(e.g. 127.0.0.1:7500; use [::]:7500 or 0.0.0.0:7500 for all interfaces).")


def run_toy_sifter_command(args):
    from .run_toy_sifter import run_toy_sifter
    run_toy_sifter(args.addr)


######################################  run fake_xengine command  #####################################


def parse_run_fake_xengine(subparsers):
    help_text = "Send fake X-engine data to one or more running FrbServers"
    parser = subparsers.add_parser("fake_xengine", help=help_text, description=help_text)
    parser.set_defaults(func=run_fake_xengine_command)
    parser.add_argument('rpc_addrs', nargs='+', metavar='RPC_ADDR',
                        help='One or more "ip:port" strings (one per server, matching the config\'s rpc_ip_addrs)')
    parser.add_argument('-w', '--workers', type=int, default=128,
                        help='Number of worker threads per FakeXEngine (default 128)')
    parser.add_argument('-P', '--unpaced', action='store_true',
                        help='Disable pacing -- send chunks as fast as possible '
                             '(default: pace to stay <=4 chunks ahead of server)')
    parser.add_argument('-N', '--unnormalized', action='store_true',
                        help='Send unnormalized data -- leave scales/offsets '
                             'arbitrary (default: calibrate them to the per-zone '
                             'noise variance)')
    parser.add_argument('-G', '--non-gaussian', action='store_true',
                        help='Fill int4 data with uniform noise over [-8,+7] '
                             '(default: simulated Gaussian noise clamped to '
                             '[-7,+7])')
    parser.add_argument('-j', '--send-junk', action='store_true',
                        help='Randomize+send only the first chunk; send all-zero '
                             'junk for every subsequent chunk (skips per-chunk '
                             'randomization)')
    parser.add_argument('-f', '--frbs', action='store_true',
                        help='Inject simulated FRBs (parameters derived from the '
                             'server GetConfig: max DM, base-tree width, and the '
                             'frequency subbands). Prints one line per injected '
                             'FRB. Incompatible with -N, -G, and -j.')
    parser.add_argument('-g', '--gap', metavar='GAP_SEC', type=float, default=0.0,
                        help='Extra padding (seconds) between consecutive simulated '
                             'FRBs on a beam (default 0). Requires -f.')
    parser.add_argument('-s', '--sifter', metavar='SIFTER_ADDR', default=None,
                        help='Send the simulated FRB events (from_simulator=True) to '
                             'an FrbSifter at this "ip:port". Requires -f.')
    parser.add_argument('--frb-snr', metavar='SNR', type=float, default=30.0, dest='frb_snr',
                        help='Matched-filter SNR of injected simulated FRBs (default 30). '
                             'Requires -f.')


def run_fake_xengine_command(args):
    # FRB injection requires normalized + gaussian data (SimulatedFrameFactory
    # enforces this), and randomizes every chunk -- so it is incompatible with
    # -N/--unnormalized, -G/--non-gaussian, and -j/--send-junk.
    if args.frbs:
        bad = []
        if args.unnormalized: bad.append('-N/--unnormalized')
        if args.non_gaussian: bad.append('-G/--non-gaussian')
        if args.send_junk:    bad.append('-j/--send-junk')
        if bad:
            atomic_print(f"Error: -f/--frbs is incompatible with {', '.join(bad)} "
                         f"(FRB injection requires normalized + gaussian data and "
                         f"randomizes every chunk).", fd=2)
            sys.exit(2)

    # Sending events to a sifter only makes sense when FRBs are being simulated.
    if args.sifter is not None and not args.frbs:
        atomic_print("Error: -s/--sifter requires -f/--frbs (there are no events to send "
                     "without FRB simulation).", fd=2)
        sys.exit(2)

    # An inter-FRB gap only has meaning when FRBs are being simulated.
    if args.gap != 0.0 and not args.frbs:
        atomic_print("Error: -g/--gap requires -f/--frbs (there are no FRBs to space "
                     "without FRB simulation).", fd=2)
        sys.exit(2)
    if args.gap < 0.0:
        atomic_print("Error: -g/--gap must be >= 0 seconds.", fd=2)
        sys.exit(2)

    # An FRB SNR only has meaning when FRBs are being simulated.
    if args.frb_snr != 30.0 and not args.frbs:
        atomic_print("Error: --frb-snr requires -f/--frbs (there are no FRBs to inject "
                     "without FRB simulation).", fd=2)
        sys.exit(2)

    from .run_fake_xengine import run_fake_xengine
    run_fake_xengine(args.rpc_addrs, nworkers=args.workers,
                     paced=not args.unpaced, normalized=not args.unnormalized,
                     gaussian=not args.non_gaussian,
                     send_junk=args.send_junk, simulate_frbs=args.frbs,
                     sifter_addr=args.sifter, frb_gap_sec=args.gap, frb_snr=args.frb_snr)

####################################################################################################


class _PirateParser(argparse.ArgumentParser):
    """ArgumentParser variant with terser invalid-choice errors.

    Swallows argparse's auto-appended '(choose from {...})' in invalid-choice
    errors and points the user at --help instead. Pairs with metavar='command'
    on add_subparsers() so the run-on choices listing also disappears from
    --help / usage."""
    def error(self, message):
        # Strip the "(choose from ...)" suffix argparse appends on
        # invalid-subcommand errors. Wording is fragile across Python
        # versions; falls through harmlessly if argparse changes it.
        message = re.sub(r" \(choose from .*\)$", "", message)
        self.print_usage(sys.stderr)
        sys.stderr.write(f"{self.prog}: error: {message}\n")
        sys.stderr.write(f"For a list of all commands, see '{self.prog} --help'.\n")
        sys.exit(2)


def get_parser():
    """
    Create and return the argument parser for pirate_frb.

    This function is separate from main() so that the docs build can introspect the
    parser without actually parsing command-line arguments: docs/source/conf.py imports
    it, walks the subcommand tree, and captures each format_help() into a cli/*.md page.
    """
    parser = _PirateParser(description="pirate_frb command-line driver (use --help for more info)")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")

    # Declaration order here is what the reader of 'pirate_frb --help' sees, and what the
    # docs build walks (docs/source/conf.py) to lay out the CLI reference. Groups first,
    # then the handful of commands that are not in one.
    parse_run(subparsers)
    parse_rpc(subparsers)
    parse_show(subparsers)
    parse_varmap(subparsers)
    parse_cfrb(subparsers)
    parse_dev(subparsers)

    parse_test(subparsers)
    parse_time(subparsers)
    parse_time_dedisperser(subparsers)

    return parser


def _install_atomic_hooks():
    """Route uncaught-exception output through atomic_print().

    The shutdown cascade is a designed feature (Ctrl-C on the sifter is
    supposed to end with an exception in every upstream process), so
    tracebacks are our most common multi-line output. The interpreter's
    default hooks emit them in many small writes, which interleave both with
    other threads and -- since 'run grouper''s children share the parent's
    stderr -- with other PROCESSES. Formatting each traceback and emitting it
    in a single write fixes both.

    Child subprocesses run 'python -m pirate_frb ...', so they install these
    hooks themselves.
    """
    def _format(exc_type, exc_value, exc_tb, prefix=""):
        return prefix + "".join(traceback.format_exception(exc_type, exc_value, exc_tb))

    def _excepthook(exc_type, exc_value, exc_tb):
        atomic_print(_format(exc_type, exc_value, exc_tb), fd=2)

    def _thread_hook(args):
        if args.exc_type is SystemExit:
            return   # parity with the default threading.excepthook
        name = args.thread.name if args.thread is not None else "<unknown>"
        atomic_print(_format(args.exc_type, args.exc_value, args.exc_traceback,
                             prefix=f"Exception in thread {name}:\n"), fd=2)

    def _unraisable_hook(unraisable):
        # Errors in __del__ / GC callbacks. The object can be mid-teardown, so
        # guard its repr().
        err = unraisable.err_msg or "Exception ignored in"
        try:
            obj = repr(unraisable.object)
        except Exception:
            obj = "<object repr() failed>"
        atomic_print(_format(unraisable.exc_type, unraisable.exc_value,
                             unraisable.exc_traceback, prefix=f"{err}: {obj}\n"), fd=2)

    sys.excepthook = _excepthook
    threading.excepthook = _thread_hook
    sys.unraisablehook = _unraisable_hook


def main():
    _install_atomic_hooks()
    seed_rngs(DEFAULT_SEED)   # 'pirate_frb test' re-seeds from its own --seed / -r flags

    parser = get_parser()
    argcomplete.autocomplete(parser)

    args = parser.parse_args()

    # Every leaf parser set its own handler (parser.set_defaults(func=...) in each parse_*),
    # so there is no dispatch table to keep in step with the parsers. A group parser sets no
    # 'func' of its own, but its subparsers are required=True, so argparse has already errored
    # out before we get here if the user typed a bare group name.
    #
    # The getattr guard is for the one way this can go wrong: a new parse_*() that adds a
    # subcommand but forgets its set_defaults(func=...). Without it that is a bare
    # AttributeError on 'args.func' with no hint of the cause. It cannot be triggered by
    # anything a USER types.
    func = getattr(args, "func", None)
    if func is None:
        atomic_print(f"Internal error: subcommand '{parser.prog} {' '.join(sys.argv[1:])}'"
                     " has no handler. Its parse_*() function is missing a"
                     " parser.set_defaults(func=...) call.", fd=2)
        sys.exit(2)
    func(args)


if __name__ == '__main__':
    main()
