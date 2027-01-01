import os
import re
import numpy as np

from . import utils
from .utils import srange

from .Dtype import Dtype
from .Kernel import Kernel
from .Ringbuf import Ringbuf
from .FrequencySubbands import FrequencySubbands


# Peak-finding kernel parameterization:
#
#  - frequency_subbands  (compile-time)
#  - Dcore               (compile-time)
#  - Dout                (compile-time, also denoted nt_in_per_out)
#  - Wmax                (compile-time, max kernel width)
#  - K                   (compile-time, extra-DM bits; 0 for a standalone kernel)
#  - nt_in               (runtime)
#  - ndm_out_per_wt      (runtime)
#  - nt_in_per_wt        (combination, see below)
#
# Note that there is no 'ndm_in_per_out' parameter, since the "uncoalesced"
# peak-finding kernel doesn't care about input DMs.
#
# A note on 'frequency_subbands' and K: the peak-finder searches (multiplet, extra DM)
# pairs, and indexes them by a single "pair index" j. See the PeakFinder class docstring for
# the definition of j and for what the class uses from frequency_subbands.
#
# Constraints:
#
#   - All of these must be a power of two, except nt_in
#   - nt_in is a multiple of nt_in_per_wt
#   - nt_in is a multiple of (32*SW), where SW = 32/dtype.nbits is the simd width
#   - nt_in_per_wt must be a multiple of Dout (= nt_in_per_out)   (*)
#   - SW <= Dcore <= Dout <= 32
#   - Wmax <= 32
#
# There is also a compile-time parameter 'Tinner' which is derived from 'nt_in_per_wt':
#
#   Tinner = max(32*SW/nt_in_per_wt, 1)             (**)
#
# (In the kernel, Tinner = "number of tw-samples per 128-byte cache line".)
#
# From the perspective of the kernel, 'Tinner' is a compile-time parameter, and the
# caller passes 'nt_in_per_wt' at runtime. If Tinner > 1, then the value of 'nt_in_per_wt'
# is ignored. If Tinner==1, then 'nt_in_per_wt' must divide (32*SW).
#
# From the perspective of the host C++ code, 'nt_in_per_wt' is the only parameter.
# The host derives Tinner using (*) and loads the appropriate kernel from the registry.
# At runtime, the value of 'nt_in_per_wt' is passed to the kernel. (This is redundant
# if nt_in_per_wt < 32*SW, but the host doesn't need to know that.)
#
# Note that the runtime constraints (*) and (**) imply the compile-time constraint:
#
#   Dout * Tinner <= (32*SW)       (***)


####################################################################################################


class PeakFinder:
    """Generates the peak-finding half of a GPU kernel, standalone or fused into a cdd2 kernel.

    INDICES. The peak-finder searches (multiplet, extra DM) pairs:

        m      compact multiplet index, 0 <= m < frequency_subbands.M (the tree's own band set)
        mu     extra-DM index, 0 <= mu < 2^K, where K = log2(dm_downsampling) - pf_rank
        m_ext  this class's PAIR index, m_ext = (m << K) | mu, 0 <= m_ext < M_ext = fs.M << K

    (Notation: M is always the compact multiplet count fs.M, and M_ext = M << K the pair
    count; likewise m is always a compact index and m_ext a pair index.)

    Registers and lanes are a flat resource, so the register-level methods below (pfx_*,
    pfy_*, pfz_*, the weight reads) work with m_ext throughout; the emitted register names
    (pfx_m{m_ext}..., pfz_m{m_ext}_p{p}, token_m{m_ext}_base) carry the pair index. Only two
    places know that m_ext is a pair:

      - process_pf_input(k, expr, m, mu) packs (m, mu) into m_ext;
      - _m_field_expr() unpacks m_ext into the argmax token's m and mu fields, m at bit 16
        and mu at bit 24 (see PeakFindingKernel.hpp for the token format).

    mu is the fast index because that is the order in which the second-stage dedisperser's
    registers become available (all 2^K registers of a multiplet are ready together, see
    Dedisperser.emit_subband_extraction()), and pfx_register_ready() requires its inputs in
    increasing m_ext.

    What the class uses from frequency_subbands is N, M and m_to_n: weights are per subband,
    so a run of 2^K consecutive m_ext -- the 2^K extra DMs of one multiplet -- share a weight,
    n(m_ext) = fs.m_to_n[m_ext >> K]. The band geometry (n_to_flo/n_to_fhi/m_to_d) is never
    touched. PfWeightReader takes K and applies that lookup itself.

    K = 0 (the default) means m_ext = m and mu is always zero.
    """

    def __init__(self, dtype, frequency_subbands, Wmax, Dcore, Dout, Tinner, ringbuf=None, K=0):
        self.dtype = dtype = Dtype(dtype)
        self.frequency_subbands = frequency_subbands   # compact band set, see the class docstring
        self.Tinner = Tinner
        self.Dcore = Dcore
        self.Dout = Dout
        self.Wmax = Wmax
        self.K = K
        assert K >= 0

        self.dt32 = dtype.simd32
        self.SW = dtype.simd_width

        # See constraints above
        assert utils.is_power_of_two(Wmax)
        assert utils.is_power_of_two(Dout)
        assert utils.is_power_of_two(Dcore)
        assert utils.is_power_of_two(Tinner)

        assert Wmax <= 32
        assert Dout <= 32
        assert Dcore <= Dout
        assert self.SW <= Dcore
        assert Dout*Tinner <= (32 * self.SW)    # see (***) above

        self.P = 3 * utils.integer_log2(Wmax) + 1   # number of peak-finding profiles
        self.pf_rank = frequency_subbands.pf_rank
        self.M_ext = frequency_subbands.M << K      # PAIR count, see the class docstring

        self.weight_reader = PfWeightReader(frequency_subbands, dtype, Dcore, self.P, Tinner, K)
        self.weight_layout = self.weight_reader.weight_layout   # depends only on (N, P, Tinner, dtype)
        self.output = PfOutput(dtype, Dout)
        
        assert self.M_ext == self.weight_reader.M_ext
        self.Mouter = self.weight_reader.Mouter
        self.Minner = self.weight_reader.Minner
        self.Pouter = self.weight_layout.Pouter
        self.Pinner = self.weight_layout.Pinner
        self.wt_touter_byte_stride = self.weight_layout.touter_byte_stride

        self.pfx_nb = utils.integer_log2(self.SW)
        self.pfx_nl = utils.integer_log2(self.Dcore) - self.pfx_nb
        self.pfys_held = set()
        self.pfz_decl = set()

        self.rb = ringbuf if (ringbuf) is not None else Ringbuf(self.dt32)

        # Typical kernel name: pf_fp32_n11_n6_n3_n1_K0_W16_Dcore8_Dout16_Tinner1
        self.kernel_name = f'pf_{dtype.fname}_{frequency_subbands.fstr}_K{K}_W{Wmax}_Dcore{Dcore}_Dout{Dout}_Tinner{Tinner}'
        self.kernel_basename = self.kernel_name + '.cu'

        # For testing: if a peak-finding kernel is precompiled, we also precompile unit tests
        # for the associated 'weight_reader' and 'output' microkernels.
        self.all_kernel_basenames = [
            self.kernel_basename,
            self.weight_reader.kernel_basename,
            self.output.kernel_basename
        ]


    @classmethod
    def _idiv(cls, var, n):
        return f'({var} >> {utils.integer_log2(n)})' if (n != 1) else var


    def _emit_pf_constants(self, k):
        """Emits the profile tapers used by the p = 3l+2 and p = 3l+3 expressions.

        Called by CoalescedDdKernel2 as well, since a fused kernel splices in the same
        expressions. Emits the C++ names rather than their values, so that changing
        constants::pf_xi{3,4} leaves every autogenerated .cu file byte-identical.
        At Wmax == 1 there are no levels, and nothing would reference them.
        """

        if self.Wmax > 1:
            k.emit(f'const {self.dt32} pf_xi3 = {self.dtype.from_float("constants::pf_xi3")};')
            k.emit(f'const {self.dt32} pf_xi4 = {self.dtype.from_float("constants::pf_xi4")};')
            k.emit()


    def emit_kernel(self, k):
        dt32, SW, Dcore, Dout, M_ext = self.dt32, self.dtype.simd_width, self.Dcore, self.Dout, self.M_ext

        k.emit('// Autogenerated by pirate_frb.cuda_generator')
        k.emit()
        k.emit('// For a high-level overview, see the long comment at the top of')
        k.emit('// pirate_frb/cuda_generator/PeakFinder.py')
        k.emit()
        k.emit('#include "../../include/pirate/PeakFindingKernel.hpp"')
        k.emit('#include "../../include/pirate/inlines.hpp"  // vec_equal()')
        k.emit()
        k.emit('#include <cstdio>')
        k.emit('#include <iostream>')
        k.emit()
        k.emit('namespace pirate {')
        k.emit()
        k.emit('// Each warp processes a shape (M_ext,nt_in) input array (one beam, one output DM),')
        k.emit(f'// where M_ext = 2^K * M = {self.M_ext} is the number of (multiplet, extra DM) pairs (K = {self.K}).')
        k.emit('// Launch with B blocks, {32,W,1} threads.')
        k.emit('//')
        k.emit('// in: shape (B*W, 2^K, M, nt_in), i.e. one (mu, m) block of M_ext rows per warp')
        k.emit('// coarse_snr: shape (B*W, nt_in/Dout)')
        k.emit('// argmax_token: shape (B*W, nt_in/Dout)')
        k.emit('// wt_reordered: peak-finding weights, in the layout of class PfWeightLayout (see below)')
        k.emit('// pstate: (B*W, PW32) where PW32 = pstate 32-bit registers per warp')
        k.emit('// nt_in: number of input time samples')
        k.emit('// ndm_out_per_wt: dm downsampling factor for weight array (relative to *output*)')
        k.emit('// nt_in_per_wt: time downsampling factor for weight array (relative to *input*)')
        k.emit('//')
        k.emit('// Caller is responsible for checking:')
        k.emit('//   - ndm_out_per_wt and nt_in_per_wt are powers of two')
        k.emit('//   - If Tinner == 1, then nt_in_per_wt >= (32 * simd_width)')
        k.emit('//   - If Tinner > 1, then nt_in_per_wt == (32 * simd_width) / Tinner')
        k.emit('//   - nt_in is a mutliple of nt_in_per_wt')
        k.emit('//   - nt_in is a multiple of (32 * simd_width)')
        k.emit('//   - total warps (B*W) is a multiple of ndm_out_per_wt')
        k.emit('//')
        k.emit('// Note: the PfWeightLayout parameters (ndm_wt,nt_wt,N,P) are given by:')
        k.emit('//   - ndm_wt = (B*W) / ndm_out_per_wt')
        k.emit('//   - nt_wt = nt_in / nt_in_pwer_wt')
        k.emit('//   - N = frequency_subbands.N')
        k.emit('//   - P = 3*log2(W) + 1')
        k.emit('//')
        k.emit('// FIXME assuming 32 threads/block and 16 threadblocks/SM for now')
        k.emit()

        k.emit('__global__ void __launch_bounds__(32,16)')
        k.emit(f'{self.kernel_name}(const void *in_, void *coarse_snr_, uint *argmax_token, const void *wt_reordered_, void *pstate_, uint nt_in, uint ndm_out_per_wt, uint nt_in_per_wt)')
        k.emit('{')
        k.emit(f'constexpr int M_ext = {self.M_ext};')
        k.emit(f'constexpr int Dout = {self.Dout};')
        k.emit(f'constexpr int Dcore = {self.Dcore};')
        k.emit(f'constexpr int Minner = {self.Minner};')
        k.emit(f'constexpr int Tinner = {self.Tinner};')
        k.emit(f'constexpr int wt_touter_stride32 = {utils.xdiv(self.wt_touter_byte_stride,4)};')

        # Line 'constexpr int PW32 = xx;' will be spliced in here (pstate 32-bit registers per warp)
        self.kpw32 = k.splice()

        k.emit()
        k.emit(f'const {dt32} *in = (const {dt32} *) in_;')
        k.emit(f'const {dt32} *wt_reordered = (const {dt32} *) wt_reordered_;')
        k.emit(f'{dt32} *coarse_snr = ({dt32} *) coarse_snr_;')
        k.emit(f'{dt32} *pstate = ({dt32} *) pstate_;')
        k.emit()

        nt_out = self._idiv('nt_in', Dout)
        nt_in32 = self._idiv('nt_in', SW)
        nt_out32 = self._idiv('nt_in', Dout*SW)

        k.emit(f'// FIXME could optimize out integer divisions')
        k.emit(f'uint warp = blockIdx.x * blockDim.y + threadIdx.y;')
        k.emit(f'uint dm_w = warp / ndm_out_per_wt;         // dm index in weight array')
        k.emit(f'uint Touter = nt_in / (Tinner * nt_in_per_wt);  // see PfWeightLayout')
        k.emit()
        
        k.emit(f'// Add per-warp pointer offsets, but not per-lane offsets')
        k.emit(f'in += warp * M_ext * {nt_in32};                // shape (B*W, M_ext, nt_in)')
        k.emit(f'coarse_snr += warp * {nt_out32};               // shape (B*W, nt_in/Dout)')
        k.emit(f'argmax_token += warp * {nt_out};               // shape (B*W, nt_in/Dout)')
        k.emit(f'wt_reordered += dm_w * Touter * wt_touter_stride32;  // shape (ndm_wt,Touter,...)')
        k.emit(f'pstate += warp * PW32;                       // shape (B*W, PW32)')    
        k.emit()

        self._emit_pf_constants(k)

        # PfWeightReader.top() is currently a placeholder that does not emit any code.
        self.weight_reader.top(k, 'wt_reordered')
        
        # Code to load ring buffer pstate will be spliced in here.
        self.kps = k.splice()

        k.emit()
        k.emit(f'for (uint tin = 0; tin < nt_in; tin += {32*SW}) {{')

        # The warp's input block is (2^K, M, nt_in): row order (mu, m), whereas the pair index
        # is m_ext = (m << K) | mu. So the loads are permuted (a compile-time offset each), and
        # process_pf_input() is called in increasing m_ext, m outer and mu inner.
        M, K = self.frequency_subbands.M, self.K

        for m in range(M):
            for mu in range(1 << K):
                moff = mu * M + m
                t = f'({moff} * {nt_in32})' if (moff > 1) else nt_in32
                t = f'in[{t} + threadIdx.x]' if (moff > 0) else 'in[threadIdx.x]'

                k.emit()
                if K == 0:
                    k.emit(f'// Read {m=} from global memory')
                else:
                    k.emit(f'// Read (m={m}, mu={mu}) from global memory: input row mu, multiplet m')
                self.process_pf_input(k, t, m, mu)

        # Bottom of tin-loop 1: process output.
        self.output.apply_outer(k, 'coarse_snr', 'argmax_token', 'tin', 'nt_in')

        # bottom of tin-loop 2: advance weight_reader.
        self.weight_reader.bottom(k, 'tin', 'nt_in_per_wt')
        
        # Bottom of tin-loop 3: advance ringbuf.
        self.rb.advance_outer(k)
        
        # Bottom of tin-loop 4: advance input pointer.
        k.emit()
        k.emit('// Advance input pointer.')
        k.emit('in += 32;')
        k.emit('}  // end of tin loop')

        # Ring buffer gymnastics. First, emit code at bottom of kernel to save pstate.
        self.rb.finalize(k, 'pstate')

        # Second (after calling finalize()), emit definition of PW32 at top of kernel (note 'kpw32' here)
        self.PW32 = self.rb.get_n32_per_warp()
        self.kpw32.emit(f'constexpr int PW32 = {self.PW32};  // 32-bit pstate registers per warp')

        # Third, emit code near top of kernel to load pstate (note 'kps' here)
        self.rb.initialize(self.kps, 'pstate')
        
        k.emit('}  // end of cuda kernel')
        k.emit()

        # Emit registration boilerplate for GpuPeakFindingKernel.
        self._emit_registration_boilerplate(k)


    def _emit_registration_boilerplate(self, k):
        """Emit C++ boilerplate to register the kernel when the library is loaded."""

        fs = self.frequency_subbands
        wl = self.weight_layout
        sb_counts = ', '.join(str(int(x)) for x in fs.subband_counts)
        m_to_n = ', '.join(str(int(n)) for n,d in fs.m_to_nd)
        m_to_d = ', '.join(str(int(d)) for n,d in fs.m_to_nd)
        n_to_flo = ', '.join(str(int(flo)) for flo,fhi in fs.n_to_frange)
        n_to_fhi = ', '.join(str(int(fhi)) for flo,fhi in fs.n_to_frange)
        
        k.emit('\n// Boilerplate to register the kernel when the library is loaded.')
        k.emit('namespace {')
        k.emit('struct register_hack {')
        k.emit('register_hack() {')
        k.emit('GpuPeakFindingKernel::RegistryKey k;')
        k.emit(f'k.dtype = ksgpu::Dtype::native<{self.dtype.scalar}>();')
        k.emit(f'k.subband_counts = {{ {sb_counts} }};')
        k.emit(f'k.K = {self.K};')
        k.emit(f'k.Tinner = {self.Tinner};')
        k.emit(f'k.Dout = {self.Dout};')
        k.emit(f'k.Wmax = {self.Wmax};')
        k.emit()
        k.emit('GpuPeakFindingKernel::RegistryValue v;')
        k.emit(f'v.cuda_kernel = {self.kernel_name};')
        k.emit(f'v.Dcore = {self.Dcore};')
        k.emit(f'v.PW32 = {self.PW32};')
        k.emit()
        k.emit(f'v.pf_weight_layout.dtype = ksgpu::Dtype::native<{self.dtype.scalar}>();')
        k.emit(f'v.pf_weight_layout.N = {fs.N};')
        k.emit(f'v.pf_weight_layout.P = {self.P};')
        k.emit(f'v.pf_weight_layout.Pouter = {wl.Pouter};')
        k.emit(f'v.pf_weight_layout.Pinner = {wl.Pinner};')
        k.emit(f'v.pf_weight_layout.Tinner = {self.Tinner};')
        k.emit(f'v.pf_weight_layout.touter_byte_stride = {wl.touter_byte_stride};')
        k.emit(f'v.pf_weight_layout.validate();  // throws an exception if anything is wrong')
        k.emit()
        k.emit('// Checks consistency of python/C++ FrequencySubbands')
        k.emit(f'FrequencySubbands fs({{ {sb_counts} }});')
        k.emit(f'xassert_eq(fs.N, {fs.N});')
        k.emit(f'xassert_eq(fs.M, {fs.M});')
        k.emit(f'xassert(vec_equal(fs.m_to_n, {{ {m_to_n} }}));')
        k.emit(f'xassert(vec_equal(fs.m_to_d, {{ {m_to_d} }}));')
        k.emit(f'xassert(vec_equal(fs.n_to_flo, {{ {n_to_flo} }}));')
        k.emit(f'xassert(vec_equal(fs.n_to_fhi, {{ {n_to_fhi} }}));')
        k.emit(f'xassert_eq(fs.M << {self.K}, {self.M_ext});   // pair count M_ext')
        k.emit()
        k.emit('bool debug = false;')
        k.emit('GpuPeakFindingKernel::registry().add(k, v, debug);')
        k.emit('} // register_hack constructor')
        k.emit('}; // struct register_hack')
        k.emit('register_hack hack;')
        k.emit('} // anonymous namespace')
        k.emit()
        k.emit('}   // namespace pirate')

        
    def process_pf_input(self, k, expr, m, mu):
        """Consume one peak-finder input register: multiplet 'm' at extra DM 'mu'.

        'expr' is a C++ expression for the register (a global-memory read in the standalone
        kernel, a dedisperser register in a cdd2 kernel). This is the ONE place that packs
        (m, mu) into the pair index m_ext = (m << K) | mu (see the class docstring); calls
        must arrive in increasing m_ext, since pfx_register_ready() builds its transposes
        incrementally.
        """

        assert 0 <= m < self.frequency_subbands.M
        assert 0 <= mu < (1 << self.K)
        m_ext = (m << self.K) | mu

        M_ext = self.M_ext
        Mpad = utils.align_up(M_ext, self.Dcore)

        b = tuple(('t',i) for i in range(self.pfx_nb))
        l = tuple(('t',i+self.pfx_nb) for i in range(self.pfx_nl))
        var = self.pfx_name(m_ext, 0, b, l)

        k.emit(f'{self.dt32} {var} = {expr};')
        self.pfx_register_ready(k, m_ext, 0, b, l)

        if (m_ext == M_ext-1) and (M_ext < Mpad):
            k.emit()
            k.emit(f'// FIXME: creating dummy pfx registers for M_ext <= m_ext < Mpad, where {M_ext=} and {Mpad=}.')
            k.emit(f'// FIXME: this is suboptimal but convenient!')

            for mm in range(M_ext, Mpad):
                dummy = self.pfx_name(mm, 0, b, l)
                k.emit(f'{self.dt32} {dummy} = {var};')

            for mm in range(M_ext, Mpad):
                self.pfx_register_ready(k, mm, 0, b, l)


    def _is_si_pair(self, x):
        return isinstance(x,tuple) and (len(x)==2) and isinstance(x[0],str) and isinstance(x[1],int)

    def _assert_is_si_tuple(self, x, expected_length):
        """Helper for pfx_name()."""
        if (not isinstance(x,tuple)) or (len(x) != expected_length) or any(not self._is_si_pair(y) for y in x):
            raise RuntimeError(f'Expected length-{expected_length} tuple of (str,int) pairs, got: {x}')

    def _si_tuple_str(self, x):
        """Helper for pfx_name()."""
        return ('_' + ''.join(f'{s}{i}' for s,i in x)) if (len(x) > 0) else ''

    def pfx_name(self, m_ext, t, b, l):
        """Helper for pfx_register_ready() and friends."""
        assert isinstance(m_ext,int) and isinstance(t,int)
        self._assert_is_si_tuple(b, self.pfx_nb)
        self._assert_is_si_tuple(l, self.pfx_nl)
        return f'pfx_m{m_ext}t{t}{self._si_tuple_str(b)}{self._si_tuple_str(l)}'

        
    def pfx_register_ready(self, k, m_ext, t, b, l):
        dt32, M_ext, Dcore = self.dt32, self.M_ext, self.Dcore

        # Transpose lanes?
        
        for i in range(self.pfx_nl):
            if l[i][0] != 't':
                continue
            
            mbit = (1 << i)
            tbit = (1 << l[i][1])
            if (m_ext & mbit) == 0:
                return

            lnew = l[:i] + (('m',i),) + l[(i+1):]
            iname0 = self.pfx_name(m_ext-mbit, t, b, l)
            iname1 = self.pfx_name(m_ext, t, b, l)
            oname0 = self.pfx_name(m_ext-mbit, t, b, lnew)
            oname1 = self.pfx_name(m_ext-mbit, t+tbit, b, lnew)

            k.emit()
            k.emit(f'// Warp transpose (bit {i})')
            k.emit(f'// Inputs: {iname0}, {iname1}')
            k.emit(f'// Outputs: {oname0}, {oname1}')

            tmp1, tmp2 = k.get_name('tmp', 2)
            k.emit(f'{dt32} {tmp1} = (threadIdx.x & {1<<i}) ? {iname0} : {iname1};')
            k.emit(f'{dt32} {tmp2} = __shfl_xor_sync(~0u, {tmp1}, {1<<i});')
            k.emit(f'{dt32} {oname0} = (threadIdx.x & {1<<i}) ? {tmp2} : {iname0};')
            k.emit(f'{dt32} {oname1} = (threadIdx.x & {1<<i}) ? {iname1} : {tmp2};')

            self.pfx_register_ready(k, m_ext-mbit, t, b, lnew)
            self.pfx_register_ready(k, m_ext-mbit, t+tbit, b, lnew)
            return

        # Transpose simd bit?

        if (self.pfx_nb == 1) and (b[0] == ('t',0)):
            mbit = (1 << self.pfx_nl)
            if (m_ext & mbit) == 0:
                return

            bnew = (('m',self.pfx_nl),)
            iname0 = self.pfx_name(m_ext-mbit, t, b, l)
            iname1 = self.pfx_name(m_ext, t, b, l)
            oname0 = self.pfx_name(m_ext-mbit, t, bnew, l)
            oname1 = self.pfx_name(m_ext-mbit, t+1, bnew, l)

            k.emit()
            k.emit(f'// Local (__half2) transpose')
            k.emit(f'// Inputs: {iname0}, {iname1}')
            k.emit(f'// Outputs: {oname0}, {oname1}')

            k.emit(f'{dt32} {oname0} = __lows2half2({iname0}, {iname1});')
            k.emit(f'{dt32} {oname1} = __highs2half2({iname0}, {iname1});')
            
            self.pfx_register_ready(k, m_ext-mbit, t, bnew, l)
            self.pfx_register_ready(k, m_ext-mbit, t+1, bnew, l)
            return

        # If we get here, then register should be "all ms".
        assert (m_ext % Dcore) == 0
        assert b == tuple(('m',i+self.pfx_nl) for i in range(self.pfx_nb))
        assert l == tuple(('m',i) for i in range(self.pfx_nl))

        if (t == Dcore-1):
            k.emit()
            k.emit(f'// Transpose complete -- now ready to run peak-finders for {m_ext} <= m_ext < {m_ext+Dcore}')
            k.emit(f'// First, some renames for readability.')

            for tt in range(Dcore):
                k.emit(f'{dt32} {self.pfy_name(1,m_ext,tt)} = {self.pfx_name(m_ext,tt,b,l)};')

            self.pfy_registers_ready(k, m_ext)


    def pfy_name(self, w, m_ext, t):
        """Helper for pfy_registers_ready() and friends."""
        return f'pfy{w}_m{m_ext}_t{t}' if (t >= 0) else f'pfy{w}_m{m_ext}_tn{-t}'

    
    def _get_pfy(self, k, w, m_ext, t, allow_ringbuf=True):
        """Helper for pfy_registers_ready()."""

        dt32, Dcore, Minner = self.dt32, self.Dcore, self.Minner
        
        # Convenient shorthand.
        pfy = lambda w,t: self.pfy_name(w,m_ext,t)
        check = lambda w,t: ((w,m_ext,t) in self.pfys_held)

        if check(w,t):
            return
        
        if (w > 1) and check(w//2,t) and check(w//2,t+w//2):
            k.emit(f'{dt32} {pfy(w,t)} = {pfy(w//2,t)} + {pfy(w//2,t+w//2)};')
            self.pfys_held.add((w,m_ext,t))
            return
                    
        for l in range(32):
            if allow_ringbuf and check(w,t+l*Dcore):
                k.emit(f'// Set {pfy(w,t)} = ringbuf.advance({pfy(w,t+l*Dcore)}, {l*Minner})')
                k.emit(f'{dt32} {pfy(w,t)};')
                self.rb.advance(k, pfy(w,t+l*Dcore), l*Minner, dst=pfy(w,t))
                self.pfys_held.add((w,m_ext,t))
                return

        raise RuntimeError(f'Internal error: PeakFinder._get_pfy({w=}, {m_ext=}, {t=}, {allow_ringbuf=}) failed')

    
    def _read_weights(self, k, m_ext, p):
        """Emit code to "prefetch" weights.

        Called in pfy_registers_ready(). The weights are applied in
        pfz_register_ready().
        """

        Dcore, Minner, Pinner = self.Dcore, self.Minner, self.Pinner
        assert (m_ext % Dcore) == 0
        
        if self.dtype == 'float':
            assert Dcore == Minner
            self.weight_reader.read_weights(k, m_ext, p)
        
        elif self.dtype == '__half' and ((p % 2) == 0):
            assert Dcore == 2*Minner
            self.weight_reader.read_weights(k, m_ext, p)
            self.weight_reader.read_weights(k, m_ext+Minner, p)
                
        elif self.dtype != '__half':
            raise RuntimeError('should never get here')

    
    def _absorb_pfz(self, k, var, m_ext, p, t):
        """Absorb pfz values into the running max.

        Helper for pfy_registers_ready().
        Variables named 'pfz_m{m_ext}_p{p}' store max-values (either float or __half2)
        Variables named 'pfiz_m{m_ext}_p{p}' store "mini-tokens" 0 <= t < Dcore.
        Mini-tokens are always declared 'uint', but are secretly either u32 or u16x2.
        """
        
        pfz = f'pfz_m{m_ext}_p{p}'
        pfiz = f'pfiz_m{m_ext}_p{p}'
        assert 0 <= t < self.Dcore

        if (m_ext,p) not in self.pfz_decl:
            k.emit(f'{self.dt32} {pfz} = {var};')
            k.emit(f'uint {pfiz} = {t};')
            self.pfz_decl.add((m_ext,p))
        
        elif self.dtype == 'float':
            k.emit(f'{pfiz} = ({pfz} < {var}) ? {t} : {pfiz};')
            k.emit(f'{pfz} = fmaxf({pfz}, {var});')
        
        elif self.dtype == '__half':
            cmp1, cmp2 = k.get_name('cmp', 2)
            tmp_lo = k.get_name('tmp_lo')
            tmp_hi = k.get_name('tmp_hi')
            k.emit(f'__half2 {cmp1} = __hle2({pfz}, {var});')
            k.emit(f'uint {cmp2} = *reinterpret_cast<uint*>(&{cmp1});  // __half2 -> uint')
            k.emit(f'uint {tmp_lo} = ({cmp2} & 0xffffu) ? ({t}) : {pfiz};')
            k.emit(f'uint {tmp_hi} = ({cmp2} & ~0xffffu) ? ({t} << 16) : {pfiz};')
            k.emit(f'{pfiz} = ({tmp_lo} & 0xffffu) | ({tmp_hi} & ~0xffffu);')
            k.emit(f'{pfz} = __hmax2({pfz}, {var});')
        
        else:
            raise RuntimeError('should never get here')
            
        
    def pfy_registers_ready(self, k, m_ext):
        dt32, Wmax, Dcore, Minner = self.dt32, self.Wmax, self.Dcore, self.Minner
        assert m_ext % Dcore == 0

        # Convenient shorthand.
        pfy = lambda w,t: self.pfy_name(w,m_ext,t)

        # Caller has ensured that these pfy registers are defined.
        for t in range(Dcore):
            self.pfys_held.add((1,m_ext,t))

        self._read_weights(k, m_ext, p=0)
        
        k.emit()
        k.emit(f'// Compute p=0 peak-finding kernel')
        for t in range(0, self.Dcore):
            self._absorb_pfz(k, pfy(1,t), m_ext, 0, t)

        self.pfz_register_ready(k, m_ext, 0)

        # Loop over w = 1, 2, 4, ..., (Wmax//2).
        for lgw in range(utils.integer_log2(Wmax)):
            w = 2**lgw

            # tends = "we want to process width-w kernels which end at these times"
            # tstarts = "we will need width-w pfy-registers which start at these times"
            # t0 = "when computing time indices in argmax tokens, use (tend-t0)"
            
            tends = list(range(w,Dcore+w,w)) if (w < Dcore) else [Dcore]
            tstarts = sorted(set(tend-i*w for tend in tends for i in range(1,5)))
            t0 = tends[0]

            for t in tstarts:
                self._get_pfy(k, w, m_ext, t)
                
            self._read_weights(k, m_ext, 3*lgw+1)

            k.emit()
            k.emit(f'// Compute p={3*lgw+1} peak-finding kernel.')
            for tend in tends:
                self._get_pfy(k, 2*w, m_ext, tend-2*w, allow_ringbuf=False)
                self._absorb_pfz(k, pfy(2*w,tend-2*w), m_ext, 3*lgw+1, tend-t0)
            self.pfz_register_ready(k, m_ext, 3*lgw+1)
            
            self._read_weights(k, m_ext, 3*lgw+2)
            
            k.emit()
            k.emit(f'// Compute p={3*lgw+2} peak-finding kernel.')
            for tend in tends:
                tmp = k.get_name('tmp')
                k.emit(f'{dt32} {tmp} = {pfy(w,tend-2*w)} + pf_xi3 * ({pfy(w,tend-3*w)} + {pfy(w,tend-w)});  // p={3*lgw+2}')
                self._absorb_pfz(k, tmp, m_ext, 3*lgw+2, tend-t0)
            self.pfz_register_ready(k, m_ext, 3*lgw+2)

            self._read_weights(k, m_ext, 3*lgw+3)
            self._get_pfy(k, 2*w, m_ext, tends[0]-3*w, allow_ringbuf=False)    # stray

            k.emit()
            k.emit(f'// Compute p={3*lgw+3} peak-finding kernel.')
            for tend in tends:
                tmp2 = k.get_name('tmp')
                k.emit(f'{dt32} {tmp2} = {pfy(2*w,tend-3*w)} + pf_xi4 * ({pfy(w,tend-4*w)} + {pfy(w,tend-w)});  // p={3*lgw+3}')
                self._absorb_pfz(k, tmp2, m_ext, 3*lgw+3, tend-t0)
            self.pfz_register_ready(k, m_ext, 3*lgw+3)

    
    def _m_field_expr(self, v):
        """C++ expression unpacking a pair index m_ext into the argmax token's m and mu fields.

        'v' is the C++ expression holding m_ext; the fields are m = (v >> K), one byte at bit 16,
        and mu = (v & (2^K - 1)), one byte at bit 24. The inverse of process_pf_input()'s
        packing, and the only other place that knows m_ext is a pair (see the class docstring).

        At K == 0 this is the bare (v << 16)."""

        K = self.K
        if K == 0:
            return f'({v} << 16)'
        E = 1 << K
        return f'(({v} >> {K}) << 16) | (({v} & {E-1}) << 24)'


    def _dcore_field_expr(self):
        """C++ expression for the argmax token's Dcore field.

        This is the compile-time constant c << 13, where c = log2(Dcore) + 1 (see
        PeakFindingKernel.hpp for the token format)."""

        c = utils.integer_log2(self.Dcore) + 1
        assert 1 <= c <= 7
        return f'({c} << 13)'


    def pfz_register_ready(self, k, m_ext, p):
        """
        Called when the following vars are ready:

          - pfz_m{m_ext}_p{p}: stores max-values (either float or __half2)

          - pfiz_m{m_ext}_p{p}: store "mini-tokens" 0 <= t < Dcore.
            Mini-tokens are always declared 'uint', but are secretly either u32 or u16x2.

        Register assignment here is (where Lm = log2(Minner) and L = log2(Dcore); the m_i
        below are bits of the pair index m_ext, see the class docstring)

           simd <->  (m_Lm or None)                      float16 or float32
           Minner lanes <-> m_0 ... m_{Lm-1}             Lm = log2(Minner)
           32/Minner lanes <-> t_L t_{L+1} ...           note: coarse-grained over Dcore times

        Thus, each call to pfz_register_ready() processes (32*SW) times, (Dcore) m_ext-values,
        and 1 p-value.

        Recall that argmax tokens are formatted as (t) | (p << 8) | (c << 13) | (m << 16) |
        (mu << 24), where c = log2(Dcore) + 1. To convert a minitoken to a token, we do something
        like this:

            tfull = minitoken | ((threadIdx.x * simd_width) & (Dout-Dcore));
            me = m_ext | (threadIdx.x & (Minner-1));   // this lane's pair index
            me = min(me, M_ext-1);                     // the last lane group can overhang M_ext
            assert (p < P);                            // p is the same on all threads
            token = tfull | (p << 8) | _dcore_field_expr() | _m_field_expr(me);

        The Dcore field is a compile-time constant, so it goes into the "base" registers
        token_m{m_ext}_base, along with the m and mu fields.
        """

        Dcore, M_ext, Minner, P = self.Dcore, self.M_ext, self.Minner, self.P
        assert (m_ext % Dcore) == 0
        
        k.emit()
        k.emit(f'// pfz_register_ready({m_ext=}, {p=}) called.')

        # "Base" registers (p == 0).

        # Note the min() clamps the pair index, before _m_field_expr() splits it into the
        # argmax token's two bytes: the clamp exists because the last lane group can overhang
        # M_ext, which is a property of the lane layout rather than of the token format.

        cf = self._dcore_field_expr()

        if (self.dtype == 'float') and (p == 0):
            k.emit(f'// token_m{m_ext}_base = {self._m_field_expr("m_ext")} | (c << 13) | (t & (Dout-Dcore))')
            k.emit(f'uint token_m{m_ext}_base = {m_ext} | (threadIdx.x & (Minner-1));  // m_ext + mi')
            if m_ext + Minner >= M_ext:
                k.emit(f'token_m{m_ext}_base = min(token_m{m_ext}_base, M_ext-1);')
            mf = self._m_field_expr(f'token_m{m_ext}_base')
            k.emit(f'token_m{m_ext}_base = {mf} | {cf} | (threadIdx.x & (Dout-Dcore));')
        
        elif (self.dtype == '__half') and (p == 1):
            for mm in [ m_ext, (m_ext+Minner) ]:
                k.emit(f'// token_m{mm}_base = {self._m_field_expr("m_ext")} | (c << 13) | (t & (Dout-Dcore))')
                k.emit(f'uint token_m{mm}_base = {mm} | (threadIdx.x & (Minner-1));  // m_ext + mi')
                if mm + Minner >= M_ext:
                    k.emit(f'token_m{mm}_base = min(token_m{mm}_base, M_ext-1);')
                mf = self._m_field_expr(f'token_m{mm}_base')
                k.emit(f'token_m{mm}_base = {mf} | {cf} | ((threadIdx.x << 1) & (Dout-Dcore));')

        # Now the update code (p >= 0).

        if self.dtype == 'float':
            k.emit(f'pfz_m{m_ext}_p{p} *= pfw_m{m_ext}_p{p};')
            k.emit(f'uint token_m{m_ext}_p{p} = token_m{m_ext}_base | ({p} << 8) | pfiz_m{m_ext}_p{p};')
            self.output.apply_inner(k, f'pfz_m{m_ext}_p{p}', [ f'token_m{m_ext}_p{p}' ])

        elif (self.dtype == '__half') and ((p % 2) == 0) and (p < (P-1)):
            k.emit(f'// This is a no-op (need to wait for p={P+1}).')

        elif (self.dtype == '__half') and ((p % 2) == 0) and (p == (P-1)):
            k.emit(f'// Creating dummpy pfz registers for {m_ext=}, p={P}')
            k.emit(f'// FIXME: this is suboptimal but convenient!')
            k.emit(f'__half2 pfz_m{m_ext}_p{P} = pfz_m{m_ext}_p{P-1};')
            k.emit(f'uint pfiz_m{m_ext}_p{P} = pfiz_m{m_ext}_p{P-1};')
            self.pfz_register_ready(k, m_ext, P)

        elif (self.dtype == '__half') and (p % 2):
            m0, m1 = m_ext, (m_ext+Minner)
            p0, p1 = (p-1), p

            pfz0, pfz1 = f'pfz_m{m0}_p{p0}', f'pfz_m{m0}_p{p1}'
            pfu0, pfu1 = f'pfu_m{m0}_p{p0}', f'pfu_m{m1}_p{p0}'

            k.emit(f'// Local transpose')
            k.emit(f'// Input: {pfz0}, {pfz1}  (simd <-> (m_ext{m0},m_ext{m1}), reg <-> (p{p0},p{p1})')
            k.emit(f'// Output: {pfu0}, {pfu1} (simd <-> (p{p0},p{p1}), reg <-> (m_ext{m0},m_ext{m1})')
            k.emit(f'__half2 {pfu0} = __lows2half2({pfz0}, {pfz1});')
            k.emit(f'__half2 {pfu1} = __highs2half2({pfz0}, {pfz1});')

            k.emit(f'{pfu0} *= pfw_m{m0}_p{p0};')
            k.emit(f'{pfu1} *= pfw_m{m1}_p{p0};')

            k.emit(f'uint token_m{m0}_p{p0} = token_m{m0}_base | ({min(p0,P-1)} << 8) | (pfiz_m{m0}_p{p0} & 0xff);')
            k.emit(f'uint token_m{m0}_p{p1} = token_m{m0}_base | ({min(p1,P-1)} << 8) | (pfiz_m{m0}_p{p1} & 0xff);')
            k.emit(f'uint token_m{m1}_p{p0} = token_m{m1}_base | ({min(p0,P-1)} << 8) | ((pfiz_m{m0}_p{p0} >> 16) & 0xff);')
            k.emit(f'uint token_m{m1}_p{p1} = token_m{m1}_base | ({min(p1,P-1)} << 8) | ((pfiz_m{m0}_p{p1} >> 16) & 0xff);')
            
            self.output.apply_inner(k, pfu0, [ f'token_m{m0}_p{p0}', f'token_m{m0}_p{p1}' ])
            self.output.apply_inner(k, pfu1, [ f'token_m{m1}_p{p0}', f'token_m{m1}_p{p1}' ])

        else:
            raise RuntimeError('should never get here')
        

    @classmethod
    def write_kernel(cls, filename):
        """Called from 'autogenerate_kernel.py' in the toplevel pirate directory."""
        
        basename = os.path.basename(filename)

        # Typical basename: pf_fp32_n11_n6_n3_n1_K0_W16_Dcore8_Dout16_Tinner1.cu
        m = re.fullmatch(r'pf_(fp\d+)_((?:n\d+_)*n\d+)_K(\d+)_W(\d+)_Dcore(\d+)_Dout(\d+)_Tinner(\d+)\.cu', basename)
        if not m:
            raise RuntimeError(f"Couldn't match filename '{filename}'")

        dtype = Dtype(m.group(1))
        frequency_subbands = FrequencySubbands.from_fstr(m.group(2))
        K, Wmax, Dcore, Dout, Tinner = (int(m.group(i)) for i in range(3, 8))

        pf_kernel = cls(dtype, frequency_subbands, Wmax, Dcore, Dout, Tinner, K=K)

        if pf_kernel.kernel_basename != basename:
            raise RuntimeError("PfKernel2.write_kernel(): internal error: expected "
                               + f" {pf_kernel.kernel_basename=} and {basename=} to be equal")
                
        k = Kernel()
        pf_kernel.emit_kernel(k)

        k.write_file(filename)
        

####################################################################################################


class PfWeightLayout:
    def __init__(self, frequency_subbands, dtype, P, Tinner):
        """
        PfWeightLayout: helper class for peak-finder.
        
        The W-array in global memory
        ----------------------------
        
        The W-array is a logical 4-d array with shape (ndm_wt,nt_wt,N,P) parameterized by:
        
          - ndm_wt = number of coarse DMs in weights array
          - nt_wt = number of coarse time samples in weights array
          - N = number of frequency subbands N
          - P = number of peak-finding profiles

        Before describing the global memory layout, a few more definitions:

          SW = 32 / dtype.nbits       "simd width"
          Tinner = max(32*SW/nt_in_per_wt, 1)   see (*) below
          Pinner = SW                  see (**) below

        Then, we split P,nt_wt into "outer" and "inner" parts:
        
          Pouter = ceil(P / Pinner)   where Pinner = SW (**)
          Touter = nt_wt / Tinner

        The W-array global memory layout can be described as either a 6-d or a 5-d array:
        
           dtype         W[ndm_wt,Touter,Pouter,N,Tinner,Pinner]
           dtype*Pinner  W[ndm_wt,Touter,Pouter,N,Tinner]

        Important note: we always pad so that the 'Touter' stride is 128-byte aligned!
        (See "self.touter_stride" below.)

        (*) Tinner is the number of W-array t-indices per iteration of the "outer time loop"
            in the larger kernel. Each iteration of this loop processes 128 / sizeof(dtype)
            "tree" time samples.
        
        (**) Pinner is an "innermost width" used for weights in the peak-finding kernel. Currently,
             it is always equal to the simd_width SW. However, in a future update, I may implement
             a shared-memory code path (see FIXME below) in which Pinner = 2*SW. (Then the C++
             function GpuPfWeightLayout::launch_reordering_kernel() must be changed too.)
        
        Constructor args
        ----------------

          - frequency_subbands: instance of class FrequencySubbands
        
          - dtype: either Dtype instance or string
        
          - P: number of peak-finding kernels (see toplevel kernel).
        
          - Tinner: defined as max(32*SW/nt_in_per_wt, 1), see above for discussion.
        """

        assert isinstance(frequency_subbands, FrequencySubbands)
        assert utils.is_power_of_two(Tinner)
        assert Tinner <= 32
        assert P > 0

        self.frequency_subbands = frequency_subbands
        self.dtype = dtype = Dtype(dtype)
        self.N = frequency_subbands.N
        self.Tinner = Tinner
        self.P = P
        
        # See docstring for definitions of these quantities. Note that for now, Pinner
        # is equal to the simd width, but this may change in the future.
        self.Pinner = dtype.simd_width
        self.Pouter = (self.P + self.Pinner - 1) // self.Pinner

        # The weights array is stored with a non-contiguous (128-byte) aligned touter-stride (see docstring).
        self.unpadded_byte_stride = self.Pouter * self.N * Tinner * self.Pinner * utils.xdiv(dtype.nbits,8)
        self.touter_byte_stride = (self.unpadded_byte_stride + 127) & ~127   # round up to multiple of 128
        

####################################################################################################


class PfWeightReader:
    def __init__(self, frequency_subbands, dtype, Dcore, P, Tinner, K=0):
        """
        The PfWeightReader is parameterized by Dcore, but the more important quantity is

            Minner = Dcore / SW        where SW = 32/dtype.nbits = simd_width.

        The PfWeightReader's purpose in life is to define
        
           read_weights(mouter, pouter)  -> one register per thread

        which reads elements of the weights array with register assignment:

           simd                      <-> (pinner or None)
           Minner lanes              <-> (minner)
           32/(Minner*Tinner) lanes  <-> spectators
           Tinner lanes              <-> time index of weights array

         Usage (in the form of schematic generated code)
         -----------------------------------------------

           // Initialization of input pointer is not supplied by PfWeightReader.
           // 'wp' is a per-warp pointer to shape (Touter,Pouter,N,Tinner,Pinner/SW),
           // where the 'touter' stride is 128-byte aligned. The pointer is "owned"
           // where the 'touter' stride is 128-byte aligned. The pointer is "owned"
           // by the PfWeightReader class, and will be incremented as data is read
           // from global memory.

           // Loop over t-values is not supplied by PfOutput.
           for (uint tin = 0; tin < nt_in; t += 32*SW) {

              // Calls to read_weights() can be arbitrarily ordered.
              // This may change in the future, since it's a receipe for running
              // out of registers or shared memory! But it's convenient for now.

              pfw_reader.read_weights(mouter, pouter)
              pfw_reader.read_weights(mouter, pouter+1)

              // One call to bottom(), near end of tin-loop.
              pfw_reader.bottom('tin', 'nt_in')
           }

        FIXME: this placeholder implementation uses a lot of registers -- not sure yet
        if this will create practical difficulties.

        The index this class reads weights for is PeakFinder's pair index
        m_ext = (m << K) | mu, 0 <= m_ext < M_ext = frequency_subbands.M << K. The only thing
        K changes here is that 2^K consecutive m_ext share a subband:
        n(m_ext) = m_to_n[m_ext >> K] (see _get_I()).
        """

        self.dtype = dtype = Dtype(dtype)
        self.weight_layout = PfWeightLayout(frequency_subbands, dtype, P, Tinner)   # uses N only
        self.frequency_subbands = frequency_subbands
        self.Tinner = Tinner
        self.Dcore = Dcore
        self.P = P

        self.dt32 = dtype.simd32
        self.SW = dtype.simd_width
        self.Pouter = self.weight_layout.Pouter
        self.Pinner = self.weight_layout.Pinner
        self.K = K
        self.M_ext = frequency_subbands.M << K   # pair count, see docstring
        self.N = frequency_subbands.N
        assert K >= 0

        assert utils.is_power_of_two(Dcore)
        assert utils.is_power_of_two(Tinner)
        assert (Dcore) >= (self.SW)
        assert (Dcore * Tinner) <= (32 * self.SW)
        assert P > 0
        
        # See docstring for definitions of these quantities. Note that for now, Pinner
        # is equal to the simd width, but this may change in the future (see FIXME below).
        self.Minner = Minner = utils.xdiv(Dcore, self.SW)
        self.Mouter = Mouter = (self.M_ext + Minner - 1) // Minner

        # Typical kernel name: pf_weight_reader_fp32_n11_n6_n3_n1_K0_Dcore8_P13_Tinner2
        self.kernel_name = f'pf_weight_reader_{dtype.fname}_{frequency_subbands.fstr}_K{K}_Dcore{Dcore}_P{P}_Tinner{Tinner}'
        self.kernel_basename = self.kernel_name + '.cu'

        # As weights are read from global memory, they populate registers named 'pf_wcl_I{I}',
        # where (I % 32) == 0. This set keeps track of which I-values have been read.
        self.wcl_cache = set()   # set of integers divisible by 32.
        
        
    def top(self, k, wp):
        """Placeholder for future expansion."""
        self.wp = wp

    
    def read_weights(self, k, m_ext, p):
        """After calling this function, weights are available with variable name 'pfw_m{m_ext}_p{p}'."""

        k.emit(f'// PfWeightReader.read_weights({m_ext=}, {p=}): start.')
        wp, N, Minner, Pinner, Tinner = self.wp, self.N, self.Minner, self.Pinner, self.Tinner

        if p == 0:
            self._init_pfI(k, m_ext)

        pfI = f'pfI_m{m_ext}'
        dI = utils.xdiv(p,Pinner) * N * Tinner
        Istr = f'{pfI} + {dI}' if (dI > 0) else pfI

        # Very important assert -- our algorithm depends on this!
        Imin = min(self._get_I(m_ext+mi, p, 0) for mi in range(Minner))
        Imax = max(self._get_I(m_ext+mi, p, Tinner-1) for mi in range(Minner))
        assert np.all(Imax < Imin + 32)

        k.emit(f'// We want to load {wp}[{Istr}] on each thread, where {Imin} <= ({Istr}) <= {Imax}.')
        wcl = self._get_wcl(k, Imin & ~0x1f)

        if (Imin & ~0x1f) != (Imax & ~0x1f):
            wcl2 = self._get_wcl(k, Imax & ~0x1f)
            wrap = k.get_name('wrap')
            k.emit(f'// Wrapped {wp}[{Imin}:{Imin+32}]')
            k.emit(f'{self.dt32} {wrap} = ((threadIdx.x & 0x1f) >= {Imin & 0x1f}) ? {wcl} : {wcl2};')
            wcl = wrap

        k.emit(f'{self.dt32} pfw_m{m_ext}_p{p} = __shfl_sync(~0u, {wcl}, {Istr});')
        k.emit(f'// PfWeightReader.read_weights({m_ext=}, {p=}): end')


    def _get_I(self, m_ext, p, tinner):
        """Return the flattened index I for the triple (pouter, n, tinner).

        Throughout 'class PfWeightReader', a capitalized index 0 <= I < Pouter*N*Tinner
        denotes a "flattened" index triple (pouter, n, tinner). Such an index I can be
        viewed as an offset relative to the 'wp' pointer (see docstring), and (I >> 5)
        corresponds to a cache line.
        """

        m_ext = min(m_ext, self.M_ext-1)
        n = self.frequency_subbands.m_to_nd[m_ext >> self.K][0]   # 2^K consecutive pair indices share a subband
        pouter = utils.xdiv(p, self.Pinner)
        return (pouter * self.N * self.Tinner) + (n * self.Tinner) + tinner


    def _get_wcl(self, k, I):
        """Helper for read_weights()."""

        assert 0 <= I < (self.Pouter * self.N * self.Tinner)
        assert (I % 32) == 0
        wcl = f'pf_wcl_I{I}'

        if I not in self.wcl_cache:
            k.emit(f'{self.dt32} {wcl} = {self.wp}[{I} + (threadIdx.x & 0x1f)];')
            self.wcl_cache.add(I)

        return wcl

    
    def _init_pfI(self, k, m_ext):
        """Helper called by read_weights()."""
        
        Minner, Tinner = self.Minner, self.Tinner

        Mbits = utils.integer_log2(Minner)
        Tbits = utils.integer_log2(Tinner)
        minner = f'(threadIdx.x & {Minner-1})' if (Minner > 1) else '0'
        tinner = f'((threadIdx.x & 0x1f) >> {5-Tbits})' if (Tinner > 1) else '0'

        pfI = f'pfI_m{m_ext}'
        Ilist = [ self._get_I(m_ext+mi,0,0) for mi in range(Minner) ]

        k.emit()
        k.emit(f'// In this part, we have {Minner=}, {Tinner=}, and the following mapping between')
        k.emit(f'// lanes and (minner,tinner) pairs:')
        k.emit(f'//    {Mbits} lane bits <-> minner')
        k.emit(f'//    {5-Mbits-Tbits} lane bits <-> spectator t-indices')
        k.emit(f'//    {Tbits} lane bits <-> tinner')
        k.emit(f'//')
        k.emit(f'// Therefore, {minner = } and {tinner = }')
        k.emit(f'//')
        k.emit(f'// Compute {pfI}: the I-index for (m_ext,p)=({m_ext},0), and (minner,tinner)')
        k.emit(f'// defined by the laneId. For tinner=0, this is described by the following lookup')
        k.emit(f'// table (minner) -> (pfI): {Ilist}')
        k.emit('//')
        k.emit('// FIXME: placeholder algorithm for computing pfI (dynamic programming is best!).')

        k.emit(f'int {pfI} = {Ilist[0]};')

        for mi in range(1, Minner):
            if Ilist[mi] != Ilist[mi-1]:
                k.emit(f'{pfI} = ({minner} < {mi}) ? {pfI} : {Ilist[mi]};')

        if Tinner != 1:
            k.emit(f'{pfI} += {tinner};')
        else:
            k.emit(f'// since Tinner=1, no need for "{pfI} += tinner;"')

    
    def bottom(self, k, tin, nt_in_per_wt):
        """The 'tin', 'nt_in_per_wt' args are string varnames."""
        
 
        nelts = self.Pouter * self.N * self.Tinner * self.Pinner
        us = self.weight_layout.unpadded_byte_stride
        bs = self.weight_layout.touter_byte_stride
        ps = utils.xdiv(bs, 4)   # since 'wp' is a 32-bit type

        k.emit()
        k.emit(f'// PfWeightReader.bottom()')
        k.emit(f'// One touter-step corresponds to (Pouter * N * Tinner * Pinner) = {nelts} W-array elements')
        k.emit(f'// unpadded_byte_stride = {us}, byte_stride = {bs}, pointer_stride = {ps}')

        if self.Tinner > 1:
            k.emit(f"// Since Tinner > 1, we ignore '{nt_in_per_wt}', and always increment the weight pointer '{self.wp}'.")
        else:
            k.emit("// FIXME optimize out mod-operator")
            k.emit(f"if (!(({tin} + {32*self.SW}) % {nt_in_per_wt}))")
            
        k.emit(f"{self.wp} += {ps};")
        

    def emit_kernel(self, k):
        dt32, SW = self.dtype.simd32, self.dtype.simd_width
        assert self.Pinner == SW  # assumed below
        
        k.emit('// Autogenerated by pirate_frb.cuda_generator')
        k.emit()
        k.emit('// For a high-level overview, see the long comment at the top of')
        k.emit('// pirate_frb/cuda_generator/PeakFinder.py')
        k.emit()
        k.emit('#include "../../include/pirate/PeakFindingKernel.hpp"')
        k.emit('#include "../../include/pirate/inlines.hpp"   // vec_equal()')
        k.emit()
        k.emit('#include <cstdio>')
        k.emit('#include <iostream>')
        k.emit()
        k.emit('namespace pirate {')
        k.emit()

        k.emit('// The test kernel does the following (schematically):')
        k.emit('//')
        k.emit('//   for (int tin = 0; tin < nt_in; tin += 32*SW)')
        k.emit('//       for (int mouter = 0; mouter < Mouter; mouter++)')
        k.emit('//           for (int Pouter = 0; pouter < Pouter; pouter++)')
        k.emit('//               call read_weights(), and write to out[]')
        k.emit('//')
        k.emit('// out: shape (nt_in/Dcore, Mouter*Minner, Pouter*Pinner)')
        k.emit('// in: shape (nt_in/(nt_in_per_wt*Tinner), Pouter, N, Tinner, Pinner)')
        k.emit('// nt_in: number of input time samples')
        k.emit('// nt_in_per_wt: time downsampling factor for weight array')
        k.emit('//')
        k.emit('// Caller is responsible for checking:')
        k.emit('//   - nt_in_per_wt is a power of two')
        k.emit('//   - If Tinner == 1, then nt_in_per_wt >= (32 * simd_width)')
        k.emit('//   - If Tinner > 1, then nt_in_per_wt == (32 * simd_width) / Tinner')
        k.emit('//   - nt_in is a mutliple of nt_in_per_wt')
        k.emit('//   - nt_in is a multiple of (32 * simd_width)')
        k.emit('//')
        k.emit('// Launch with 32 threads, 1 block.')
        k.emit()
        
        k.emit(f'__global__ void {self.kernel_name}(void *out_, const void *in_, uint nt_in, uint nt_in_per_wt)')
        k.emit(f'{{')
        k.emit(f'constexpr int Dcore = {self.Dcore};')
        k.emit(f'constexpr int Pouter = {self.Pouter};')
        k.emit(f'constexpr int Mouter = {self.Mouter};')
        k.emit(f'constexpr int Minner = {self.Minner};')
        k.emit(f'constexpr int log2_Minner = {utils.integer_log2(self.Minner)};')
        k.emit()
        k.emit(f'{dt32} *out = ({dt32} *) out_;')
        k.emit(f'const {dt32} *in = (const {dt32} *) in_;')

        k.emit()
        k.emit(f"// Apply per-lane offsets to 'out'.")
        k.emit(f'out += Pouter * (threadIdx.x & (Minner-1));   // m_ext-offset')
        k.emit(f'out += Mouter * Minner * Pouter * (threadIdx.x >> log2_Minner);   // t-offset')

        self.top(k, 'in')

        k.emit()
        k.emit(f'for (uint tin = 0; tin < nt_in; tin += {32*SW}) {{')

        for m_ext in range(0, self.M_ext, self.Minner):
            for p in range(0, self.P, self.Pinner):
                self.read_weights(k, m_ext, p)
                pouter = utils.xdiv(p, self.Pinner)

                k.emit()
                k.emit(f'// (m_ext, p) = ({m_ext}, {p})')
                k.emit(f'out[({m_ext} * Pouter) + {pouter}] = pfw_m{m_ext}_p{p};')
                k.emit()
        
        k.emit(f'// Advance output pointer by ({32*SW}/Dcore) time samples')
        k.emit(f'out += ({32*SW}/Dcore) * Mouter * Minner * Pouter;')

        self.bottom(k, 'tin', 'nt_in_per_wt')
        
        k.emit('}   // end of tin loop')
        k.emit('}   // end of cuda kernel')

        fs = self.frequency_subbands
        m_to_n = ', '.join(str(int(n)) for n,d in fs.m_to_nd)
        m_to_d = ', '.join(str(int(d)) for n,d in fs.m_to_nd)
        n_to_flo = ', '.join(str(int(flo)) for flo,fhi in fs.n_to_frange)
        n_to_fhi = ', '.join(str(int(fhi)) for flo,fhi in fs.n_to_frange)
        sb_counts = ', '.join(str(int(x)) for x in fs.subband_counts)
        
        k.emit('\n// Boilerplate to register the kernel when the library is loaded.')
        k.emit('namespace {')
        k.emit('struct register_hack {')
        k.emit('register_hack() {')
        k.emit('PfWeightReaderMicrokernel::RegistryKey k;')
        k.emit(f'k.dtype = ksgpu::Dtype::native<{self.dtype.scalar}>();')
        k.emit(f'k.subband_counts = {{ {sb_counts} }};')
        k.emit(f'k.K = {self.K};')
        k.emit(f'k.Dcore = {self.Dcore};')
        k.emit(f'k.Tinner = {self.Tinner};')
        k.emit(f'k.P = {self.P};')
        k.emit()
        k.emit('PfWeightReaderMicrokernel::RegistryValue v;')
        k.emit(f'v.cuda_kernel = {self.kernel_name};')
        k.emit(f'v.Mouter = {self.Mouter};')
        k.emit(f'v.Minner = {self.Minner};')
        k.emit()
        k.emit(f'v.pf_weight_layout.dtype =  ksgpu::Dtype::native<{self.dtype.scalar}>();')
        k.emit(f'v.pf_weight_layout.N = {self.N};')
        k.emit(f'v.pf_weight_layout.P = {self.P};')
        k.emit(f'v.pf_weight_layout.Pouter = {self.Pouter};')
        k.emit(f'v.pf_weight_layout.Pinner = {self.Pinner};')
        k.emit(f'v.pf_weight_layout.Tinner = {self.Tinner};')
        k.emit(f'v.pf_weight_layout.touter_byte_stride = {self.weight_layout.touter_byte_stride};')
        k.emit(f'v.pf_weight_layout.validate();  // throws an exception if anything is wrong')
        k.emit()
        k.emit('// Checks consistency of python/C++ FrequencySubbands')
        k.emit(f'FrequencySubbands fs( {{ {sb_counts} }} );')
        k.emit(f'xassert_eq(fs.N, {self.N});')
        k.emit(f'xassert_eq(fs.M << {self.K}, {self.M_ext});   // pair count M_ext')
        k.emit(f'xassert(vec_equal(fs.m_to_n, {{ {m_to_n} }}));')
        k.emit(f'xassert(vec_equal(fs.m_to_d, {{ {m_to_d} }}));')
        k.emit(f'xassert(vec_equal(fs.n_to_flo, {{ {n_to_flo} }}));')
        k.emit(f'xassert(vec_equal(fs.n_to_fhi, {{ {n_to_fhi} }}));')
        k.emit()
        k.emit('bool debug = false;')
        k.emit('PfWeightReaderMicrokernel::registry().add(k, v, debug);')
        k.emit('} // register_hack constructor')
        k.emit('}; // struct register hack')
        k.emit('register_hack hack;')
        k.emit('} // anonymous namespace')
        k.emit()
        k.emit('}   // namespace pirate')

        
    @classmethod
    def write_kernel(cls, filename):
        """Called from 'autogenerate_kernel.py' in the toplevel pirate directory."""
        
        basename = os.path.basename(filename)

        # Typical basename: pf_weight_reader_fp32_n11_n6_n3_n1_K0_Dcore8_P13_Tinner2.cu
        m = re.fullmatch(r'pf_weight_reader_(fp\d+)_((?:n\d+_)*n\d+)_K(\d+)_Dcore(\d+)_P(\d+)_Tinner(\d+)\.cu', basename)
        if not m:
            raise RuntimeError(f"Couldn't match filename '{filename}'")

        dtype = Dtype(m.group(1))
        frequency_subbands = FrequencySubbands.from_fstr(m.group(2))
        K, Dcore, P, Tinner = (int(m.group(i)) for i in range(3, 7))

        pf_weight_reader = PfWeightReader(frequency_subbands, dtype, Dcore, P, Tinner, K)

        if pf_weight_reader.kernel_basename != basename:
            raise RuntimeError("PfWeightReader.write_kernel(): internal error: expected "
                               + f" {pf_weight_reader.kernel_basename=} and {basename=} to be equal")
        
        k = Kernel()
        pf_weight_reader.emit_kernel(k)
        k.write_file(filename)


####################################################################################################


class PfOutput:
    def __init__(self, dtype, Dout):
        """Generator for the PfOutput microkernel.

        Input: partially reduced Z_{st} array, with associated 32-bit argmax values.
        Here, "s" is a spectator index (from the perspective of the PfOutput microkernel).
        In the larger kernel, "s" is a combination of (m,p,tlo). The register assignment is:
         
          [float32]  lane <-> s(0,L) tout(0,5-L)
          [float16]  simd <-> s(0)    lane <-> s(1,L) tout(0,6-L)

        Output: as an "outer" t-loop is iterated, the Z_{st} array gets reduced over
        spectator indices, and two length nt_out=(nt_in/Dout) array gets incrementally
        written to global memory (see below).

        Generated code looks like this:

          constexpr int SW = 32 / dtype.nbits;  // simd width (1 for fp32, 2 for fp16)
        
          // Initialization of output pointers is not supplied by PfOutput.
          T32 *zp = ...;   // per-warp output pointer, points to length (nt_in/(Dout*SW))
          uint *ap = ...;  // per-warp "argmax" pointer, points to length (nt_in/(Dout*SW))
          
          // Loop over t-values is not supplied by PfOutput.
          for (uint tin = 0; tin < nt_in; t += 32*SW) {
        
              // Multiple calls to PfOutput.apply_inner().
        
              pf_output.apply_inner(k, zname1, amax_names1);
                // ...
              pf_output.apply_inner(k, zname2, amax_names2);
                // ...

              // One call to PfOutput.apply_outer(), at bottom of t-loop, to write
              // output incrementally. The'zout' and 'aout' pointers are "owned" by
              // the PfOutput class, and these pointers will be incremented, as data
              // gets written to global memory.

              pf_output.apply_outer(k, 'zp', 'ap', 'tin', 'nt_in');
          }
        """
        
        self.Dout = Dout
        self.dtype = dtype = Dtype(dtype)
        self.L = utils.integer_log2(Dout)
        self.SW = dtype.simd_width
        self.dt32 = dtype.simd32

        # Assumed in this placeholder version of PfOutput, but may change in the future.
        # If it does change, then changes should be reflected in PeakFindingKernelParams::validate()
        # and in code that makes random unit tests.
        assert utils.is_power_of_two(Dout)
        assert self.SW <= Dout <= 32

        self.kernel_name = f'pf_output_fp{32//self.SW}_Dout{Dout}'
        self.kernel_basename = self.kernel_name + '.cu'
        self.apply_inner_called = False
        self.apply_outer_called = False
        
        
    def apply_inner(self, k, z, alist):
        """Emit the inner (within-warp) reduction.

        The 'z' arg is the name of a variable containing Z-values to be reduced (dtype=dt32).
        The 'alist' arg is a list of varnames for corresponding argmax values (length 1,2 for fp32,fp16).
        Contents of the 'alist' registers are opaque "tokens" in class PfOutput.
        """

        dtype, dt32, L, SW = self.dtype, self.dt32, self.L, self.SW
        
        assert not self.apply_outer_called
        assert len(alist) == SW

        k.emit()
        k.emit(f'// PfOutput.apply_inner() called: {z=}, {alist=}')
        k.emit('// These represent partially reduced Z-values, with associated 32-bit argmax values')
        k.emit('// Register assignment is:')

        self._emit_za_register_assignment(k)

        if not self.apply_inner_called:
            k.emit(f'// First call to apply_inner() just initializes zinner, ainner*')
            k.emit(f'{dt32} zinner = {z};')
            for s in range(SW):
                k.emit(f'uint ainner{s} = {alist[s]};')
            self.apply_inner_called = True
            return

        k.emit(f'// Absorbing {z=}, {alist=} into zinner, ainner*')

        if dtype.nbits == 32:
            k.emit(f'ainner0 = ({z} <= zinner) ? ainner0 : {alist[0]};')
            k.emit(f'zinner = fmaxf(zinner, {z});')
        elif dtype.scalar == '__half':
            cmp1, cmp2 = k.get_tmp_rname(2)
            k.emit(f'__half2 {cmp1} = __hle2({z}, zinner);')
            k.emit(f'uint {cmp2} = *reinterpret_cast<uint*>(&{cmp1});  // __half2 -> uint')
            k.emit(f'ainner0 = ({cmp2} & 0xffffu) ? ainner0 : {alist[0]};')
            k.emit(f'ainner1 = ({cmp2} & 0xffff0000u) ? ainner1 : {alist[1]};')
            k.emit(f'zinner = __hmax2(zinner, {z});')
        else:
            raise RuntimeError('should never get here')

    
    def apply_outer(self, k, zout, aout, tin, nt_in):
        """Emit the outer (across-warp) reduction.

        The 'zout' arg is a per-warp (dt32 *) varname.
        The 'aout' arg is a per-warp (uint *) varname.
        The 'tin' and 'nt_in' args are uint varnames.

        NOTE: The'zout' and 'aout' pointers are "owned" by the PfOutput class, and these
        pointers will be incremented, as data gets written to global memory.
        """
        
        dtype, L, SW = self.dtype, self.L, self.SW

        assert self.apply_inner_called
        assert not self.apply_outer_called
        self.apply_outer_called = True
        
        k.emit()
        k.emit(f'// PfOutput.apply_outer() called: {zout=}, {aout}, {tin=}, {nt_in=}')
        k.emit(f'// In this placeholder implementation, we ignore values of tin/nt_in,')
        k.emit(f'// and do partial writes directly to global memory. (FIXME suboptimal)')
        k.emit(f'// Starting point is zinner, {srange("ainner",SW,sep=", ")}, with register assignemnt')

        self._emit_za_register_assignment(k)

        z = 'zinner'
        
        if dtype.scalar != 'float':
            z = 'zinner0'
            lo, hi = k.get_tmp_rname(2)
            k.emit(f'\n// Thread-local reduction from (__half2 zinner) -> (__half zinner0)')
            k.emit(f'__half zinner0 = __low2half(zinner);')
            k.emit(f'__half zinner1 = __high2half(zinner);')
            k.emit(f'ainner0 = (zinner0 < zinner1) ? ainner1 : ainner0;')
            k.emit(f'zinner0 = __hmax(zinner0, zinner1);')

        for b in range(L+1-SW):
            zz, aa = k.get_tmp_rname(2);
            k.emit(f'\n// Reduce {z}, ainner0 over lanes, stride={2**b}')
            k.emit(f'{dtype.scalar} {zz} = __shfl_sync(~0u, {z}, threadIdx.x ^ {2**b});')
            k.emit(f'uint {aa} = __shfl_sync(~0u, ainner0, threadIdx.x ^ {2**b});')
            k.emit(f'ainner0 = ({z} < {zz}) ? {aa} : ainner0;')
            k.emit(f'{z} = {self.dtype.max_scalar(z,zz)};')

        if dtype.scalar == 'float':
            k.emit(f'\n// Now {z}, ainner0 have been fully reduced, with register assignment:')
            k.emit(f'//   lane <-> {srange("s",L)} {srange("tout",5-L)}')
            
            if L >= 1:
                k.emit(f'// Gather onto initial lanes of warp, obtaining register assignment:')
                k.emit(f'//   {srange("l",5-L)} <-> {srange("tout",5-L)}')
                k.emit(f'{z} = __shfl_sync(~0u, {z}, threadIdx.x << {L});')
                k.emit(f'ainner0 = __shfl_sync(~0u, ainner0, threadIdx.x << {L});')
        
        elif dtype.scalar == '__half':
            k.emit(f'\n// Now {z}, ainner0 have been fully reduced, with register assignment:')
            k.emit(f'//   lane <-> {srange("s",1,L)} {srange("tout",6-L)}')
            
            k.emit(f'// Gather {z} into initial lanes of warp, and pack to (__half2 zinner):')
            k.emit(f'//   [zinner] simd <-> tout0,  {srange("l",5-L)} <-> {srange("tout",1,6-L)}')
            
            lo, hi = k.get_tmp_rname(2)
            k.emit(f'__half {lo} = __shfl_sync(~0u, {z}, (threadIdx.x << {L}));')
            k.emit(f'__half {hi} = __shfl_sync(~0u, {z}, (threadIdx.x << {L}) + {1<<(L-1)});')
            k.emit(f'zinner = __halves2half2({lo}, {hi});')

            if L >= 2:
                k.emit(f'// Gather ainner0 onto initial lanes of warp:')
                k.emit(f'//   [ainner0] {srange("l",6-L)} <-> {srange("tout",6-L)}')
                k.emit(f'ainner0 = __shfl_sync(~0u, ainner0, threadIdx.x << {L-1});')

        else:
            raise RuntimeError('should never get here')

        k.emit(f'\n// Now write zinner, ainner0 to global memory (may be partial writes)')
        k.emit(f'// This code could be improved, but apply_outer() is currently a placeholder anyway.')
        
        nz = 2**(5-L)
        na = 2**(4+SW-L)
        laneId = k.get_tmp_rname()
        
        k.emit(f'uint {laneId} = (threadIdx.x & 0x1f); // laneId')
        k.emit(f'if ((threadIdx.x & 0x1f) < {nz})')
        k.emit(f'    {zout}[{laneId}] = zinner;')
        k.emit(f'if ((threadIdx.x & 0x1f) < {na})')
        k.emit(f'    {aout}[{laneId}] = ainner0;')
        k.emit(f'{zout} += {nz};')
        k.emit(f'{aout} += {na};')
        
        k.emit(f'\n// PfOutput.apply_outer() ends here')
        
    
    def _emit_za_register_assignment(self, k):
        """Helper function, called by apply_inner() and apply_outer()."""
        
        dtype, L = self.dtype, self.L
        
        if dtype.scalar == 'float':
            k.emit(f'//   [z,a0]: lane <-> {srange("s",L)} {srange("tout",5-L)}')
        elif dtype.scalar == '__half':            
            k.emit(f'//   [z]: simd <-> s0  lane <-> {srange("s",1,L)} {srange("tout",6-L)}')
            k.emit(f'//   [a0+a1]:  reg <-> s0   lane <-> {srange("s",1,L)} {srange("tout",6-L)}')
        else:
            raise RuntimeError('should never get here')

        
    @classmethod
    def write_kernel(cls, filename):
        """Called from 'autogenerate_kernel.py' in the toplevel pirate directory."""
        
        basename = os.path.basename(filename)
        
        m = re.fullmatch(r'pf_output_(fp\d+)_Dout(\d+)\.cu', basename)
        if not m:
            raise RuntimeError(f"Couldn't match filename '{filename}'")

        dtype = Dtype(m.group(1))
        Dout = int(m.group(2))

        pf_output = PfOutput(dtype, Dout)
        assert pf_output.kernel_basename == basename

        k = Kernel()
        SW = pf_output.SW
        
        k.emit('// Autogenerated by pirate_frb.cuda_generator')
        k.emit()
        k.emit('// For a high-level overview, see the long comment at the top of')
        k.emit('// pirate_frb/cuda_generator/PeakFinder.py')
        k.emit()
        k.emit('#include <cstdio>')
        k.emit('#include <iostream>')
        k.emit('#include "../../include/pirate/PeakFindingKernel.hpp"')
        k.emit()
        k.emit('namespace pirate {')
        k.emit()

        k.emit(f'// Use 4 calls to apply_inner() inside t-loop.')
        k.emit(f'// Thus, the number of reduced spectator indices is 4*Dout = 4*{Dout} = {4*Dout}')
        k.emit(f'//')
        k.emit(f'// zout: shape (nt_in//Dout) == (nt_in//{Dout})')
        k.emit(f'// aout32: shape (nt_in//Dout) == (nt_in//{Dout})')
        k.emit(f'// zin: shape (4, nt_in)')
        k.emit(f'// ain32: shape (4, nt_in)')
        k.emit(f'// nt_in: number of input time samples')
        k.emit('//')
        k.emit('// Caller is responsible for checking:')
        k.emit('//   - nt_in is a multiple of (32 * simd_width)')
        k.emit()
        k.emit(f'// Call with 32 threads, and 1 threadblock.')

        k.emit(f'__global__ void {pf_output.kernel_name}(void *zout_, uint *aout32, void *zin_, uint *ain32, uint nt_in)')
        k.emit(f'{{')

        if dtype.scalar == 'float':
            k.emit(f'float *zout32 = (float *) zout_;')
            k.emit(f'float *zin32 = (float *) zin_;')
        elif dtype.scalar == '__half':
            k.emit(f'__half2 *zout32 = (__half2 *) zout_;')
            k.emit(f'__half2 *zin32 = (__half2 *) zin_;')
            k.emit(f'uint2 *ain64 = (uint2 *) ain32;')
        else:
            raise RuntimeError('should never get here')

        k.emit(f'\nfor (uint tin = 0; tin < nt_in; tin += {32*SW}) {{')
        
        for s in range(4):
            if dtype.scalar == 'float':
                p = f'{s}*nt_in + ' if (s > 0) else ''
                k.emit(f'float z{s} = zin32[{p}threadIdx.x];')
                k.emit(f'uint a{s} = ain32[{p}threadIdx.x];')
                pf_output.apply_inner(k, f'z{s}', [f'a{s}'])
            elif dtype.scalar == '__half':
                p = f'{s}*(nt_in>>1) + ' if (s > 0) else ''
                k.emit(f'__half2 z{s} = zin32[{p}threadIdx.x];')
                k.emit(f'uint2 a{s} = ain64[{p}threadIdx.x];')
                pf_output.apply_inner(k, f'z{s}', [f'a{s}.x', f'a{s}.y'])
            else:
                raise RuntimeError('should never get here')
                
            k.emit()

        k.emit(f'// Advance input pointers')
        k.emit(f'zin32 += 32;')
        k.emit(f'ain{32*dtype.simd_width} += 32;')  # either 'ain32' or 'ain64'
        k.emit()

        pf_output.apply_outer(k, 'zout32', 'aout32', 'tin', 'nt_in')
        
        k.emit('}   // end of tin loop')
        k.emit('}   // end of cuda kernel')

        k.emit('\n// Boilerplate to register the kernel when the library is loaded.')
        k.emit('namespace {')
        k.emit('struct register_hack {')
        k.emit('register_hack() {')
        k.emit('PfOutputMicrokernel::RegistryKey k;')
        k.emit(f'k.dtype = ksgpu::Dtype::native<{dtype.scalar}>();')
        k.emit(f'k.Dout = {pf_output.Dout};')
        k.emit()
        k.emit('PfOutputMicrokernel::RegistryValue v;')
        k.emit(f'v.cuda_kernel = {pf_output.kernel_name};')
        k.emit()
        k.emit('bool debug = false;')
        k.emit('PfOutputMicrokernel::registry().add(k, v, debug);')
        k.emit('} // register_hack constructor')
        k.emit('}; // struct register hack')
        k.emit('register_hack hack;')
        k.emit('} // anonymous namespace')
        k.emit()
        
        k.emit('}   // namespace pirate')
        k.write_file(filename)
