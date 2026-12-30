# Unit tests for pirate_frb

# Not a test -- a diagnostic, reached as 'pirate_frb dev coverage'. See its module docstring.
from .coverage import report_coverage

from .test_assembled_frame_allocator import test_assembled_frame_allocator
from .test_assembled_frame_asdf import test_assembled_frame_asdf
from .test_atomic_out import test_atomic_out
from .test_bowtie_grouper import test_bowtie_grouper
from .test_chord_incoherent_file import test_chord_incoherent_file
from .test_decode_argmax import test_decode_argmax
from .test_dedispersion_config import test_primary_tree_chains, test_random_args_flags, test_zone_nfreq_coarse, test_placeholder_for_rfi, test_grouper_config
from .test_gpu_pf_kernel_bindings import test_gpu_pf_kernel_bindings
from .test_grouper_selection import test_grouper_selection
from .test_grouper_handshake import test_grouper_handshake
from .test_network import test_network, test_slow_subscriber
from .test_offline_grouper import test_offline_grouper
from .test_offline_dedisperser import test_offline_dedisperser
from .test_pulse_injection import test_pulse_injection, test_pulse_invariants
from .test_python_grouper import test_python_grouper
from .test_server import test_server
from .test_sifter_client import test_sifter_client
from .test_snrmap_file import test_snrmap_file
from .test_subbands import test_frequency_subbands_parity, test_subband_property
from .test_two_stage_grouper import test_two_stage_grouper

