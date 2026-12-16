"""FrbSifterClient method injections, plus re-export of the pybind11 class."""

import math

import numpy as np
import yaml

import ksgpu
from ..pirate_pybind11 import FrbSifterClient


def _to_yaml(name, value):
    """Return 'value' unchanged if it is a str, else yaml.dump() it to a string."""
    if isinstance(value, str):
        return value
    try:
        return yaml.dump(value)
    except Exception as e:
        raise RuntimeError(f"FrbSifterClient: argument {name!r} (type {type(value).__name__}) is "
                           f"neither a str nor yaml-serializable: {e}") from e


@ksgpu.inject_methods(FrbSifterClient)
class FrbSifterClientInjections:
    """Pirate's client side of the grouper -> sifter protocol (frb_sifter.proto).

    Two kinds of sender use it: a grouper, which sends the search's events
    (``from_simulator=False``), and the fake X-engine, which sends a parallel stream of
    "ideal" simulated events (``from_simulator=True``), so that the sifter can compare the
    two. The client sends a ConfigMessage once, then one FrbEventsMessage per time chunk.

    A chunk's events may be handed off in pieces, one beam range per ``send_events()`` call
    (e.g. one beam batch at a time). The client merges the pieces, and when they cover all
    beams, a C++ worker thread sends the chunk's message. Messages are sent in order, one at a
    time.

    Constructor::

        FrbSifterClient(sifter_ip_addr, from_simulator=False, timeout=1.0,
                        drop_on_failure=False, max_queued_messages=16)

    where:

    - ``sifter_ip_addr`` (str) is the sifter's ``ip:port`` address.
    - ``from_simulator`` (bool) is sent in each FrbEventsMessage.
    - ``timeout`` (float) is the deadline of each FrbEvents RPC, in seconds. Until it expires,
      an unreachable sifter is waited for.
    - ``drop_on_failure`` (bool): if False (the default), a message whose RPC fails or expires
      stops the client, and the next ``send_events()`` or ``wait_until_sent()`` raises the
      error. If True, the message is dropped, counted by ``get_num_dropped()``, and reported
      on stdout.
    - ``max_queued_messages`` (int): a queue of unsent messages this long means that the
      sifter is unreachable, or can't keep up, and ``send_events()`` raises. (A producer that
      runs faster than real time can fill the queue before the first RPC's deadline expires.)

    A message that the sifter rejects (reply ``ok=False``) is reported on stderr, and doesn't
    stop the client.

    Usage::

        with FrbSifterClient('127.0.0.1:7100') as sifter:
            sifter.send_configuration(xengine_metadata, time_samples_per_chunk, ...)
            for ichunk in ...:
                sifter.send_events(ichunk, 0, nbeams, events, coarsegrain_snr)

    where ``ichunk`` is an absolute (FPGA-based) chunk index, and ``events`` is an
    FrbEventList. The context manager calls ``close()`` on exit.

    Attributes (read-only):

    - ``sifter_ip_addr`` (str) -- the sifter's ``ip:port`` address.
    """
    # This class docstring (above) is the FrbSifterClient docstring: the pybind11 binding
    # deliberately sets none, and ksgpu.inject_methods copies this one onto the class
    # (option 2 in notes/docstrings.md).

    # Save the pybind11 C++ constructor, so that the python __init__ below can call it (the
    # ksgpu.inject_methods constructor-override pattern).
    _cpp_init = FrbSifterClient.__init__

    def __init__(self, sifter_ip_addr, from_simulator=False, timeout=1.0, drop_on_failure=False,
                 max_queued_messages=16):
        timeout = float(timeout)
        if not (math.isfinite(timeout) and (timeout > 0)):
            raise ValueError(f"FrbSifterClient: timeout must be a finite number of seconds > 0, "
                             f"got {timeout!r}")
        rpc_timeout_ms = max(1, round(1000 * timeout))
        self._cpp_init(sifter_ip_addr, bool(from_simulator), rpc_timeout_ms, bool(drop_on_failure),
                       int(max_queued_messages))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        return f"FrbSifterClient({self.sifter_ip_addr!r})"

    def send_configuration(self, xengine_metadata, time_samples_per_chunk, pirate_yaml="",
                           dedispersion_plan_yaml="", grouper_yaml="", search_ip_addr=""):
        """Send the ConfigMessage (CheckConfiguration RPC), and wait for the sifter's reply.

        Must be called once, before ``send_events()``. Raises if the sifter is unreachable
        (without waiting for it to come up), or rejects the configuration.

        The metadata supplies the beam set id, the beam ids (whose count is the number of
        beams that ``send_events()`` must cover per chunk) and the X-engine yaml. Each yaml
        argument may be a str (sent unmodified), or any yaml-serializable object (sent as
        ``yaml.dump(obj)``). The fake X-engine sends only the metadata, and leaves the other
        arguments empty.

        Parameters
        ----------
        xengine_metadata : XEngineMetadata
            The X-engine metadata of the beam set.
        time_samples_per_chunk : int
            With the metadata's ``seq_per_frb_time_sample``, gives the chunk length in FPGA
            counts.
        pirate_yaml : str or object
            The dedispersion config.
        dedispersion_plan_yaml : str or object
            The dedispersion plan.
        grouper_yaml : str or object
            Grouper-specific configuration.
        search_ip_addr : str
            The producer FrbServer's FrbSearch RPC endpoint (``ip:port``), so that the sifter
            can call back to pirate. Sent as-is (not yaml-serialized).
        """
        self._send_configuration(
            xengine_metadata,
            int(time_samples_per_chunk),
            _to_yaml("pirate_yaml", pirate_yaml),
            _to_yaml("dedispersion_plan_yaml", dedispersion_plan_yaml),
            _to_yaml("grouper_yaml", grouper_yaml),
            search_ip_addr)

    def send_events(self, ichunk, ibeam_start, ibeam_end, events, coarsegrain_snr=None):
        """Hand off the events of one time chunk, for a range of beams. Doesn't block.

        Hands off the events of absolute (FPGA-based) chunk ``ichunk``, for the beam indices
        ``[ibeam_start, ibeam_end)`` (positions in ``xengine_metadata.beam_ids``). When a
        chunk's ranges cover all beams, the chunk's message is queued, and a worker thread
        sends it (see ``wait_until_sent()``). The arguments are copied, so the caller may reuse
        its arrays at once.

        Rules, whose violation raises (and stops the client):

        - Only one chunk may be partly handed off at a time, and chunks must increase.
        - Within a chunk, beam ranges may come in any order, but must not overlap.
        - ``coarsegrain_snr`` is given for all of a chunk's ranges, or for none.
        - Every event's beam id must be one of the range's beam ids.

        A chunk's message carries the events of its ranges in hand-off order, and the
        ``coarsegrain_snr`` of all beams, in beam order.

        Parameters
        ----------
        ichunk : int
            Absolute (FPGA-based) chunk index.
        ibeam_start : int
            The first beam index of the range.
        ibeam_end : int
            One past the last beam index of the range.
        events : FrbEventList
            The range's events.
        coarsegrain_snr : array_like or None
            The range's per-beam coarse-grained S/N over the chunk (length
            ``ibeam_end - ibeam_start``), as a 1-d numpy or cupy array, or any 1-d iterable. A
            cupy array is copied to the host with ``.get()``. Cast to float64.
        """
        if coarsegrain_snr is None:
            cg = np.zeros(0)   # the C++ method reads an empty array as "none"
        else:
            cg = coarsegrain_snr
            if type(cg).__module__.split('.', 1)[0] == 'cupy':
                cg = cg.get()   # cupy raises on implicit conversion to numpy
            cg = np.ascontiguousarray(cg, dtype=np.float64)
            if cg.size == 0:
                raise ValueError(f"FrbSifterClient.send_events: coarsegrain_snr has length 0 "
                                 f"(expected ibeam_end - ibeam_start = {ibeam_end - ibeam_start})")

        self._send_events(int(ichunk), int(ibeam_start), int(ibeam_end), events, cg)
