"""FrbSifterClient method injections, plus re-export of the pybind11 class."""

import math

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
    Before that, ``ping()`` can check that the sifter is reachable (e.g. at startup).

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
                events = ...   # an FrbEventList
                events.set_coverage(ichunk, 0, nbeams, coarse_snr_max)
                sifter.send_events(events)

    where ``ichunk`` is an absolute (FPGA-based) chunk index, and ``coarse_snr_max`` is None,
    or a 1-d float64 numpy array of length ``nbeams`` (sent in the proto field coarsegrain_snr).
    The context manager calls ``close()`` on exit.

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
