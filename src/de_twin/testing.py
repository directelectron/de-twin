"""Test your automation against a twin: every face on free ports, in one ``with``.

::

    import deapi
    from de_twin.testing import served_twin

    def test_my_autofocus():
        with served_twin("Ted Pella 607", camera="DE16") as t:
            client = deapi.Client(); client.usingMmf = False
            client.connect(port=t.deapi_port)          # your code talks to "DE-Server"
            scope = t.microscope()                     # ... and to "the microscope"
            run_my_autofocus(client, scope)
            assert abs(t.twin.column.get("Defocus")) < 0.2

Or as a pytest fixture (``conftest.py``)::

    import pytest
    from de_twin.testing import served_twin

    @pytest.fixture
    def twin_server():
        with served_twin("Dense Au on holey C", camera="DESim", deapi=True, soap=True) as t:
            yield t

The specimen seed fixes where every particle is (``specimen_seed=``) and ``seed=`` fixes
the detector noise. The clock runs 20x real time by default so stage moves made over SOAP
arrive quickly; ``clock="manual"`` is fully deterministic for in-process use.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ServedTwin:
    """A twin and the faces serving it. Ports are the bound ones (``0`` asked for any)."""

    twin: Any
    deapi_port: int | None = None
    soap_port: int | None = None
    control_url: str | None = None
    _stops: list = field(default_factory=list, repr=False)

    def microscope(self):
        """de_microscope's column interface on this twin: in-process, or over the SOAP face
        when de_microscope is installed and the twin serves SOAP (so the test exercises the
        same path a real microscope would)."""
        from .microscope import connect, have_de_microscope

        if self.soap_port and have_de_microscope():
            return connect(f"127.0.0.1:{self.soap_port}")
        return connect(self.twin)

    def control(self):
        """A :class:`~de_twin.control.TwinControl` for this twin (switch specimen, load data)."""
        from .control import TwinControl

        return TwinControl(self.control_url) if self.control_url else TwinControl(self.twin)


@contextlib.contextmanager
def served_twin(
    specimen: Any = "Dense Au on holey C",
    camera: str = "DESim",
    *,
    deapi: bool = True,
    soap: bool = True,
    control: bool = False,
    clock: Any = "fast",
    pace: bool = False,
    recording: str | None = None,
    recording_side: int | None = None,
    **twin_kw: Any,
) -> Iterator[ServedTwin]:
    """Build a :class:`~de_twin.twin.DigitalTwin` and serve it on free localhost ports.

    ``deapi`` needs ``de-twin[deapi]``. ``clock``: ``"fast"`` (real time x20, the default:
    stage moves over SOAP arrive quickly), ``"real"``, ``"manual"`` (deterministic, for
    in-process work: a manual clock only advances as frames are taken, so a stage move made
    over SOAP waits forever) or a clock object. ``pace=False`` returns deapi acquisitions as fast as they
    render instead of in camera time. Extra keywords go to ``DigitalTwin``.
    """
    from .clock import Clock, ManualClock
    from .twin import DigitalTwin

    if clock == "fast":
        clock = Clock(time_scale=20.0)
    elif clock == "manual":
        clock = ManualClock()
    elif clock == "real":
        clock = Clock()
    twin = DigitalTwin(specimen, camera=camera, clock=clock, **twin_kw)
    served = ServedTwin(twin)
    try:
        if recording:
            twin.load_recording(recording, side=recording_side)
        if soap:
            from .faces.temchannel_soap import TemChannelServer

            s = TemChannelServer(twin.column, host="127.0.0.1", port=0).start()
            served.soap_port = s.port
            served._stops.append(s.stop)
        if deapi:
            from .faces.deapi_server import TwinDeapiServer

            d = TwinDeapiServer(twin, port=0, pace=pace).start()
            served.deapi_port = d.port
            served._stops.append(d.stop)
        if control:
            from .faces.control import ControlServer

            c = ControlServer(twin, port=0).start()
            served.control_url = c.url
            served._stops.append(c.stop)
        yield served
    finally:
        for stop in reversed(served._stops):
            try:
                stop()
            except Exception:  # pragma: no cover - best effort teardown
                pass
        twin.close()


__all__ = ["ServedTwin", "served_twin"]
