"""de_twin.testing.served_twin: the automation-test harness users copy into conftest.py."""

from __future__ import annotations

import time

import pytest

from de_twin.testing import served_twin


def test_soap_and_control_without_deapi():
    with served_twin("607", deapi=False, soap=True, control=True) as t:
        assert t.soap_port and t.control_url and t.deapi_port is None
        scope = t.microscope()
        scope.move_stage(3.0, 4.0)
        x, y = scope.stage_xy()
        assert (x, y) == pytest.approx((3.0, 4.0), abs=1e-3)
        tc = t.control()
        tc.set_specimen("Au thin film 20 nm", start=False)
        assert t.twin.specimen.config.preparation == "thin_film"


def test_deapi_acquisition_through_the_harness():
    deapi = pytest.importorskip("deapi")
    with served_twin("Dense Au on holey C", soap=False) as t:
        c = deapi.Client()
        c.usingMmf = False
        c.connect(port=t.deapi_port)
        c["Frames Per Second"] = 40
        c["Frame Count"] = 2
        c.start_acquisition(1)
        deadline = time.time() + 30
        while c.acquiring and time.time() < deadline:
            time.sleep(0.02)
        img = c.get_result("sumtotal")[0]
        assert img.size > 0
        c.disconnect()
