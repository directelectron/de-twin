"""The control face (HTTP/JSON + RPC) and its Python client."""

from __future__ import annotations

import json
import urllib.request

import numpy as np
import pytest

from de_twin import DigitalTwin
from de_twin.clock import ManualClock
from de_twin.control import ControlError, TwinControl
from de_twin.faces.control import ControlServer, TwinController, handle, handle_message


@pytest.fixture(scope="module")
def twin():
    t = DigitalTwin("Dense Au on holey C", camera="DESim", clock=ManualClock())
    yield t
    t.close()


@pytest.fixture(scope="module")
def server(twin):
    with ControlServer(twin, port=0) as s:
        yield s


@pytest.fixture
def tc(server):
    return TwinControl(server.url)


def test_state_and_catalogue(tc):
    st = tc.state()
    assert st["source"] == "specimen" and st["camera"] == "DESim"
    assert st["specimen"]["config"]["preparation"] == "nanoparticles"
    cat = tc.catalogue()
    groups = {s["group"] for s in cat["specimens"]}
    assert {"Presets", "Calibration standards", "Test patterns"} <= groups
    assert "thickness_map" in cat["preparations"]
    assert "particle_density_per_um2" in cat["relevant_options"]["nanoparticles|mesh_grid"]


def test_switch_specimen_by_name_config_and_file(tc, tmp_path):
    assert tc.set_specimen("607")["specimen"]["name"].startswith("Ted Pella 607")
    st = tc.set_specimen({"preparation": "thickness_map", "options": {"map_thickness_nm": 30}}, seed=5)
    assert st["specimen"]["config"]["preparation"] == "thickness_map"
    assert st["specimen"]["config"]["seed"] == 5
    path = tmp_path / "mine.yaml"
    assert tc.save_specimen(path, name="Mine").endswith("mine.yaml")
    tc.set_specimen("Dense Au on holey C")
    assert tc.set_specimen(path)["specimen"]["name"] == "Mine"


def test_live_options(tc):
    tc.set_specimen("Dense Au on holey C")
    st = tc.set_options(particle_density_per_um2=50.0)
    assert st["specimen"]["config"]["options"]["particle_density_per_um2"] == 50.0
    with pytest.raises(ControlError) as e:
        tc.set_options(not_an_option=1)
    assert e.value.status == 400


def test_errors_are_messages(tc):
    with pytest.raises(ControlError) as e:
        tc.set_specimen("no such specimen")
    assert e.value.status == 400 and "de-twin list" in str(e.value)
    with pytest.raises(ControlError) as e:
        tc.load_recording("C:/no/such/recording.mrc")
    assert e.value.status == 400


def test_column_and_stage_through_the_microscope_interface(tc):
    tc.set_specimen("Dense Au on holey C")
    v = tc.move_stage(12.0, -4.0)["values"]
    assert v["StageX"] == pytest.approx(12.0) and v["StageY"] == pytest.approx(-4.0)
    assert tc.set("Magnification", 20000)["values"]["Magnification"] == pytest.approx(20000, rel=0.2)
    with pytest.raises(ControlError) as e:
        tc.set("HighTension", 100)
    assert e.value.status == 409  # the column refuses, as de_microscope's does
    feats = tc.features()
    assert feats and {"x", "y", "name"} <= set(feats[0])
    tc.go_to(0)
    x, y = tc.stage_xy()
    assert (x, y) == pytest.approx((feats[0]["x"], feats[0]["y"]), abs=1e-3)


def test_pictures(tc):
    png, extent = tc.overview_png(128)
    assert png[:4] == b"\x89PNG" and len(extent) == 4 and extent[0] < extent[1]
    assert tc.snap_png(0.01, 64)[:4] == b"\x89PNG"


def test_ui_and_files_routes(server):
    html = urllib.request.urlopen(server.url + "/ui/index.html").read().decode()
    assert "createTwinPanel" in html
    js = urllib.request.urlopen(server.url + "/ui/twin_panel.js")
    assert js.headers["Content-Type"].startswith("text/javascript")
    listing = json.loads(urllib.request.urlopen(server.url + "/api/files").read())
    assert "entries" in listing
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(server.url + "/ui/../control.py")


def test_rpc_form_matches_http(twin):
    c = TwinController(twin)
    r = handle_message(c, {"id": 3, "method": "GET", "path": "/api/state"})
    assert r["id"] == 3 and r["ok"] and r["data"]["camera"] == "DESim"
    img = handle_message(c, {"id": 4, "method": "GET", "path": "/api/overview.png?size=64"})
    assert img["data_url"].startswith("data:image/png;base64,")
    assert handle(c, "GET", "/api/nope").status == 404


def test_local_client_needs_no_server(twin):
    tc = TwinControl(twin)
    assert tc.state()["camera"] == "DESim"
    tc.set_specimen("Au thin film 20 nm", start=False)
    assert tc.state()["specimen"]["config"]["preparation"] == "thin_film"


def test_png_bytes_shape():
    from de_twin.faces.control import png_bytes

    data = png_bytes(np.arange(12.0).reshape(3, 4))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
