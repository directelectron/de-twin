"""deapi face: a real deapi.Client against TwinFakeServer (stub twin, and the real twin if ready)."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

deapi = pytest.importorskip("deapi")
pytestmark = pytest.mark.deapi

from de_twin.clock import Clock, ManualClock
from de_twin.column import Column
from de_twin.faces.camera_health import (
    STATUS_DARK_REFERENCE_MISSED,
    STATUS_GAIN_REFERENCE_MISSED,
    STATUS_WAIT_FOR_COOL_DOWN,
    CameraHealth,
)
from de_twin.faces.deapi_protocol import TEMPERATURE_PROP, _property_key
from de_twin.faces.deapi_request import request_from_properties
from de_twin.faces.deapi_server import TwinDeapiServer
from de_twin.holder import NoHolder
from de_twin.processing import Processor
from de_twin.state import ExposureMode, FrameMeta, RenderMode, Roi


class StubDetector:
    def __init__(self, shape=(64, 96)):
        self.model = SimpleNamespace(name="StubCam", sensor_shape=shape, full_frame_time_s=0.001)

    def roi(self, request):
        h, w = self.model.sensor_shape
        return request.hw_roi or Roi(0, 0, w, h)

    def output_shape(self, request):
        r = self.roi(request)
        bx, by = request.hw_binning
        return r.h // by, r.w // bx


class StubTwin:
    """Raw frames: dark offset 100 ADU + (beam) a bright column at stage x."""

    def __init__(self):
        self.lock = threading.RLock()
        self.clock = Clock()
        self.column = Column(clock=self.clock, stage_speed_um_s=1e6)
        self.detector = StubDetector()
        self.holder = NoHolder(clock=self.clock)
        self.requests = []
        self.specimen_name = None
        #: Seconds each frame takes, for a test that needs an exposure to last.
        self.frame_delay_s = 0.0

    def set_specimen(self, name):
        self.specimen_name = name

    def frames(self, request, pace=False, stop=None):
        self.requests.append(request)
        h, w = self.detector.output_shape(request)
        rng = np.random.default_rng(request.acquisition_index)
        for i in range(request.total_frames):
            if stop is not None and stop.is_set():
                return
            if self.frame_delay_s:
                time.sleep(self.frame_delay_s)
            state = self.column.state()
            blanked = not request.beam_reaches_detector or state.beam_blanked
            frame = 100.0 + rng.normal(0, 2, (h, w))
            if not blanked:
                if request.exposure_mode == ExposureMode.GAIN:
                    frame += 400.0
                else:
                    column = int(state.stage.x_um) % w
                    frame[:, column] += 3000.0
                    frame += 50.0
            meta = FrameMeta(
                frame_index=i,
                time_s=self.clock.now(),
                exposure_s=request.frame_time_s,
                electrons_per_pixel=0.0 if blanked else 5.0,
                render_mode=RenderMode.TEM_IMAGING,
                blanked=blanked,
                scan_point=_scan_point(request, i),
                microscope=state,
            )
            yield np.clip(frame, 0, 65535).astype(np.uint16), meta

    def virtual_image(self, request, inner, outer):
        nx, ny = request.scan.size
        return np.arange(nx * ny, dtype=np.float32).reshape(ny, nx)


def _scan_point(request, i):
    if not request.scan.enabled:
        return None
    nx, ny = request.scan.size
    p = (i // request.scan.frames_per_point) % (nx * ny)
    return p % nx, p // nx


@pytest.fixture
def twin():
    return StubTwin()


@pytest.fixture
def server(twin):
    srv = TwinDeapiServer(twin, port=0, pace=False).start()
    yield srv
    srv.stop()


@pytest.fixture
def client(server):
    c = deapi.Client()
    c.usingMmf = False
    c.connect(port=server.port)
    yield c
    c.disconnect()


def _acquire(client, frame_type="singleframe_integrated", n=1):
    client.start_acquisition(n)
    deadline = time.time() + 10
    while client.acquiring and time.time() < deadline:
        time.sleep(0.01)
    image, _pixel_format, attrs, _hist = client.get_result(frame_type)
    return image, attrs


def test_connect_and_properties(client, twin):
    assert client["Camera Name"] == "StubCam"
    assert client["Sensor Size X (pixels)"] == 96 and client["Sensor Size Y (pixels)"] == 64
    assert client["Image Size X (pixels)"] == 96
    assert client["Instrument Project Magnification"] == 20000.0
    assert client["Instrument Project Name"] == "MAG1"
    assert "PROJ_Magnification=20000" in client["Instrument Metadata"]
    twin.column.move_stage(x=42.0)  # waits: the stage travels at 100 um/s
    assert client["Instrument Stage Position X (micrometers)"] == 42.0
    client["Frames Per Second"] = 100
    client["Exposure Time (seconds)"] = 0.05
    assert client["Frame Count"] == 5
    client["Frame Count"] = 3
    assert client["Exposure Time (seconds)"] == pytest.approx(0.03)
    assert TEMPERATURE_PROP in client.list_properties()
    client["Simulator Virtual Specimen"] = "Gold grating"
    assert twin.specimen_name == "Gold grating"
    spec = client.get_property_specifications("Exposure Mode")
    # deapi releases name these fields differently (options/valueType vs values/prop_allowable_type)
    options = getattr(spec, "options", None) or getattr(spec, "values", None)
    allowable = getattr(spec, "valueType", None) or getattr(spec, "prop_allowable_type", None)
    assert "Dark" in options and "Set" in getattr(allowable, "name", str(allowable))


def test_request_mapping(client, server, twin):
    client["Frames Per Second"] = 50
    client["Frame Count"] = 4
    client["Exposure Mode"] = "Dark"
    client["Hardware Binning X"] = 2
    client.set_hw_roi(0, 0, 64, 32)
    req = server.fake.request()
    assert req.exposure_mode == ExposureMode.DARK
    assert req.frame_time_s == pytest.approx(0.02) and req.total_frames == 4
    assert req.hw_binning == (2, 2)
    assert req.hw_roi == Roi(0, 0, 64, 32)
    assert req.camera_model == "StubCam"
    props = {
        "Frames Per Second": 10,
        "Frame Count": 2,
        "Exposure Mode": "Normal",
        "Hardware ROI Offset X": 0,
        "Hardware ROI Offset Y": 0,
        "Hardware ROI Size X": 96,
        "Hardware ROI Size Y": 64,
        "Hardware Binning X": 1,
        "Hardware Binning Y": 1,
        "Scan - Enable": "On",
        "Scan - Size X": 4,
        "Scan - Size Y": 3,
        "Scan - Camera Frames Per Point": 2,
        "Scan - Repeats": 1,
        "Scan - ROI Enable": "Off",
        "Grabbing - Frames Per Buffer": 1,
        "Scan - Type": "Raster",
    }
    r = request_from_properties(props.__getitem__, "X", (64, 96))
    assert r.hw_roi is None and r.scan.enabled and r.scan.size == (4, 3)
    assert r.total_frames == 4 * 3 * 2


def test_singleframe_dark_vs_normal_and_sum(client, twin):
    client["Frames Per Second"] = 100
    client["Frame Count"] = 3
    normal, attrs = _acquire(client, "singleframe_integrated")
    assert normal.shape == (64, 96) and normal.dtype == np.uint16
    assert attrs.frameCount == 3
    client["Exposure Mode"] = "Dark"
    dark, _ = _acquire(client, "singleframe_integrated")
    assert dark.mean() == pytest.approx(100, abs=2)
    assert normal.mean() > dark.mean() + 40
    client["Exposure Mode"] = "Normal"
    total, attrs = _acquire(client, "sumtotal")
    assert total.dtype == np.float32
    assert total.mean() == pytest.approx(3 * normal.mean(), rel=0.05)
    assert twin.requests[1].exposure_mode == ExposureMode.DARK
    assert not twin.requests[1].beam_reaches_detector


def test_gain_mode_is_flood(client):
    client["Exposure Mode"] = "Gain"
    flood, _ = _acquire(client)
    assert flood.mean() == pytest.approx(500, abs=5)
    assert flood.std() < 10  # no specimen, no bright column


def test_stage_moves_change_the_image(client, twin):
    a, _ = _acquire(client)
    twin.column.set_stage(x=30.0)
    twin.column.wait_idle()
    b, _ = _acquire(client)
    assert int(np.argmax(a.mean(axis=0))) == 0
    assert int(np.argmax(b.mean(axis=0))) == 30
    assert client["Instrument Stage Position X (micrometers)"] == 30.0


def test_hw_roi_and_binning_shape(client):
    client.set_hw_roi(16, 8, 64, 32)
    client["Hardware Binning X"] = 2
    client.update_image_size()
    image, attrs = _acquire(client)
    assert image.shape == (16, 32)
    assert (attrs.frameWidth, attrs.frameHeight) == (32, 16)


def test_scan_virtual_images(client, twin):
    client["Scan - Enable"] = "On"
    client["Scan - Size X"] = 6
    client["Scan - Size Y"] = 4
    client.update_scan_size()
    client.start_acquisition(1)
    while client.acquiring:
        time.sleep(0.01)
    vi, *_ = client.get_result("virtual_image0")
    assert vi.shape == (4, 6)
    assert np.all(vi > 0)
    assert twin.requests[-1].scan.enabled and twin.requests[-1].total_frames == 24
    haadf, *_ = client.get_result("external_image1")
    assert haadf.shape == (4, 6)
    assert haadf[3, 5] == pytest.approx(23)


def test_movie_buffer_has_real_frames(client):
    client["Frames Per Second"] = 100  # keeps Exposure Time, so set it before Frame Count
    client["Frame Count"] = 4
    client.start_acquisition(1, request_movie_buffer=True)
    info = client.get_movie_buffer_info()
    frames = []
    while True:
        status, _total, n, buffer = client.get_movie_buffer(
            None, info.headerBytes + info.imageBufferBytes, info.framesInBuffer
        )
        if status.name != "OK":
            break
        assert (info.imageW, info.imageH) == (96, 64)
        data = np.frombuffer(buffer, np.uint16, offset=info.headerBytes).reshape(n, 64, 96)
        frames.extend(data)
    assert len(frames) == 4
    assert np.mean(frames) > 120


def test_temperature_property_drives_holder(client, twin):
    assert client[TEMPERATURE_PROP] == pytest.approx(25.0)
    client[TEMPERATURE_PROP] = 400.0  # a NoHolder is replaced by a heating holder
    time.sleep(0.1)
    assert twin.holder.state().target_c == 400.0
    assert client[TEMPERATURE_PROP] == pytest.approx(400.0, abs=1.0)


def test_state_is_shared_across_connections(server):
    c1 = deapi.Client()
    c1.usingMmf = False
    c1.connect(port=server.port)
    c1["Frame Count"] = 7
    c1.disconnect()
    c2 = deapi.Client()
    c2.usingMmf = False
    c2.connect(port=server.port)
    assert c2["Frame Count"] == 7
    c2.disconnect()


def test_stop_acquisition(client):
    client["Frame Count"] = 100000
    client.start_acquisition(1)
    time.sleep(0.05)
    assert client.stop_acquisition()
    deadline = time.time() + 5
    while client.acquiring and time.time() < deadline:
        time.sleep(0.01)
    assert not client.acquiring


def test_zero_acquisitions_is_live_until_stopped(client):
    """start_acquisition(0) is live view: it repeats until stopped (Ground Crew relies on it)."""
    client["Frame Count"] = 1
    client.start_acquisition(0)
    time.sleep(0.3)
    assert client.acquiring  # a single one-frame acquisition would have finished by now
    time.sleep(0.3)
    assert client.acquiring
    assert client.stop_acquisition()
    deadline = time.time() + 5
    while client.acquiring and time.time() < deadline:
        time.sleep(0.01)
    assert not client.acquiring


def test_a_live_scan_follows_the_offset_and_zoom_as_they_change(client, twin):
    """The coils are what a client steers while scanning (probe, drift, pan, zoom)."""
    client["Scan - Enable"] = "On"
    client["Scan - Size X"] = 4  # the smallest scan DE-Server accepts
    client["Scan - Size Y"] = 4
    client["Scan - Voltage H Max"] = 0.5
    client.start_acquisition(0)
    try:
        deadline = time.time() + 5
        while not twin.requests and time.time() < deadline:
            time.sleep(0.01)
        assert twin.requests[-1].scan.voltage_h == (-1.0, 0.5)
        client["Scan - Pixel Offset X"] = 2.5
        client["Scan - Voltage V Min"] = -0.25
        while twin.requests[-1].scan.pixel_offset != (2.5, 0.0) and time.time() < deadline:
            time.sleep(0.01)
        assert twin.requests[-1].scan.pixel_offset == (2.5, 0.0)
        assert twin.requests[-1].scan.voltage_v == (-0.25, 1.0)
        assert twin.requests[-1].total_frames == 16  # the grid itself does not change mid-scan
    finally:
        client.stop_acquisition()
        while client.acquiring:
            time.sleep(0.01)


def _offset_per_repeat(server, twin, *, output_buffer_ms, change_at_frame=20):
    """Scan 8x8 ten times, change the pixel offset at ``change_at_frame``, and return the
    offset each repeat scanned with."""
    face = server.fake
    face["Scan - Enable"] = "On"
    face["Scan - Size X"] = face["Scan - Size Y"] = 8
    face["Scan - Repeats"] = 10
    face["Frames Per Second"] = 40
    face["Scan - Output Buffer (milliseconds)"] = output_buffer_ms
    frames = twin.frames

    def changing(request, pace=False, stop=None):
        for raw, meta in frames(request, pace=pace, stop=stop):
            if sum(r.total_frames for r in twin.requests[:-1]) + meta.frame_index == change_at_frame:
                face["Scan - Pixel Offset X"] = 3.0
            yield raw, meta

    twin.frames = changing
    face._start(_start_command(1))
    face._acq.thread.join(timeout=10)
    return [r.scan.pixel_offset[0] for r in twin.requests]


def _start_command(n):
    from deapi.buffer_protocols import pb

    command = pb.DEPacket()
    c = command.command.add()
    c.command_id = 0
    p = c.parameter.add()
    p.type, p.p_int = pb.AnyParameter.P_INT, n
    return command


def test_an_offset_lands_one_output_buffer_later_on_a_repeat_boundary(server, twin):
    """DE-Server queues the output buffer ahead of the beam (6.4 s at 40 fps is 256 points):
    an offset written at point 20 is in the points written at 20 + 256, i.e. from repeat 5."""
    assert _offset_per_repeat(server, twin, output_buffer_ms=6400.0) == [0.0] * 5 + [3.0] * 5


def test_by_default_an_offset_waits_out_half_the_fifo(server, twin):
    """Without an output buffer set, DE-Server queues 524,288 points: a 640-point scan never
    sees an offset written while it runs."""
    assert _offset_per_repeat(server, twin, output_buffer_ms=0.0) == [0.0] * 10


def test_real_twin_if_available():
    try:
        from de_twin.twin import DigitalTwin

        twin = DigitalTwin(camera="DE16")
        twin.detector.output_shape(twin.request())
    except Exception as exc:
        pytest.skip(f"DigitalTwin not ready: {exc}")
    with TwinDeapiServer(twin, port=0, pace=False) as srv:
        c = deapi.Client()
        c.usingMmf = False
        c.connect(port=srv.port)
        c["Simulator Auto References"] = "Off"
        c.set_hw_roi(0, 0, 512, 512)
        c.update_image_size()
        c["Frame Count"] = 1
        raw, _ = _acquire(c)  # no references yet: uncorrected, like a fresh DE-Server
        c["Exposure Mode"] = "Dark"
        c["Frame Count"] = 10
        dark, _ = _acquire(c)  # stored as the dark reference
        c["Exposure Mode"] = "Normal"
        c["Frame Count"] = 1
        corrected, _ = _acquire(c)
        c.disconnect()
    assert raw.shape == dark.shape == corrected.shape
    assert raw.mean() > dark.mean() + 50
    # dark-subtracted now: the offset is gone, the beam signal remains
    assert corrected.mean() == pytest.approx(raw.mean() - dark.mean(), rel=0.1)


def test_deapi_own_loop_with_patched_factory(twin, monkeypatch):
    """deapi's initialize_server loop, patched like Ground Crew's launcher patches inp_file."""
    import socket

    from deapi.simulated_server import initialize_server

    from de_twin.faces.deapi_server import make_factory

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setattr(initialize_server, "FakeServer", make_factory(twin, pace=False))
    monkeypatch.setattr("sys.argv", ["x"])
    threading.Thread(target=initialize_server.main, args=(port,), daemon=True).start()
    c = deapi.Client()
    c.usingMmf = False
    for _ in range(100):
        try:
            c.connect(port=port)
            break
        except OSError:
            time.sleep(0.05)
    assert c["Camera Name"] == "StubCam"
    image, _ = _acquire(c)
    assert image.shape == (64, 96) and image.mean() > 120
    c.disconnect()


def test_specimen_pixel_size_includes_binning():
    """DE-Server reports the pixel size of a binned pixel (ParseEmMetaData multiplies by the
    hardware and software binning); clients converting pixels to stage moves rely on it."""
    from de_twin.twin import DigitalTwin

    twin = DigitalTwin(camera="DESim")
    with TwinDeapiServer(twin, port=0, pace=False) as srv:
        c = deapi.Client()
        c.usingMmf = False
        c.connect(port=srv.port)
        unbinned = c["Specimen Pixel Size X (nanometers)"]
        c["Hardware Binning X"] = 2
        binned = c["Specimen Pixel Size X (nanometers)"]
        c.disconnect()
    assert unbinned > 0
    assert binned == pytest.approx(2 * unbinned)


def test_a_fresh_face_exposes_for_half_a_second():
    """One frame per image reads as noise on a DE camera: a frame is sparse by design."""
    from de_twin.faces import deapi_protocol as face_mod
    from de_twin.twin import DigitalTwin

    with TwinDeapiServer(DigitalTwin(camera="DESim"), port=0, pace=False) as srv:
        c = deapi.Client()
        c.usingMmf = False
        c.connect(port=srv.port)
        exposure = float(c["Exposure Time (seconds)"])
        c.disconnect()
    assert exposure == pytest.approx(face_mod.DEFAULT_EXPOSURE_S, rel=0.05)


def test_port_is_known_after_stop(twin):
    srv = TwinDeapiServer(twin, port=0, pace=False).start()
    port = srv.port
    assert port > 0
    srv.stop()
    assert srv.port == port  # no getsockname on a closed socket


def test_simulator_source_marks_the_frames(client):
    from de_twin import __version__

    assert client["Simulator Source"] == f"de-twin {__version__}"


def test_apollo_super_resolution_over_deapi():
    from de_twin.clock import ManualClock
    from de_twin.twin import DigitalTwin

    twin = DigitalTwin("Dense Au on holey C", camera="Apollo", clock=ManualClock())
    with TwinDeapiServer(twin, port=0, pace=False) as srv:
        c = deapi.Client()
        c.usingMmf = False
        c.connect(port=srv.port)
        c["Simulator Auto References"] = "Off"
        c.set_hw_roi(0, 0, 256, 256)
        c.update_image_size()
        c["Frame Count"] = 1
        std, _ = _acquire(c, "singleframe_integrated")
        c["Centroiding Mode"] = "Super-resolution"
        c.update_image_size()
        assert int(c["Image Size X (pixels)"]) == 512
        sr, _ = _acquire(c, "singleframe_integrated")
        c.disconnect()
    assert std.shape == (256, 256) and sr.shape == (512, 512)
    assert srv.fake.request().super_resolution is True


def test_specimen_pixel_size_stays_nominal_behind_a_post_column_magnification():
    """The column does not know the camera sits behind a post-column magnification, so the
    served pixel size is the calibration's even though the rendered pixel is smaller."""
    from de_twin.optics import OpticsConfig
    from de_twin.twin import DigitalTwin

    served = []
    for post_magnification in (1.0, 1.4):
        twin = DigitalTwin(camera="DESim", optics_config=OpticsConfig(post_magnification=post_magnification))
        with TwinDeapiServer(twin, port=0, pace=False) as srv:
            c = deapi.Client()
            c.usingMmf = False
            c.connect(port=srv.port)
            served.append(c["Specimen Pixel Size X (nanometers)"])
            c.disconnect()
    assert served[0] > 0
    assert served[1] == served[0]


def test_use_de_camera_takes_de_servers_options_and_keeps_off_for_anything_else(client):
    spec = client.get_property_specifications("Scan - Use DE Camera")
    options = getattr(spec, "options", None) or getattr(spec, "values", None)
    assert {"Use Frame Time", "Independent", "Off"} <= set(options)
    assert client["Scan - Use DE Camera"] == "Use Frame Time"
    assert client.set_property("Scan - Use DE Camera", "Independent")
    assert client["Scan - Use DE Camera"] == "Independent"
    client.set_property("Scan - Use DE Camera", "On")  # DE-Server 2.8 adjusts it, not refuses it
    assert client["Scan - Use DE Camera"] == "Off"


def _scan(client, use_camera):
    client["Scan - Enable"] = "On"
    client["Scan - Size X"] = 6
    client["Scan - Size Y"] = 4
    client["Scan - Use DE Camera"] = use_camera
    client.update_scan_size()
    client.start_acquisition(1)
    while client.acquiring:
        time.sleep(0.01)


def test_a_scan_without_the_camera_forms_only_the_external_image(client, twin):
    _scan(client, "Off")
    assert twin.requests[-1].scan.enabled and twin.requests[-1].total_frames == 24
    virtual, *_ = client.get_result("virtual_image0")
    assert not np.any(virtual)
    pattern, *_ = client.get_result("singleframe_integrated")
    assert not np.any(pattern)
    haadf, *_ = client.get_result("external_image1")
    assert haadf.shape == (4, 6) and haadf[3, 5] == pytest.approx(23)


def test_a_scan_with_the_camera_forms_virtual_images(client, twin):
    _scan(client, "Use Frame Time")
    virtual, *_ = client.get_result("virtual_image0")
    assert np.all(virtual > 0)


def test_a_parked_beam_holds_its_point_and_follows_a_new_one(client, twin):
    client["Scan - Enable"] = "Off"
    client["Scan - Size X"] = 8
    client["Scan - Size Y"] = 8
    client["Scan - Park Enable"] = "On"
    client["Scan - Park Position X"] = 2
    client["Scan - Park Position Y"] = 5
    client["Frame Count"] = 3
    client.start_acquisition(0)
    deadline = time.time() + 5
    while not twin.requests and time.time() < deadline:
        time.sleep(0.01)
    scan = twin.requests[0].scan
    assert scan.enabled and scan.park and scan.park_position == (2, 5)
    assert twin.requests[0].total_frames == 3
    client["Scan - Park Position X"] = 7
    while twin.requests[-1].scan.park_position != (7, 5) and time.time() < deadline:
        time.sleep(0.01)
    assert client.stop_acquisition()
    assert twin.requests[-1].scan.park_position == (7, 5)


def test_an_xy_array_is_acknowledged_once_its_positions_are_in(client, twin):
    positions = np.array([[1, 2], [3, 2], [5, 0]], dtype=np.int32)
    started = time.monotonic()
    assert client.set_xy_array(positions, width=6, height=4)
    assert time.monotonic() - started < 5
    client["Scan - Enable"] = "On"
    client.start_acquisition(1)
    while client.acquiring:
        time.sleep(0.01)
    assert twin.requests[-1].scan.points == [(1, 2), (3, 2), (5, 0)]


def test_a_frame_rate_beyond_the_camera_is_clamped(client):
    client["Frames Per Second"] = 1.0e6
    assert client["Frames Per Second"] == pytest.approx(1 / 0.001)  # the stub's 1 ms full frame


def test_the_maximum_frame_rate_is_the_readouts_and_a_faster_rate_is_held_to_it(client):
    assert client["Frames Per Second (Max)"] == pytest.approx(1000.0)
    assert client.get_property_specifications("Frames Per Second (Max)").read_only
    client["Frames Per Second"] = 100
    client["Exposure Time (seconds)"] = 0.5
    client["Frames Per Second"] = 5000
    assert client["Frames Per Second"] == pytest.approx(1000.0)
    assert client["Exposure Time (seconds)"] == pytest.approx(0.5)  # the frame count follows
    client.set_hw_roi(0, 0, 96, 32)  # half the rows: read out in half the time
    assert client["Frames Per Second (Max)"] == pytest.approx(2000.0)
    assert client["Frames Per Second"] == pytest.approx(1000.0)  # held, not raised back
    client["Frames Per Second"] = 1.0e6
    assert client["Frames Per Second"] == pytest.approx(2000.0)
    client.set_hw_roi(0, 0, 96, 64)
    assert client["Frames Per Second"] == pytest.approx(1000.0)  # a slower readout pulls it down


def test_a_frame_count_written_after_a_slower_readout_is_kept():
    from de_twin.faces.deapi_server import TwinFakeServer

    face = TwinFakeServer(twin=StubTwin(), pace=False)
    face["Hardware ROI Size Y"] = 32
    face["Frames Per Second"] = 1.0e6
    assert float(face["Frames Per Second"]) == pytest.approx(2000.0)
    face["Hardware ROI Size Y"] = 64  # slower: DE-Server clamps as it applies the write
    face["Frame Count"] = 50
    assert int(face["Frame Count"]) == 50
    assert float(face["Frames Per Second"]) == pytest.approx(1000.0)


def _apollo_face():
    from de_twin.faces.deapi_server import TwinFakeServer

    twin = StubTwin()
    twin.detector = StubDetector(shape=(64, 64))
    twin.detector.model = SimpleNamespace(
        name="Apollo",
        de_model="APOLLO",
        sensor_shape=(64, 64),
        full_frame_time_s=0.418e-3,
        sensor_family="CASPAR2",
        hardware_counting=True,
    )
    return TwinFakeServer(twin=twin, pace=False)


def test_a_counting_camera_runs_whole_cycles_and_reports_hardware_counting():
    from de_twin.faces.deapi_server import TwinFakeServer

    face = _apollo_face()
    assert face["Feature - Hardware Counting"] == "On"
    face["Frames Per Second"] = 1.0e6  # the fewest cycles: 42
    assert float(face["Frames Per Second"]) == pytest.approx(1e9 / (42 * 418_000), abs=1e-6)
    face["Frames Per Second"] = 40.0  # 59.8 cycles: 60 of them
    assert float(face["Frames Per Second"]) == pytest.approx(1e9 / (60 * 418_000), abs=1e-6)
    face["Frames Per Second"] = 10.0  # at most 64 cycles a frame
    assert float(face["Frames Per Second"]) == pytest.approx(1e9 / (64 * 418_000), abs=1e-6)
    assert TwinFakeServer(twin=StubTwin(), pace=False)["Feature - Hardware Counting"] == "Off"


def test_a_counting_cameras_maximum_reads_its_current_rate(client):
    face = _apollo_face()
    face["Frames Per Second"] = 10.0  # held to 64 cycles: 37.38 frames per second
    assert float(face["Frames Per Second (Max)"]) == pytest.approx(37.38, abs=0.01)
    assert float(face["Frames Per Second (Max)"]) == float(face["Frames Per Second"])
    face["Frames Per Second"] = 1.0e6
    assert float(face["Frames Per Second (Max)"]) == pytest.approx(56.96, abs=0.01)
    spec = client.get_property_specifications("Feature - Hardware Counting")
    assert spec.read_only and not spec.values  # no option list, as on DE-Server


def test_floats_read_back_on_de_servers_millionth_grid():
    from de_twin.faces.deapi_compat import round_float
    from de_twin.faces.deapi_server import TwinFakeServer

    face = TwinFakeServer(twin=StubTwin(), pace=False)
    face["Frames Per Second"] = 30
    assert face["Frames Per Second"] == "30.0"  # not 30.000000300000004

    assert round_float(30.000000300000004) == 30.0
    assert round_float(0.8999995) == 0.9 and round_float(-0.8999995) == -0.9


def test_the_minimum_frame_time_follows_de_servers_rules_per_camera():
    from de_twin.detector.models import CAMERAS
    from de_twin.faces.deapi_properties import minimum_frame_time_ns

    de16 = CAMERAS["DE16"]
    assert minimum_frame_time_ns(de16, 4096, (4096, 4096)) == 10_821_000  # rounded up to 1 us
    assert minimum_frame_time_ns(de16, 1024, (1024, 4096)) == 2_706_000
    celeritas = CAMERAS["Celeritas"]
    assert minimum_frame_time_ns(celeritas, 1024, (1024, 1024)) == 1_000_000  # DE-Server's floor
    assert minimum_frame_time_ns(celeritas, 256, (256, 256)) == 127_500
    assert minimum_frame_time_ns(celeritas, 64, (64, 64)) == 62_500
    apollo = CAMERAS["Apollo"]
    # DE-Server's fewest cycles a frame, CASPAR2_HWQUANTA_MIN = 42 (ApolloConstants.h:105):
    # 42 x 0.418 ms, 56.96 frames per second
    assert minimum_frame_time_ns(apollo, 4096, (4096, 4096)) == 42 * 418_000
    assert 1e9 / minimum_frame_time_ns(apollo, 4096, (4096, 4096)) == pytest.approx(56.96, abs=0.01)
    assert minimum_frame_time_ns(CAMERAS["Centuri"], 4096, (4096, 4096)) == 42 * 418_000
    directview = CAMERAS["DirectView2"]
    assert minimum_frame_time_ns(directview, 128, (128, 4096)) == 1_000_000


def test_the_camera_health_properties_answer_like_de_server(client):
    assert client["Camera Position Status"] == "Extended"
    assert client["Camera Position Control"] == "Extend"
    assert client["Temperature - Control"] == "Cool Down"
    assert client["Temperature - Detector Status"] == "Cooled"
    assert client["Temperature - Detector (Celsius)"] == -30
    assert client["Temperature - Cool Down Setpoint (Celsius)"] == -30
    assert client["Temperature - Warm Up Setpoint (Celsius)"] == 25
    assert client["Temperature - Heat Setpoint (Celsius)"] == 25
    assert client["Temperature - Chilled Water Status"] == "OK"
    assert client["Temperature - Chilled Water (Celsius)"] == pytest.approx(20.0)
    assert client["Vacuum State"] == "Vacuum"
    assert float(client["Humidity (%RH)"]) == pytest.approx(10.0)
    for name in ("4D STEM Workflow", "Event Counting", "HDR Readout Modes", "In Situ Workflow"):
        assert client[f"License - {name}"].startswith("Valid")
    assert client["System Status"] == "OK"
    assert client["Simulator Camera Fault"] == "None"
    status = client.get_property_specifications("Camera Position Status")
    assert status.read_only and "Interlocked" in status.values
    control = client.get_property_specifications("Camera Position Control")
    assert not control.read_only and {"Extend", "Retract"} <= set(control.values)
    setpoint = client.get_property_specifications("Temperature - Cool Down Setpoint (Celsius)")
    assert (setpoint.min_value, setpoint.max_value) == (-65, 20)
    assert client.get_property_specifications("System Status").read_only


def test_extend_goes_through_in_progress(client, server):
    clock = ManualClock()
    server.fake.camera_health = CameraHealth(clock, extended=False)
    assert client["Camera Position Status"] == "Retracted"
    client["Camera Position Control"] = "Extend"
    assert client["Camera Position Status"] == "In Progress"
    assert client["Camera Position Control"] == "Extend"
    clock.advance(2.0)
    assert client["Camera Position Status"] == "Extended"
    client["Camera Position Control"] = "Middle"  # a Zaber command: not this camera's
    client["Camera Position Status"] = "Retracted"  # read only
    assert client["Camera Position Status"] == "Extended"


def test_cool_down_reaches_cooled(client, server):
    clock = ManualClock()
    server.fake.camera_health = CameraHealth(clock, cooled=False)
    assert client["Temperature - Detector Status"] == "Warmed"
    client["Temperature - Control"] = "Cool Down"
    assert client["Temperature - Detector Status"] == "Cooling"
    assert client["System Status"] == STATUS_WAIT_FOR_COOL_DOWN
    clock.advance(1.0)
    assert -30 < client["Temperature - Detector (Celsius)"] < 25
    clock.advance(10.0)
    assert client["Temperature - Detector Status"] == "Cooled"
    assert client["Temperature - Detector (Celsius)"] == -30
    assert client["System Status"] == "OK"


def test_system_status_asks_for_the_references_the_settings_need(client, twin):
    twin.processor = Processor(twin)
    client["Frame Count"] = 2
    assert client["System Status"] == "OK"  # auto references: measured on first use
    client["Simulator Auto References"] = "Off"
    assert client["System Status"] == STATUS_DARK_REFERENCE_MISSED
    client["Exposure Mode"] = "Dark"
    assert client["System Status"] == "OK"  # a dark needs no reference
    _acquire(client)
    client["Exposure Mode"] = "Normal"
    assert client["System Status"] == STATUS_GAIN_REFERENCE_MISSED
    client["Exposure Mode"] = "Gain"
    _acquire(client)
    client["Exposure Mode"] = "Normal"
    assert client["System Status"] == "OK"
    client["Frames Per Second"] = 20  # a dark matches its frame rate: none taken at this one
    assert client["System Status"] == STATUS_DARK_REFERENCE_MISSED


def test_an_injected_fault_reads_as_de_server_reports_it(client):
    client["Simulator Camera Fault"] = "Interlocked"
    assert client["Camera Position Status"] == "Interlocked"
    client["Camera Position Control"] = "Retract"  # refused while interlocked
    client["Simulator Camera Fault"] = "None"
    assert client["Camera Position Status"] == "Extended"
    client["Simulator Camera Fault"] = "Atmosphere"
    assert client["Vacuum State"] == "Atmosphere"
    client["Simulator Camera Fault"] = "Chilled Water Too High"
    assert client["Temperature - Chilled Water Status"] == "Too High"
    client["Simulator Camera Fault"] = "Meltdown"  # not an option
    assert client["Simulator Camera Fault"] == "Chilled Water Too High"


def _reference(client, name):
    """A reference report split into its state and file: ("None", "") or ("Valid", file)."""
    report = client[f"Reference - {name}"]
    if report == "None":
        return "None", ""
    state, _, rest = report.partition(" (")
    assert rest.endswith(")"), report
    return state, rest[:-1]


def test_each_reference_report_goes_from_none_to_valid_to_applied(client, twin):
    twin.processor = Processor(twin)
    client["Simulator Auto References"] = "Off"
    client["Frame Count"] = 2
    assert _reference(client, "Dark") == _reference(client, "Integrating Gain") == ("None", "")
    client["Exposure Mode"] = "Dark"
    _acquire(client)
    state, dark = _reference(client, "Dark")
    assert state == "Valid" and dark.endswith("_dark_ref.tif")  # taken, not yet corrected with
    assert _reference(client, "Integrating Gain") == ("None", "")
    client["Exposure Mode"] = "Gain"
    _acquire(client)
    assert _reference(client, "Dark") == ("Applied", dark)  # a gain acquisition subtracts it
    state, gain = _reference(client, "Integrating Gain")
    assert state == "Valid" and gain.endswith("_gain_ref.tif")
    client["Exposure Mode"] = "Normal"
    _acquire(client)
    assert _reference(client, "Dark") == ("Applied", dark)
    assert _reference(client, "Integrating Gain") == ("Applied", gain)
    client["Exposure Mode"] = "Dark"
    _acquire(client)  # a new dark: the newest matching reference wins
    state, newer = _reference(client, "Dark")
    assert state == "Valid" and newer != dark
    assert _reference(client, "Integrating Gain") == ("Valid", gain)  # a dark is not gain corrected


def test_system_status_and_the_reports_read_the_same_references(client, twin):
    twin.processor = Processor(twin)
    client["Simulator Auto References"] = "Off"
    client["Frame Count"] = 2
    for mode in ("Dark", "Gain", "Normal"):
        client["Exposure Mode"] = mode
        assert (client["System Status"] == STATUS_DARK_REFERENCE_MISSED) == (
            mode != "Dark" and client["Reference - Dark"] == "None"
        )
        _acquire(client)
    assert client["System Status"] == "OK"
    assert "None" not in (client["Reference - Dark"], client["Reference - Integrating Gain"])


def test_a_dark_matches_the_frame_rate_within_one_frame_per_second_and_a_gain_any_rate(client, twin):
    twin.processor = Processor(twin)
    client["Simulator Auto References"] = "Off"
    client["Frames Per Second"] = 40
    client["Frame Count"] = 2
    for mode in ("Dark", "Gain"):
        client["Exposure Mode"] = mode
        _acquire(client)
    client["Exposure Mode"] = "Normal"
    _, dark = _reference(client, "Dark")
    _, gain = _reference(client, "Integrating Gain")
    client["Frames Per Second"] = 40.5  # DE-Server allows a dark within 1 frame per second
    assert _reference(client, "Dark")[1] == dark
    assert client["System Status"] == "OK"
    client["Frames Per Second"] = 20
    assert _reference(client, "Dark") == ("None", "")
    assert _reference(client, "Integrating Gain")[1] == gain  # a gain is not matched by rate
    assert client["System Status"] == STATUS_DARK_REFERENCE_MISSED
    client["Exposure Mode"] = "Dark"
    client["Frame Count"] = 2
    _acquire(client)
    client["Exposure Mode"] = "Normal"
    assert client["System Status"] == "OK"  # the 40 fps gain serves 20 fps: no 702


def test_a_gain_matches_the_accelerating_voltage(client, twin):
    twin.processor = Processor(twin)
    client["Simulator Auto References"] = "Off"
    client["Frame Count"] = 2
    for mode in ("Dark", "Gain"):
        client["Exposure Mode"] = mode
        _acquire(client)
    client["Exposure Mode"] = "Normal"
    assert client["System Status"] == "OK"
    dark = _reference(client, "Dark")
    twin.column.allow_ht = True
    twin.column.set_ht_kv(twin.column.state().ht_kv / 2)
    assert _reference(client, "Integrating Gain") == ("None", "")
    assert _reference(client, "Dark") == dark  # a dark does not depend on the voltage
    assert client["System Status"] == STATUS_GAIN_REFERENCE_MISSED


def test_auto_references_measure_what_the_reports_then_show_applied(client, twin):
    twin.processor = Processor(twin)
    twin.seed = 0  # a missing gain is synthesized from the detector's flat field
    twin.detector.expected_gain = lambda request: np.ones(twin.detector.output_shape(request))
    client["Frame Count"] = 2
    # Nothing is measured until it is first used, but the next acquisition makes and applies it.
    assert _reference(client, "Dark") == ("Applied", "twin_auto_dark_ref")
    assert _reference(client, "Integrating Gain") == ("Applied", "twin_auto_gain_ref")
    assert client["System Status"] == "OK"
    _acquire(client)
    assert _reference(client, "Dark")[0] == _reference(client, "Integrating Gain")[0] == "Applied"
    assert _reference(client, "Dark")[1].endswith("_dark_ref.tif")  # the one it measured
    client["Simulator Auto References"] = "Off"
    client["Frames Per Second"] = 200  # a readout with no reference measured
    assert _reference(client, "Dark") == ("None", "")


def test_a_scan_without_the_camera_leaves_the_reports_as_they_were(client, twin):
    twin.processor = Processor(twin)
    client["Simulator Auto References"] = "Off"
    client["Frame Count"] = 2
    client["Exposure Mode"] = "Dark"
    _acquire(client)
    client["Exposure Mode"] = "Normal"
    client["Scan - Use DE Camera"] = "Off"
    assert client["System Status"] == "OK"  # DE-Server asks no references of a camera it skips
    _scan(client, "Off")
    assert _reference(client, "Dark")[0] == "Valid"  # no frame processor was set up


def _property_names(twin, **kwargs):
    with TwinDeapiServer(twin, port=0, pace=False, **kwargs) as srv:
        c = deapi.Client()
        c.usingMmf = False
        c.connect(port=srv.port)
        try:
            return set(c.list_properties()), {
                name: c[name] for name in c.list_properties() if "License" in name
            }
        finally:
            c.disconnect()


def test_the_reference_reports_follow_the_licenses(twin):
    names, licenses = _property_names(twin)
    assert {"Reference - Dark", "Reference - Integrating Gain"} <= names
    assert {"Reference - Counting Gain", "Reference - Vacuum"} <= names  # every license is valid
    assert "Reference - Status" not in names  # an engineering property
    unlicensed = {"Event Counting": "Not Licensed", "4D STEM Workflow": "Not Licensed"}
    names, licenses = _property_names(twin, licenses=unlicensed)
    assert {"Reference - Dark", "Reference - Integrating Gain"} <= names
    assert not {"Reference - Counting Gain", "Reference - Vacuum"} & names
    assert licenses["License - Event Counting"] == "Not Licensed"
    twin.detector.model.hardware_counting = True  # a counting camera has a counting gain anyway
    names, _ = _property_names(twin, licenses=unlicensed)
    assert "Reference - Counting Gain" in names and "Reference - Vacuum" not in names
    with pytest.raises(ValueError):
        TwinDeapiServer(twin, port=0, licenses={"Time Travel": "Valid (Perpetual)"})


def test_the_twin_takes_no_counting_gain_or_vacuum_reference(client, twin):
    twin.processor = Processor(twin)
    client["Frame Count"] = 2
    for mode in ("Dark", "Gain", "Vacuum", "Normal"):
        client["Exposure Mode"] = mode
        _acquire(client)
    assert client["Reference - Counting Gain"] == client["Reference - Vacuum"] == "None"


# ---------------------------------------------------------------------- Meridian
class MeridianTwin(StubTwin):
    """A stub twin whose camera is a Meridian (a 26.624 mm sensor, as DE-Server's), in EBSD mode
    with the geometry a client sets."""

    def __init__(self):
        from de_twin.ebsd import EbsdGeometry

        super().__init__()
        self.detector = StubDetector(shape=(256, 256))
        self.detector.model = SimpleNamespace(
            name="Meridian",
            de_model="MERIDIAN",
            sensor_shape=(256, 256),
            pixel_um=104.0,
            full_frame_time_s=0.001,
            sensor_family="ADELE",
        )
        self.ebsd = EbsdGeometry(pcy=0.3, pcz=0.6)
        self.seen_pattern_centres = []
        self.between_frames = None

    def frames(self, request, pace=False, stop=None):
        self.seen_pattern_centres.append(self.ebsd.pcz)  # what this request renders with
        for frame in super().frames(request, pace=pace, stop=stop):
            if self.between_frames is not None:
                self.between_frames()
            yield frame

    def configure_ebsd(self, geometry=None, *, beam_kv=None, **fields):
        geometry = geometry or self.ebsd
        self.ebsd = geometry.replace(**fields) if fields else geometry
        return self.ebsd


SENSOR_HEIGHT_MM = 256 * 104.0 / 1000.0

ACTUATOR_PROPERTIES = {
    "Camera Position Ready",
    "Camera Position (mm)",
    "Camera Position Extend Location (mm)",
    "Camera Position Step Size (mm)",
    "Camera Position ATM Move To (mm)",
    "Camera Position Vertically Aligned",
    "Sensor Tilt Ready",
    "Sensor Tilt (deg)",
    "Sensor Tilt To (deg)",
    "Sensor Tilt Step Size (deg)",
    "Sensor Tilt Control",
    "Sensor Tilt Control Status",
    "Detector Distance (mm)",
    "Simulator Actuator Fault",
}
#: Engineering: DE-Server lists them to its GUI only, and answers a read by name.
ENGINEERING_PROPERTIES = {
    "Camera Position Boundary (mm)",
    "Sensor Tilt Minimum (deg)",
    "Sensor Tilt Maximum (deg)",
    "Electron Beam Axis (mm)",
}


@pytest.fixture
def meridian_server():
    from de_twin.faces.meridian import MeridianActuator

    srv = TwinDeapiServer(MeridianTwin(), port=0, pace=False).start()
    srv.clock = ManualClock()
    srv.fake.actuator = MeridianActuator(srv.clock, speed_mm_per_s=10.0, tilt_speed_deg_per_s=4.0)
    yield srv
    srv.stop()


@pytest.fixture
def meridian(meridian_server):
    c = deapi.Client()
    c.usingMmf = False
    c.connect(port=meridian_server.port)
    yield c
    c.disconnect()


def test_engineering_properties_are_not_listed_to_a_client_but_answer_by_name(meridian):
    """As DE-Server: Server.cpp:876 (isGui=false), Property.cpp:659-663, Camera.cpp:1451-1479."""
    listed = set(meridian.list_properties())
    assert not ENGINEERING_PROPERTIES & listed
    assert meridian["Camera Position Boundary (mm)"] == pytest.approx(80.0)
    assert meridian["Sensor Tilt Maximum (deg)"] == pytest.approx(89.6998)
    assert meridian["Sensor Tilt Minimum (deg)"] == pytest.approx(0.0)
    assert meridian["Electron Beam Axis (mm)"] > 0
    # the connection is still good after them
    assert meridian["Camera Position Ready"] == "On"


def test_a_meridian_has_the_actuator_properties_and_a_tem_camera_does_not(client, meridian):
    assert ACTUATOR_PROPERTIES <= set(meridian.list_properties())
    assert not ACTUATOR_PROPERTIES & set(client.list_properties())
    control = meridian.get_property_specifications("Camera Position Control")
    assert control.values == [
        "",
        "Extend",
        "Move To",
        "Middle",
        "Retract",
        "Step In",
        "Step Out",
        "Stop",
        "Rehome",
    ]
    assert set(client.get_property_specifications("Camera Position Control").values) == {
        "",
        "Retract",
        "Extend",
    }
    tilt = meridian.get_property_specifications("Sensor Tilt Control")
    assert tilt.values == ["", "Minimum", "Maximum", "Tilt Up", "Tilt Down", "Tilt To", "Stop", "Rehome"]
    for name in ("Detector Distance (mm)", "Sensor Tilt (deg)", "Camera Position Status"):
        assert meridian.get_property_specifications(name).read_only
    assert meridian["Camera Position Status"] == "Extended"
    assert meridian["Camera Position Vertically Aligned"] == "On"
    assert meridian["Camera Position (mm)"] == pytest.approx(100.0)
    assert meridian["Sensor Tilt Control Status"] == "Completed"


def test_the_meridian_flags_read_on_and_off_as_deserver_serves_them(meridian):
    """DE-Server holds the actuator's flags as "True"/"False" (Grabber.cpp:1902, 1909, 1925) but
    serves them through Property::ToOnOff to any client at command version 2 or later
    (Camera.cpp:1464-1465, 2585-2591, 2641-2646; Property.cpp:23-31), as deapi is."""
    for name in ("Camera Position Ready", "Camera Position Vertically Aligned", "Sensor Tilt Ready"):
        assert meridian[name] == "On"
        specification = meridian.get_property_specifications(name)
        assert specification.values == ["On", "Off"]
        assert specification.current_value == "On"


def test_a_meridian_move_passes_through_in_progress(meridian, meridian_server):
    clock = meridian_server.clock
    distance = meridian["Detector Distance (mm)"]
    meridian["Camera Position ATM Move To (mm)"] = 102.0
    meridian["Camera Position Control"] = "Move To"
    assert meridian["Camera Position Status"] == "In Progress"
    assert meridian["Camera Position Control"] == "Move To"
    clock.advance(0.1)
    assert meridian["Camera Position (mm)"] == pytest.approx(101.0)
    clock.advance(0.1)
    assert meridian["Camera Position Status"] == "Extended"
    assert meridian["Detector Distance (mm)"] == pytest.approx(distance - 2.0)
    meridian["Sensor Tilt To (deg)"] = 8.0
    meridian["Sensor Tilt Control"] = "Tilt To"
    assert meridian["Sensor Tilt Control Status"] == "In Progress"
    clock.advance(2.0)
    assert meridian["Sensor Tilt Control Status"] == "Completed"
    assert meridian["Sensor Tilt (deg)"] == pytest.approx(8.0)
    meridian["Camera Position Step Size (mm)"] = 500.0  # held to the property's limits
    assert meridian["Camera Position Step Size (mm)"] == pytest.approx(191.0)
    meridian["Camera Position Control"] = "Park"  # not an option: refused
    assert meridian["Camera Position Status"] == "Extended"


def test_the_actuator_faults_read_as_de_server_reports_them(meridian, meridian_server):
    meridian["Simulator Actuator Fault"] = "Position Not Homed"
    assert meridian["Camera Position Status"] == "Not Homed"
    assert meridian["Camera Position Ready"] == "Off"
    meridian["Camera Position Control"] = "Extend"  # refused: DE-Server would ask at the server
    assert meridian["Camera Position Status"] == "Not Homed"
    meridian["Camera Position Control"] = "Rehome"
    assert meridian["Camera Position Status"] == "In Progress"
    assert meridian["Simulator Actuator Fault"] == "None"
    meridian_server.clock.advance(20.0)
    assert meridian["Camera Position Status"] == "Retracted"
    meridian["Simulator Actuator Fault"] = "Tilt Not Homed"
    assert meridian["Sensor Tilt Ready"] == "Off"
    meridian["Simulator Actuator Fault"] = "Not Vertically Aligned"
    assert meridian["Camera Position Vertically Aligned"] == "Off"
    assert meridian["Sensor Tilt Ready"] == "On"


def test_the_pattern_centre_follows_the_meridian(meridian, meridian_server):
    import math

    twin = meridian_server.fake.twin
    # anchored: the detector distance is the screen's distance from the beam axis
    assert meridian["Detector Distance (mm)"] == pytest.approx(0.6 * SENSOR_HEIGHT_MM)
    meridian["Camera Position ATM Move To (mm)"] = 103.0
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(1.0)
    distance = meridian["Detector Distance (mm)"]
    assert distance == pytest.approx(0.6 * SENSOR_HEIGHT_MM - 3.0)
    assert meridian["Simulator EBSD Pattern Center Z"] == pytest.approx(distance / SENSOR_HEIGHT_MM)
    assert meridian["Simulator EBSD Pattern Center Y"] == pytest.approx(0.3)  # upright: PCy stays
    meridian["Sensor Tilt To (deg)"] = 10.0
    meridian["Sensor Tilt Control"] = "Tilt To"
    meridian_server.clock.advance(5.0)
    distance = meridian["Detector Distance (mm)"]
    theta = math.radians(10.0)
    height = (0.3 - 0.5) * SENSOR_HEIGHT_MM  # the screen centre below the source
    # the face turns down, towards the sample, about the screen's centre: PCy falls
    assert twin.ebsd.detector_tilt_deg == pytest.approx(-10.0)
    assert twin.ebsd.pcz == pytest.approx(
        (distance * math.cos(theta) + height * math.sin(theta)) / SENSOR_HEIGHT_MM
    )
    assert twin.ebsd.pcy == pytest.approx(
        0.5 + (-distance * math.sin(theta) + height * math.cos(theta)) / SENSOR_HEIGHT_MM
    )
    assert twin.ebsd.pcy < 0.3
    # a pattern centre a client sets is the new anchor: the distance follows it
    meridian["Simulator EBSD Detector Tilt (degrees)"] = 0.0
    meridian["Simulator EBSD Pattern Center Z"] = 0.7
    assert meridian["Detector Distance (mm)"] == pytest.approx(0.7 * SENSOR_HEIGHT_MM)
    meridian["Camera Position ATM Move To (mm)"] = 100.0
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(1.0)
    assert meridian["Simulator EBSD Pattern Center Z"] == pytest.approx(
        (0.7 * SENSOR_HEIGHT_MM + 3.0) / SENSOR_HEIGHT_MM
    )
    # an axis that has lost its home reads nonsense, but the screen has not moved
    pattern_centre_z = meridian["Simulator EBSD Pattern Center Z"]
    meridian["Simulator Actuator Fault"] = "Position Not Homed"
    assert meridian["Detector Distance (mm)"] < 0
    assert meridian["Simulator EBSD Pattern Center Z"] == pytest.approx(pattern_centre_z)


def _pattern_centre_after_move(pattern_centre, distance, tilt_deg, new_distance, new_tilt_deg, height_mm):
    """de_ebsd's ``pattern_center_after_move(..., screen_face_turns="down",
    screen_height_mm=height_mm)`` (de_ebsd/core/detector_move.py), which Autopilot predicts
    the pattern centre with; written out here because de-twin does not depend on de_ebsd. The
    screen's centre sits at ``(x, height)`` from the beam spot and turns about itself, its face
    down as the sensor tilt grows."""
    import math

    sign = -1.0  # the face turns down
    pattern_x, pattern_y, pattern_z = pattern_centre
    angle, new_angle = math.radians(tilt_deg), math.radians(new_tilt_deg)
    offset_y = pattern_y - 0.5
    x = (pattern_z * math.cos(angle) + sign * offset_y * math.sin(angle)) * height_mm
    height = (offset_y * math.cos(angle) - sign * pattern_z * math.sin(angle)) * height_mm
    new_x = x + new_distance - distance
    new_pattern_z = (new_x * math.cos(new_angle) - sign * height * math.sin(new_angle)) / height_mm
    new_offset_y = (sign * new_x * math.sin(new_angle) + height * math.cos(new_angle)) / height_mm
    return pattern_x, 0.5 + new_offset_y, new_pattern_z


@pytest.mark.parametrize("position_mm", [100.0, 106.0])
def test_the_followed_pattern_centre_is_the_one_autopilot_predicts(meridian, meridian_server, position_mm):
    """Autopilot carries a calibrated pattern centre across a move with de_ebsd's formula, the
    screen's face turning down as the sensor tilt grows; the twin's screen must move the same."""
    twin = meridian_server.fake.twin
    meridian["Simulator EBSD Detector Tilt (degrees)"] = 0.0  # the anchor: upright, face level
    calibrated = (twin.ebsd.pcx, twin.ebsd.pcy, twin.ebsd.pcz)
    calibrated_distance = meridian["Detector Distance (mm)"]
    meridian["Camera Position ATM Move To (mm)"] = position_mm
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(2.0)
    for tilt_deg in (0.0, 10.0, 20.0):
        meridian["Sensor Tilt To (deg)"] = tilt_deg
        meridian["Sensor Tilt Control"] = "Tilt To"
        meridian_server.clock.advance(10.0)
        assert meridian["Sensor Tilt (deg)"] == pytest.approx(tilt_deg)
        distance = meridian["Detector Distance (mm)"]
        expected = _pattern_centre_after_move(
            calibrated, calibrated_distance, 0.0, distance, tilt_deg, SENSOR_HEIGHT_MM
        )
        followed = (twin.ebsd.pcx, twin.ebsd.pcy, twin.ebsd.pcz)
        assert followed == pytest.approx(expected, abs=1e-4)
        assert twin.ebsd.detector_tilt_deg == pytest.approx(-tilt_deg)


def test_a_meridian_twin_has_the_actuator_and_its_patterns_follow_it():
    from de_twin.faces.deapi_server import TwinFakeServer
    from de_twin.faces.meridian import MeridianActuator
    from de_twin.twin import DigitalTwin

    twin = DigitalTwin(camera="Meridian")
    twin.configure_ebsd(pcz=0.6, pcy=0.3)
    face = TwinFakeServer(twin=twin, pace=False)
    assert face.actuator is not None  # by the camera's type, as DE-Server decides
    clock = ManualClock()
    face.actuator = MeridianActuator(clock)
    height_mm = 4096 * 6.5e-3  # DE-Server's Meridian sensor width (ProcProp.cpp)
    assert float(face["Detector Distance (mm)"]) == pytest.approx(0.6 * height_mm)
    face["Camera Position ATM Move To (mm)"] = 105.0
    face["Camera Position Control"] = "Move To"
    clock.advance(10.0)
    assert float(face["Detector Distance (mm)"]) == pytest.approx(0.6 * height_mm - 5.0)
    assert twin.ebsd.pcz == pytest.approx(float(face["Detector Distance (mm)"]) / height_mm)  # what renders
    assert not TwinFakeServer(twin=DigitalTwin(camera="DE16"), pace=False).actuator


def test_a_move_is_followed_before_the_geometry_is_changed_in_process(meridian, meridian_server):
    twin = meridian_server.fake.twin
    assert meridian["Detector Distance (mm)"] == pytest.approx(0.6 * SENSOR_HEIGHT_MM)  # anchored
    meridian["Camera Position ATM Move To (mm)"] = 103.0
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(1.0)
    twin.configure_ebsd(probe_current_na=5.0)  # in process, with no read of the face between
    assert twin.ebsd.probe_current_na == 5.0
    assert twin.ebsd.pcz == pytest.approx((0.6 * SENSOR_HEIGHT_MM - 3.0) / SENSOR_HEIGHT_MM)
    assert meridian["Detector Distance (mm)"] == pytest.approx(0.6 * SENSOR_HEIGHT_MM - 3.0)


def test_writing_the_beam_axis_calibration_moves_the_readings_not_the_screen(meridian, meridian_server):
    twin = meridian_server.fake.twin
    distance = meridian["Detector Distance (mm)"]
    beam_axis = meridian["Electron Beam Axis (mm)"]
    calibration = meridian["Electron Beam Axis Calibration EBSD (mm)"]
    meridian["Electron Beam Axis Calibration EBSD (mm)"] = calibration + 10.0
    assert meridian["Detector Distance (mm)"] == pytest.approx(distance + 10.0, abs=1e-4)
    assert meridian["Electron Beam Axis (mm)"] == pytest.approx(beam_axis + 10.0, abs=1e-4)
    assert twin.ebsd.pcz == pytest.approx(0.6)
    twin.configure_ebsd(probe_current_na=5.0)  # not a new pattern centre: the calibration stays
    assert meridian["Electron Beam Axis Calibration EBSD (mm)"] == pytest.approx(calibration + 10.0, abs=1e-4)
    meridian["Camera Position ATM Move To (mm)"] = 102.0
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(1.0)
    assert meridian["Simulator EBSD Pattern Center Z"] == pytest.approx(
        (0.6 * SENSOR_HEIGHT_MM - 2.0) / SENSOR_HEIGHT_MM
    )


def test_the_control_reads_nothing_after_a_move_to_until_the_camera_rests_at_a_named_place(meridian):
    meridian["Camera Position ATM Move To (mm)"] = 150.0
    meridian["Camera Position Control"] = "Move To"
    assert meridian["Camera Position Control"] == ""


def test_float_writes_read_as_atof_and_the_tilt_is_a_read_only_range(meridian):
    meridian["Camera Position ATM Move To (mm)"] = "far"  # atof: 0
    assert meridian["Camera Position ATM Move To (mm)"] == 0.0
    meridian["Camera Position ATM Move To (mm)"] = "120 mm"
    assert meridian["Camera Position ATM Move To (mm)"] == pytest.approx(120.0)
    tilt = meridian.get_property_specifications("Sensor Tilt (deg)")
    assert tilt.read_only
    assert (tilt.min_value, tilt.max_value) == (0.0, pytest.approx(89.6998))


def test_actuator_writes_are_refused_while_the_camera_acquires(meridian, meridian_server):
    meridian["Frame Count"] = 1
    meridian.start_acquisition(0)  # live until stopped
    try:
        deadline = time.time() + 5
        while not meridian.acquiring and time.time() < deadline:
            time.sleep(0.01)
        meridian["Camera Position ATM Move To (mm)"] = 150.0
        meridian["Camera Position Control"] = "Move To"
        meridian["Sensor Tilt Control"] = "Maximum"
        assert meridian["Camera Position Status"] == "Extended"
        assert meridian["Camera Position ATM Move To (mm)"] == 0.0
        assert meridian["Sensor Tilt Control Status"] == "Completed"
        meridian["Simulator Actuator Fault"] = "Not Vertically Aligned"  # the twin's own: allowed
        assert meridian["Camera Position Vertically Aligned"] == "Off"
    finally:
        meridian_server.fake.stop()  # not over UDP: its port may be taken while the suite runs
        deadline = time.time() + 5
        while meridian.acquiring and time.time() < deadline:
            time.sleep(0.01)


def test_a_running_acquisition_follows_the_moving_camera(meridian, meridian_server):
    twin = meridian_server.fake.twin
    assert meridian["Detector Distance (mm)"] == pytest.approx(0.6 * SENSOR_HEIGHT_MM)
    meridian["Camera Position ATM Move To (mm)"] = 105.0
    meridian["Camera Position Control"] = "Move To"  # 0.5 s at 10 mm/s
    twin.between_frames = lambda: meridian_server.clock.advance(0.01)
    meridian["Frames Per Second"] = 100  # 0.1 s buffers of 10 frames
    meridian["Frame Count"] = 100
    _acquire(meridian)
    seen = twin.seen_pattern_centres
    assert len(seen) > 2  # rendered a buffer at a time while it moved
    assert seen[0] == pytest.approx(0.6)
    assert seen[1] < seen[0] and seen[-1] == pytest.approx((0.6 * SENSOR_HEIGHT_MM - 5.0) / SENSOR_HEIGHT_MM)


def test_an_insertion_moves_the_pattern_centre_along_the_horizontal(meridian, meridian_server):
    """Independent of the face's own formula: with the screen tilted, an insertion of d moves the
    screen d along the horizontal, the direction at right angles to the beam
    (:meth:`EbsdGeometry.beam_direction_d`) in the plane of the beam and the screen normal."""
    twin = meridian_server.fake.twin
    meridian["Simulator EBSD Detector Tilt (degrees)"] = 10.0  # a new anchor, tilted
    before = twin.ebsd
    meridian["Detector Distance (mm)"]
    beam = before.beam_direction_d()
    horizontal = np.array([0.0, -beam[2], beam[1]])  # towards the detector: +z on the screen
    assert abs(float(horizontal @ beam)) < 1e-12 and horizontal[2] > 0
    meridian["Camera Position ATM Move To (mm)"] = 103.0
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(1.0)
    meridian["Detector Distance (mm)"]
    after = twin.ebsd
    # the screen centre moves 3 mm towards the beam, so the source moves +3 mm along the
    # horizontal as the screen sees it: z by its z part, the pattern's y by its y part
    assert (after.pcz - before.pcz) * SENSOR_HEIGHT_MM == pytest.approx(-3.0 * horizontal[2])
    assert (after.pcy - before.pcy) * SENSOR_HEIGHT_MM == pytest.approx(3.0 * horizontal[1])
    assert after.detector_tilt_deg == before.detector_tilt_deg


def test_a_follow_does_not_lose_a_geometry_change_made_from_another_thread(meridian, meridian_server):
    face = meridian_server.fake
    twin = face.twin
    assert meridian["Detector Distance (mm)"] == pytest.approx(0.6 * SENSOR_HEIGHT_MM)
    meridian["Camera Position ATM Move To (mm)"] = 150.0
    meridian["Camera Position Control"] = "Move To"
    meridian_server.clock.advance(0.2)

    def column_writes_a_working_distance():  # as DigitalTwin._follow_sem_column does
        with twin.lock:
            twin.ebsd = twin.ebsd.replace(working_distance_mm=20.0)

    writer = threading.Thread(target=column_writes_a_working_distance)

    class Racing(MeridianTwin):
        armed = True

        @property
        def ebsd(self):
            value = self.__dict__["ebsd"]
            if Racing.armed:  # the follow has read the geometry: the column writes now
                Racing.armed = False
                writer.start()
                writer.join(0.2)  # held off until the follow is done
            return value

        @ebsd.setter
        def ebsd(self, value):
            self.__dict__["ebsd"] = value

    twin.__class__ = Racing
    try:
        face._follow_actuator()  # as the acquisition thread does between buffers
        writer.join(5)
    finally:
        twin.__class__ = MeridianTwin
    assert twin.ebsd.working_distance_mm == pytest.approx(20.0)  # kept
    assert twin.ebsd.pcz < 0.6  # and the move followed


def test_faces_on_one_twin_share_one_wrapper_and_give_it_back():
    from de_twin.faces.deapi_server import TwinFakeServer
    from de_twin.faces.meridian import MeridianActuator

    twin = MeridianTwin()
    own = type(twin).configure_ebsd
    first = TwinFakeServer(twin=twin, pace=False)
    second = TwinFakeServer(twin=twin, pace=False)
    assert second._configure_ebsd.__func__ is own  # the twin's own method, not a wrapper
    clock = ManualClock()
    first.actuator, second.actuator = MeridianActuator(clock), MeridianActuator(ManualClock())
    first["Detector Distance (mm)"], second["Detector Distance (mm)"]
    first["Camera Position ATM Move To (mm)"] = 110.0
    first["Camera Position Control"] = "Move To"
    clock.advance(10)
    first.close_meridian()  # the first face is done: its camera's moves no longer count
    twin.configure_ebsd(probe_current_na=2.0)
    assert twin.ebsd.pcz == pytest.approx(0.6)
    second.close_meridian()
    assert "configure_ebsd" not in twin.__dict__


def test_the_position_status_is_the_cached_one_while_the_camera_grabs(meridian, meridian_server):
    clock = meridian_server.clock
    meridian["Camera Position ATM Move To (mm)"] = 105.0
    meridian["Camera Position Control"] = "Move To"
    meridian["Frame Count"] = 1
    meridian.start_acquisition(0)  # live until stopped
    try:
        deadline = time.time() + 5
        while not meridian.acquiring and time.time() < deadline:
            time.sleep(0.01)
        clock.advance(10.0)  # the move is done, but DE-Server answers what it cached
        assert meridian["Camera Position Status"] == "In Progress"
    finally:
        meridian_server.fake.stop()
        deadline = time.time() + 5
        while meridian.acquiring and time.time() < deadline:
            time.sleep(0.01)
    assert meridian["Camera Position Status"] == "Extended"


# ── the in-situ modes: Intervals, and Continuous with a pre-record ────────────


def _wait_idle(client, timeout=30.0):
    deadline = time.time() + timeout
    while client.acquiring and time.time() < deadline:
        time.sleep(0.01)
    assert not client.acquiring


def test_the_in_situ_modes_and_their_properties_are_offered(client):
    spec = client.get_property_spec("Exposure Mode")
    # The simulated server puts the option list in the category slot.
    assert "Intervals" in str(spec) and "Continuous" in str(spec)
    assert float(client["Interval Time (seconds)"]) == 4.0
    assert float(client["In Situ - Pre-Record Duration Max (seconds)"]) == 15.0
    assert float(client["In Situ - Pre-Record Duration (seconds)"]) == 0.0


def test_intervals_waits_out_the_interval_after_every_exposure_the_last_one_too(client, server):
    # The twin's own range starts at DE-Server's 4 s; a short interval keeps the test quick.
    client["Frame Count"] = 1
    client["Exposure Mode"] = "Intervals"
    server.fake._values[_property_key("Interval Time (seconds)")]._value = "0.3"
    started = time.time()
    client.start_acquisition(3)
    _wait_idle(client)
    took = time.time() - started
    # Three intervals, not two: DE-Server waits after the last exposure as well.
    assert took == pytest.approx(0.9, abs=0.25)
    assert server.fake._acq.count == 3


def test_a_stop_between_intervals_ends_at_once(client, server):
    client["Frame Count"] = 1
    client["Exposure Mode"] = "Intervals"
    server.fake._values[_property_key("Interval Time (seconds)")]._value = "30"
    client.start_acquisition(5)
    time.sleep(0.2)
    started = time.time()
    assert client.stop_acquisition()
    _wait_idle(client, 5)
    assert time.time() - started < 1.0


def _continuous(client, pre_record_s):
    client["Frames Per Second"] = 100
    client["Exposure Mode"] = "Continuous"
    client["Exposure Time (seconds)"] = 7200
    client["In Situ - Pre-Record Duration (seconds)"] = pre_record_s


def _taken_up(client, timeout=5.0):
    """Wait for a frame to take up the manual movie word just sent. A word waits for the next
    frame, and a later word replaces it, so the next is sent only once this one is taken up."""
    deadline = time.time() + timeout
    while client["Simulator Manual Movie Saving"] != "Idle":
        assert time.time() < deadline, "no frame took up the manual movie word"


def test_a_manual_movie_save_in_continuous_starts_from_the_pre_record(client, server):
    _continuous(client, 2.0)
    client.start_acquisition(1)
    time.sleep(0.5)
    acquisition = server.fake._acq
    before = acquisition.count
    assert client.start_manual_movie_saving()
    _taken_up(client)
    assert client.stop_manual_movie_saving()
    _taken_up(client)
    written = int(client["Autosave Movie Frames Written"])
    # Every frame so far is inside the 2 s (200-frame) pre-record when the save starts.
    assert written >= min(before, 200)
    assert client.stop_acquisition()
    _wait_idle(client)


def test_without_a_pre_record_a_manual_save_starts_at_the_press(client, server):
    _continuous(client, 0.0)
    client.start_acquisition(1)
    time.sleep(0.3)
    assert client.start_manual_movie_saving()
    _taken_up(client)
    time.sleep(0.2)
    assert client.stop_manual_movie_saving()
    _taken_up(client)
    acquisition = server.fake._acq
    assert acquisition.saving_from >= 1
    assert int(client["Autosave Movie Frames Written"]) == acquisition.saving_to - acquisition.saving_from
    assert client.stop_acquisition()
    _wait_idle(client)


def test_a_stop_in_intervals_lets_the_exposure_under_way_finish(client, server):
    client["Frame Count"] = 5
    client["Exposure Mode"] = "Intervals"
    server.fake._values[_property_key("Interval Time (seconds)")]._value = "30"
    client.start_acquisition(3)
    time.sleep(0.2)
    assert client.stop_acquisition()
    _wait_idle(client, 5)
    assert server.fake._acq.count == 5  # the whole first exposure, and no second


def test_a_manual_stop_sent_while_idle_stays_pending_and_ends_the_next_movie(client, server):
    assert client["Simulator Manual Movie Saving"] == "Idle"
    assert client.stop_manual_movie_saving()
    assert client["Simulator Manual Movie Saving"] == "Stop"
    client["Frame Count"] = 3
    client["Autosave Movie"] = "On"
    client.start_acquisition(1)
    _wait_idle(client)
    acquisition = server.fake._acq
    assert (acquisition.saving_from, acquisition.saving_to) == (0, 0)  # ended at its first frame
    assert client["Simulator Manual Movie Saving"] == "Idle"


def test_a_manual_start_sent_while_idle_saves_the_next_movie(client, server):
    assert client.start_manual_movie_saving()
    client["Frame Count"] = 3
    client.start_acquisition(1)
    _wait_idle(client)
    assert server.fake._acq.saving_from == 0
    assert client["Simulator Manual Movie Saving"] == "Idle"


def test_an_intervals_acquisition_leaves_no_manual_word_pending(client, server):
    assert client.start_manual_movie_saving()
    client["Frame Count"] = 1
    client["Exposure Mode"] = "Intervals"
    server.fake._values[_property_key("Interval Time (seconds)")]._value = "0.05"
    client.start_acquisition(2)
    _wait_idle(client)
    assert client["Simulator Manual Movie Saving"] == "Idle"


def test_a_stop_in_intervals_reads_stopped_at_once_while_the_exposure_finishes(client, server, twin):
    twin.frame_delay_s = 0.05
    client["Frame Count"] = 20  # a 1 s exposure
    client["Exposure Mode"] = "Intervals"
    server.fake._values[_property_key("Interval Time (seconds)")]._value = "30"
    client.start_acquisition(3)
    time.sleep(0.2)
    assert client["Remaining Number of Acquisitions"] == 1  # one acquisition, the series
    assert client.stop_acquisition()
    # Stopped at once (Camera.cpp:3383), the loop not yet ended (Camera.cpp:3246).
    assert client["Acquisition Status"] == "Stopped"
    assert client["Remaining Number of Acquisitions"] == 1
    deadline = time.time() + 5
    while client["Remaining Number of Acquisitions"] != 0 and time.time() < deadline:
        time.sleep(0.02)
    assert client["Remaining Number of Acquisitions"] == 0
    assert server.fake._acq.count == 20


def _echoes(port):
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp:
        udp.settimeout(2.0)
        udp.sendto(b"PyClientManualMovieStart", ("127.0.0.1", port))
        return udp.recv(64) == b"ManualMovieStart"


def test_a_pinned_port_udp_cannot_have_is_refused_loudly(twin):
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as taken:
        taken.bind(("127.0.0.1", 0))
        port = taken.getsockname()[1]
        with pytest.raises(OSError):
            TwinDeapiServer(twin, port=port, pace=False).start()


def test_an_ephemeral_port_taken_for_udp_is_passed_over_beside_another_twin(twin, monkeypatch):
    first = TwinDeapiServer(StubTwin(), port=0, pace=False).start()
    try:
        bind = TwinDeapiServer._bind_udp
        refused = []

        def taken_once(self, port):
            if not refused:
                refused.append(port)
                raise OSError("taken for UDP")
            return bind(self, port)

        monkeypatch.setattr(TwinDeapiServer, "_bind_udp", taken_once)
        second = TwinDeapiServer(twin, port=0, pace=False).start()
        try:
            assert refused and second.port != refused[0]
            assert _echoes(first.port) and _echoes(second.port)
        finally:
            second.stop()
    finally:
        first.stop()


def test_an_ephemeral_port_is_chosen_where_udp_may_listen(twin, monkeypatch):
    """Windows keeps ranges of ports from UDP that TCP may still have (Hyper-V's
    excluded ranges); a port picked for TCP first can land in one, and so can
    every port after it. A port UDP chose is one UDP may have."""
    bind = TwinDeapiServer._bind_udp

    def excluded(self, port):
        if port != 0:
            raise OSError(10013, "excluded for UDP")
        return bind(self, port)

    monkeypatch.setattr(TwinDeapiServer, "_bind_udp", excluded)
    server = TwinDeapiServer(twin, port=0, pace=False).start()
    try:
        assert _echoes(server.port)
    finally:
        server.stop()


def test_a_port_tcp_may_not_have_is_passed_over_too(twin, monkeypatch):
    """Windows keeps ranges from TCP as well, and the system hands UDP its
    ports in order too: a block of refusals is left behind, not retried in."""
    bind = TwinDeapiServer._bind_tcp
    refused = []

    def excluded(self, port):
        if len(refused) < 30:
            refused.append(port)
            raise OSError(10013, "excluded for TCP")
        return bind(self, port)

    monkeypatch.setattr(TwinDeapiServer, "_bind_tcp", excluded)
    server = TwinDeapiServer(twin, port=0, pace=False).start()
    try:
        assert len(refused) == 30 and server.port not in refused
        assert _echoes(server.port)
    finally:
        server.stop()
