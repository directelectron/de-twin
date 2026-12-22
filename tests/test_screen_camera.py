"""The viewing-screen camera: picture, ground truth, throttling and the DE-TEM-Channel face."""

import io
import math
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from de_twin.column import Column, ColumnAdapter, SoapTemChannelClient
from de_twin.column.soap import parse_screen_frame_jpeg, split_batch
from de_twin.faces.screen_capture import ScreenCapture
from de_twin.faces.temchannel_soap import TemChannelServer
from de_twin.screen_camera import ScreenCamera, ScreenCameraConfig, homography_from_points


def _lowered(column: Column, intensity: float = 0.2) -> None:
    column.set_screen(True)
    column.set("Intensity", intensity)


def _disc_center_mm(camera: ScreenCamera, image: np.ndarray, fraction: float = 0.5) -> np.ndarray:
    """Center of the bright disc on the screen, mm: the pixels above *fraction* of its
    brightness, mapped back onto the screen and weighted by the screen area each covers."""
    level = image[..., 1].astype(np.float64)
    floor = np.median(level)
    mask = level > floor + fraction * (level.max() - floor)
    ys, xs = np.nonzero(mask)
    centers = camera.picture_to_screen(np.stack([xs, ys], axis=-1).astype(np.float64))
    right = camera.picture_to_screen(np.stack([xs + 1.0, ys], axis=-1)) - centers
    down = camera.picture_to_screen(np.stack([xs, ys + 1.0], axis=-1)) - centers
    area = np.abs(right[:, 0] * down[:, 1] - right[:, 1] * down[:, 0])
    return (centers * area[:, None]).sum(axis=0) / area.sum()


def _flux_center_px(flux: np.ndarray) -> np.ndarray:
    """Center of the illuminated disc on the DE sensor, (column, row): outside it there are
    no electrons at all, so any pixel with some is in it, whatever the specimen there."""
    mask = flux > 1e-6 * flux.max()
    rows, columns = np.nonzero(mask)
    return np.array([columns.mean(), rows.mean()])


def _illuminate(twin, diameter_um: float) -> None:
    """Set the condenser so the illuminated disc is *diameter_um* across on the specimen."""
    request = twin.request()
    best = None
    for intensity in np.linspace(0.0, 1.0, 401):
        twin.column.set("Intensity", float(intensity))
        miss = abs(twin.optics(request).illuminated_diameter_um - diameter_um)
        if best is None or miss < best[0]:
            best = (miss, float(intensity))
    twin.column.set("Intensity", best[1])


@pytest.fixture
def adapter():
    return ColumnAdapter(Column(stage_speed_um_s=1e5, tilt_speed_deg_s=1e4))


# ----------------------------------------------------------------- picture


def test_raised_screen_is_dark(adapter):
    frame = adapter.screen_frame()
    assert not frame.screen_down
    assert frame.image.shape == (480, 640, 3) and frame.image.dtype == np.uint8
    assert frame.image.mean() < 25
    assert not frame.image.flags.writeable


def test_lowered_screen_shows_the_beam_on_the_optic_axis(adapter):
    _lowered(adapter.column)
    camera = adapter.screen_camera
    frame = adapter.screen_frame()
    assert frame.screen_down
    footprint = camera.camera_footprint()
    x, y = np.round(footprint.center_picture_px).astype(int)
    assert frame.image[y, x, 1] > 150  # the disc
    assert frame.image[5, 5, 1] < 30  # the chamber
    # the beam with no shift sits on the optic axis, which is the DE sensor's center
    center = _disc_center_mm(camera, frame.image)
    np.testing.assert_allclose(center, footprint.center_screen_mm, atol=0.3)


def test_blanked_beam_leaves_the_screen_unlit(adapter):
    _lowered(adapter.column)
    adapter.column.set("BeamBlank", 1)
    frame = adapter.screen_frame()
    assert frame.screen_down and frame.image[..., 1].max() < 80


def test_beam_shift_moves_the_disc_by_the_screen_magnification(adapter):
    column = adapter.column
    _lowered(column)
    camera = ScreenCamera(column, config=ScreenCameraConfig(max_fps=1e6))
    before = _disc_center_mm(camera, camera.frame().image)
    column.set("BeamShift", (0.5, 0.0))  # um on the specimen
    after = _disc_center_mm(camera, camera.frame().image)
    moved = after - before
    # 0.5 um at the reported 20 kx is 10 mm on the screen, along the sensor's columns
    assert math.hypot(*moved) == pytest.approx(0.5e-3 * 20000.0, abs=0.3)
    angle = math.degrees(math.atan2(moved[1], moved[0]))
    assert angle == pytest.approx(camera.config.camera_rotation_deg, abs=1.5)


def test_diffraction_puts_the_pattern_center_on_the_optic_axis(adapter):
    _lowered(adapter.column)
    adapter.column.set("ProjectionMode", 2)
    camera = adapter.screen_camera
    image = adapter.screen_frame().image
    footprint = camera.camera_footprint()
    np.testing.assert_allclose(_disc_center_mm(camera, image), footprint.center_screen_mm, atol=0.5)


def test_grayscale_and_perspective_are_configurable():
    corners = ((100.0, 50.0), (540.0, 50.0), (600.0, 430.0), (40.0, 430.0))
    config = ScreenCameraConfig(tint=(1.0, 1.0, 1.0), screen_corners_px=corners)
    column = Column()
    _lowered(column)
    camera = ScreenCamera(column, config=config)
    image = camera.frame().image
    assert np.array_equal(image[..., 0], image[..., 1])
    radius = 0.5 * config.screen_diameter_mm
    square = [(-radius, -radius), (radius, -radius), (radius, radius), (-radius, radius)]
    np.testing.assert_allclose(camera.screen_to_picture(square), corners, atol=1e-9)
    np.testing.assert_allclose(homography_from_points(square, corners)[2, 2], 1.0)


# ------------------------------------------------------------ ground truth


@pytest.mark.parametrize("realistic", [False, True], ids=["ideal", "realistic"])
def test_footprint_is_where_the_de_camera_sees_the_beam(make_twin, realistic):
    from de_twin.optics import OpticsConfig

    # a film with little contrast, so the disc's edge is all that decides where it is; a
    # realistic column turns and scales the image and couples the beam-shift axes
    config = OpticsConfig.realistic(seed=7) if realistic else OpticsConfig()
    twin = make_twin("Au thin film 20 nm", camera="DE16", optics_config=config)
    column = twin.column
    _illuminate(twin, diameter_um=0.4)
    camera = column.screen_camera
    assert camera.twin is twin
    footprint = camera.camera_footprint()
    height, width = footprint.sensor_shape
    np.testing.assert_allclose(
        footprint.sensor_to_picture([(width - 1) / 2.0, (height - 1) / 2.0]),
        footprint.center_picture_px,
        atol=1e-9,
    )
    # the sensor's size on the screen: its pixels at the camera-to-screen ratio
    side_mm = np.linalg.norm(footprint.corners_screen_mm[1] - footprint.corners_screen_mm[0])
    assert side_mm == pytest.approx(
        width * footprint.sensor_pixel_um / 1000.0 / footprint.camera_to_screen_ratio
    )
    request = twin.request()
    for shift in ((0.0, 0.0), (0.3, -0.2)):
        column.set("BeamShift", shift)
        column.set_screen(False)
        on_sensor = _flux_center_px(np.asarray(twin.flux(request)))
        column.set_screen(True)
        time.sleep(0.11)  # past the frame interval: a new picture
        on_screen = _disc_center_mm(camera, camera.frame().image, fraction=0.15)
        expected = footprint.sensor_to_screen[:, :2] @ on_sensor + footprint.sensor_to_screen[:, 2]
        np.testing.assert_allclose(on_screen, expected, atol=0.4)
        if shift == (0.0, 0.0):  # a spot at the footprint's center is at the sensor's center
            np.testing.assert_allclose(on_sensor, [(width - 1) / 2.0, (height - 1) / 2.0], atol=8.0)
            np.testing.assert_allclose(on_screen, footprint.center_screen_mm, atol=0.4)


def test_the_twin_shows_its_specimen_on_the_screen(make_twin):
    twin = make_twin(camera="DE16")
    twin.column.set_screen(True)
    image = twin.column.screen_camera.frame().image[..., 1].astype(float)
    footprint = twin.column.screen_camera.camera_footprint()
    x, y = np.round(footprint.center_picture_px).astype(int)
    patch = image[y - 30 : y + 30, x - 30 : x + 30]
    assert patch.std() > 15  # gold particles, not a flat disc


def test_a_specimen_swap_reaches_the_screen(make_twin):
    twin = make_twin(camera="DE16")
    twin.column.set_screen(True)
    camera = twin.column.screen_camera
    camera.frame()
    twin.set_specimen("Sparse Au on holey C", start=False)
    time.sleep(0.11)
    camera.frame()
    assert camera.renders == 2


# --------------------------------------------------------------- throttling


def test_calls_faster_than_the_frame_rate_get_the_same_picture(adapter):
    _lowered(adapter.column)
    camera = ScreenCamera(adapter.column, config=ScreenCameraConfig(max_fps=1e-3))
    first = camera.frame()
    assert camera.frame() is first
    assert camera.renders == 1 and first.frames == 1


def test_the_screen_is_rendered_again_only_when_the_column_changes(adapter):
    _lowered(adapter.column)
    camera = ScreenCamera(adapter.column, config=ScreenCameraConfig(max_fps=1e6))
    first = camera.frame()
    second = camera.frame()
    assert second.frames == first.frames + 1  # a new exposure, with its own noise
    assert not np.array_equal(first.image, second.image)
    assert camera.renders == 1
    adapter.column.set("BeamShift", (0.2, 0.0))
    camera.frame()
    assert camera.renders == 2


def test_rendering_does_not_hold_the_column_lock(adapter):
    """A slow picture must not stall a reader of the column (the DE camera's own frames)."""
    _lowered(adapter.column)
    camera = ScreenCamera(adapter.column, config=ScreenCameraConfig(max_fps=1e6))
    rendering = threading.Event()
    release = threading.Event()
    original = camera._render_current_density

    def slow(state):
        rendering.set()
        release.wait(5.0)
        return original(state)

    camera._render_current_density = slow
    worker = threading.Thread(target=camera.frame)
    worker.start()
    assert rendering.wait(5.0)
    acquired = adapter.column.lock.acquire(timeout=1.0)
    release.set()
    worker.join(5.0)
    assert acquired
    adapter.column.lock.release()


# ---------------------------------------------------------- the channel face


def _poll(client, keys, done, timeout=15.0):
    deadline = time.monotonic() + timeout
    while True:
        fields = client.execute_batch(keys)
        if done(fields) or time.monotonic() > deadline:
            return fields
        time.sleep(0.05)


def test_soap_face_serves_the_screen_like_the_channel(tmp_path):
    from PIL import Image

    column = Column()
    column.set_screen(True)
    server = TemChannelServer(column, host="127.0.0.1", port=0, screen_capture_folder=tmp_path).start()
    try:
        server.screen_capture.interval_s = 0.05
        client = SoapTemChannelClient("127.0.0.1", server.port, timeout=10)
        keys = ["GUN_HT", "SCREEN_VideoDevices", "SCREEN_Frame", "SCREEN_FrameJpeg", "PROJ_ScreenPosition"]
        fields = _poll(client, keys, lambda f: f[3] != "pending" and f[2] != "pending")
        gun, devices, status, jpeg_field, screen = fields
        assert gun == "200000" and screen == "1"
        assert devices == "0:de-twin screen camera"
        match = re.fullmatch(
            r"path=(.+);width=640;height=480;ageMs=(\d+);frames=(\d+);device=de-twin screen camera", status
        )
        assert match, status
        assert Path(match.group(1)) == tmp_path / "latest.jpg" and Path(match.group(1)).is_file()
        # several semicolon fields in one batch field, and the reply still splits by commas
        width, height, frames, age_ms, encoded = jpeg_field.split(";")
        assert (width, height) == ("640", "480") and int(frames) >= 1 and int(age_ms) >= 0
        assert re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", encoded)
        raw = server.handle(
            "<Envelope><Body><executeBatchCommands><commands>SCREEN_FrameJpeg,GUN_HT</commands>"
            "<totalCommands>2</totalCommands></executeBatchCommands></Body></Envelope>"
        )[1]
        reply = re.search(r"<r>(.*)</r>", raw, re.DOTALL).group(1)
        parts = split_batch(reply, 2)
        assert parts is not None and parts[1] == "200000"
        frame = parse_screen_frame_jpeg(parts[0])
        picture = Image.open(io.BytesIO(frame["jpeg"]))
        assert picture.size == (640, 480) and picture.format == "JPEG"
        assert np.asarray(picture)[..., 1].max() > 150  # the beam, through the JPEG
        assert client.screen_frame_jpeg()["width"] == 640
    finally:
        server.stop()
    assert (tmp_path / "latest.jpg").is_file()  # a folder it was given is left alone


class _GatedCamera:
    """A screen camera that answers only when let go: the channel's first-request window."""

    def __init__(self, name="Screen, cam; 1|A"):
        self.config = ScreenCameraConfig(device_name=name)
        self.gate = threading.Event()
        self._camera = ScreenCamera(Column(), config=self.config)

    def frame(self):
        self.gate.wait(5.0)
        return self._camera.frame()


def test_capture_answers_pending_until_the_first_frame():
    camera = _GatedCamera()
    capture = ScreenCapture(lambda: camera, interval_s=0.05)
    try:
        assert capture.frame_jpeg() == "pending"
        assert capture.request_frame() == "pending"
        camera.gate.set()
        deadline = time.monotonic() + 10.0
        while capture.frame_jpeg() == "pending" and time.monotonic() < deadline:
            time.sleep(0.02)
        assert capture.devices() == "0:Screen  cam  1 A"  # the separators become spaces
        assert capture.frame_jpeg().count(";") == 4
        folder = capture.folder
        assert (folder / "latest.jpg").is_file()
    finally:
        capture.stop()
    assert not folder.exists()  # its own folder is removed


def test_capture_reports_errors_without_breaking_the_batch_split():
    class Broken:
        config = ScreenCameraConfig()

        def frame(self):
            raise RuntimeError("no device, none; at all")

    capture = ScreenCapture(lambda: Broken(), interval_s=0.05)
    try:
        capture.request_frame()
        deadline = time.monotonic() + 10.0
        while not capture.request_frame().startswith("error=") and time.monotonic() < deadline:
            time.sleep(0.02)
        answer = capture.frame_jpeg()
        assert answer.startswith("error=") and "," not in answer and ";" not in answer
    finally:
        capture.stop()


def test_capture_stops_when_nobody_asks():
    camera = _GatedCamera()
    camera.gate.set()
    capture = ScreenCapture(lambda: camera, interval_s=0.05, hold_s=0.3)
    try:
        capture.request_frame()
        time.sleep(1.0)
        frames = int(capture.frame_jpeg().split(";")[2])
        time.sleep(0.5)  # the request above restarted it; wait it out again
        thread = capture._thread
        thread.join(2.0)
        assert not thread.is_alive()
        assert 1 <= frames <= 20
    finally:
        capture.stop()
