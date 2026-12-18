"""deapi face: a DE-Server impersonation (deapi fake server) that renders through the twin.

:class:`TwinFakeServer` subclasses ``deapi.simulated_server.fake_server.FakeServer``
(so every property from deapi's ``prop_dump.json`` and every command it already
answers keeps working) and replaces the synthetic data with the twin:

* ``start_acquisition`` maps the deapi properties to an
  :class:`~de_twin.state.AcquisitionRequest` (:func:`request_from_properties`)
  and renders ``twin.frames(request)`` on a background thread, honouring
  ``Exposure Mode`` (Dark -> blanked frames, Gain/Vacuum -> flood, both done
  by the twin), ROI/binning, frames per second, frame count and STEM scans.
* References work like DE-Server: an acquisition in ``Exposure Mode`` Dark or
  Gain stores a dark/gain reference (matched as DE-Server matches them by default:
  a dark by ROI, binning and frame rate to within 1 fps, a gain by ROI, binning and
  accelerating voltage), and every other acquisition is dark/gain corrected with
  the matching references. ``Reference - Dark`` / ``Integrating Gain`` report them
  as DE-Server does (None, Valid (file), Applied (file); :mod:`.deapi_references`).
  ``Simulator Auto References`` (default On) measures missing references on
  first use. Turn it Off to exercise reference workflows.
* ``get_result``: single-frame types (2..8) return the latest (corrected) frame,
  ``SUMINTERMEDIATE``/``SUMTOTAL``/``CUMULATIVE`` the sum of the frames so far,
  ``VIRTUAL_MASK*`` the masks, ``VIRTUAL_IMAGE*`` virtual detector images
  integrated from the real frames through the masks (``Sum`` / ``Difference``),
  ``EXTERNAL_IMAGE*`` the twin's noiseless annular (HAADF) image.
* ``get_movie_buffer`` streams the real frames (when the acquisition asked for a
  movie buffer).
* The twin is shared by every connection: one :class:`TwinFakeServer` instance
  per twin, whose socket is thread-local, so properties persist across
  reconnects like on a real DE-Server.

Extra properties merged into the property table (like Ground Crew's launcher):
``Simulator Virtual Specimen Temperature (C)`` (drives the twin's holder),
``Simulator Virtual Specimen`` (preset name), ``Scan - Pixel Offset X/Y``,
twin clock/holder read-outs and DE-Server's read-only ``Instrument ...``
properties mirroring the column (``Instrument Stage Position X (micrometers)``,
``Instrument Project Magnification``, ``Instrument Metadata``, ...).

The camera's health, as DE-Server reports it (:mod:`de_twin.faces.camera_health`):
``Camera Position Control/Status`` (an Extend passes through In Progress), ``Temperature -
Control``, ``Detector Status``, ``Detector (Celsius)`` and setpoints (a Cool Down passes
through Cooling), chilled water, ``Vacuum State``, ``Humidity (%RH)``, ``License - ...`` and
``System Status`` (204 while cooling, 206 heating, 701/702 for a reference the settings need,
else OK). ``Simulator Camera Fault`` injects an interlock, hot chilled water or atmosphere.

A Meridian's actuator (:mod:`de_twin.faces.deapi_meridian`): ``Camera Position Control`` takes
the actuator's commands (Extend, Move To, Middle, Retract, Step In/Out, Stop, Rehome), ``Sensor
Tilt Control`` tilts, a move passes through In Progress, ``Detector Distance (mm)`` follows,
and in EBSD mode the twin's pattern centre moves with the camera. ``Simulator Actuator Fault``
injects an axis that is not homed or a port that is not vertically aligned.

``Frames Per Second (Max)`` reports the fastest rate the current readout allows, and a faster
``Frames Per Second`` reads back clamped to it, as DE-Server clamps the frame time.

The in-situ modes, as an In Situ license gives them: ``Exposure Mode`` Intervals starts each
exposure ``Interval Time (seconds)`` after the one before and waits the interval out after the
last one too; a stop lets the exposure under way finish and ends a wait at once. Continuous
keeps ``In Situ - Pre-Record Duration (seconds)`` of its newest frames, so a manual movie save
(the UDP words ``ManualMovieStart`` / ``ManualMovieStop``) covers them too. A word is pending
until a frame takes it up, across acquisitions, as DE-Server keeps it: a start only when the
movie is not being saved, a stop only when it is (``Simulator Manual Movie Saving`` shows it).

Simplifications: the twin writes no file, so ``Autosave Movie Frames Written`` counts the frames
a save covered and ``Autosave Movie Frames File Path`` stays empty; the pre-record maximum is
DE-Server's 15 s ceiling, not worked out from buffers and the readout; Intervals takes up no
manual word mid-series. As on DE-Server, a stop reads Stopped at once while an Intervals
exposure finishes, and Remaining Number of Acquisitions reads 1 until the loop has ended.

Extra commands answered (beyond deapi's fake server): ``SET_HW_ROI`` (16),
``SET_SCAN_SIZE`` (27), ``SET_SCAN_ROI`` (28), ``SET_SCAN_XY_ARRAY`` (32),
``GET_PROPERTY_SPECIFICATIONS`` (35) and ``GET_GPU_FRAMES`` (44): the twin's frames in
shared GPU memory, as DE-Server shares its movie buffers (:mod:`de_twin.faces.gpu_frames`).

Scan properties DE-Server has and deapi's table lacks: ``Scan - Use DE Camera``
(``Use Frame Time`` / ``Independent`` / ``Off``; Off forms only the external image, and a
value DE-Server does not offer, ``On`` included, is kept as Off as DE-Server 2.8 does) and
the parked beam, ``Scan - Park Enable`` with ``Scan - Park Position X/Y`` (with ``Scan -
Enable`` Off every frame is taken at that point of the scan grid).

A scan acquisition runs a repeat at a time, and each repeat scans with the coil settings
(pixel offset, voltages, rotation, flips) DE-Server would have written for it:
``Scan - Output Buffer (milliseconds)`` of scan output is queued ahead of the beam, so a
change reaches the beam that much later, on a repeat boundary (:class:`_CoilTimeline`).

Launcher (deapi-compatible CLI, "started .... " banner)::

    python -m de_twin.faces.deapi_server 13240 --specimen "Dense Au on holey C" --camera DE16 --soap-port 5002
"""

from __future__ import annotations

import argparse
import logging
import random
import socket as _socketmod
import struct
import sys
import threading
import traceback

import numpy as np

from ..state import AcquisitionRequest
from .deapi_acquisition import _Acquisition
from .deapi_camera_health import CameraHealthMixin
from .deapi_compat import FakeServer, Property, add_parameter, commandVersion, pb
from .deapi_meridian import MeridianMixin
from .deapi_properties import PropertiesMixin
from .deapi_protocol import (
    GET_GPU_FRAMES,
    GET_PROPERTY_SPECIFICATIONS,
    MANUAL_MOVIE_START,
    MANUAL_MOVIE_STOP,
    SET_HW_ROI,
    SET_SCAN_ROI,
    SET_SCAN_SIZE,
    SET_SCAN_XY_ARRAY,
    _property_key,
    _recv_exact,
)
from .deapi_references import ReferenceReportsMixin
from .deapi_request import (
    request_from_properties,
)
from .deapi_results import ResultsMixin

log = logging.getLogger(__name__)


#: Read-only property naming the simulator behind the frames (``"de-twin <version>"``), so
class TwinFakeServer(  # type: ignore[misc,valid-type]
    PropertiesMixin, CameraHealthMixin, MeridianMixin, ReferenceReportsMixin, ResultsMixin, FakeServer
):
    """deapi's FakeServer, rendering through a de_twin twin.

    ``twin`` needs: ``lock``, ``column``, ``detector`` (``.model`` with ``name``,
    ``sensor_shape``; optionally ``output_shape(request)``), ``holder``,
    ``frames(request, pace=, stop=)``; optionally ``virtual_image``,
    ``set_specimen``, ``calibration``, ``clock``, ``processor``.

    ``licenses`` overrides the ``License - ...`` values (all "Valid (Perpetual)" otherwise),
    and with them which reference reports the face has, as DE-Server decides at start-up.
    ``actuator`` gives the face a Meridian's actuator (True) or none (False); by default it has
    one when the twin's camera is a Meridian, as DE-Server decides by the camera's type.
    """

    #: class-level default twin, for code that instantiates the class with
    #: deapi's own signature (e.g. a patched ``initialize_server.FakeServer``)
    twin = None
    pace = True

    def __init__(
        self,
        dataset: str = "grains",
        socket=None,
        *,
        twin=None,
        pace: bool | None = None,
        default_fps: float = 40.0,
        licenses: dict[str, str] | None = None,
        actuator: bool | None = None,
    ):
        if pb is None:
            raise ImportError("TwinFakeServer needs the deapi package")
        self._tls = threading.local()
        self.twin = twin if twin is not None else type(self).twin
        if self.twin is None:
            raise ValueError("TwinFakeServer needs a twin (pass twin= or set TwinFakeServer.twin)")
        if pace is not None:
            self.pace = pace
        self._acq: _Acquisition | None = None
        self._acq_count = 0
        self._shared_frames = None  # de_twin.faces.gpu_frames.SharedFrames, made on first attach
        self._scan_points: list | None = None
        self._specimen_name = ""
        self._mask_cache: dict = {}
        self._cmd_lock = threading.RLock()
        super().__init__(dataset=dataset, socket=socket)
        self._install_properties(default_fps)
        self._install_camera_health(licenses)
        self._install_meridian(actuator)
        self._install_reference_reports()

    # ------------------------------------------------------------ listing
    #: The category DE-Server lists only to its own GUI: a socket client asking for the
    #: property names gets the rest (Server.cpp:876 processes it with isGui=false, and
    #: PropertyCollection::GetNames lists an Engineering property only for eng or "all",
    #: Property.cpp:659-663). A read by name answers whatever the category
    #: (Camera::GetProperty, Camera.cpp:1451-1479), and so does the face's.
    UNLISTED_CATEGORY = "Engineering"

    def _fake_list_properties(self, command):
        acknowledge = pb.DEPacket()
        acknowledge.type = pb.DEPacket.P_ACKNOWLEDGE
        ack = acknowledge.acknowledge.add()
        ack.command_id = command.command[0].command_id
        for prop in self._values.values():
            if getattr(prop, "category", None) == self.UNLISTED_CATEGORY:
                continue
            name = ack.parameter.add()
            name.type = pb.AnyParameter.P_STRING
            name.p_string = prop.name
        return (acknowledge,)

    # ------------------------------------------------------------ socket
    @property
    def socket(self):
        return getattr(self._tls, "socket", None)

    @socket.setter
    def socket(self, value):
        self._tls.socket = value

    # ------------------------------------------------------------ properties
    def _put(self, prop) -> None:
        prop.server = self
        self._values[_property_key(prop.name)] = prop

    def _plain(self, name, value, data_type="String", value_type="AllowAll", options="", category="Twin"):
        self._put(
            Property(
                name=name,
                value=str(value),
                data_type=data_type,
                category=category,
                value_type=value_type,
                options=options,
                default_value=str(value),
                server=self,
            )
        )

    def request(self) -> AcquisitionRequest:
        """The AcquisitionRequest the current properties describe."""
        model = self.twin.detector.model
        return request_from_properties(
            self.__getitem__,
            model.name,
            tuple(model.sensor_shape),
            scan_points=self._scan_points,
            acquisition_index=self._acq_count,
        )

    # ------------------------------------------------------------ status
    @property
    def acquisition_status(self):
        """Acquiring while it runs; Stopped from the moment a stop is asked, as DE-Server
        sets it before an Intervals exposure under way has finished (Camera.cpp:3376-3383)."""
        a = self._acq
        if a is None or not a.running:
            return "Idle"
        return "Stopped" if a.stop.is_set() else "Acquiring"

    @property
    def remaining_number_of_acquisitions(self):
        """0 only once the acquisition loop has ended (Camera.cpp:3246). DE-Server runs a
        whole Intervals series as one acquisition and reads 1 throughout it
        (Camera.cpp:3441-3444)."""
        a = self._acq
        if a is None or not a.running:
            return 0
        if a.continuous or a.interval_s:
            return 1
        return max(1, a.n_acq - a.index)

    def stop(self):
        if self._acq is not None:
            self._acq.stop.set()

    #: The manual movie word waiting for a frame to act on, as DE-Server keeps it
    #: (``m_manualMovieSaving``, Processor.h:1364): "start", "stop" or None (IDLE). It is
    #: set whether or not an acquisition runs (Processor.cpp:3850-3854) and kept across
    #: acquisitions until a frame takes it up.
    manual_movie_pending: str | None = None

    def manual_movie(self, start: bool) -> None:
        """A manual movie save started or stopped (the UDP control words, Server.cpp:241-256):
        pending until a frame takes it up (`_Acquisition.take_up_manual_movie`)."""
        self.manual_movie_pending = "start" if start else "stop"

    # ------------------------------------------------------------ commands
    def _ack(self, command, *values, error: bool = False):
        ack = pb.DEPacket()
        ack.type = pb.DEPacket.P_ACKNOWLEDGE
        a1 = ack.acknowledge.add()
        a1.command_id = command.command[0].command_id
        if error:
            a1.error = True
        for v in values:
            add_parameter(a1, v)
        return ack

    def _respond_to_command(self, command=None):
        if command is None:
            return False
        cid = command.command[0].command_id - commandVersion * 100
        params = command.command[0].parameter
        with self._cmd_lock:
            self._follow_sensor()
            if cid == SET_HW_ROI:
                ox, oy, sx, sy = (p.p_int for p in params[:4])
                self["Hardware ROI Offset X"], self["Hardware ROI Offset Y"] = ox, oy
                self["Hardware ROI Size X"], self["Hardware ROI Size Y"] = sx, sy
                return (self._ack(command),)
            if cid == SET_SCAN_SIZE:
                self["Scan - Size X"], self["Scan - Size Y"] = params[0].p_int, params[1].p_int
                return (self._ack(command),)
            if cid == SET_SCAN_ROI:
                vals = [p.p_bool if p.type == pb.AnyParameter.P_BOOL else p.p_int for p in params[:5]]
                self["Scan - ROI Enable"] = "On" if vals[0] else "Off"
                (
                    self["Scan - ROI Offset X"],
                    self["Scan - ROI Offset Y"],
                    self["Scan - ROI Size X"],
                    self["Scan - ROI Size Y"],
                ) = vals[1:5]
                return (self._ack(command),)
            if cid == SET_SCAN_XY_ARRAY:
                return self._set_scan_xy_array(command)
            if cid == GET_PROPERTY_SPECIFICATIONS:
                return self._property_specifications(command)
            if cid == self.START_ACQUISITION:
                return self._start(command)
            if cid == self.GET_RESULT:
                return self._get_result(command)
            if cid == self.GET_MOVIE_BUFFER_INFO:
                return self._movie_buffer_info(command)
            if cid == self.GET_MOVIE_BUFFER:
                return self._movie_buffer(command)
            if cid == self.SET_VIRTUAL_MASK:
                out = self._set_virtual_mask(command)
                self._mask_cache = {}
                return out
            if cid == self.GET_VIRTUAL_IMAGE_INFO:
                return self._virtual_image_info(command)
            if cid == self.GET_VIRTUAL_IMAGE:
                return self._virtual_image(command)
            if cid == GET_GPU_FRAMES:
                return self._gpu_frames(command)
            if cid == self.LIST_CAMERAS:
                return (self._ack(command, str(self.twin.detector.model.name)),)
            return super()._respond_to_command(command)

    def _set_scan_xy_array(self, command):
        vals = [p.p_int for p in command.command[0].parameter]
        width, height, counts = vals[0], vals[1], vals[2:]
        sock_reply = self._ack(command)
        # the client sends the positions right after reading our acknowledge
        packet = struct.pack("I", sock_reply.ByteSize()) + sock_reply.SerializeToString()
        self.socket.sendall(packet)
        points = []
        for n in counts:
            xs = np.frombuffer(_recv_exact(self.socket, 4 * n), np.int32)
            ys = np.frombuffer(_recv_exact(self.socket, 4 * n), np.int32)
            points.extend(zip(xs.tolist(), ys.tolist()))
        self._scan_points = points
        self["Scan - Size X"], self["Scan - Size Y"] = int(width), int(height)
        self._values["scan_-_type"]._value = "XY File"
        # deapi's client reads a second acknowledge once the positions are in, as DE-Server
        # sends; without it set_xy_array waits out its socket timeout and reports failure.
        return (self._ack(command),)

    def _start(self, command):
        params = command.command[0].parameter
        n_acq = params[0].p_int if len(params) > 0 else 1
        movie = bool(params[1].p_bool) if len(params) > 1 else False
        if self._acq is not None and self._acq.running:
            self._acq.stop.set()
            self._acq.thread.join(timeout=5)
        self._follow_actuator()
        self._camera_starts_grabbing()
        req = self.request()
        if self._shared_frames is not None:
            self._shared_frames.new_acquisition()
        self._acq_count += 1
        self.number_of_frames_requested = req.total_frames * max(1, n_acq)
        self._acq = _Acquisition(self, req, n_acq, movie).start()
        return (self._ack(command),)


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------


def make_factory(twin, *, pace: bool = True):
    """A ``FakeServer``-signature factory returning ONE shared TwinFakeServer.

    For patching deapi's loop: ``initialize_server.FakeServer = make_factory(twin)``
    (Ground Crew patches ``fake_server.inp_file`` the same way).
    """
    shared: dict = {}

    def factory(dataset="grains", socket=None):
        srv = shared.get("srv")
        if srv is None:
            srv = shared["srv"] = TwinFakeServer(socket=socket, twin=twin, pace=pace)
        srv.socket = socket
        return srv

    return factory


#: Windows' dynamic port range, where a port the twin picks itself is looked for.
DYNAMIC_PORTS = (49152, 65535)


class TwinDeapiServer:
    """The deapi protocol on a TCP port (plus the UDP stop listener), for one twin.

    Unlike deapi's ``initialize_server.main`` it serves several connections at
    once (one thread each, commands serialised), binds any host and can be
    stopped, which is what tests and ``de-twin serve`` need.
    """

    def __init__(
        self,
        twin,
        port: int = 13240,
        host: str = "127.0.0.1",
        *,
        pace: bool = True,
        licenses: dict[str, str] | None = None,
        actuator: bool | None = None,
    ):
        self.twin = twin
        self.host = host
        self._requested_port = int(port)
        self._port = int(port)
        self.fake = TwinFakeServer(twin=twin, pace=pace, licenses=licenses, actuator=actuator)
        self._stop = threading.Event()
        self._tcp: _socketmod.socket | None = None
        self._udp: _socketmod.socket | None = None
        self._threads: list[threading.Thread] = []

    @property
    def port(self) -> int:
        """The bound TCP port (cached at `start`: the socket may be closed by now)."""
        return self._port

    #: How many ports are tried for one free for TCP and UDP both.
    PORT_TRIES = 200

    def start(self) -> TwinDeapiServer:
        """Listen for TCP and UDP on the SAME port, as DE-Server does: a client sends its
        stop and manual save words by UDP to the port it dialled. With no port asked for,
        UDP chooses it and TCP takes the same number: Windows keeps ranges of ports from
        UDP that TCP may still have (Hyper-V's excluded ranges), and the system hands TCP
        its ports in order, so a TCP-first choice can land in one and stay there. A port
        asked for by number that either cannot have is an error, not a warning: the
        camera would never stop."""
        failure: OSError | None = None
        for attempt in range(self.PORT_TRIES if self._requested_port == 0 else 1):
            # The system's own choice first; after a refusal, anywhere in the dynamic
            # range, so a whole excluded block is left behind rather than walked.
            asked = self._requested_port or (0 if attempt == 0 else random.randint(*DYNAMIC_PORTS))
            try:
                udp = self._bind_udp(asked)
            except OSError as e:
                failure = e
                continue
            port = int(udp.getsockname()[1])
            try:
                tcp = self._bind_tcp(port)
            except OSError as e:
                udp.close()
                failure = e
                continue
            break
        else:
            raise OSError(f"no port free for both TCP and UDP on {self.host}: {failure}")
        tcp.listen()
        tcp.settimeout(0.25)
        self._port = port
        self._tcp = tcp
        self._udp = udp
        for target in (self._accept_loop, self._udp_loop):
            t = threading.Thread(target=target, daemon=True, name=f"TwinDeapi-{target.__name__}")
            t.start()
            self._threads.append(t)
        return self

    def serve_forever(self) -> None:
        if self._tcp is None:
            self.start()
        try:
            while not self._stop.wait(0.5):
                pass
        finally:
            self.stop()

    def stop(self) -> None:
        self._stop.set()
        self.fake.stop()
        self.fake.close_meridian()
        shared = getattr(self.fake, "_shared_frames", None)
        if shared is not None:
            if self.fake._acq is not None:
                self.fake._acq.thread.join(timeout=5)
            shared.close()
            self.fake._shared_frames = None
        if self._tcp is not None:
            try:
                self._tcp.close()
            except OSError:
                pass

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _bind_tcp(self, port: int):
        tcp = _socketmod.socket(_socketmod.AF_INET, _socketmod.SOCK_STREAM)
        tcp.setsockopt(_socketmod.SOL_SOCKET, _socketmod.SO_REUSEADDR, 1)
        try:
            tcp.bind((self.host, port))
        except OSError:
            tcp.close()
            raise
        return tcp

    def _bind_udp(self, port: int):
        udp = _socketmod.socket(_socketmod.AF_INET, _socketmod.SOCK_DGRAM)
        try:
            udp.bind((self.host, port))
        except OSError:
            udp.close()
            raise
        udp.settimeout(0.25)
        return udp

    def _udp_loop(self) -> None:
        with self._udp as udp:
            while not self._stop.is_set():
                try:
                    message, addr = udp.recvfrom(64)
                except (TimeoutError, OSError):
                    continue
                if MANUAL_MOVIE_START in message or MANUAL_MOVIE_STOP in message:
                    start = MANUAL_MOVIE_START in message
                    self.fake.manual_movie(start)
                    udp.sendto(MANUAL_MOVIE_START if start else MANUAL_MOVIE_STOP, addr)
                    continue
                if message.startswith(b"PyClientStopAcq"):
                    self.fake.stop()
                udp.sendto(b"Stopped", addr)

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._tcp.accept()
            except (TimeoutError, OSError):
                continue
            conn.settimeout(None)
            t = threading.Thread(target=self._serve_conn, args=(conn,), daemon=True, name="TwinDeapi-conn")
            t.start()

    def _serve_conn(self, conn) -> None:
        fake = self.fake
        fake.socket = conn
        with conn:
            while not self._stop.is_set():
                try:
                    size = struct.unpack("I", _recv_exact(conn, 4))[0]
                    packet = pb.DEPacket()
                    packet.ParseFromString(_recv_exact(conn, size))
                    responses = fake._respond_to_command(packet)
                    for r in responses:
                        if isinstance(r, pb.DEPacket):
                            conn.sendall(struct.pack("I", r.ByteSize()) + r.SerializeToString())
                        else:
                            conn.sendall(r)
                except (ConnectionResetError, ConnectionAbortedError, OSError):
                    return
                except Exception:
                    traceback.print_exc(file=sys.stderr)
                    return


def serve(twin, port: int = 13240, host: str = "127.0.0.1", *, pace: bool = True) -> None:
    """Serve the deapi protocol for an existing twin. Blocks (run it in a thread)."""
    TwinDeapiServer(twin, port=port, host=host, pace=pace).serve_forever()


def main(argv=None) -> int:
    """deapi-compatible launcher: ``python -m de_twin.faces.deapi_server [port]``."""
    p = argparse.ArgumentParser(prog="de_twin.faces.deapi_server", description=main.__doc__)
    p.add_argument("port_pos", nargs="?", type=int, help="port (deapi's positional form)")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--specimen", default="Dense Au on holey C")
    p.add_argument("--camera", default="DE16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--holder", default="none", help="none | sim-heating | sim-biasing | impulse")
    p.add_argument("--time-scale", type=float, default=1.0)
    p.add_argument(
        "--soap-port",
        type=int,
        default=None,
        help="also serve the DE-TEM-Channel SOAP face for the same twin",
    )
    p.add_argument(
        "--mirror-temchannel",
        metavar="HOST[:PORT]",
        default=None,
        help="follow a real/Dummy DE-TEM-Channel instead of simulating the column",
    )
    p.add_argument("--no-pace", action="store_true", help="render frames as fast as possible")
    p.add_argument(
        "--deapi-loop",
        action="store_true",
        help="use deapi's own initialize_server loop (single connection) patched to the twin",
    )
    args = p.parse_args(argv)
    port = args.port or args.port_pos or 13240

    from ..clock import Clock
    from ..twin import DigitalTwin

    clock = Clock(time_scale=args.time_scale)
    column = None
    if args.mirror_temchannel:
        from ..column import MirrorColumn

        h, _, pt = args.mirror_temchannel.partition(":")
        column = MirrorColumn(host=h, port=int(pt or 5002), clock=clock)
    twin = DigitalTwin(
        specimen=args.specimen,
        camera=args.camera,
        column=column,
        holder=args.holder,
        seed=args.seed,
        clock=clock,
    )
    if args.soap_port:
        from .temchannel_soap import TemChannelServer

        TemChannelServer(twin.column, host="0.0.0.0", port=args.soap_port).start()
        sys.stderr.write(f"DE-TEM-Channel SOAP face on port {args.soap_port}\n")
    if args.deapi_loop:
        from deapi.simulated_server import initialize_server

        initialize_server.FakeServer = make_factory(twin, pace=not args.no_pace)
        initialize_server.main(port)  # prints deapi's own "started .... " banner
        return 0
    server = TwinDeapiServer(twin, port=port, host=args.host, pace=not args.no_pace).start()
    sys.stdout.write("started .... \n\n")
    sys.stdout.flush()
    sys.stderr.write(f"Waiting for a Connection to: \n    Host: {args.host}\n    Port: {server.port} \n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
