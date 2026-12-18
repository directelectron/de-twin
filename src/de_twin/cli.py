"""Command line: ``de-twin serve | snap | list | specimen | gui``.

``de-twin serve`` hosts one twin and any combination of faces::

    # Everything a laptop needs: SOAP microscope + deapi fake server
    de-twin serve --soap 5002 --deapi 13240

    # Feed a real DE-Server (test pattern "External Frame Source (Shared Memory)")
    # and let DE-Server poll the twin's column as its TEM-Channel
    de-twin serve --shm --soap 5002 --camera DE16

    # ... as a live view (Ground Crew): fast previews while the stage or mag changes
    de-twin serve --shm --soap 5002 --camera DE16 --interactive

    # Follow a real / Dummy DE-TEM-Channel instead of simulating the column,
    # and a real DENS Impulse holder
    de-twin serve --shm --mirror-temchannel 192.168.0.10 --holder impulse

    # A probe-corrected column (CEOS-like corrector on the SOAP face)
    de-twin serve --soap 5002 --deapi 13240 --corrector probe

    # Behind DE-MC, with the control panel: change sample / load data / drive the stage
    de-twin serve --shm --soap 5002 --control --gui

    # Your own specimen: start from a template, preview it, serve it
    de-twin specimen new my.yaml --from "Dense Au on holey C"
    de-twin specimen preview my.yaml
    de-twin serve --deapi --specimen my.yaml

    # Just the control panel, on its own twin
    de-twin gui --specimen "Ted Pella 607"
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading


def _build_twin(args):
    from .clock import Clock
    from .twin import DigitalTwin

    clock = Clock(time_scale=args.time_scale)
    column = None
    if args.mirror_temchannel:
        from .column import MirrorColumn

        host, _, port = args.mirror_temchannel.partition(":")
        column = MirrorColumn(host=host, port=int(port or 5002), clock=clock)
        if args.corrector != "none":
            print(
                "--corrector ignored: the column mirrors a real DE-TEM-Channel (its corrector "
                "is read over SOAP)",
                file=sys.stderr,
            )
    elif args.corrector != "none":
        from .column import Column

        column = Column(
            clock=clock,
            corrector=args.corrector,
            seed=args.seed,
            corrector_options={"tuned": not args.corrector_cold},
        )
    render_config = None
    if getattr(args, "interactive", False):
        from .render import RenderConfig

        render_config = RenderConfig(interactive=True, prefetch=True)
    return DigitalTwin(
        specimen=_specimen_arg(args),
        specimen_seed=getattr(args, "specimen_seed", None),
        camera=args.camera,
        column=column,
        holder=args.holder,
        seed=args.seed,
        clock=clock,
        render_config=render_config,
    )


def _parse_value(text: str):
    """A command-line option value: JSON (numbers, true/false, null, lists), else a string."""
    import json

    try:
        return json.loads(text)
    except ValueError:
        return text


def _specimen_arg(args):
    """The --specimen name or file, with any --specimen-option overrides applied."""
    pairs = getattr(args, "specimen_option", None) or []
    if not pairs:
        return args.specimen
    from .specimen import from_name

    config = from_name(args.specimen)
    changes = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--specimen-option wants NAME=VALUE, got {pair!r}")
        changes[key.strip()] = _parse_value(value.strip())
    return config.with_options(**changes)


def _add_twin_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--specimen",
        default="Dense Au on holey C",
        help="a preset, calibration standard (e.g. 607) or pattern name (`de-twin list`), "
        "or a specimen file (.yaml/.yml/.json; `de-twin specimen new`)",
    )
    p.add_argument(
        "--specimen-option",
        action="append",
        metavar="NAME=VALUE",
        help="override one specimen option (repeatable; `de-twin specimen options`)",
    )
    p.add_argument(
        "--specimen-seed",
        type=int,
        default=None,
        help="the specimen's seed: where every particle, grain and hole is (default: the preset's)",
    )
    p.add_argument("--camera", default="DE16", help="camera model (see `de-twin list`)")
    p.add_argument(
        "--seed",
        type=int,
        default=0,
        help="the instrument's seed: detector noise and column, not the specimen",
    )
    p.add_argument("--holder", default="none", help="none | sim-heating | impulse")
    p.add_argument("--time-scale", type=float, default=1.0, help="simulated seconds per wall second")
    p.add_argument(
        "--mirror-temchannel",
        metavar="HOST[:PORT]",
        help="follow a real/Dummy DE-TEM-Channel instead of simulating the column",
    )
    p.add_argument(
        "--corrector",
        default="none",
        choices=("none", "probe", "image", "both"),
        help="fit a CEOS-like aberration corrector to the simulated column",
    )
    p.add_argument(
        "--corrector-cold",
        action="store_true",
        help="start the corrector out of tune (cold start) instead of tuned",
    )


def cmd_serve(args) -> int:
    twin = _build_twin(args)
    if args.recording:
        replay = twin.load_recording(args.recording, side=args.recording_side)
        described = replay.recording.describe()
        print(
            f"replaying {described['name']}: {described['field'][0]}x{described['field'][1]} points, "
            f"{described['scans']} scans, frames {described['frame_shape']}"
        )
    stoppers = []
    if args.soap:
        if args.mirror_temchannel:
            print("--soap ignored: the column mirrors a real DE-TEM-Channel", file=sys.stderr)
        else:
            from .faces.temchannel_soap import TemChannelServer

            server = TemChannelServer(twin.column, host=args.host, port=args.soap).start()
            stoppers.append(server.stop)
            corr = getattr(twin.column, "corrector", None)
            extra = f" (corrector: {corr.kind}, serving {corr.served_side})" if corr else ""
            print(f"TEM-Channel SOAP face on {args.host}:{args.soap}{extra}")
    if args.shm is not None:
        from .faces.shm_face import ShmFace

        face = ShmFace(twin, name=args.shm, reuse=args.reuse, threads=args.threads).start()
        stoppers.append(face.stop)
        print(f"shared-memory frame source '{args.shm}' ({twin.detector.model.name})")
    if args.deapi:
        from .faces import deapi_server

        t = threading.Thread(target=deapi_server.serve, args=(twin, args.deapi), daemon=True)
        t.start()
        print(f"deapi fake server on 127.0.0.1:{args.deapi}")
    if args.control is not None or args.gui:
        control = _start_control(twin, args)
        stoppers.append(control.stop)
    if not stoppers and not args.deapi:
        print("nothing to serve: pass --soap, --shm, --deapi and/or --control", file=sys.stderr)
        return 2
    print("started .... ", flush=True)

    done = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: done.set())
    try:
        signal.signal(signal.SIGTERM, lambda *_: done.set())
    except (ValueError, AttributeError):  # pragma: no cover
        pass
    while not done.wait(0.5):
        pass
    for stop in reversed(stoppers):
        stop()
    twin.close()
    return 0


def cmd_snap(args) -> int:
    import numpy as np

    twin = _build_twin(args)
    if args.magnification:
        twin.column.set("Magnification", args.magnification)
    if args.defocus is not None:
        twin.column.set("Defocus", args.defocus)
    if args.stage:
        values = [float(v) for v in args.stage.split(",")]
        if not 2 <= len(values) <= 5:
            raise SystemExit("--stage wants x,y[,z[,alpha[,beta]]] (µm, degrees)")
        twin.column.set_stage(**dict(zip(("x", "y", "z", "alpha", "beta"), values)))
        twin.column.wait_idle() if hasattr(twin.column, "wait_idle") else None
    frame = twin.snap(args.exposure)
    if args.out.endswith(".npy"):
        np.save(args.out, frame)
    elif args.out.lower().endswith(".png"):
        from .faces.control import png_bytes

        with open(args.out, "wb") as f:
            f.write(png_bytes(frame))
    else:
        try:
            import tifffile

            tifffile.imwrite(args.out, frame)
        except ImportError:
            np.save(args.out + ".npy", frame)
            args.out += ".npy"
    print(f"{args.out}: {frame.shape} {frame.dtype} mean={frame.mean():.1f}")
    return 0


def _catalogue() -> dict:
    from .detector import CAMERAS
    from .specimen import CALIBRATION_STANDARDS, FILMS, HOLDERS, PATTERNS, PRESETS, preparations
    from .specimen.bulk import BULK_PRESETS
    from .specimen.standards import PRODUCTS

    return {
        "cameras": {
            n: {"sensor": [m.sensor_shape[1], m.sensor_shape[0]], "bit_depth": m.bit_depth}
            for n, m in CAMERAS.items()
        },
        "presets": list(PRESETS),
        "calibration_standards": {
            n: PRODUCTS[str(c.options["standard"])].use for n, c in CALIBRATION_STANDARDS.items()
        },
        "patterns": list(PATTERNS),
        "bulk": list(BULK_PRESETS),
        "holders": list(HOLDERS),
        "films": list(FILMS),
        "preparations": {
            n: {"doc": k.doc, "builtin": k.builtin, "module": k.module} for n, k in preparations().items()
        },
    }


def cmd_list(args) -> int:
    cat = _catalogue()
    if args.json:
        import json

        print(json.dumps(cat, indent=2))
        return 0
    print("Cameras:")
    for name, m in cat["cameras"].items():
        print(f"  {name:14s} {m['sensor'][0]}x{m['sensor'][1]}  {m['bit_depth']}-bit")
    print("Specimen presets:")
    for name in cat["presets"]:
        print(f"  {name}")
    print("Calibration standards (or just the product number, e.g. --specimen 607):")
    for name in cat["calibration_standards"]:
        print(f"  {name}")
    print("Specimen patterns:")
    for name in cat["patterns"]:
        print(f"  {name}")
    if cat["bulk"]:
        print("Bulk specimens (EBSD):")
        for name in cat["bulk"]:
            print(f"  {name}")
    print("Preparations (for specimen files; `de-twin specimen new`):")
    for name, p in cat["preparations"].items():
        origin = "" if p["builtin"] else f"  [plugin: {p['module']}]"
        print(f"  {name:22s} {p['doc']}{origin}")
    print(f"Holders: {', '.join(cat['holders'])}")
    print(f"Films:   {', '.join(cat['films'])}")
    return 0


def cmd_specimen_new(args) -> int:
    from pathlib import Path

    from .specimen.io import template

    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"{out} exists (use --force to overwrite)", file=sys.stderr)
        return 1
    if out.suffix.lower() == ".json":
        from .specimen import SpecimenConfig, from_name

        cfg = from_name(args.base) if args.base else SpecimenConfig(name=out.stem)
        if args.preparation:
            cfg.preparation = args.preparation
        if args.holder:
            cfg.holder = args.holder
        cfg.to_file(out)
    else:
        out.write_text(template(args.base, args.preparation, args.holder), encoding="utf-8")
    print(f"wrote {out}: edit it, then `de-twin specimen preview {out}` or `de-twin serve --specimen {out}`")
    return 0


def cmd_specimen_options(args) -> int:
    from .specimen import SpecimenOptions
    from .specimen.io import relevant_options

    described = SpecimenOptions.describe()
    names = relevant_options(args.preparation, args.holder) if args.preparation else list(described)
    if args.json:
        import json

        from .faces.control import _jsonable

        print(json.dumps(_jsonable({n: described[n] for n in names}), indent=2))
        return 0
    group = None
    for n in names:
        spec = described[n]
        if spec.get("group") != group:
            group = spec.get("group")
            print(f"\n[{group}]")
        rng = ""
        if spec.get("choices"):
            rng = " {" + ", ".join(map(str, spec["choices"])) + "}"
        elif spec.get("lo") is not None:
            rng = f" [{spec['lo']}, {spec['hi']}]"
        live = "" if spec.get("regenerates", True) else " (changes live)"
        print(f"  {n} = {spec['default']!r}{rng}{live}")
        if spec.get("doc"):
            print(f"      {spec['doc']}")
    return 0


def cmd_specimen_preview(args) -> int:
    import numpy as np

    from .faces.control import png_bytes
    from .specimen import Specimen, from_name

    cfg = from_name(args.specimen, seed=args.specimen_seed)
    sp = Specimen(cfg)
    stem = (cfg.name or str(args.specimen)).replace("/", "_").replace("\\", "_").replace(" ", "_")
    out = args.out or stem + ".png"
    img = np.asarray(sp.overview((args.size, args.size)), np.float64)
    with open(out, "wb") as f:
        f.write(png_bytes(img, lo=0.0, hi=float(np.percentile(img, 99.5)) or 1.0))
    x0, y0, x1, y1 = sp.bounds_um()
    hx, hy = sp.home_um()
    print(
        f"{out}: {cfg.name or args.specimen} ({cfg.holder} / {cfg.preparation} / {cfg.resolved_film()}), "
        f"{x1 - x0:.0f} x {y1 - y0:.0f} um, the twin starts at specimen ({hx:.1f}, {hy:.1f}) um"
    )
    if args.snap:
        from .clock import ManualClock
        from .twin import DigitalTwin

        twin = DigitalTwin(cfg, camera=args.camera, clock=ManualClock())
        if args.magnification:
            twin.column.set("Magnification", args.magnification)
        frame = twin.snap(args.exposure)
        snap_out = out.rsplit(".", 1)[0] + "_snap.png"
        with open(snap_out, "wb") as f:
            f.write(png_bytes(frame))
        print(f"{snap_out}: {frame.shape[1]}x{frame.shape[0]} at {twin.column.get('Magnification'):.0f}x")
        twin.close()
    return 0


def _start_control(twin, args):
    from .faces.control import ControlServer

    host = args.control_host
    port = args.control if args.control is not None else 5010
    server = ControlServer(twin, host=host, port=port, microscope=args.microscope).start()
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(
            f"warning: the control face on {host} can list folders and load files on this machine; "
            "keep it on a trusted network",
            file=sys.stderr,
        )
    print(f"control face on {server.url}  (panel: {server.url}/ui/)")
    if args.gui:
        import webbrowser

        webbrowser.open(server.url + "/ui/")
    return server


def cmd_gui(args) -> int:
    if args.connect:
        import webbrowser

        url = args.connect if "://" in args.connect else f"http://{args.connect}"
        if url.count(":") < 2:
            url += ":5010"
        print(f"opening {url}/ui/")
        webbrowser.open(url.rstrip("/") + "/ui/")
        return 0
    if args.control is None:
        args.control = 5010
    return cmd_serve(args)


def _add_control_args(p: argparse.ArgumentParser, gui_flag: bool = True) -> None:
    p.add_argument(
        "--control",
        type=int,
        nargs="?",
        const=5010,
        default=None,
        metavar="PORT",
        help="serve the control face (HTTP/JSON, and the control panel at /ui/; default port "
        "5010): change the specimen, load a dataset, drive the column while the twin runs",
    )
    p.add_argument("--control-host", default="127.0.0.1", help="bind address of the control face")
    p.add_argument(
        "--microscope",
        metavar="HOST[:PORT]",
        help="the control face drives this DE-TEM-Channel (through de_microscope) instead of the twin's column",
    )
    if gui_flag:
        p.add_argument(
            "--gui", action="store_true", help="open the control panel in a browser (implies --control)"
        )
    else:
        p.set_defaults(gui=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="de-twin", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="host the twin and its faces")
    _add_twin_args(p)
    p.add_argument("--host", default="0.0.0.0", help="bind address for the SOAP face")
    p.add_argument(
        "--soap",
        type=int,
        nargs="?",
        const=5002,
        default=None,
        help="serve the DE-TEM-Channel SOAP API (default port 5002)",
    )
    p.add_argument(
        "--deapi",
        type=int,
        nargs="?",
        const=13240,
        default=None,
        help="serve a deapi-compatible fake DE-Server (default port 13240)",
    )
    p.add_argument(
        "--shm",
        nargs="?",
        const="DE_ExternalFrames",
        default=None,
        metavar="NAME",
        help="publish frames into the shared-memory ring for DE-Server",
    )
    p.add_argument(
        "--reuse",
        type=int,
        default=1,
        metavar="N",
        help="shared memory: publish each rendered frame up to N times, so the stream "
        "keeps up with fast frame rates (a real camera's GB/s); 1 = every frame unique",
    )
    p.add_argument(
        "--threads",
        type=int,
        default=None,
        metavar="N",
        help="shared memory: cores the detector physics may use (leave the rest for DE-Server's processing)",
    )
    p.add_argument(
        "--recording",
        metavar="PATH",
        help="replay a recorded dataset in place of the specimen: an Autopilot run folder, a "
        "DE-Server .mrc movie (its _info.txt beside it) or a .up1/.up2 file",
    )
    p.add_argument(
        "--recording-side",
        type=int,
        metavar="N",
        help="the recording's square scan side, where its files do not say it",
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help="live view: while the stage or magnification keeps changing, show a fast "
        "low-resolution render and the full one once the view settles "
        "(RenderConfig.interactive)",
    )
    _add_control_args(p)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("snap", help="render one frame to a file")
    _add_twin_args(p)
    p.add_argument("--exposure", type=float, default=1.0)
    p.add_argument("--magnification", type=float)
    p.add_argument("--defocus", type=float, help="um")
    p.add_argument("--stage", help="x,y[,z[,alpha[,beta]]] in um and degrees")
    p.add_argument("--out", default="snap.npy", help=".npy, .png or .tif")
    p.set_defaults(func=cmd_snap)

    p = sub.add_parser("list", help="list cameras, specimens, calibration standards and preparations")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("specimen", help="design your own specimen: new | options | preview")
    ssub = p.add_subparsers(dest="specimen_cmd", required=True)
    q = ssub.add_parser("new", help="write a commented specimen file to start from")
    q.add_argument("out", help="the file to write (.yaml, .yml or .json)")
    q.add_argument("--from", dest="base", help="start from this preset, standard or pattern")
    q.add_argument("--preparation", help="preparation (see `de-twin list`)")
    q.add_argument("--holder", help="holder (see `de-twin list`)")
    q.add_argument("--force", action="store_true", help="overwrite an existing file")
    q.set_defaults(func=cmd_specimen_new)
    q = ssub.add_parser("options", help="every specimen option: default, range, meaning")
    q.add_argument("--preparation", help="only the options this preparation reads")
    q.add_argument("--holder", default="mesh_grid")
    q.add_argument("--json", action="store_true")
    q.set_defaults(func=cmd_specimen_options)
    q = ssub.add_parser("preview", help="render a specimen's overview (and optionally a camera frame) to PNG")
    q.add_argument("specimen", help="a name or a specimen file")
    q.add_argument("-o", "--out", help="PNG to write (default: <name>.png)")
    q.add_argument("--size", type=int, default=1024)
    q.add_argument("--specimen-seed", type=int, default=None)
    q.add_argument("--snap", action="store_true", help="also render one camera frame where the twin starts")
    q.add_argument("--camera", default="DESim")
    q.add_argument("--magnification", type=float)
    q.add_argument("--exposure", type=float, default=0.2)
    q.set_defaults(func=cmd_specimen_preview)

    p = sub.add_parser("gui", help="open the control panel (on its own twin, or --connect to a running one)")
    _add_twin_args(p)
    p.add_argument(
        "--connect", metavar="HOST[:PORT]", help="open the panel of a running `de-twin serve --control`"
    )
    p.add_argument("--host", default="0.0.0.0", help="bind address for the SOAP face")
    p.add_argument(
        "--soap", type=int, nargs="?", const=5002, default=None, help="also serve DE-TEM-Channel SOAP"
    )
    p.add_argument("--deapi", type=int, nargs="?", const=13240, default=None, help="also serve deapi")
    p.add_argument(
        "--shm",
        nargs="?",
        const="DE_ExternalFrames",
        default=None,
        metavar="NAME",
        help="also feed DE-Server (DE-MC) through shared memory",
    )
    p.add_argument("--recording", metavar="PATH", help="start by replaying this dataset")
    p.add_argument("--recording-side", type=int, metavar="N")
    p.set_defaults(func=cmd_gui, reuse=1, threads=None, interactive=False)
    _add_control_args(p, gui_flag=False)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
