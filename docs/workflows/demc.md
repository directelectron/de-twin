# Running behind DE-MC

DE-MC (DE-Server and its GUI) can run on the twin's frames, so the whole DE software
stack works without a camera or a microscope: live view, references, counting, 4D-STEM
scans, saving, deapi scripts against the real DE-Server. Everything on the other pages
works here too: change the sample, replay a dataset, drive the stage, all from the
control panel while DE-MC acquires.

```text
 de-twin serve --shm --soap 5002 --control --gui
 ┌───────────────────────────────┐
 │ shared-memory face  ──frames──┼──▶ DE-Server ──▶ DE-MC GUI, deapi scripts
 │                     ◀─scan────┼───   │
 │ SOAP face (DE-TEM-Channel) ───┼──────┘ stage, mag, focus (DE-Server polls)
 │        ▲                      │
 │ control face + panel ◀────────┼──── you: change sample, load data
 └────────┼──────────────────────┘
          └── de_microscope: drive the stage and column
```

## What you need

* DE-Server built from the `sandbox/submit-frames-desim` branch (it has the external frame
  source the twin feeds, and `configurations/server_twin.xml`). Trunk does not yet.
* `pip install de-twin` on the same PC; de_microscope next to it for the stage map and
  scripted stage moves.

## Steps

1. **Configure DE-Server.** Copy `configurations/server_twin.xml` over `server.xml` (keep
   yours). It is the DESim configuration with three changes:

   | Property | Value | Why |
   |---|---|---|
   | `Test Pattern` | `External Frame Source (Shared Memory)` | frames come from the twin |
   | `Instrument Client Address` | `127.0.0.1` | DE-Server reads the microscope (stage, mag, focus) from the twin |
   | `GrabberType` | `Software` | no frame grabber |

   `Instrument Client Address` accepts `host:port` on this branch, for a twin serving SOAP
   on a port other than 5002.

2. **Start the twin first** (it must be serving when DE-Server polls):

   ```
   de-twin serve --shm --soap 5002 --control --gui --camera DESim --specimen "Ted Pella 607"
   ```

   `--shm` feeds frames, `--soap` is the microscope, `--control --gui` opens the panel.

3. **Start DE_MC.exe** and acquire. The image is the twin's specimen; the metadata (stage,
   magnification, defocus) is the twin's column.

## Then

| To… | Do |
|---|---|
| change the sample | panel → **Sample**, or `TwinControl().set_specimen("my.yaml")` |
| replay a recorded dataset | panel → **Data**, or start with `--recording D:/data/run` |
| move the stage, change mag/focus | panel → **Microscope**, or de_microscope on `127.0.0.1:5002` |
| script acquisitions | deapi against DE-Server (`127.0.0.1:13240`), as on a real system |

DE-MC itself reads the microscope; it does not move it. Stage and column control stay
with de_microscope (and the panel, which uses it), exactly as on a real instrument.

## How it fits together

* **Frames.** DE-Server creates the shared memory `DE_ExternalFrames`, writes each
  acquisition's request (frame size after hardware ROI and binning, frame time, frame
  count, exposure mode, scan size) and copies the frames the twin renders for it into its
  grab buffer. See {doc}`../user_guide/deserver` for the protocol.
* **Scans.** Where DE-Server publishes its coil voltages in `DE_ScanOutput`, each frame of
  a 4D-STEM scan is rendered (or read from a recording) at the point the beam is on;
  otherwise the twin follows the scan from the request's scan size and the frame index.
* **Metadata.** DE-Server polls the twin's SOAP face once a second, as it polls
  DE-TEM-Channel on a real column.
* **Beam blanking.** The frame request carries no blanker state. The twin follows the
  column's own `BeamBlank`, so blank from the panel or de_microscope.

## Troubleshooting

**DE-MC shows a blank image and DE-Server logs "external frame source: no frame".**
: The twin is not running with `--shm`, or started after DE-Server created the memory with
  a different name. Start the twin first, with the default name `DE_ExternalFrames`.

**The metadata stays at its defaults.**
: DE-Server cannot reach the SOAP face: check `Instrument Client Address`, that the twin
  was started with `--soap 5002`, and that the address answers ping (DE-Server pings
  before it connects).

**Frames look saturated or empty after changing magnification.**
: The twin keeps the dose the camera can take as you zoom with the condenser, as an
  operator would. If you changed `Intensity` by hand, reload the specimen from the panel
  to reset the beam.
