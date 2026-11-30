# The control panel

One panel to **change the sample**, **design one**, **load a dataset** and **drive the
microscope**. It is a single web component (`de_twin/widget/twin_panel.js`) that runs in
three places:

| Where | How |
|---|---|
| Your browser, standalone | `de-twin gui` (starts a twin), or `de-twin gui --connect host:5010` |
| Next to DE-MC / any served twin | `de-twin serve … --control --gui` |
| Jupyter | `TwinPanel(twin)` (`pip install "de-twin[gui]"`) |
| Ground Crew, Autopilot (de-shell apps) | the app mounts it; see below |

## Tabs

**Sample**
: The catalogue (presets, Ted Pella calibration standards, test patterns) with search;
  click one to load it. The design side edits holder, preparation, film, seed and every
  relevant option; **Build specimen** applies it, live options apply as you move them.
  **Save as file** writes a specimen file ({doc}`design_specimen`). The overview shows the
  whole holder.

**Data**
: Replay a dataset ({doc}`datasets`): a file browser for run folders, `.mrc` movies and
  `.up1/.up2` files. **Snap** shows what the camera sees now.

**Microscope**
: The stage map and the clickable column from de_microscope, plus plain fields for stage,
  tilt, magnification, defocus and spot size, and a list of features to go to
  ({doc}`drive`).

## Standalone

```
de-twin gui --specimen "Ted Pella 607"                 # a twin with SOAP off; panel only
de-twin gui --specimen 607 --soap --deapi              # ... and serve it too
de-twin serve --shm --soap 5002 --control --gui        # behind DE-MC, with the panel
de-twin gui --connect 192.168.1.20:5010                # a twin on another machine
```

The control face binds `127.0.0.1` by default. It can list folders and load files on the
machine it runs on, so use `--control-host 0.0.0.0` only on a trusted network.

## Jupyter

```python
from de_twin import DigitalTwin
from de_twin.widget import TwinPanel

twin = DigitalTwin("Dense Au on holey C", camera="DESim")
TwinPanel(twin)                         # or TwinPanel(twin, microscope="10.0.0.5:5002")
```

## Inside Ground Crew / Autopilot (de-shell apps)

The panel talks to the twin through a *transport*. In an Electron app the renderer
mounts it with an RPC transport over the app's own channel, and the Python sidecar
answers with the same router the HTTP face uses:

```python
# sidecar, at import
from de_twin.shell_actions import register
register()          # staged actions twin_open / twin_call / twin_close
```

```ts
// renderer
import { createTwinPanel, rpcTransport } from '<python -m de_twin.widget>/twin_panel.js'

const t = rpcTransport((msg) => shell.action('twin_call', msg))
shell.on('twin_reply', (m) => t.receive(m.reply))
createTwinPanel(el, { transport: t, vendorBase: '<de_microscope widget dir>/' })
```

`twin_open` with `{"url": "host:5010"}` points the panel at a twin served elsewhere;
without a url it uses the session's own `session.twin`. Types are in `twin_panel.d.ts`.

## The control API

The panel is a page over plain HTTP/JSON routes, which scripts can use too, directly or
through {class}`de_twin.control.TwinControl`:

| Route | Does |
|---|---|
| `GET /api/state` | what is served now (specimen or recording, stage, camera) |
| `GET /api/catalogue` | every specimen, preparation, holder, film, material and option schema |
| `POST /api/specimen` | `{"name": …}` or `{"config": {…}}`, optional `seed`, `start` |
| `PATCH /api/specimen` | `{"options": {…}}`: live option change |
| `POST /api/specimen/save` | `{"path": "x.yaml"}` |
| `POST /api/recording`, `DELETE /api/recording` | replay a dataset / stop |
| `GET /api/overview.png` | the holder in stage coordinates (extent in `X-Stage-Extent`) |
| `GET /api/features` | features in stage coordinates |
| `GET/POST /api/column`, `POST /api/stage` | the microscope, through de_microscope's column interface |
| `GET /api/snap.png` | a camera image now |

```python
from de_twin.control import TwinControl

tc = TwinControl("127.0.0.1:5010")
tc.set_specimen("Ted Pella 607")
tc.go_to(0)                              # the first feature
png = tc.snap_png(0.1)
```
