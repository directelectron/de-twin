# What do you want to do?

Four things people use the twin for, each a page below. Every one works on its own (a
laptop, nothing else running) and with DE-MC in front of it ({doc}`demc`).

| I want to… | Quickest start | Page |
|---|---|---|
| **Load a dataset** and replay it as if the camera were recording it | `de-twin serve --deapi --recording D:/data/run_0042` | {doc}`datasets` |
| **Test automation** (a deapi script, Autopilot, SerialEM) without a microscope | `de-twin serve --deapi --soap` | {doc}`automation` |
| **Drive around a fake sample**: stage, magnification, focus | `de-twin gui --specimen "Ted Pella 607"` | {doc}`drive` |
| **Design my own sample**, from a preset, a file or an image | `de-twin specimen new my.yaml --from 607` | {doc}`design_specimen` |

All four can be done from the **control panel** ({doc}`gui`), from the command line or
from Python. The panel is the same page standalone, in Jupyter and inside Ground Crew or
Autopilot.

```{toctree}
:maxdepth: 1

datasets
automation
drive
design_specimen
gui
demc
```

## Words used on these pages

**Specimen** (or sample)
: What is on the grid. Chosen by name (a *preset* such as `Dense Au on holey C`, a Ted
  Pella *calibration standard* such as `607`, a *test pattern*) or by a *specimen file*
  (`.yaml`). `de-twin list` prints every name.

**Faces**
: The ways software reaches the twin: the **deapi** face (a stand-in for DE-Server), the
  **SOAP** face (a stand-in for DE-TEM-Channel, the microscope), the **shared-memory** face
  (feeds a real DE-Server, so DE-MC shows the twin's frames), and the **control** face (the
  panel and `TwinControl`: change specimen, load data).

**Two seeds**
: `--specimen-seed` decides where every particle, hole and grain is. `--seed` decides the
  instrument's randomness: detector noise and the column's small errors. Changing one
  never moves the other.
