# Load a dataset

The twin can serve a **recorded dataset instead of its virtual specimen**. Every face then
delivers the recording's frames, picked for wherever the scan puts the beam: the deapi
face, the shared memory that feeds DE-Server (so **DE-MC shows the recording**), and
`twin.snap` in Python. Use it to re-run an analysis pipeline on real data, to test a live
viewer, or to demo without a microscope.

It reads:

* **an Autopilot run folder** (the one with `dataset.json`),
* **a DE-Server movie** (`…_movie.mrc`, with its `…_info.txt` beside it),
* **EDAX pattern files** (`.up1`, `.up2`).

## From the control panel

Open the **Data** tab, click **File…** or **Folder…**, choose the recording and click
**Replay**. If its files do not say how big the scan was, the panel asks for the scan side
(a 256 × 256 scan has side 256). **Back to the specimen** returns to the virtual sample.

## From the command line

```
de-twin serve --deapi --recording D:/data/run_0042
de-twin serve --shm --soap 5002 --recording D:/data/20240223_movie.mrc --recording-side 256
```

The second line feeds DE-Server; see {doc}`demc`.

## From Python

```python
from de_twin import DigitalTwin

twin = DigitalTwin(camera="DE16")
twin.load_recording(r"D:\data\20240223_02783_movie.mrc", side=256)
frame = twin.snap(0.1)
twin.unload_recording()
```

or on a twin that is already serving (`de-twin serve --control`):

```python
from de_twin.control import TwinControl, ControlError

tc = TwinControl()                              # 127.0.0.1:5010
try:
    tc.load_recording("D:/data/movie.mrc")
except ControlError as e:
    if e.side_needed:
        tc.load_recording("D:/data/movie.mrc", side=256)
```

## Things to know

* The recording **replaces the specimen**. The column still matters: moving the scan
  offset or scanning a smaller area reads different recorded points; blanking the beam
  gives zero frames.
* Repeated scans play in order as you acquire, then the last one repeats. See
  {doc}`../user_guide/recordings` for exactly which frame is served when, and how ROIs,
  binning and scan sizes map onto the recording.
* Files are streamed, not loaded: a recording larger than memory replays with flat memory.
