# Test automation

Point your automation at the twin instead of a microscope. The twin answers the same
protocols as the real hardware:

| Your code talks to | The twin serves | Flag | Default port |
|---|---|---|---|
| DE-Server (deapi, DE-MC scripts) | a deapi server | `--deapi` | 13240 |
| the microscope (DE-TEM-Channel: de_microscope, SerialEM, Autopilot, DE-Server) | a SOAP server | `--soap` | 5002 |
| a real DE-Server, for code that needs DE-Server itself | a shared-memory frame source | `--shm` | — |
| the twin itself (switch specimen, load data) | the control face | `--control` | 5010 |

```
pip install "de-twin[deapi]"
de-twin serve --deapi --soap --control --specimen "Ted Pella 607"
```

## A deapi script, unchanged

```python
import deapi

c = deapi.Client()
c.usingMmf = False
c.connect(port=13240)                   # the twin, not DE-Server
c["Frames Per Second"] = 40
c["Frame Count"] = 20
c.start_acquisition(1)
while c.acquiring:
    pass
image = c.get_result("sumtotal")[0]
```

## Moving the microscope from the script

Stage, magnification and focus belong to the microscope, so scripts drive them through
[de_microscope](drive.md), the same way they would on a real column:

```python
from de_twin.microscope import connect

scope = connect("127.0.0.1:5002")       # the twin's SOAP face (needs de_microscope)
scope.move_stage(10.0, -5.0)            # µm; waits until the stage arrives
scope.set("Magnification", 50000)
```

## Automated tests (pytest)

`de_twin.testing.served_twin` starts a twin with every face on **free ports** and stops it
afterwards, so tests can run in parallel and in CI:

```python
# conftest.py
import pytest
from de_twin.testing import served_twin

@pytest.fixture
def twin_server():
    with served_twin("Dense Au on holey C", camera="DESim", deapi=True, soap=True,
                     specimen_seed=1, seed=1) as t:
        yield t
```

```python
# test_my_autofocus.py
import deapi

def test_autofocus_converges(twin_server):
    client = deapi.Client(); client.usingMmf = False
    client.connect(port=twin_server.deapi_port)
    scope = twin_server.microscope()               # de_microscope's column interface
    scope.set("Defocus", -3.0)
    my_autofocus(client, scope)
    assert abs(twin_server.twin.column.get("Defocus")) < 0.2
```

What makes these tests reliable:

* **Reproducible specimen**: `specimen_seed=` fixes every particle's position; the same
  seed gives the same pixels on every machine.
* **Reproducible noise**: `seed=` fixes the detector noise.
* **Ground truth**: the test can read the twin directly (`twin_server.twin.column.get(...)`,
  `twin.specimen.features()`) to check what the automation claims.
* **Time**: `served_twin` runs the clock 20× real time so stage moves finish quickly. For
  in-process tests (no servers), `DigitalTwin(..., clock=ManualClock())` makes time advance
  only as frames are taken: fully deterministic and instant.
* **Switching samples mid-test**: `twin_server.control().set_specimen("607")`, or load a
  recording to test against real data ({doc}`datasets`).

## In-process, no servers

For the fastest tests, call the twin directly; the column has the de_microscope interface
through {func}`de_twin.microscope.connect`:

```python
from de_twin import DigitalTwin, ManualClock
from de_twin.microscope import connect

twin = DigitalTwin("Dense Au on holey C", camera="DESim", clock=ManualClock())
scope = connect(twin)
scope.move_stage(5.0, 5.0)
img = twin.snap(0.5)
```
