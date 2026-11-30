# Drive around a fake sample

Move the stage, change magnification, focus and tilt, and watch the image follow, as on a
real microscope.

## With the control panel

```
de-twin gui --specimen "Ted Pella 607"
```

opens the panel in your browser. On the **Microscope** tab:

* the **stage map** shows the whole grid (the twin's real holder geometry) with the
  specimen's features (grid squares, particle clusters, lamellae) as points. Click a point
  and **Go**, or double-click anywhere to add your own;
* the **column** is de_microscope's clickable column: click a lens or the stage for its
  controls;
* the plain **Values** fields set stage, tilt, magnification, defocus and spot size
  directly.

The stage map and the clickable column come from
[de_microscope](https://github.com/CSSFrancis/de_microscope); install it next to de-twin.
Without it, the panel shows the plain fields only.

## From Python

Driving a microscope is de_microscope's job, and the twin speaks the same
DE-TEM-Channel API as a real column. {func}`de_twin.microscope.connect` gives you
de_microscope's column interface on any twin:

```python
from de_twin import DigitalTwin
from de_twin.microscope import connect

twin = DigitalTwin("Dense Au on holey C", camera="DE16")
scope = connect(twin)                    # in-process; or connect("127.0.0.1:5002")
scope.move_stage(25.0, -10.0)            # µm, waits for the stage
scope.tilt_to(20.0)                      # degrees
scope.set("Magnification", 80_000)
scope.set("Defocus", -1.0)
image = twin.snap(0.5)
```

The same code drives a real microscope: replace the twin with the microscope PC's address.

Without de_microscope you can use the twin's own column (`twin.column.move_stage(x=…,
y=…)`, `twin.column.set("Magnification", …)`); it has the same property names.

## Finding things to look at

```python
for f in twin.specimen.features()[:5]:   # biggest particle clusters, lamellae, ...
    print(f.label, f.center_um)
```

**Stage coordinates are the specimen's, negated**: to put the feature at
`(x, y)` on the optical axis, move the stage to `(-x, -y)`. The control face's `/api/features`
and `TwinControl.features()` already give stage coordinates, and `TwinControl.go_to(i)` moves
there.

When a twin starts or changes specimen, it moves the stage to somewhere worth looking at
(the nearest intact grid square, the biggest particle cluster), sets a dose the camera
can take and, for proteins in ice, a defocus that shows contrast.

## With DE-MC

DE-MC reads the stage, magnification and focus from the microscope over DE-TEM-Channel,
so when DE-MC runs on the twin's frames ({doc}`demc`) its metadata follows every move you
make from the panel or from de_microscope.
