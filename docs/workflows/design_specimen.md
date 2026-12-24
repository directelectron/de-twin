# Design your own sample

Three levels, from no code to a plugin:

1. **Tweak a preset** in the control panel or with `--specimen-option`.
2. **Write a specimen file** (YAML): holder, preparation, film and options. A **thickness
   map** preparation turns any image into a specimen.
3. **Write a plugin** that registers a new kind of preparation, in a few lines of Python.

## 1. Tweak a preset

In the panel's **Sample** tab, pick a specimen, move the sliders, and click **Save as
file** to keep the result. Options that do not change the world (descan, drift, the
crystallisation model) apply live; the rest rebuild the specimen.

From the command line:

```
de-twin serve --deapi --specimen "Dense Au on holey C" \
    --specimen-option particle_density_per_um2=60 \
    --specimen-option particle_median_diameter_nm=10 \
    --specimen-seed 7
```

`de-twin specimen options` lists every option with its default, range and meaning;
`--preparation proteins` shows only the ones a preparation reads.

## 2. A specimen file

Start from a template; it lists every relevant option, commented out with its default:

```
de-twin specimen new my_sample.yaml --from "Dense Au on holey C"
```

```yaml
version: 1
name: Small gold on lacey carbon
seed: 7
holder: mesh_grid            # mesh_grid | waffle_grid | fib_liftout | insitu_heating_chip
preparation: nanoparticles   # `de-twin list` shows every registered preparation
film: lacey                  # holey | holey_ice | lacey | continuous | none | vitreous_ice | auto
options:
  particle_density_per_um2: 40
  particle_median_diameter_nm: 12
  clustered_fraction: 0.6
```

Check it, then use it anywhere a specimen name goes:

```
de-twin specimen preview my_sample.yaml --snap        # my_sample.png (+ a camera frame)
de-twin serve --shm --soap 5002 --specimen my_sample.yaml
```

```python
twin = DigitalTwin("my_sample.yaml")
twin.set_specimen("other.yaml", seed=3)
```

A file can also start from a preset (`base: Apoferritin in ice`) and override only what
differs. Relative paths in the file resolve against the file's folder, so a folder with a
specimen file and its images can be shared as a whole.

| Key | Meaning |
|---|---|
| `name` | shown in the panel and the logs |
| `seed` | where every particle, hole and grain is |
| `holder`, `preparation`, `film` | what the specimen is |
| `base` | a preset, standard or pattern to start from |
| `options` | any specimen option (`de-twin specimen options`) |
| `plugins` | modules or `.py` files that register preparations (see below) |
| `materials` | extra crystalline materials: `- {cif: my_phase.cif, name: My phase}` |

### A cryo-EM grid: `holey_ice`

The `holey_ice` film is holey R2/2 carbon with vitreous ice in its holes, as a plunge-frozen
grid comes out. Each grid square has its own mean ice thickness (log-normal about
`ice_thickness_nm`, with a gradient across the grid, a few squares nearly dry and a few far
too thick), and the ice varies smoothly within a square and from hole to hole. Squares
whose film broke stay empty: they are the vacuum reference. With the `proteins`
preparation, the ice holds apoferritin (a hollow octahedral shell, 12 nm across) at random
positions and orientations, drawn once a particle spans a few pixels. The preset
`Apoferritin on holey carbon` is this grid.

The ground truth comes from the specimen:

```python
s = Specimen(from_name("Apoferritin on holey carbon", seed=3))
s.square_ice_thickness_nm()  # each square's mean ice, by area index (0: no film)
s.holes(xmin, ymin, xmax, ymax)  # IceHole: centre, radius, square, ice at its centre
s.ice_thickness_nm(x_um, y_um)  # the ice anywhere (0 on carbon and bars)
s.particles(xmin, ymin, xmax, ymax)  # Particle: centre, 3x3 orientation, square
ice_mean_free_path_nm(300.0)  # t = that * ln(I_vacuum / I_hole)
```

### A sample from an image: `thickness_map`

Draw your sample: bright is thick, black is empty. The `thickness_map` preparation tiles
the image over every grid square:

```yaml
name: Test pattern
holder: mesh_grid
preparation: thickness_map
film: continuous             # carbon under the pattern; `none` for free-standing
options:
  map_path: pattern.png      # .png/.tif (needs Pillow), .npy/.npz or .mrc
  map_pixel_nm: 2.0          # one image pixel on the specimen
  map_thickness_nm: 30.0     # thickness of the brightest pixel
  map_material: gold         # any material name: gold, platinum, carbon, silicon, ...
  map_tile: true             # repeat over the square (false: once, centred)
```

## 3. A plugin: a new kind of preparation

A preparation decides what sits on each placement area (grid square, chip window,
lamella). The simplest kind gives the projected thickness of one material as a function
of position:

```python
# stripes.py
import numpy as np
from de_twin.specimen import ThicknessPreparation, register_preparation


@register_preparation(
    "stripes",
    doc="Gold stripes on carbon",
    default_film="continuous",
    options={
        "stripe_period_nm": {"default": 200.0, "lo": 10.0, "hi": 1e4, "doc": "Distance between stripes, nm"}
    },
)
def stripes(holder, film, options):
    period_um = options.get("stripe_period_nm") / 1000.0
    return ThicknessPreparation(
        lambda x_um, y_um: 25.0 * (np.mod(x_um, period_um) < period_um / 2),
        material="gold",
        mean_nm=12.5,  # what low magnification shows: the average thickness
    )
```

```yaml
# stripes.yaml
preparation: stripes
plugins: [stripes.py]
options:
  stripe_period_nm: 150
```

Its options behave like built-in ones: validated, clamped to range, listed by `de-twin
specimen options`, editable in the panel, saved in files.

To ship a plugin with a package, add an entry point so de-twin finds it without a
`plugins:` line:

```toml
[project.entry-points."de_twin.specimens"]
stripes = "my_package.stripes"
```

or name modules in `DE_TWIN_PLUGINS=my_package.stripes` for scripts.

For full control, subclass {class}`~de_twin.specimen.Preparation` and return primitives
with your own {class}`~de_twin.specimen.Structure` (see the built-in ones in
`de_twin/specimen/preparations.py` and {doc}`../architecture`).

## Calibration standards

The Ted Pella calibration specimens are built in: gratings and replicas for magnification
and pixel size, Al and MoO₃ for camera length and rotation. Use them by product number:

```
de-twin serve --deapi --specimen 607
```

{doc}`../reference/specimens` lists every one with what it calibrates.
