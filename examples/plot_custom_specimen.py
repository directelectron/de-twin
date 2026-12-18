"""
Designing your own specimen
===========================

Three ways to make a specimen of your own, from no code to a plugin:

1. a preset with a few options changed,
2. a ``thickness_map``: any image becomes a specimen (bright is thick),
3. a registered preparation: projected thickness as a function of position.

Each is a :class:`~de_twin.specimen.SpecimenConfig`, which saves to and loads from a
specimen file (``config.to_file("my.yaml")``, then ``--specimen my.yaml`` anywhere).
The images are the noiseless electron flux the twin renders.
"""

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from de_twin import DigitalTwin, ManualClock
from de_twin.specimen import (
    SpecimenConfig,
    ThicknessPreparation,
    from_name,
    load_specimen,
    register_preparation,
)

folder = Path(tempfile.mkdtemp())

# 1. A preset, tweaked: smaller, denser gold on lacey carbon, saved as a file.
tweaked = from_name("Dense Au on holey C").with_options(
    particle_density_per_um2=80.0, particle_median_diameter_nm=8.0
)
tweaked.film = "lacey"
tweaked.name = "Small gold on lacey carbon"
tweaked.to_file(folder / "small_gold.yaml")
print((folder / "small_gold.yaml").read_text())

# 2. A thickness map: a ring and a bar, drawn as an array (a .png/.tif works the same).
y, x = np.mgrid[-100:100, -100:100]
r = np.hypot(x, y)
drawing = ((r > 45) & (r < 70)) | (np.abs(y) < 8)
np.save(folder / "drawing.npy", drawing.astype(float))
drawn = SpecimenConfig(
    holder="mesh_grid",
    preparation="thickness_map",
    film="continuous",
    name="Drawn",
    options={
        "map_path": str(folder / "drawing.npy"),
        "map_pixel_nm": 4.0,
        "map_thickness_nm": 40.0,
        "map_material": "gold",
    },
)


# 3. A plugin preparation: gold stripes whose period is an option of its own.
@register_preparation(
    "example_stripes",
    doc="Gold stripes on carbon",
    default_film="continuous",
    options={"stripe_period_nm": {"default": 200.0, "lo": 10.0, "hi": 1e4, "doc": "stripe period"}},
)
def stripes(holder, film, options):
    period_um = options.get("stripe_period_nm") / 1000.0
    return ThicknessPreparation(
        lambda x_um, y_um: 25.0 * (np.mod(x_um + 0.3 * y_um, period_um) < period_um / 2),
        material="gold",
        mean_nm=12.5,
    )


striped = SpecimenConfig(preparation="example_stripes", options={"stripe_period_nm": 150.0}, name="Stripes")

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, config, mag in [
    (axes[0], load_specimen(folder / "small_gold.yaml"), 40000),
    (axes[1], drawn, 15000),
    (axes[2], striped, 30000),
]:
    twin = DigitalTwin(config, camera="DESim", clock=ManualClock())
    twin.column.set("Magnification", mag)
    flux = twin.flux(twin.request())
    ax.imshow(flux, cmap="gray")
    ax.set_title(f"{config.name}\n{config.preparation}, {mag:,}x", fontsize=9)
    ax.axis("off")
fig.tight_layout()
plt.show()
