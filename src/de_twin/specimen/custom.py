"""Custom specimens without writing a structure kernel.

Two ways to make a specimen of your own:

* **A thickness map** (no Python): the built-in ``thickness_map`` preparation tiles a 2-D
  image over every placement area of the holder. Pixel values (normalised to 0..1) times
  ``map_thickness_nm`` give the projected thickness of ``map_material``. The image is a
  ``.npy``/``.npz`` array, an ``.mrc`` file, or a ``.png``/``.tif`` (needs Pillow). In a
  specimen file::

      holder: mesh_grid
      preparation: thickness_map
      film: continuous
      options:
        map_path: my_pattern.png        # relative to the specimen file
        map_pixel_nm: 2.0
        map_thickness_nm: 30.0
        map_material: gold

* **A thickness function** (a few lines of Python, in a plugin): subclass nothing, just
  return a :class:`ThicknessPreparation` from a registered factory::

      import numpy as np
      from de_twin.specimen import ThicknessPreparation, register_preparation

      @register_preparation("stripes", default_film="continuous",
                            options={"stripe_period_nm": {"default": 200.0, "lo": 5.0, "hi": 1e5}})
      def stripes(holder, film, options):
          period_um = options.get("stripe_period_nm") / 1000.0
          return ThicknessPreparation(
              lambda x_um, y_um: 20.0 * (np.sin(2 * np.pi * x_um / period_um) > 0),
              material="gold", mean_nm=10.0)

Both render through the same path as the built-in specimens (level of detail, the mean
thickness at low magnification, drift, tilt), so a custom specimen behaves like any other.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .materials import material_by_name
from .options import SpecimenOptions
from .preparations import Batch, Preparation, _rect_prim
from .raster import PrimitiveSet
from .registry import register_preparation
from .structures import EMPTY_THICKNESS_NM, Structure, _claim, _owner_pixels

ThicknessFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


class FunctionStructure(Structure):
    """Thickness (nm) of one material from a function of world position (µm)."""

    def __init__(self, func: ThicknessFn, material: int, mean_nm: float, local: bool = False):
        self.func = func
        self.material = int(material)
        self.mean = float(mean_nm)
        self.local = bool(local)

    def fill(self, context, owner) -> None:
        for B in _owner_pixels(context, owner):
            if self.local:
                t = self.func(B.lx, B.ly)
            else:
                t = self.func(B.X, B.Y)
            t = np.broadcast_to(np.asarray(t, np.float64), B.X.shape)
            context.add_thickness(B.flat, t - self.mean)
            if isinstance(B.flat, slice):
                flat = np.arange(B.flat.start, B.flat.stop)
            else:
                flat = np.asarray(B.flat)
            empty = t <= EMPTY_THICKNESS_NM
            if np.any(~empty):
                _claim(context, flat[~empty], -1, self.material)
            if np.any(empty):
                gone = flat[empty]
                gone = gone[context.thick[gone] <= EMPTY_THICKNESS_NM]
                context.material[gone] = 0


class ThicknessPreparation(Preparation):
    """A preparation whose projected thickness is ``func(x_um, y_um)`` nanometres of
    ``material`` over every placement area.

    ``mean_nm`` is the area-averaged thickness drawn at low magnification (where the scene
    shows one flat rectangle per area); estimate it if ``func`` has no closed form.
    ``local=True`` passes coordinates relative to each area's centre (in the area's own
    rotated frame) instead of world coordinates.
    """

    kind = "thickness_function"

    def __init__(
        self,
        func: ThicknessFn,
        material: str | int = "amorphous_carbon",
        mean_nm: float = 0.0,
        *,
        local: bool = False,
    ):
        self.material = material_by_name(material)
        self.mean = float(mean_nm)
        self.structure = FunctionStructure(func, self.material, self.mean, local=local)

    def populate(self, holder, area, seed) -> Batch:
        if abs(area.half[0]) <= 0 or abs(area.half[1]) <= 0:
            return Batch(area.index, PrimitiveSet(0))
        return Batch(area.index, _rect_prim(area, self.mean, self.material, seed, structure=self.structure))

    def aggregate_params(self, holder, area, seed):
        return self.mean, self.material, -1, 0.0


# -- the thickness map -----------------------------------------------------------------------
def load_map(path: str | os.PathLike) -> np.ndarray:
    """A 2-D float map from ``.npy``/``.npz``/``.mrc``/image, normalised to 0..1."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        a = np.load(p)
    elif suffix == ".npz":
        with np.load(p) as z:
            a = z[z.files[0]]
    elif suffix in (".mrc", ".mrcs", ".rec"):
        a = _read_mrc_2d(p)
    else:
        try:
            from PIL import Image
        except ImportError:  # pragma: no cover - optional dependency
            raise ImportError(f"reading {suffix} thickness maps needs Pillow: pip install pillow") from None
        with Image.open(p) as im:
            a = np.asarray(im.convert("F"))
    a = np.asarray(a, np.float64)
    while a.ndim > 2:
        a = a[0]
    if a.ndim != 2 or min(a.shape) < 1:
        raise ValueError(f"thickness map {p} is not a 2-D image (shape {a.shape})")
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    a = np.nan_to_num(a, nan=lo)
    return (a - lo) / (hi - lo) if hi > lo else np.ones_like(a)


_MRC_DTYPES = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}


def _read_mrc_2d(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        header = np.frombuffer(f.read(1024), np.int32)
        nx, ny, _nz, mode = (int(v) for v in header[:4])
        ext = int(header[23])
        if mode not in _MRC_DTYPES:
            raise ValueError(f"MRC mode {mode} not supported for a thickness map")
        f.seek(1024 + ext)
        dt = np.dtype(_MRC_DTYPES[mode])
        return np.frombuffer(f.read(nx * ny * dt.itemsize), dt).reshape(ny, nx)


class MapStructure(Structure):
    """A normalised thickness image, tiled (or placed once) on the owner's own frame."""

    def __init__(
        self,
        image: np.ndarray,
        pixel_um: float,
        thickness_nm: float,
        material: int,
        tile: bool,
        mean_nm: float,
    ):
        self.image = np.ascontiguousarray(image, np.float64)
        self.pixel_um = float(pixel_um)
        self.thickness = float(thickness_nm)
        self.material = int(material)
        self.tile = bool(tile)
        self.mean = float(mean_nm)

    def sample(self, lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
        h, w = self.image.shape
        # image centred on the area: column runs with +x, row with -y (image rows go down)
        c = lx / self.pixel_um + 0.5 * w - 0.5
        r = -ly / self.pixel_um + 0.5 * h - 0.5
        if self.tile:
            c = np.mod(c, w)
            r = np.mod(r, h)
            inside = np.ones(c.shape, bool)
        else:
            inside = (c >= -0.5) & (c <= w - 0.5) & (r >= -0.5) & (r <= h - 0.5)
        c0 = np.floor(c).astype(np.int64)
        r0 = np.floor(r).astype(np.int64)
        fc, fr = c - c0, r - r0
        if self.tile:
            c1, r1 = (c0 + 1) % w, (r0 + 1) % h
            c0, r0 = c0 % w, r0 % h
        else:
            c1, r1 = np.clip(c0 + 1, 0, w - 1), np.clip(r0 + 1, 0, h - 1)
            c0, r0 = np.clip(c0, 0, w - 1), np.clip(r0, 0, h - 1)
        im = self.image
        v = (
            im[r0, c0] * (1 - fc) * (1 - fr)
            + im[r0, c1] * fc * (1 - fr)
            + im[r1, c0] * (1 - fc) * fr
            + im[r1, c1] * fc * fr
        )
        return np.where(inside, v * self.thickness, 0.0)

    def fill(self, context, owner) -> None:
        FunctionStructure(lambda lx, ly: self.sample(lx, ly), self.material, self.mean, local=True).fill(
            context, owner
        )


class ThicknessMapPreparation(Preparation):
    """The ``thickness_map`` preparation (see the module docstring)."""

    kind = "thickness_map"

    def __init__(self, image: np.ndarray, pixel_um: float, thickness_nm: float, material: int, tile: bool):
        self.image = image
        self.pixel_um = max(float(pixel_um), 1e-6)
        self.thickness = float(thickness_nm)
        self.material = int(material)
        self.tile = bool(tile)
        self._mean_tile = float(image.mean()) * self.thickness

    def _mean(self, area) -> float:
        if self.tile:
            return self._mean_tile
        h, w = self.image.shape
        img_area = (w * self.pixel_um) * (h * self.pixel_um)
        area_area = max(4.0 * abs(area.half[0]) * abs(area.half[1]), 1e-12)
        return self._mean_tile * min(1.0, img_area / area_area)

    def populate(self, holder, area, seed) -> Batch:
        if abs(area.half[0]) <= 0 or abs(area.half[1]) <= 0:
            return Batch(area.index, PrimitiveSet(0))
        mean = self._mean(area)
        s = MapStructure(self.image, self.pixel_um, self.thickness, self.material, self.tile, mean)
        return Batch(area.index, _rect_prim(area, mean, self.material, seed, structure=s))

    def aggregate_params(self, holder, area, seed):
        return self._mean(area), self.material, -1, 0.0

    def typical_feature_radius_um(self) -> float:
        return 0.0


_MAP_CACHE: dict[tuple, np.ndarray] = {}


@register_preparation(
    "thickness_map",
    doc="Your own specimen from an image: a thickness map tiled over every placement area.",
    default_film="continuous",
    options={
        "map_path": {
            "default": "",
            "doc": "Thickness-map image (.png/.tif/.npy/.npz/.mrc); "
            "relative paths are relative to the specimen file.",
        },
        "map_pixel_nm": {
            "default": 1.0,
            "lo": 0.01,
            "hi": 1e5,
            "doc": "Size of one map pixel on the specimen, nm.",
        },
        "map_thickness_nm": {
            "default": 20.0,
            "lo": 0.0,
            "hi": 5000.0,
            "doc": "Thickness of the brightest map pixel, nm (black is 0).",
        },
        "map_material": {
            "default": "gold",
            "doc": "Material of the map (any material name, including registered ones).",
        },
        "map_tile": {"default": True, "doc": "Repeat the map over each area (else place it once, centred)."},
        "map_invert": {"default": False, "doc": "Dark pixels are thick instead of bright ones."},
    },
    builtin=True,
)
def _make_thickness_map(holder_kind: str, film: str, o: SpecimenOptions) -> Preparation:
    path = str(o.get("map_path") or "")
    if not path:
        image = _default_map()
    else:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"thickness map {path!r} does not exist")
        key = (str(p.resolve()), p.stat().st_mtime_ns)
        image = _MAP_CACHE.get(key)
        if image is None:
            image = load_map(p)
            _MAP_CACHE.clear()
            _MAP_CACHE[key] = image
    if o.get("map_invert"):
        image = 1.0 - image
    return ThicknessMapPreparation(
        image,
        float(o.get("map_pixel_nm")) / 1000.0,
        float(o.get("map_thickness_nm")),
        material_by_name(o.get("map_material")),
        bool(o.get("map_tile")),
    )


def _default_map(n: int = 64) -> np.ndarray:
    """A checkerboard of discs: what ``thickness_map`` shows before a map is chosen."""
    y, x = np.mgrid[0:n, 0:n] + 0.5
    cell = n / 4
    dx = np.mod(x, cell) - cell / 2
    dy = np.mod(y, cell) - cell / 2
    return (np.hypot(dx, dy) < 0.35 * cell).astype(np.float64)


__all__ = [
    "FunctionStructure",
    "MapStructure",
    "ThicknessMapPreparation",
    "ThicknessPreparation",
    "load_map",
]
