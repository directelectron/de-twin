"""Specimen options, presets and test patterns (port of ``VirtualSpecimenProps`` + pattern table).

Every *specimen-related* ``Simulator Virtual Specimen ...`` property of DE-Server's
VirtualSpecimen module appears here as a snake_case field of :class:`SpecimenOptions`, with the
same default and range. Optics/render/detector knobs (pixel-size fallbacks, flips, SA aperture,
beam stop, probe, diffraction cache, render threads, ...) belong to other subpackages and are
not repeated here.

Dropped options (dead or superseded in the C++ as well):

* ``Chip Window Grid`` - the authored in-situ SVG has exactly ten openings; the N x N window grid
  of the old parametric chip is never read.
* ``Support Film`` / ``Seed`` - these are :attr:`SpecimenConfig.film` / :attr:`SpecimenConfig.seed`.
* ``Preset`` - a preset is a whole :class:`SpecimenConfig` (see :data:`PRESETS`); the C++ used
  ``options.preset`` only to smuggle the thin-film material, which is now the real option
  :attr:`SpecimenOptions.thin_film_material`.
* ``Temperature (C)`` is kept as a fallback only; the live value comes from
  ``HolderState.temperature_c`` passed to :meth:`Specimen.update`.
* ``Nearest Cluster`` / ``Nearest Feature`` / ``Feature Table`` (read-only publishers) are the
  methods :meth:`Specimen.nearest_feature` / :meth:`Specimen.features`.
* ``Legacy Scan Patterns`` (gate) - legacy names are always accepted by :func:`from_name`.

The C++ global option snapshot (``CurrentVirtualSpecimenOptions``), the Structure constructor
side tables and the primitive-field smuggling of ``TimeEvolvingStructure`` are gone: every
consumer receives a resolved :class:`SpecimenOptions` (or real constructor arguments).
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field, fields
from typing import Any

HOLDERS = ("mesh_grid", "waffle_grid", "fib_liftout", "insitu_heating_chip")
PREPARATIONS = (
    "nanoparticles",
    "proteins",
    "thin_film",
    "bulk",
    "time_evolving",
    "cross_grating",
    "calibration_standard",
)
FILMS = ("holey", "holey_ice", "lacey", "continuous", "none", "vitreous_ice", "auto")
FIB_POST_SAMPLES = (
    "auto",
    "precipitate_matrix",
    "pn_junction",
    "strained_inclusion",
    "polycrystal",
    "multilayer",
)
THIN_FILM_MATERIALS = ("auto", "gold", "aluminum", "copper", "iron", "silicon", "platinum")


def _opt(default, lo=None, hi=None, doc="", choices=None):
    return field(default=default, metadata={"lo": lo, "hi": hi, "doc": doc, "choices": choices})


@dataclass
class SpecimenOptions:
    """Every specimen knob of the VirtualSpecimen module (defaults and ranges as in the C++)."""

    # -- level of detail -------------------------------------------------------------------
    lod_threshold_px: float = _opt(
        0.5,
        0.0,
        16.0,
        "Simulator LOD Threshold (pixels): primitives "
        "smaller than this many raster pixels across are culled.",
    )

    # -- support film ------------------------------------------------------------------------
    film_thickness_nm: float = _opt(
        0.0,
        0.0,
        1000.0,
        "Support-film thickness; 0 keeps the film "
        "type's default (12 continuous, 20 holey, 15 lacey, ice = "
        "ice_thickness_nm).",
    )

    # -- nanoparticles --------------------------------------------------------------------------
    particle_density_per_um2: float = _opt(24.0, 0.0, 5000.0, "Particles per um^2 of placement area.")
    particle_median_diameter_nm: float = _opt(24.0, 0.5, 1000.0, "Median particle diameter (log-normal).")
    particle_size_sigma_log: float = _opt(0.8, 0.0, 2.0, "Std-dev of ln(diameter).")
    clustered_fraction: float = _opt(0.35, 0.0, 1.0, "Fraction of particles in agglomerates.")
    cluster_density_per_um2: float = _opt(0.06, 0.0, 100.0, "Agglomerate centres per um^2.")
    cluster_radius_um: float = _opt(0.45, 0.01, 50.0, "Gaussian sigma of an agglomerate.")

    # -- proteins -----------------------------------------------------------------------------
    protein_diameter_nm: float = _opt(12.0, 2.0, 100.0, "Median protein blob diameter.")
    protein_density_per_um2: float = _opt(2000.0, 0.0, 50000.0, "Protein blobs per um^2.")
    ice_thickness_nm: float = _opt(
        60.0,
        0.0,
        1000.0,
        "Vitreous-ice layer thickness (holey_ice: the median of the grid squares' mean thickness).",
    )
    negative_stain_fraction: float = _opt(0.0, 0.0, 1.0, "Fraction of blobs with a Pt stain halo.")
    dose_fading_per_step: float = _opt(
        0.0, 0.0, 1.0, "Protein contrast lost per time step (fade = exp(-k * time_index))."
    )
    protein_crystal_patch_fraction: float = _opt(
        0.0,
        0.0,
        1.0,
        "Fraction of the area in 2D-crystal "
        "patches (C++ ProteinParams field without a "
        "property; exposed here).",
    )

    # -- deposited thin film -----------------------------------------------------------------
    grain_size_nm: float = _opt(150.0, 2.0, 5000.0, "Median grain size (fine lattice) of a deposited film.")
    deposited_film_thickness_nm: float = _opt(40.0, 1.0, 1000.0, "Nominal deposited-film thickness.")
    standard: str = _opt(
        "607", doc="Calibration standard: the Ted Pella product number (see specimen.standards.PRODUCTS)."
    )
    grating_lines_per_mm: float = _opt(2160.0, 10.0, 10000.0, "Cross grating: lines per mm (period 1/that).")
    grating_base_nm: float = _opt(20.0, 0.0, 500.0, "Cross grating: carbon film under the ridges, nm.")
    grating_depth_nm: float = _opt(40.0, 0.0, 500.0, "Cross grating: ridge height, nm.")
    grating_metal: str = _opt(
        "platinum",
        doc="Cross grating: the shadowing metal (Pt/Pd-like platinum, or gold).",
        choices=("platinum", "gold", "none"),
    )
    grating_metal_nm: float = _opt(2.0, 0.0, 20.0, "Cross grating: mean shadowing deposit, nm.")
    grating_shadow_elevation_deg: float = _opt(30.0, 5.0, 90.0, "Cross grating: shadowing elevation, deg.")
    grating_shadow_azimuth_deg: float = _opt(45.0, -180.0, 180.0, "Cross grating: shadowing azimuth, deg.")
    pinhole_fraction: float = _opt(0.03, 0.0, 1.0, "Fraction of the film area that is a pinhole.")
    crack_density_per_um: float = _opt(0.02, 0.0, 5.0, "Film cracks per micrometre.")
    thin_film_material: str = _opt(
        "auto",
        doc="Deposited-film material; 'auto' = gold on a waffle "
        "grid, aluminium otherwise (replaces the C++ preset check).",
        choices=THIN_FILM_MATERIALS,
    )
    thin_film_gradient_per_mm: float = _opt(
        0.4, -10.0, 10.0, "Fractional thickness change per mm across the grid (C++ ThinFilmParams constant)."
    )

    # -- FIB liftout ---------------------------------------------------------------------------
    fib_post_count: int = _opt(4, 3, 5, "Number of FIB posts (authored SVG flags used).")
    fib_post_sample: str = _opt(
        "auto",
        doc="Force every post's BulkSampleKind; 'auto' keeps the seeded distinct permutation.",
        choices=FIB_POST_SAMPLES,
    )
    lamella_thickness_nm: float = _opt(100.0, 20.0, 1000.0, "Nominal lamella thickness (+/-20% per lamella).")
    curtain_depth: float = _opt(0.35, 0.0, 1.0, "FIB curtaining depth (fraction of mean thickness).")
    junction_descan_x_px: float = _opt(2.0, -512.0, 512.0, "PN-junction descan step, x (detector px).")
    junction_descan_y_px: float = _opt(4.0, -512.0, 512.0, "PN-junction descan step, y (detector px).")
    junction_width_frac: float = _opt(
        0.60, 0.01, 2.0, "Junction smoothing width (fraction of lamella height)."
    )
    strain_magnitude: float = _opt(0.02, 0.0, 0.5, "Strained-inclusion magnitude m -> (1+m, m, 1-m/2).")

    # -- time evolution (nucleation + growth, TimeEvolvingPreparation) ---------------------------
    nucleation_sites_per_window: int = _opt(8, 0, 1000, "Nucleation sites per placement area.")
    growth_rate_nm_per_step: float = _opt(100.0, 0.0, 100000.0, "Growth radius r = rate * sqrt(t - t_k).")
    drift_per_step_x_nm: float = _opt(0.0, -100000.0, 100000.0, "Field drift per time step, x.")
    drift_per_step_y_nm: float = _opt(0.0, -100000.0, 100000.0, "Field drift per time step, y.")
    time_step_s: float = _opt(
        1.0,
        1e-6,
        1e6,
        "Seconds of scene time per time index step (the C++ "
        "used whole seconds of acquisition time, or the scan repeat).",
    )

    # -- in-situ crystallisation (thermal budget) ------------------------------------------------
    in_situ_crystallization: bool | None = _opt(
        None, doc="Per-grain glassy->crystalline model; None = on for the in-situ heating chip only."
    )
    nucleation_start_s: float = _opt(25.0, 0.0, 3600.0, "Thermal budget at which the first grain nucleates.")
    nucleation_end_s: float = _opt(75.0, 0.0, 3600.0, "Thermal budget at which the last grain nucleates.")
    crystal_growth_s: float = _opt(6.0, 0.1, 600.0, "Budget from nucleation to fully crystalline.")
    specimen_temperature_c: float = _opt(
        25.0, -273.0, 1500.0, "Fallback temperature when update() gets no holder."
    )
    crystallization_onset_c: float = _opt(400.0, -273.0, 1500.0, "Budget advances at and above this.")
    melting_temperature_c: float = _opt(
        800.0, -273.0, 3000.0, "At and above this the specimen re-amorphises."
    )

    # -- hints for other subpackages (carried by presets/aliases, not used by the specimen) -------
    dose_rate_counts_per_s: float = _opt(4000.0, 1.0, 1e6, "Preset dose-rate hint for the renderer.")
    start_dose_e_per_px_s: float = _opt(
        0.0,
        0.0,
        1e6,
        "Dose rate a twin starts the beam at, in "
        "e-/detector px/s (it solves the Intensity for it). 0 is the "
        "detector's own safe rate: well inside what a pixel holds per "
        "frame at 40 fps, so frames never saturate.",
    )
    start_defocus_um: float = _opt(
        0.0,
        -20.0,
        20.0,
        "Defocus a twin starts at: a thin phase object (proteins in ice) shows no contrast in focus.",
    )
    legacy_force_descan: bool = _opt(False, doc="PNJunction-Scan quirk: renderer should force descan on.")

    # -- options declared by plugin preparations (see specimen.registry) ------------------------
    extra: dict = field(default_factory=dict, metadata={"hidden": True})

    # ------------------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, values: dict | None = None) -> SpecimenOptions:
        """Build from a (possibly partial) dict; unknown keys raise, numbers are clamped to range.

        Keys may be built-in options or options a registered preparation declares (see
        :mod:`de_twin.specimen.registry`); a nested ``extra`` dict is flattened.
        """
        opts = cls()
        values = dict(values or {})
        for k, v in dict(values.pop("extra", None) or {}).items():
            opts.set(k, v)
        for k, v in values.items():
            opts.set(k, v)
        return opts

    @staticmethod
    def field_names() -> frozenset:
        """Names of the built-in options."""
        return _FIELD_NAMES

    def set(self, name: str, value: Any) -> None:
        if name in _FIELD_NAMES:
            f = _FIELDS[name]
            setattr(self, name, _coerce(name, value, f.default, f.metadata))
            return
        from .registry import option_spec

        spec = option_spec(name)
        if spec is None:
            raise KeyError(f"unknown specimen option {name!r}")
        self.extra[name] = _coerce(name, value, spec["default"], spec)

    def get(self, name: str, default: Any = dataclasses.MISSING) -> Any:
        """An option's value: built-in or plugin-declared (its declared default when unset)."""
        if name in _FIELD_NAMES:
            return getattr(self, name)
        if name in self.extra:
            return self.extra[name]
        from .registry import option_spec

        spec = option_spec(name)
        if spec is not None:
            return spec["default"]
        if default is not dataclasses.MISSING:
            return default
        raise KeyError(f"unknown specimen option {name!r}")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def replace(self, **changes) -> SpecimenOptions:
        out = copy.deepcopy(self)
        for k, v in changes.items():
            out.set(k, v)
        return out

    @staticmethod
    def describe(include_plugins: bool = True) -> dict[str, dict]:
        """Name -> {default, lo, hi, doc, choices, group, regenerates} for every option.

        ``group`` is the option's section (``"film"``, ``"nanoparticles"``, ...);
        ``regenerates`` says whether changing it live rebuilds the scene. Options a plugin
        preparation declares carry ``preparation`` (the preparation that owns them) and that as their ``group``.
        """
        out = {}
        for name, f in _FIELDS.items():
            out[name] = {
                "default": f.default,
                **f.metadata,
                "group": OPTION_GROUPS.get(name, "other"),
                "regenerates": name not in NON_REGENERATING,
            }
        if include_plugins:
            from .registry import plugin_options

            for k, spec in plugin_options().items():
                out[k] = {**spec, "group": spec["preparation"], "regenerates": True}
        return out


_FIELDS = {f.name: f for f in fields(SpecimenOptions) if not f.metadata.get("hidden")}
_FIELD_NAMES = frozenset(_FIELDS)


def _coerce(name: str, value: Any, default: Any, md) -> Any:
    """Validate and convert *value* for an option with *default* and metadata *md* (clamped)."""
    if md.get("choices") is not None:
        value = str(value).lower().replace(" ", "_")
        if value not in md["choices"]:
            raise ValueError(f"{name} must be one of {tuple(md['choices'])}, got {value!r}")
    elif isinstance(default, str):
        value = str(value)
    elif isinstance(default, bool) or default is None:
        value = None if value is None else bool(value)
    elif isinstance(default, int):
        value = round(float(value))
    elif isinstance(default, float):
        value = float(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        lo, hi = md.get("lo"), md.get("hi")
        if lo is not None:
            value = max(lo, value)
        if hi is not None:
            value = min(hi, value)
    return value


# The section each built-in option belongs to: the first option of each section, in field order.
_GROUP_STARTS = {
    "lod_threshold_px": "detail",
    "film_thickness_nm": "film",
    "particle_density_per_um2": "nanoparticles",
    "protein_diameter_nm": "proteins",
    "grain_size_nm": "thin_film",
    "standard": "calibration_standard",
    "grating_lines_per_mm": "cross_grating",
    "pinhole_fraction": "thin_film",
    "fib_post_count": "fib_liftout",
    "nucleation_sites_per_window": "time_evolution",
    "in_situ_crystallization": "in_situ",
    "dose_rate_counts_per_s": "start",
}


def _option_groups() -> dict[str, str]:
    out, group = {}, "other"
    for name in _FIELDS:
        group = _GROUP_STARTS.get(name, group)
        out[name] = group
    return out


OPTION_GROUPS: dict[str, str] = _option_groups()


# Options whose change does NOT require regenerating the world (C++ RequiresSceneRegeneration
# is false for these); all others rebuild the scene.
NON_REGENERATING = frozenset(
    {
        "lod_threshold_px",
        "junction_descan_x_px",
        "junction_descan_y_px",
        "junction_width_frac",
        "strain_magnitude",
        "drift_per_step_x_nm",
        "drift_per_step_y_nm",
        "time_step_s",
        "in_situ_crystallization",
        "nucleation_start_s",
        "nucleation_end_s",
        "crystal_growth_s",
        "specimen_temperature_c",
        "crystallization_onset_c",
        "melting_temperature_c",
        "dose_rate_counts_per_s",
        "legacy_force_descan",
        "start_dose_e_per_px_s",
        "start_defocus_um",
    }
)
# Of those, the ones baked into populated areas (C++ clears the population cache for them).
CLEARS_POPULATION = frozenset(
    {
        "junction_descan_x_px",
        "junction_descan_y_px",
        "junction_width_frac",
        "strain_magnitude",
        "drift_per_step_x_nm",
        "drift_per_step_y_nm",
    }
)


@dataclass
class SpecimenConfig:
    """What to build: seed, holder, preparation, support film and option overrides."""

    seed: int = 42
    holder: str = "mesh_grid"  # mesh_grid | waffle_grid | fib_liftout | insitu_heating_chip
    preparation: str = "nanoparticles"  # nanoparticles | proteins | thin_film | bulk | time_evolving
    film: str = "auto"  # holey | holey_ice | lacey | continuous | none | vitreous_ice | auto
    options: dict = field(default_factory=dict)  # SpecimenOptions overrides (snake_case)
    name: str = ""  # preset / pattern name it came from (informational)
    plugins: list = field(default_factory=list)  # plugin modules / .py files it needs (registry)

    def __post_init__(self):
        self.holder = _snake_case_name(self.holder)
        self.preparation = _snake_case_name(self.preparation)
        self.film = _snake_case_name(self.film)
        if self.holder not in HOLDERS:
            raise ValueError(f"holder must be one of {HOLDERS}, got {self.holder!r}")
        if self.preparation not in PREPARATIONS:
            from .registry import get_preparation

            try:
                kind = get_preparation(self.preparation)
            except KeyError as e:
                raise ValueError(str(e.args[0])) from None
            if kind.holders and self.holder not in kind.holders:
                raise ValueError(
                    f"preparation {self.preparation!r} sits on {kind.holders}, not {self.holder!r}"
                )
        if self.film not in FILMS:
            raise ValueError(f"film must be one of {FILMS}, got {self.film!r}")

    def resolved_options(self) -> SpecimenOptions:
        return SpecimenOptions.from_dict(self.options)

    def resolved_film(self) -> str:
        """The film after resolving 'auto' to the pattern's default film (C++ defaultFilm)."""
        if self.film != "auto":
            return self.film
        if self.preparation in PREPARATIONS:
            return DEFAULT_FILM.get((self.holder, self.preparation), "holey")
        from .registry import get_preparation

        return get_preparation(self.preparation).film_for(self.holder)

    def with_options(self, **changes) -> SpecimenConfig:
        out = copy.deepcopy(self)
        out.options.update(changes)
        return out

    def copy(self) -> SpecimenConfig:
        return copy.deepcopy(self)

    def to_dict(self) -> dict:
        """The config as plain data (what a specimen file holds; see :mod:`.io`)."""
        out = {
            "name": self.name,
            "seed": int(self.seed),
            "holder": self.holder,
            "preparation": self.preparation,
            "film": self.film,
            "options": dict(self.options),
        }
        if self.plugins:
            out["plugins"] = list(self.plugins)
        return out

    def to_file(self, path, *, comments: bool = True) -> None:
        """Save as a YAML (``.yaml``/``.yml``) or JSON specimen file."""
        from .io import save_specimen

        save_specimen(self, path, comments=comments)

    @classmethod
    def from_file(cls, path) -> SpecimenConfig:
        """Load a YAML or JSON specimen file (see :func:`de_twin.specimen.io.load_specimen`)."""
        from .io import load_specimen

        return load_specimen(path)


def _snake_case_name(s: str) -> str:
    return str(s).strip().lower().replace(" ", "_").replace("-", "_")


# Pattern table (VirtualSpecimen.cpp PatternTable): holder, preparation, default film.
DEFAULT_FILM = {
    ("mesh_grid", "nanoparticles"): "holey",
    ("mesh_grid", "proteins"): "vitreous_ice",
    ("mesh_grid", "thin_film"): "continuous",
    ("waffle_grid", "thin_film"): "continuous",
    ("fib_liftout", "bulk"): "none",
    ("insitu_heating_chip", "nanoparticles"): "continuous",
    ("insitu_heating_chip", "time_evolving"): "continuous",
}

_PATTERN_TABLE = (
    ("Virtual Specimen - TEM Grid (Nanoparticles)", "mesh_grid", "nanoparticles"),
    ("Virtual Specimen - TEM Grid (Proteins)", "mesh_grid", "proteins"),
    ("Virtual Specimen - TEM Grid (Thin Film)", "mesh_grid", "thin_film"),
    ("Virtual Specimen - Waffle Grid (Thin Film)", "waffle_grid", "thin_film"),
    ("Virtual Specimen - FIB Liftout", "fib_liftout", "bulk"),
    ("Virtual Specimen - In Situ Heating (Nanoparticles)", "insitu_heating_chip", "nanoparticles"),
)

# ApplyPreset (VirtualSpecimenProps.cpp): option overrides + support film per preset, applied on
# top of the defaults. The (holder, preparation) pairing is the pattern each preset was designed
# for (PHASE5_DESIGN 7.1 "intended preset").
_PRESET_TABLE: dict[str, tuple[str, str, str, dict]] = {
    "Sparse Au on holey C": (
        "mesh_grid",
        "nanoparticles",
        "holey",
        {
            "film_thickness_nm": 0.0,
            "particle_density_per_um2": 6.0,
            "particle_median_diameter_nm": 22.0,
            "particle_size_sigma_log": 0.75,
            "clustered_fraction": 0.35,
            "cluster_density_per_um2": 0.02,
            "cluster_radius_um": 0.80,
            "dose_rate_counts_per_s": 4000.0,
        },
    ),
    "Dense Au on holey C": (
        "mesh_grid",
        "nanoparticles",
        "holey",
        {
            "film_thickness_nm": 0.0,
            "particle_density_per_um2": 24.0,
            "particle_median_diameter_nm": 24.0,
            "particle_size_sigma_log": 0.80,
            "clustered_fraction": 0.35,
            "cluster_density_per_um2": 0.06,
            "cluster_radius_um": 0.45,
            "dose_rate_counts_per_s": 4000.0,
        },
    ),
    "Au clusters on lacey C": (
        "mesh_grid",
        "nanoparticles",
        "lacey",
        {
            "film_thickness_nm": 0.0,
            "particle_density_per_um2": 14.0,
            "particle_median_diameter_nm": 16.0,
            "particle_size_sigma_log": 0.70,
            "clustered_fraction": 0.85,
            "cluster_density_per_um2": 0.05,
            "cluster_radius_um": 0.25,
            "dose_rate_counts_per_s": 6000.0,
        },
    ),
    "Custom": ("mesh_grid", "nanoparticles", "auto", {}),
    "Apoferritin in ice": (
        "mesh_grid",
        "proteins",
        "vitreous_ice",
        {
            "film_thickness_nm": 0.0,
            "ice_thickness_nm": 60.0,
            "protein_diameter_nm": 12.0,
            "protein_density_per_um2": 2000.0,
            "negative_stain_fraction": 0.0,
            "dose_fading_per_step": 0.0,
            "dose_rate_counts_per_s": 6000.0,
            "start_defocus_um": -1.5,
        },
    ),
    "Apoferritin on holey carbon": (
        "mesh_grid",
        "proteins",
        "holey_ice",
        {
            "film_thickness_nm": 0.0,
            "ice_thickness_nm": 45.0,
            "protein_diameter_nm": 12.0,
            "protein_density_per_um2": 600.0,
            "negative_stain_fraction": 0.0,
            "dose_fading_per_step": 0.0,
            "dose_rate_counts_per_s": 6000.0,
            "start_defocus_um": -1.5,
        },
    ),
    "Negative stain on carbon": (
        "mesh_grid",
        "proteins",
        "continuous",
        {
            "film_thickness_nm": 12.0,
            "ice_thickness_nm": 60.0,
            "protein_diameter_nm": 18.0,
            "protein_density_per_um2": 900.0,
            "negative_stain_fraction": 0.9,
            "dose_fading_per_step": 0.0,
            "dose_rate_counts_per_s": 4000.0,
        },
    ),
    "Cross grating 2160 l/mm": ("mesh_grid", "cross_grating", "none", {}),
    "Au thin film 20 nm": (
        "mesh_grid",
        "thin_film",
        "continuous",
        {
            "deposited_film_thickness_nm": 20.0,
            "grain_size_nm": 30.0,
            "pinhole_fraction": 0.02,
            "crack_density_per_um": 0.0,
            "thin_film_material": "gold",
        },
    ),
    "Al thin film 100 nm": (
        "waffle_grid",
        "thin_film",
        "continuous",
        {
            "deposited_film_thickness_nm": 100.0,
            "grain_size_nm": 250.0,
            "pinhole_fraction": 0.05,
            "crack_density_per_um": 0.05,
            "thin_film_material": "aluminum",
        },
    ),
    "Steel lamella with carbides": (
        "fib_liftout",
        "bulk",
        "none",
        {"fib_post_sample": "precipitate_matrix", "lamella_thickness_nm": 100.0},
    ),
    "PN junction lamella": (
        "fib_liftout",
        "bulk",
        "none",
        {
            "fib_post_sample": "pn_junction",
            "lamella_thickness_nm": 100.0,
            "junction_descan_x_px": 2.0,
            "junction_descan_y_px": 4.0,
            "junction_width_frac": 0.60,
        },
    ),
    "Strained inclusion lamella": (
        "fib_liftout",
        "bulk",
        "none",
        {"fib_post_sample": "strained_inclusion", "lamella_thickness_nm": 100.0, "strain_magnitude": 0.02},
    ),
    "Droplet crystallization": (
        "insitu_heating_chip",
        "nanoparticles",
        "auto",
        {
            "particle_density_per_um2": 60.0,
            "nucleation_sites_per_window": 8,
            "growth_rate_nm_per_step": 100.0,
            "drift_per_step_x_nm": 0.0,
            "drift_per_step_y_nm": 0.0,
        },
    ),
}

# LegacyAlias.cpp: legacy name -> (pattern, preset, forced post sample, force descan).
_LEGACY_ALIASES = (
    ("NanoCrystals-Scan", "Virtual Specimen - TEM Grid (Nanoparticles)", "Dense Au on holey C", None, False),
    (
        "Strain-Scan",
        "Virtual Specimen - FIB Liftout",
        "Strained inclusion lamella",
        "strained_inclusion",
        False,
    ),
    ("PNJunction-Scan", "Virtual Specimen - FIB Liftout", "PN junction lamella", "pn_junction", True),
    (
        "DropletCrystallization-Scan",
        "Virtual Specimen - In Situ Heating (Nanoparticles)",
        "Droplet crystallization",
        None,
        False,
    ),
)


def _build_presets() -> dict[str, SpecimenConfig]:
    out = {}
    for name, (holder, prep, film, opts) in _PRESET_TABLE.items():
        SpecimenOptions.from_dict(opts)  # validate
        out[name] = SpecimenConfig(
            seed=42, holder=holder, preparation=prep, film=film, options=dict(opts), name=name
        )
    return out


def _build_patterns() -> dict[str, SpecimenConfig]:
    out = {}
    for name, holder, prep in _PATTERN_TABLE:
        out[name] = SpecimenConfig(
            seed=42, holder=holder, preparation=prep, film="auto", options={}, name=name
        )
    presets = _build_presets()
    for legacy, pattern, preset, post, descan in _LEGACY_ALIASES:
        base = out[pattern]
        opts = dict(presets[preset].options)
        if post is not None:
            opts["fib_post_sample"] = post
        if descan:
            opts["legacy_force_descan"] = True
        film = presets[preset].film if presets[preset].film != "auto" else "auto"
        out[legacy] = SpecimenConfig(
            seed=42, holder=base.holder, preparation=base.preparation, film=film, options=opts, name=legacy
        )
    return out


def _build_standards() -> dict:
    from .standards import PRODUCTS, preset_name

    return {
        preset_name(n): SpecimenConfig(
            seed=0,
            holder="mesh_grid",
            preparation="calibration_standard",
            film="none",
            options={"standard": n},
            name=preset_name(n),
        )
        for n in PRODUCTS
    }


#: The VirtualSpecimen presets (ApplyPreset), each paired with the pattern it was designed for.
PRESETS: dict[str, SpecimenConfig] = _build_presets()
#: Ted Pella's TEM/STEM calibration and test specimens, by product (`specimen.standards`).
CALIBRATION_STANDARDS: dict[str, SpecimenConfig] = _build_standards()
#: The 6 "Virtual Specimen - ..." test patterns plus the 4 legacy ``*-Scan`` aliases.
PATTERNS: dict[str, SpecimenConfig] = _build_patterns()
LEGACY_ALIASES: tuple[str, ...] = tuple(a[0] for a in _LEGACY_ALIASES)


SPECIMEN_FILE_SUFFIXES = (".yaml", ".yml", ".json")


def is_specimen_file(name) -> bool:
    """Whether *name* names a specimen file (by its suffix) rather than a preset."""
    return str(name).strip().lower().endswith(SPECIMEN_FILE_SUFFIXES)


def known_names() -> list[str]:
    """Every name :func:`from_name` accepts: presets, calibration standards, patterns."""
    return [*PRESETS, *CALIBRATION_STANDARDS, *PATTERNS]


def from_name(name, seed: int | None = None) -> SpecimenConfig:
    """Look up a preset, calibration standard, test pattern or legacy alias by name
    (case-insensitive), or load a specimen file (a path ending ``.yaml``/``.yml``/``.json``).

    Pattern names may omit the ``"Virtual Specimen - "`` prefix, and a calibration standard
    may be given by its bare product number (``"607"``). Returns a fresh copy.
    """
    if is_specimen_file(name):
        from .io import load_specimen

        out = load_specimen(name)
        if seed is not None:
            out.seed = int(seed)
        return out
    key = str(name).strip().lower()
    for config in CALIBRATION_STANDARDS.values():
        if key == str(config.options.get("standard", "")).lower():
            out = config.copy()
            if seed is not None:
                out.seed = int(seed)
            return out
    for table in (PRESETS, CALIBRATION_STANDARDS, PATTERNS):
        for k, config in table.items():
            kl = k.lower()
            if key == kl or (
                kl.startswith("virtual specimen - ") and key == kl[len("virtual specimen - ") :]
            ):
                out = config.copy()
                if seed is not None:
                    out.seed = int(seed)
                return out
    raise KeyError(
        f"unknown specimen {name!r}. Presets: {sorted(PRESETS)}; calibration standards: "
        f"{sorted(CALIBRATION_STANDARDS)}; patterns: {sorted(PATTERNS)}; or a specimen file "
        f"({'/'.join(SPECIMEN_FILE_SUFFIXES)}). `de-twin list` prints them all."
    )
