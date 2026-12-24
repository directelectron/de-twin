"""The virtual specimen: holder + preparation + time evolution, rasterised into FieldMaps.

Port of DE-Server's VirtualSpecimen scene model (Geometry, Holder, Preparation, Structure,
Scene, FieldMap rasterisation, options/presets/patterns). See ``docs/architecture.md``.

Choosing a specimen: :func:`from_name` takes a preset, a calibration standard, a test pattern
or a specimen file (:mod:`.io`). Designing one: a :class:`SpecimenConfig` (holder,
preparation, film, options), saved with :meth:`SpecimenConfig.to_file`. Adding new kinds of
specimen: :func:`register_preparation` (see :mod:`.registry` and :mod:`.custom`).
"""

from .bulk import BULK_PRESETS, BulkPhase, BulkSurface, BulkSurfaceConfig, bulk_from_name
from .cryo import IceHole, Particle, ice_mean_free_path_nm
from .custom import ThicknessMapPreparation, ThicknessPreparation, load_map
from .fieldmap import FieldMap, GrainTable, ViewWindow
from .io import SpecimenFileError, load_specimen, save_specimen
from .materials import MaterialId, material_by_name, material_names, register_material
from .model import Specimen, advance_thermal_budget, crystalline_fraction
from .options import (
    CALIBRATION_STANDARDS,
    FILMS,
    HOLDERS,
    LEGACY_ALIASES,
    PATTERNS,
    PRESETS,
    SpecimenConfig,
    SpecimenOptions,
    from_name,
    is_specimen_file,
    known_names,
)
from .preparations import Preparation
from .registry import (
    discover_plugins,
    get_preparation,
    load_plugin,
    preparation_names,
    preparations,
    register_preparation,
    unregister_preparation,
)
from .scene import Feature
from .structures import Structure

__all__ = [
    "BULK_PRESETS",
    "CALIBRATION_STANDARDS",
    "FILMS",
    "HOLDERS",
    "LEGACY_ALIASES",
    "PATTERNS",
    "PRESETS",
    "BulkPhase",
    "BulkSurface",
    "BulkSurfaceConfig",
    "Feature",
    "FieldMap",
    "GrainTable",
    "IceHole",
    "MaterialId",
    "Particle",
    "Preparation",
    "Specimen",
    "SpecimenConfig",
    "SpecimenFileError",
    "SpecimenOptions",
    "Structure",
    "ThicknessMapPreparation",
    "ThicknessPreparation",
    "ViewWindow",
    "advance_thermal_budget",
    "bulk_from_name",
    "crystalline_fraction",
    "discover_plugins",
    "from_name",
    "get_preparation",
    "ice_mean_free_path_nm",
    "is_specimen_file",
    "known_names",
    "load_map",
    "load_plugin",
    "load_specimen",
    "material_by_name",
    "material_names",
    "preparation_names",
    "preparations",
    "register_material",
    "register_preparation",
    "save_specimen",
    "unregister_preparation",
]
