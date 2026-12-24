"""Specimen files: a :class:`~de_twin.specimen.SpecimenConfig` saved as YAML or JSON.

A specimen file is the whole recipe of a virtual specimen, so it can be versioned, shared and
handed to any entry point that takes a specimen name (``de-twin serve --specimen my.yaml``,
``DigitalTwin(specimen="my.yaml")``, the DE-API ``Simulator Virtual Specimen`` property, the
twin control panel)::

    # my_specimen.yaml
    name: Gold islands on lacey carbon
    seed: 7
    holder: mesh_grid            # mesh_grid | waffle_grid | fib_liftout | insitu_heating_chip
    preparation: nanoparticles   # any registered preparation (`de-twin list`)
    film: lacey                  # holey | holey_ice | lacey | continuous | none | vitreous_ice | auto
    base: Dense Au on holey C    # optional: start from a preset, then override
    options:                     # any of `de-twin specimen options`
      particle_density_per_um2: 40
      particle_median_diameter_nm: 12
    plugins: [my_plugin.py]      # optional: modules / .py files that register preparations
    materials:                   # optional: extra materials from CIF files
      - cif: my_phase.cif
        name: My phase

Relative paths (``plugins``, ``materials[].cif`` and any option ending in ``_path``) are
resolved against the file's own folder.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .options import (
    FILMS,
    HOLDERS,
    SpecimenConfig,
    SpecimenOptions,
    from_name,
)

FORMAT_VERSION = 1
_KEYS = {
    "name",
    "seed",
    "holder",
    "preparation",
    "film",
    "options",
    "plugins",
    "materials",
    "base",
    "version",
    "description",
}


class SpecimenFileError(ValueError):
    """A specimen file that cannot be read; the message names the file and the problem."""


def _read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SpecimenFileError(f"{path}: a specimen file holds a mapping, not {type(data).__name__}")
    return data


def _resolve(base: Path, value: str) -> str:
    p = Path(os.path.expanduser(str(value)))
    return str(p if p.is_absolute() else (base / p).resolve())


def config_from_dict(
    data: dict, base_dir: str | os.PathLike | None = None, *, source: str = ""
) -> SpecimenConfig:
    """Build a config from specimen-file data (see the module docstring)."""
    from .registry import load_plugin

    where = f"{source}: " if source else ""
    unknown = set(data) - _KEYS
    if unknown:
        raise SpecimenFileError(f"{where}unknown keys {sorted(unknown)}; a specimen file has {sorted(_KEYS)}")
    base = Path(base_dir) if base_dir is not None else Path.cwd()
    plugins = [str(p) for p in (data.get("plugins") or [])]
    for p in plugins:
        try:
            load_plugin(p, base_dir=base)
        except Exception as e:
            raise SpecimenFileError(f"{where}plugin {p!r} failed to load: {e}") from e
    for i, m in enumerate(data.get("materials") or []):
        if not isinstance(m, dict) or "cif" not in m:
            raise SpecimenFileError(f"{where}materials[{i}] needs a 'cif' path")
        from ..crystal.phases import register_cif
        from .materials import material_by_name

        kw = {k: v for k, v in m.items() if k != "cif"}
        if "like" in kw and not isinstance(kw["like"], int):
            kw["like"] = material_by_name(kw["like"])
        cif = _resolve(base, m["cif"])
        try:
            material_by_name(kw.get("name") or Path(cif).stem)
            continue  # registered already (the file was loaded before)
        except KeyError:
            pass
        try:
            register_cif(cif, **kw)
        except Exception as e:
            raise SpecimenFileError(f"{where}materials[{i}] ({m['cif']}): {e}") from e
    if data.get("base"):
        try:
            cfg = from_name(str(data["base"]))
        except KeyError as e:
            raise SpecimenFileError(f"{where}base: {e.args[0]}") from None
        options = dict(cfg.options)
    else:
        cfg = SpecimenConfig()
        options = {}
    raw_options = data.get("options") or {}
    if not isinstance(raw_options, dict):
        raise SpecimenFileError(f"{where}options must be a mapping")
    for k, v in raw_options.items():
        if str(k).endswith("_path") and v:
            v = _resolve(base, v)
        options[str(k)] = v
    try:
        SpecimenOptions.from_dict(options)  # validate (unknown names, bad choices)
        out = SpecimenConfig(
            seed=int(data.get("seed", cfg.seed if data.get("base") else 42)),
            holder=str(data.get("holder", cfg.holder)),
            preparation=str(data.get("preparation", cfg.preparation)),
            film=str(data.get("film", cfg.film)),
            options=options,
            name=str(data.get("name") or (source and Path(source).stem) or cfg.name),
            plugins=[_resolve(base, p) if p.endswith(".py") else p for p in plugins],
        )
    except (KeyError, ValueError) as e:
        raise SpecimenFileError(f"{where}{e.args[0] if e.args else e}") from None
    return out


def load_specimen(path: str | os.PathLike) -> SpecimenConfig:
    """Read a YAML (``.yaml``/``.yml``) or JSON specimen file."""
    p = Path(os.path.expanduser(str(path).strip()))
    if not p.exists():
        raise FileNotFoundError(f"specimen file {p} does not exist")
    return config_from_dict(_read(p), base_dir=p.parent.resolve(), source=str(p))


def save_specimen(config: SpecimenConfig, path: str | os.PathLike, *, comments: bool = True) -> Path:
    """Write *config* as YAML or JSON (by suffix). YAML carries each option's doc as a comment."""
    p = Path(path)
    data = {"version": FORMAT_VERSION, **config.to_dict()}
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return p
    p.write_text(to_yaml(data, comments=comments), encoding="utf-8")
    return p


def _scalar(v: Any) -> str:
    import yaml

    return yaml.safe_dump(v, default_flow_style=True, width=10_000).strip().removesuffix("...").strip()


def to_yaml(data: dict, *, comments: bool = True) -> str:
    """Specimen-file data as commented YAML."""
    described = SpecimenOptions.describe() if comments else {}
    lines = []
    if comments:
        lines += [
            "# de-twin specimen file. Load it anywhere a specimen name goes:",
            "#   de-twin serve --specimen this.yaml   |   DigitalTwin(specimen='this.yaml')",
            "#   de-twin specimen preview this.yaml   (writes an overview image)",
            "",
        ]
    for key in ("version", "name", "seed", "holder", "preparation", "film"):
        if key in data:
            note = ""
            if comments and key == "holder":
                note = "  # " + " | ".join(HOLDERS)
            elif comments and key == "film":
                note = "  # " + " | ".join(FILMS)
            elif comments and key == "preparation":
                note = "  # `de-twin list` shows every registered preparation"
            lines.append(f"{key}: {_scalar(data[key])}{note}")
    if data.get("plugins"):
        lines.append(f"plugins: {_scalar(list(data['plugins']))}")
    options = data.get("options") or {}
    lines.append("options:" if options else "options: {}")
    for k, v in options.items():
        doc = described.get(k, {}).get("doc", "") if comments else ""
        lines.append(f"  {k}: {_scalar(v)}" + (f"  # {doc}" if doc else ""))
    return "\n".join(lines) + "\n"


def template(base: str | None = None, preparation: str | None = None, holder: str | None = None) -> str:
    """A commented specimen file to start from: the base preset's settings, then every option
    the preparation reads, commented out with its default, range and meaning."""
    if base:
        cfg = from_name(base)
    else:
        cfg = SpecimenConfig(
            preparation=preparation or "nanoparticles", holder=holder or "mesh_grid", name="My specimen"
        )
    if preparation:
        cfg.preparation = preparation
    if holder:
        cfg.holder = holder
    data = {"version": FORMAT_VERSION, **cfg.to_dict()}
    text = to_yaml(data)
    described = SpecimenOptions.describe()
    groups = _groups_for(cfg.preparation, cfg.holder)
    out = [text.rstrip("\n"), "", "  # --- more options (uncomment to change; defaults shown) ---"]
    for name, spec in described.items():
        if name in cfg.options:
            continue
        group = spec.get("group")
        if "preparation" in spec:
            if spec.get("preparation") != cfg.preparation:
                continue
        elif group not in groups:
            continue
        rng = ""
        if spec.get("choices"):
            rng = " one of " + "|".join(str(c) for c in spec["choices"])
        elif spec.get("lo") is not None or spec.get("hi") is not None:
            rng = f" [{spec.get('lo')}, {spec.get('hi')}]"
        out.append(f"  # {name}: {_scalar(spec['default'])}  #{rng} {spec.get('doc', '')}".rstrip())
    return "\n".join(out) + "\n"


_GROUPS_BY_PREP = {
    "nanoparticles": {"nanoparticles"},
    "time_evolving": {"nanoparticles", "time_evolution", "in_situ"},
    "proteins": {"proteins"},
    "thin_film": {"thin_film"},
    "cross_grating": {"cross_grating"},
    "calibration_standard": {"calibration_standard"},
    "bulk": {"fib_liftout"},
}


def relevant_options(preparation: str, holder: str = "mesh_grid") -> list[str]:
    """The options that change a specimen of this preparation on this holder (in order)."""
    groups = _groups_for(preparation, holder)
    out = []
    for name, spec in SpecimenOptions.describe().items():
        group = spec.get("group")
        if "preparation" in spec:
            if spec.get("preparation") == preparation:
                out.append(name)
        elif group in groups:
            out.append(name)
    return out


def _groups_for(preparation: str, holder: str) -> set[str]:
    g = {"detail", "film", "start"} | _GROUPS_BY_PREP.get(preparation, set())
    if holder == "insitu_heating_chip":
        g |= {"time_evolution", "in_situ"}
    if holder == "fib_liftout":
        g |= {"fib_liftout"}
    return g


__all__ = [
    "FORMAT_VERSION",
    "SpecimenFileError",
    "config_from_dict",
    "load_specimen",
    "relevant_options",
    "save_specimen",
    "template",
    "to_yaml",
]
