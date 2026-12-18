"""The preparation registry: what a :class:`~de_twin.specimen.SpecimenConfig` can put on a holder.

Every ``preparation`` name a config accepts is an entry here. The built-in ones
(nanoparticles, proteins, thin films, FIB lamellae, the calibration standards, ...) are
registered by :mod:`de_twin.specimen.preparations`; a plugin adds its own the same way::

    from de_twin.specimen import Preparation, register_preparation

    @register_preparation(
        "my_sample",
        doc="Gold stripes on carbon",
        default_film="continuous",
        options={"stripe_period_nm": {"default": 200.0, "lo": 10.0, "hi": 1e4,
                                       "doc": "Stripe period"}},
    )
    def make_my_sample(holder, film, options):
        return StripesPreparation(options.get("stripe_period_nm"))

The factory is called with the holder kind, the resolved support film and the resolved
:class:`~de_twin.specimen.SpecimenOptions`, and returns a
:class:`~de_twin.specimen.preparations.Preparation`. Options a plugin declares are accepted
by :class:`SpecimenOptions` (``options.get(name)``), validated and clamped like the built-in
ones, listed by :meth:`SpecimenOptions.describe`, and saved in specimen files.

Plugins are found three ways, all loaded lazily on the first lookup of an unknown name:

* the ``de_twin.specimens`` entry-point group of installed packages,
* ``DE_TWIN_PLUGINS``: a ``os.pathsep``- or comma-separated list of module names or ``.py``
  files,
* ``plugins:`` in a specimen file (see :mod:`de_twin.specimen.io`), or :func:`load_plugin`.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from .options import SpecimenOptions
    from .preparations import Preparation

log = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "de_twin.specimens"
ENV_PLUGINS = "DE_TWIN_PLUGINS"

Factory = Callable[[str, str, "SpecimenOptions"], "Preparation"]


@dataclass
class PreparationKind:
    """One registered preparation.

    ``default_film`` maps a holder kind to the support film ``film="auto"`` resolves to, with
    ``"*"`` as the fallback for any other holder. ``options`` declares the extra options the
    preparation reads (name -> ``{default, lo, hi, doc, choices}``), on top of the built-in
    :class:`SpecimenOptions` fields. ``holders`` limits the holders it can sit on (empty: any).
    """

    name: str
    factory: Factory
    doc: str = ""
    default_film: dict[str, str] = field(default_factory=dict)
    options: dict[str, dict] = field(default_factory=dict)
    holders: tuple[str, ...] = ()
    module: str = ""
    builtin: bool = False

    def film_for(self, holder: str) -> str:
        return self.default_film.get(holder, self.default_film.get("*", "holey"))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "doc": self.doc,
            "default_film": dict(self.default_film),
            "options": {k: dict(v) for k, v in self.options.items()},
            "holders": list(self.holders),
            "module": self.module,
            "builtin": self.builtin,
        }


_KINDS: dict[str, PreparationKind] = {}
_OPTION_OWNERS: dict[str, str] = {}  # plugin option name -> preparation that declared it
_LOCK = threading.RLock()
_DISCOVERED = False
_LOADED_MODULES: set[str] = set()


def _norm(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def _check_option_spec(owner: str, name: str, spec: dict) -> dict:
    from .options import SpecimenOptions

    if name in SpecimenOptions.field_names():
        raise ValueError(f"preparation {owner!r}: option {name!r} is a built-in specimen option")
    other = _OPTION_OWNERS.get(name)
    if other is not None and other != owner:
        raise ValueError(f"preparation {owner!r}: option {name!r} is already declared by {other!r}")
    if "default" not in spec:
        raise ValueError(f"preparation {owner!r}: option {name!r} needs a 'default'")
    out = {"default": spec["default"], "lo": spec.get("lo"), "hi": spec.get("hi"), "doc": spec.get("doc", "")}
    choices = spec.get("choices")
    out["choices"] = tuple(choices) if choices is not None else None
    return out


def register_preparation(
    name: str,
    factory: Factory | None = None,
    *,
    doc: str = "",
    default_film: str | dict[str, str] = "holey",
    options: dict[str, dict] | None = None,
    holders: tuple[str, ...] | list[str] = (),
    replace: bool = False,
    builtin: bool = False,
):
    """Register a preparation factory under *name*; usable as a decorator.

    ``default_film`` is a film name for every holder, or a ``{holder: film}`` dict (``"*"``
    for the rest). Registering a taken name raises unless ``replace=True``.
    """

    def deco(fn: Factory) -> Factory:
        key = _norm(name)
        films = {"*": default_film} if isinstance(default_film, str) else dict(default_film)
        with _LOCK:
            if key in _KINDS and not replace:
                raise ValueError(f"preparation {key!r} is already registered (by {_KINDS[key].module})")
            specs = {k: _check_option_spec(key, k, dict(v)) for k, v in (options or {}).items()}
            _KINDS[key] = PreparationKind(
                name=key,
                factory=fn,
                doc=doc or (fn.__doc__ or "").strip().split("\n")[0],
                default_film=films,
                options=specs,
                holders=tuple(_norm(h) for h in holders),
                module=getattr(fn, "__module__", ""),
                builtin=builtin,
            )
            for k in specs:
                _OPTION_OWNERS[k] = key
        return fn

    if factory is not None:
        return deco(factory)
    return deco


def unregister_preparation(name: str) -> None:
    """Remove a registered preparation (and the options it declared). Mostly for tests."""
    key = _norm(name)
    with _LOCK:
        kind = _KINDS.pop(key, None)
        if kind is not None:
            for k in kind.options:
                _OPTION_OWNERS.pop(k, None)


def _ensure_builtins() -> None:
    # The built-in preparations register themselves when this module is imported.
    from . import preparations  # noqa: F401


def get_preparation(name: str) -> PreparationKind:
    """The registered preparation *name*, discovering plugins if it is not known yet."""
    _ensure_builtins()
    key = _norm(name)
    kind = _KINDS.get(key)
    if kind is None:
        discover_plugins()
        kind = _KINDS.get(key)
    if kind is None:
        raise KeyError(f"unknown preparation {name!r}; registered: {sorted(_KINDS)}")
    return kind


def preparations() -> dict[str, PreparationKind]:
    """Every registered preparation (built-in and plugins), by name."""
    _ensure_builtins()
    discover_plugins()
    return dict(_KINDS)


def preparation_names() -> tuple[str, ...]:
    return tuple(preparations())


def plugin_options() -> dict[str, dict]:
    """Option specs declared by registered preparations: name -> spec (with ``preparation``)."""
    _ensure_builtins()
    discover_plugins()
    out = {}
    for kind in _KINDS.values():
        for k, spec in kind.options.items():
            out[k] = {**spec, "preparation": kind.name}
    return out


def option_spec(name: str) -> dict | None:
    """The spec of plugin option *name*, or None. Discovers plugins on a miss."""
    owner = _OPTION_OWNERS.get(name)
    if owner is None:
        _ensure_builtins()
        discover_plugins()
        owner = _OPTION_OWNERS.get(name)
    if owner is None:
        return None
    return _KINDS[owner].options[name]


# -- plugin loading ------------------------------------------------------------------------------
def load_plugin(target: str | os.PathLike, base_dir: str | os.PathLike | None = None) -> str:
    """Import a plugin module by dotted name or ``.py`` path (relative to *base_dir*).

    Importing it runs its ``register_preparation`` calls. Returns the module name; loading the
    same plugin twice is a no-op.
    """
    text = os.fspath(target)
    if text.endswith(".py") or os.sep in text or "/" in text:
        path = Path(text)
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        path = path.resolve()
        mod_name = f"de_twin_plugin_{path.stem}_{abs(hash(str(path))) & 0xFFFFFF:06x}"
        if mod_name in _LOADED_MODULES:
            return mod_name
        if not path.exists():
            raise FileNotFoundError(f"specimen plugin {path} does not exist")
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import specimen plugin {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(mod_name, None)
            raise
        _LOADED_MODULES.add(mod_name)
        return mod_name
    if text not in _LOADED_MODULES:
        importlib.import_module(text)
        _LOADED_MODULES.add(text)
    return text


def discover_plugins(force: bool = False) -> list[str]:
    """Load entry-point and ``DE_TWIN_PLUGINS`` plugins once (again with ``force``).

    A plugin that fails to import is logged and skipped: one broken package must not take the
    built-in specimens down with it. Returns the modules loaded by this call.
    """
    global _DISCOVERED
    with _LOCK:
        if _DISCOVERED and not force:
            return []
        _DISCOVERED = True
    loaded: list[str] = []
    targets: list[tuple[str, Any]] = []
    try:
        from importlib.metadata import entry_points

        for ep in entry_points(group=ENTRY_POINT_GROUP):
            targets.append((ep.name, ep))
    except Exception as e:  # pragma: no cover - broken metadata
        log.warning("could not list %s entry points: %s", ENTRY_POINT_GROUP, e)
    env = os.environ.get(ENV_PLUGINS, "")
    for part in env.replace(",", os.pathsep).split(os.pathsep):
        if part.strip():
            targets.append((part.strip(), part.strip()))
    for label, target in targets:
        try:
            if isinstance(target, str):
                loaded.append(load_plugin(target))
            else:
                obj = target.load()
                if callable(obj) and not isinstance(obj, type):
                    obj()  # an entry point may name a register() function instead of a module
                loaded.append(target.value)
        except Exception as e:
            log.warning("specimen plugin %s failed to load: %s", label, e)
    return loaded


def plugin_modules() -> list[str]:
    """Modules that registered preparations which are not built in."""
    return sorted({k.module for k in preparations().values() if not k.builtin})
