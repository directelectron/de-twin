"""Specimen files: YAML/JSON round trips, relative paths, errors, and every entry point."""

from __future__ import annotations

import json

import numpy as np
import pytest

from de_twin.specimen import (
    CALIBRATION_STANDARDS,
    PATTERNS,
    PRESETS,
    Specimen,
    SpecimenConfig,
    SpecimenFileError,
    ViewWindow,
    from_name,
    load_specimen,
)
from de_twin.specimen.io import template


@pytest.mark.parametrize("suffix", [".yaml", ".json"])
@pytest.mark.parametrize("name", [*PRESETS, *list(CALIBRATION_STANDARDS)[:2], *list(PATTERNS)[:2]])
def test_round_trip(tmp_path, name, suffix):
    cfg = from_name(name)
    path = tmp_path / f"s{suffix}"
    cfg.to_file(path)
    back = load_specimen(path)
    assert back.to_dict() == cfg.to_dict()


def test_same_file_same_pixels(tmp_path):
    cfg = from_name("Dense Au on holey C")
    path = tmp_path / "s.yaml"
    cfg.to_file(path)
    a, b = Specimen(cfg), Specimen(from_name(str(path)))
    v = ViewWindow(center_um=a.home_um(), pixel_um=0.01, shape=(64, 64))
    np.testing.assert_array_equal(a.rasterize(v).thickness_nm, b.rasterize(v).thickness_nm)


def test_base_and_overrides(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(
        "base: Dense Au on holey C\nfilm: lacey\noptions:\n  particle_density_per_um2: 99\n", encoding="utf-8"
    )
    cfg = load_specimen(p)
    assert cfg.film == "lacey"
    assert cfg.options["particle_density_per_um2"] == 99
    assert cfg.options["particle_median_diameter_nm"] == 24.0  # from the base preset
    assert cfg.seed == 42
    assert cfg.name == "s"


def test_relative_paths_resolve_against_the_file(tmp_path):
    np.save(tmp_path / "map.npy", np.eye(8))
    sub = tmp_path / "specimens"
    sub.mkdir()
    p = sub / "m.yaml"
    p.write_text("preparation: thickness_map\noptions:\n  map_path: ../map.npy\n", encoding="utf-8")
    cfg = load_specimen(p)
    assert cfg.options["map_path"] == str((tmp_path / "map.npy").resolve())
    Specimen(cfg)


def test_plugins_listed_in_the_file_load(tmp_path):
    (tmp_path / "plug.py").write_text(
        "from de_twin.specimen import ThicknessPreparation, register_preparation\n"
        "@register_preparation('test_yaml_plugin', default_film='none', "
        "options={'yaml_plugin_nm': {'default': 5.0}})\n"
        "def make(h, f, o):\n"
        "    return ThicknessPreparation(lambda x, y: o.get('yaml_plugin_nm') + 0 * x, mean_nm=o.get('yaml_plugin_nm'))\n"
    )
    p = tmp_path / "s.yaml"
    p.write_text(
        "preparation: test_yaml_plugin\nplugins: [plug.py]\noptions:\n  yaml_plugin_nm: 7\n", encoding="utf-8"
    )
    from de_twin.specimen import unregister_preparation

    try:
        cfg = load_specimen(p)
        assert cfg.preparation == "test_yaml_plugin"
        assert Specimen(cfg).options.get("yaml_plugin_nm") == 7.0
    finally:
        unregister_preparation("test_yaml_plugin")


@pytest.mark.parametrize(
    "text, match",
    [
        ("holder: nope\n", "holder"),
        ("preparation: nope\n", "unknown preparation"),
        ("options:\n  not_an_option: 1\n", "not_an_option"),
        ("colour: red\n", "unknown keys"),
        ("base: Not a preset\n", "base"),
        ("- a list\n", "mapping"),
    ],
)
def test_errors_name_the_file_and_the_problem(tmp_path, text, match):
    p = tmp_path / "bad.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(SpecimenFileError, match=match):
        load_specimen(p)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        from_name("does/not/exist.yaml")


def test_template_is_loadable(tmp_path):
    for base, prep in [("Apoferritin in ice", None), (None, "thickness_map"), ("607", None)]:
        p = tmp_path / "t.yaml"
        p.write_text(template(base, prep), encoding="utf-8")
        cfg = load_specimen(p)
        if prep:
            assert cfg.preparation == prep
        assert "# " in p.read_text(encoding="utf-8")


def test_json_is_plain_data(tmp_path):
    p = tmp_path / "s.json"
    from_name("Au thin film 20 nm").to_file(p)
    data = json.loads(p.read_text())
    assert data["preparation"] == "thin_film" and data["version"] == 1


def test_twin_takes_a_file_and_a_specimen_seed(tmp_path):
    from de_twin import DigitalTwin
    from de_twin.clock import ManualClock

    p = tmp_path / "s.yaml"
    from_name("Sparse Au on holey C").to_file(p)
    twin = DigitalTwin(p, camera="DESim", clock=ManualClock(), specimen_seed=7)
    assert twin.specimen.config.seed == 7
    assert twin.specimen.config.name == "Sparse Au on holey C"
    twin.set_specimen("607", seed=3, start=False)
    assert twin.specimen.config.seed == 3
    twin.close()


def test_bare_standard_number():
    assert from_name("607").name.startswith("Ted Pella 607 ")
    assert isinstance(from_name("619"), SpecimenConfig)
