"""The preparation registry, plugin options and custom (thickness) specimens."""

from __future__ import annotations

import numpy as np
import pytest

from de_twin.specimen import (
    PATTERNS,
    PRESETS,
    Specimen,
    SpecimenConfig,
    SpecimenOptions,
    ThicknessPreparation,
    ViewWindow,
    get_preparation,
    load_plugin,
    material_by_name,
    preparation_names,
    register_preparation,
    unregister_preparation,
)
from de_twin.specimen.options import PREPARATIONS


def test_every_builtin_preparation_is_registered():
    names = set(preparation_names())
    assert set(PREPARATIONS) <= names
    assert "thickness_map" in names
    for n in PREPARATIONS:
        assert get_preparation(n).builtin


def test_presets_and_patterns_still_build_through_the_registry():
    # Spot-check one per preparation kind (the full table is covered by test_specimen_options).
    seen = set()
    for cfg in [*PRESETS.values(), *PATTERNS.values()]:
        if cfg.preparation in seen:
            continue
        seen.add(cfg.preparation)
        sp = Specimen(cfg)
        assert type(sp.scene.preparation).__name__.endswith("Preparation")


def test_unknown_preparation_names_the_registered_ones():
    with pytest.raises(ValueError, match="thickness_map"):
        SpecimenConfig(preparation="no_such_thing")


@pytest.fixture
def stripes():
    @register_preparation(
        "test_stripes",
        doc="Gold stripes",
        default_film={"mesh_grid": "continuous", "*": "none"},
        options={"stripe_period_nm": {"default": 200.0, "lo": 10.0, "hi": 1e4, "doc": "period"}},
    )
    def make(holder, film, options):
        period = options.get("stripe_period_nm") / 1000.0
        return ThicknessPreparation(
            lambda x, y: 30.0 * (np.mod(x, period) < 0.5 * period), material="gold", mean_nm=15.0
        )

    yield make
    unregister_preparation("test_stripes")


def test_plugin_preparation_options_validate_and_clamp(stripes):
    o = SpecimenOptions.from_dict({"stripe_period_nm": 5.0})
    assert o.get("stripe_period_nm") == 10.0  # clamped to lo
    assert SpecimenOptions().get("stripe_period_nm") == 200.0  # declared default
    d = SpecimenOptions.describe()
    assert d["stripe_period_nm"]["preparation"] == "test_stripes"
    with pytest.raises(KeyError):
        SpecimenOptions.from_dict({"no_such_option": 1})


def test_plugin_film_default_and_render(stripes):
    cfg = SpecimenConfig(preparation="test_stripes", options={"stripe_period_nm": 100.0})
    assert cfg.resolved_film() == "continuous"
    assert SpecimenConfig(holder="waffle_grid", preparation="test_stripes").resolved_film() == "none"
    sp = Specimen(cfg)
    x, y = sp.home_um()
    fm = sp.rasterize(ViewWindow(center_um=(x, y), pixel_um=0.005, shape=(64, 64)))
    t = fm.thickness_nm
    # 100 nm stripes at 5 nm/px: alternating 30 nm gold over the film
    assert t.max() - t.min() > 20.0
    assert (fm.material_id == material_by_name("gold")).any()


def test_plugin_option_change_live(stripes):
    sp = Specimen(SpecimenConfig(preparation="test_stripes"))
    sp.set_options(stripe_period_nm=400.0)
    assert sp.options.get("stripe_period_nm") == 400.0
    assert sp.config.options["stripe_period_nm"] == 400.0


def test_duplicate_registration_refused(stripes):
    with pytest.raises(ValueError, match="already registered"):
        register_preparation("test_stripes", lambda h, f, o: None)


def test_plugin_cannot_shadow_a_builtin_option():
    with pytest.raises(ValueError, match="built-in"):
        register_preparation("bad", lambda h, f, o: None, options={"grain_size_nm": {"default": 1.0}})


def test_load_plugin_from_a_file(tmp_path):
    plugin = tmp_path / "my_plugin.py"
    plugin.write_text(
        "from de_twin.specimen import ThicknessPreparation, register_preparation\n"
        "@register_preparation('test_file_plugin', default_film='none')\n"
        "def make(holder, film, options):\n"
        "    return ThicknessPreparation(lambda x, y: 10.0 + 0 * x, material='carbon', mean_nm=10.0)\n"
    )
    try:
        load_plugin(plugin)
        load_plugin(plugin)  # twice is a no-op
        assert "test_file_plugin" in preparation_names()
        Specimen(SpecimenConfig(preparation="test_file_plugin"))
    finally:
        unregister_preparation("test_file_plugin")


def test_material_by_name():
    assert material_by_name("gold") == material_by_name("GOLD") == material_by_name("Gold")
    assert material_by_name("carbon") == material_by_name("amorphous_carbon")
    with pytest.raises(KeyError):
        material_by_name("unobtainium")


def test_thickness_map_from_an_array(tmp_path):
    img = np.zeros((40, 40))
    img[:, :20] = 1.0
    path = tmp_path / "half.npy"
    np.save(path, img)
    cfg = SpecimenConfig(
        preparation="thickness_map",
        film="none",
        options={
            "map_path": str(path),
            "map_pixel_nm": 5.0,
            "map_thickness_nm": 50.0,
            "map_material": "platinum",
        },
    )
    sp = Specimen(cfg)
    x, y = sp.home_um()
    fm = sp.rasterize(ViewWindow(center_um=(x, y), pixel_um=0.002, shape=(128, 128)))
    t = fm.thickness_nm
    assert t.max() == pytest.approx(50.0, abs=2.0)
    assert np.percentile(t, 10) < 5.0  # the empty half
