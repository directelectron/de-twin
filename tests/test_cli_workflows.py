"""The command line's user workflows: list, specimen new/options/preview, snap options."""

from __future__ import annotations

import json

import pytest

from de_twin.cli import main
from de_twin.specimen import load_specimen


def test_list_includes_standards_and_preparations(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "Calibration standards" in out and "Ted Pella 607" in out
    assert "thickness_map" in out
    assert main(["list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert "calibration_standards" in data and "preparations" in data


def test_specimen_new_then_load(tmp_path, capsys):
    out = tmp_path / "my.yaml"
    assert main(["specimen", "new", str(out), "--from", "Apoferritin in ice"]) == 0
    cfg = load_specimen(out)
    assert cfg.preparation == "proteins"
    assert main(["specimen", "new", str(out)]) == 1  # refuses to overwrite
    assert main(["specimen", "new", str(out), "--preparation", "thickness_map", "--force"]) == 0
    assert load_specimen(out).preparation == "thickness_map"


def test_specimen_options(capsys):
    assert main(["specimen", "options", "--preparation", "proteins"]) == 0
    out = capsys.readouterr().out
    assert "protein_diameter_nm" in out and "particle_density_per_um2" not in out
    assert main(["specimen", "options", "--json"]) == 0
    assert "grain_size_nm" in json.loads(capsys.readouterr().out)


def test_specimen_preview(tmp_path, capsys):
    out = tmp_path / "o.png"
    assert main(["specimen", "preview", "Cross grating 2160 l/mm", "-o", str(out), "--size", "128"]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"


def test_snap_with_options_seed_and_full_stage(tmp_path, capsys):
    out = tmp_path / "s.png"
    rc = main(
        [
            "snap",
            "--camera",
            "DESim",
            "--specimen",
            "Dense Au on holey C",
            "--specimen-option",
            "particle_density_per_um2=60",
            "--specimen-seed",
            "3",
            "--stage",
            "1,2,0,5",
            "--exposure",
            "0.02",
            "--out",
            str(out),
        ]
    )
    assert rc == 0 and out.read_bytes()[:4] == b"\x89PNG"


def test_bad_specimen_option_names_it():
    with pytest.raises(KeyError, match="nope"):
        main(["snap", "--camera", "DESim", "--specimen-option", "nope=1", "--out", "x.npy"])
