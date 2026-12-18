"""Write docs/reference/specimens.md from the code: every specimen name, standard,
preparation and option, so the reference can never drift from what the twin accepts.

Run by conf.py on every docs build (and runnable on its own: python docs/gen_specimens.py).
"""

from __future__ import annotations

from pathlib import Path


def _cell(text) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def generate(out: Path) -> None:
    from de_twin.specimen import (
        CALIBRATION_STANDARDS,
        FILMS,
        HOLDERS,
        PATTERNS,
        PRESETS,
        SpecimenOptions,
        material_names,
        preparations,
    )
    from de_twin.specimen.bulk import BULK_PRESETS
    from de_twin.specimen.standards import PRODUCTS

    lines = [
        "# Specimen reference",
        "",
        "Every name `--specimen`, `DigitalTwin(specimen=…)`, `from_name` and the control panel",
        "accept, and every option a specimen file can set. Generated from the code on each docs",
        "build (`docs/gen_specimens.py`). See {doc}`../workflows/design_specimen` for how to use",
        "them.",
        "",
        "## Presets",
        "",
        "| Name | Holder | Preparation | Film | Changes from the defaults |",
        "|---|---|---|---|---|",
    ]
    for name, c in PRESETS.items():
        opts = ", ".join(f"`{k}={v}`" for k, v in c.options.items()) or "—"
        lines.append(f"| {_cell(name)} | {c.holder} | {c.preparation} | {c.resolved_film()} | {opts} |")

    lines += [
        "",
        "## Calibration standards (Ted Pella)",
        "",
        "Use the full name or just the product number (`--specimen 607`). *Published* is what",
        "the catalogue states; the twin models the specimen to match.",
        "",
        "| Product | Name | Family | Use | Published |",
        "|---|---|---|---|---|",
    ]
    for name, c in CALIBRATION_STANDARDS.items():
        p = PRODUCTS[str(c.options["standard"])]
        pub = "; ".join(f"{k}: {v}" for k, v in p.numbers.items()) or "—"
        lines.append(f"| {p.number} | {_cell(p.name)} | {_cell(p.family)} | {_cell(p.use)} | {_cell(pub)} |")

    lines += [
        "",
        "## Test patterns",
        "",
        "DE-Server's *Virtual Specimen* test-pattern names (the `Virtual Specimen - ` prefix is",
        "optional) and the legacy `*-Scan` names.",
        "",
    ]
    lines += [f"* {n}" for n in PATTERNS]
    if BULK_PRESETS:
        lines += ["", "## Bulk specimens (EBSD)", ""] + [f"* {n}" for n in BULK_PRESETS]

    lines += [
        "",
        "## Preparations",
        "",
        "What a specimen file's `preparation:` can be. Plugins add more ({doc}`../workflows/design_specimen`).",
        "",
        "| Preparation | What it is | Film for `auto` |",
        "|---|---|---|",
    ]
    for name, k in preparations().items():
        films = ", ".join(f"{h}: {f}" if h != "*" else f"otherwise {f}" for h, f in k.default_film.items())
        lines.append(f"| `{name}` | {_cell(k.doc)} | {_cell(films)} |")
    lines += [
        "",
        f"**Holders:** {', '.join(f'`{h}`' for h in HOLDERS)}.  ",
        f"**Films:** {', '.join(f'`{f}`' for f in FILMS)}.  ",
        f"**Materials** (for `map_material`, `thin_film_material`, ...): {', '.join(f'`{m}`' for m in material_names())}.",
        "",
        "## Options",
        "",
        "*Live* options change a running specimen in place; the others rebuild it (same seed,",
        "so the same specimen with the new setting).",
        "",
    ]
    group = None
    for name, spec in SpecimenOptions.describe().items():
        if spec.get("group") != group:
            group = spec.get("group")
            lines += [
                "",
                f"### {group.replace('_', ' ').capitalize()}",
                "",
                "| Option | Default | Range | Live | Meaning |",
                "|---|---|---|---|---|",
            ]
        if spec.get("choices"):
            rng = " / ".join(f"`{c}`" for c in spec["choices"])
        elif spec.get("lo") is not None or spec.get("hi") is not None:
            rng = f"{spec.get('lo')} … {spec.get('hi')}"
        else:
            rng = ""
        live = "" if spec.get("regenerates", True) else "yes"
        lines.append(f"| `{name}` | `{spec['default']!r}` | {rng} | {live} | {_cell(spec.get('doc', ''))} |")
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    if not out.exists() or out.read_text(encoding="utf-8") != text:
        out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    generate(Path(__file__).parent / "reference" / "specimens.md")
