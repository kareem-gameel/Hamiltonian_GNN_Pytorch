#!/usr/bin/env python3
"""Extract crystal geometries from CP2K input files.

Parses:
- &CELL with A/B/C lattice vectors
- &COORD ... SCALED T/F

Writes:
- geometry_manifest.jsonl
- geometry_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple


CELL_RE = re.compile(r"^\s*([ABC])\s+([-\dEe+.]+)\s+([-\dEe+.]+)\s+([-\dEe+.]+)\s*$")
COORD_LINE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z]?)\s+([-\dEe+.]+)\s+([-\dEe+.]+)\s+([-\dEe+.]+)\s*$")


def parse_cp2k_geometry(path: Path) -> Dict:
    lines = path.read_text().splitlines()
    cell: Dict[str, List[float]] = {}
    atoms: List[Dict] = []

    in_cell = False
    in_coord = False
    scaled = False

    for raw in lines:
        line = raw.strip()
        up = line.upper()

        if up.startswith("&CELL"):
            in_cell = True
            continue
        if up.startswith("&END CELL"):
            in_cell = False
            continue
        if up.startswith("&COORD"):
            in_coord = True
            continue
        if up.startswith("&END COORD"):
            in_coord = False
            continue

        if in_cell:
            m = CELL_RE.match(raw)
            if m:
                label = m.group(1)
                cell[label] = [float(m.group(2)), float(m.group(3)), float(m.group(4))]
            continue

        if in_coord:
            if up.startswith("SCALED"):
                parts = up.split()
                if len(parts) >= 2:
                    scaled = parts[1].startswith("T")
                continue
            m = COORD_LINE_RE.match(raw)
            if m:
                atoms.append(
                    {
                        "element": m.group(1),
                        "xyz": [float(m.group(2)), float(m.group(3)), float(m.group(4))],
                    }
                )

    missing = [k for k in ("A", "B", "C") if k not in cell]
    if missing:
        raise ValueError(f"{path}: missing cell vectors {missing}")
    if not atoms:
        raise ValueError(f"{path}: no coordinates found in &COORD")

    return {"cell": [cell["A"], cell["B"], cell["C"]], "coord_scaled": scaled, "atoms": atoms}


def cp2k_records(root: Path) -> List[Dict]:
    records: List[Dict] = []
    for p in sorted(root.rglob("*.cp2k")):
        rel = p.relative_to(root)
        parts = rel.parts
        if len(parts) < 3:
            # expected: <crystal>/<material>/<file>.cp2k
            continue
        crystal = parts[0]
        material = parts[1]
        geom = parse_cp2k_geometry(p)
        records.append(
            {
                "source_path": str(rel),
                "crystal": crystal,
                "material": material,
                "n_atoms": len(geom["atoms"]),
                "coord_scaled": geom["coord_scaled"],
                "cell": geom["cell"],
                "atoms": geom["atoms"],
            }
        )
    return records


def write_outputs(records: List[Dict], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "geometry_manifest.jsonl"
    csv_path = out_dir / "geometry_manifest.csv"

    with jsonl_path.open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "source_path",
                "crystal",
                "material",
                "n_atoms",
                "coord_scaled",
                "cell_A",
                "cell_B",
                "cell_C",
                "atoms_json",
            ]
        )
        for r in records:
            w.writerow(
                [
                    r["source_path"],
                    r["crystal"],
                    r["material"],
                    r["n_atoms"],
                    r["coord_scaled"],
                    json.dumps(r["cell"][0]),
                    json.dumps(r["cell"][1]),
                    json.dumps(r["cell"][2]),
                    json.dumps(r["atoms"]),
                ]
            )

    return jsonl_path, csv_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cp2k-root",
        required=True,
        help="Root containing crystal/material/*.cp2k (e.g., cp2k_zhb_geometries).",
    )
    ap.add_argument(
        "--out-dir",
        default=".",
        help="Output directory for geometry_manifest.jsonl/csv.",
    )
    args = ap.parse_args()

    root = Path(args.cp2k_root).resolve()
    out_dir = Path(args.out_dir).resolve()
    records = cp2k_records(root)
    if not records:
        raise RuntimeError(f"No CP2K files found under {root}")
    jsonl_path, csv_path = write_outputs(records, out_dir)
    print(f"[OK] Parsed {len(records)} CP2K geometries")
    print(f"[OK] Wrote {jsonl_path}")
    print(f"[OK] Wrote {csv_path}")


if __name__ == "__main__":
    main()
