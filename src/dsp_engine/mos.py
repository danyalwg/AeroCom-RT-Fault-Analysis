from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


@dataclass(frozen=True)
class MOSTrial:
    sample_a_kind: str
    sample_b_kind: str

    def to_dict(self) -> dict[str, str]:
        return {
            "sample_a_kind": self.sample_a_kind,
            "sample_b_kind": self.sample_b_kind,
        }


def create_blinded_trial(run_id: str, participant_id: str) -> MOSTrial:
    digest = hashlib.sha256(
        f"{run_id}|{participant_id.strip().lower()}".encode("utf-8")
    ).digest()
    return (
        MOSTrial("enhanced", "original")
        if digest[0] % 2
        else MOSTrial("original", "enhanced")
    )


def _validate_score(value: int, name: str) -> int:
    v = int(value)
    if v not in range(1, 6):
        raise ValueError(f"{name} must be an integer from 1 to 5.")
    return v


def append_p835_rating(
    csv_path: Path,
    run_id: str,
    participant_id: str,
    trial: MOSTrial,
    *,
    a_sig: int,
    a_bak: int,
    a_ovrl: int,
    b_sig: int,
    b_bak: int,
    b_ovrl: int,
    notes: str = "",
) -> dict[str, Any]:
    """Store a blinded P.835-style SIG/BAK/OVRL rating for original and enhanced audio."""
    vals = {
        k: _validate_score(v, k)
        for k, v in {
            "a_sig": a_sig,
            "a_bak": a_bak,
            "a_ovrl": a_ovrl,
            "b_sig": b_sig,
            "b_bak": b_bak,
            "b_ovrl": b_ovrl,
        }.items()
    }
    a = {"sig": vals["a_sig"], "bak": vals["a_bak"], "ovrl": vals["a_ovrl"]}
    b = {"sig": vals["b_sig"], "bak": vals["b_bak"], "ovrl": vals["b_ovrl"]}
    original = a if trial.sample_a_kind == "original" else b
    enhanced = a if trial.sample_a_kind == "enhanced" else b
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "participant_id": participant_id.strip() or "anonymous",
        "sample_a_kind": trial.sample_a_kind,
        "sample_b_kind": trial.sample_b_kind,
        **vals,
        "original_sig": original["sig"],
        "original_bak": original["bak"],
        "original_ovrl": original["ovrl"],
        "enhanced_sig": enhanced["sig"],
        "enhanced_bak": enhanced["bak"],
        "enhanced_ovrl": enhanced["ovrl"],
        "notes": notes.strip(),
    }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return row


def append_mos_rating(
    csv_path: Path,
    run_id: str,
    participant_id: str,
    trial: MOSTrial,
    rating_a: int,
    rating_b: int,
    notes: str = "",
) -> dict[str, Any]:
    """Backward-compatible overall-MOS wrapper for older integrations."""
    return append_p835_rating(
        csv_path,
        run_id,
        participant_id,
        trial,
        a_sig=rating_a,
        a_bak=rating_a,
        a_ovrl=rating_a,
        b_sig=rating_b,
        b_bak=rating_b,
        b_ovrl=rating_b,
        notes=notes,
    )


def summarize_mos(csv_path: Path, run_id: str | None = None) -> dict[str, Any]:
    if not csv_path.exists():
        return {"count": 0, "dimensions": {}}
    rows = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if run_id is None or row.get("run_id") == run_id:
                rows.append(row)
    if not rows:
        return {"count": 0, "dimensions": {}}
    dims = {}
    for dim in ("sig", "bak", "ovrl"):
        orig = [
            float(r.get(f"original_{dim}", r.get("original_rating", 0))) for r in rows
        ]
        enh = [
            float(r.get(f"enhanced_{dim}", r.get("enhanced_rating", 0))) for r in rows
        ]
        dims[dim] = {
            "original_mean": mean(orig),
            "original_std": pstdev(orig) if len(orig) > 1 else 0.0,
            "enhanced_mean": mean(enh),
            "enhanced_std": pstdev(enh) if len(enh) > 1 else 0.0,
            "improvement": mean(enh) - mean(orig),
        }
    # Keep old summary keys mapped to OVRL for compatibility.
    ov = dims["ovrl"]
    return {
        "count": len(rows),
        "dimensions": dims,
        "original_mean": ov["original_mean"],
        "enhanced_mean": ov["enhanced_mean"],
        "improvement": ov["improvement"],
    }


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Summarize AeroCom human P.835-style ratings."
    )
    parser.add_argument("csv", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    print(json.dumps(summarize_mos(args.csv, args.run_id), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
