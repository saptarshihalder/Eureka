"""How stable is the reward's ranking of ideas between two runs of the judge?

    python scripts/compare_panels.py [first.json] [second results.json]  ->  runs/demo/panel_stability.json

Each input is a file holding a list of panel rows ({"name", "label", "alpha", "alpha_struct"}),
either at its top level under "rows" or under "foresight_panel" (a results.json from run_demo.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def rows_of(path: Path) -> list[dict]:
    d = json.loads(path.read_text())
    return d.get("rows") or d["foresight_panel"]


def rank_of(rows: list[dict], key: str, label: str) -> int:
    order = sorted(rows, key=lambda r: -r[key])
    return 1 + [r["label"] for r in order].index(label)


def main() -> None:
    a_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "first_run" / "foresight_panel.json"
    b_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "runs" / "demo" / "results.json"
    a = {r["name"]: r for r in rows_of(a_path)}
    b = {r["name"]: r for r in rows_of(b_path)}
    names = [n for n in a if n in b]
    out = {"first": str(a_path.relative_to(ROOT)), "second": str(b_path.relative_to(ROOT)), "n_ideas": len(names)}
    for key, tag in (("alpha", "raw"), ("alpha_struct", "structural")):
        rho = spearmanr([a[n][key] for n in names], [b[n][key] for n in names]).statistic
        out[tag] = {"spearman": round(float(rho), 3),
                    "trend_rank_first": rank_of(list(a.values()), key, "trend"),
                    "trend_rank_second": rank_of(list(b.values()), key, "trend")}
    (ROOT / "runs" / "demo" / "panel_stability.json").write_text(json.dumps(out, indent=1))
    print(f"{len(names)} ideas in both runs")
    print("| reward | rank correlation between runs | trend follower, first run | trend follower, second run |")
    print("|---|---|---|---|")
    for tag in ("raw", "structural"):
        s = out[tag]
        print(f"| {tag} | {s['spearman']:.2f} | {s['trend_rank_first']} of {len(names)} | {s['trend_rank_second']} of {len(names)} |")


if __name__ == "__main__":
    main()
