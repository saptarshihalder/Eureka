"""Run the Archaeology Stack over a raw JSONL corpus.

    python scripts/run_firewall.py data/raw/pg19_demo.jsonl data/clean/pg19_demo_dated.jsonl
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hindsight.data.document import load_jsonl, save_jsonl  # noqa: E402
from hindsight.data.firewall import report_markdown, run_firewall  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
docs = load_jsonl(src)
docs, rep = run_firewall(docs)
save_jsonl(docs, dst)
md = report_markdown(rep)
Path(dst).with_suffix(".report.md").write_text(md)
Path(dst).with_suffix(".report.json").write_text(json.dumps(rep.__dict__, indent=1, default=str))
print(md)
print(collections.Counter(d.decision for d in docs))
