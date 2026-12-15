"""The Document record that flows through the firewall and into era shards."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass
class Person:
    name: str
    birth: int | None = None
    death: int | None = None
    role: str = "author"  # author | translator | editor | contributor | ...


@dataclass
class Document:
    doc_id: str
    text: str
    claimed_year: int | None            # what the catalogue says
    title: str = ""
    people: list[Person] = field(default_factory=list)
    lang: str = "en"
    source: str = ""
    license: str = ""
    subjects: str = ""
    year: int | None = None             # resolved by the firewall (never earlier than evidence allows)
    decision: str = "pending"           # accept | redate | quarantine
    flags: list[str] = field(default_factory=list)
    evidence: dict = field(default_factory=dict)

    @property
    def authors(self) -> list[Person]:
        return [p for p in self.people if p.role == "author"]

    @property
    def translators(self) -> list[Person]:
        return [p for p in self.people if p.role in ("translator", "editor")]

    def to_json(self, with_text: bool = True) -> str:
        d = asdict(self)
        if not with_text:
            d.pop("text")
        return json.dumps(d, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        d = dict(d)
        d["people"] = [Person(**p) for p in d.get("people", [])]
        return cls(**d)


def save_jsonl(docs: Iterable[Document], path: str | Path, with_text: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.to_json(with_text) + "\n")


def load_jsonl(path: str | Path) -> list[Document]:
    return list(iter_jsonl(path))


def iter_jsonl(path: str | Path) -> Iterator[Document]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Document.from_dict(json.loads(line))
