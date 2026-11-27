"""Load the evaluation test set (JSONL)."""

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalItem:
    question: str
    expected_answer: str
    relevant_sources: list[str] = field(default_factory=list)  # file names and/or chunk ids

    @property
    def answerable(self) -> bool:
        return bool(self.relevant_sources)


def load_dataset(path: str | Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            items.append(EvalItem(row["question"], row["expected_answer"], list(row.get("relevant_sources", []))))
        except KeyError as exc:
            raise ValueError(f"{path}:{n} missing field {exc}") from exc
    return items
