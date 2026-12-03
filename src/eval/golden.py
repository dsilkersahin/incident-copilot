from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class GoldenItem:
    id: str
    type: str  # keyword | paraphrase | postmortem | safety | unanswerable
    question: str
    expected_sources: list[str] = field(default_factory=list)
    expected_section: str = ""
    expected_keywords: list[str] = field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.expected_sources)


def load_golden(path: str) -> list[GoldenItem]:
    with open(path, encoding="utf-8") as f:
        return [GoldenItem(**json.loads(line)) for line in f if line.strip()]
