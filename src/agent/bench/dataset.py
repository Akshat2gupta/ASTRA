"""SWE-bench datasets, fetched from the Hugging Face datasets server and cached as JSONL.

Each instance carries the gold patch and the hidden tests (FAIL_TO_PASS etc.).
Those are for grading only: the agent only ever sees `problem_statement`.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import httpx

DATASETS = {
    "lite": "princeton-nlp/SWE-bench_Lite",
    "verified": "princeton-nlp/SWE-bench_Verified",
}
ROWS_API = "https://datasets-server.huggingface.co/rows"
PAGE = 100  # the rows API's maximum page size


@dataclass
class Instance:
    instance_id: str
    repo: str
    base_commit: str
    version: str
    problem_statement: str
    hints_text: str = ""

    @classmethod
    def from_row(cls, row: dict) -> "Instance":
        return cls(row["instance_id"], row["repo"], row["base_commit"], str(row.get("version") or ""),
                   row["problem_statement"], row.get("hints_text") or "")


def dataset_id(name: str) -> str:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose one of {', '.join(DATASETS)}")
    return DATASETS[name]


def fetch_rows(name: str, transport: httpx.BaseTransport | None = None) -> list[dict]:
    rows: list[dict] = []
    with httpx.Client(timeout=60, transport=transport) as http:
        total = None
        while total is None or len(rows) < total:
            resp = http.get(ROWS_API, params={"dataset": dataset_id(name), "config": "default", "split": "test",
                                              "offset": len(rows), "length": PAGE})
            resp.raise_for_status()
            data = resp.json()
            total = data["num_rows_total"]
            page = [r["row"] for r in data["rows"]]
            if not page:
                break
            rows += page
    return rows


def load(name: str, cache_dir: Path, transport: httpx.BaseTransport | None = None) -> list[Instance]:
    cache = cache_dir / f"swe-bench-{name}.jsonl"
    if not cache.exists():
        rows = fetch_rows(name, transport)
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(cache)
    return [Instance.from_row(json.loads(line)) for line in cache.read_text(encoding="utf-8").splitlines() if line]


def select(instances: list[Instance], ids: list[str] | None = None, repos: list[str] | None = None,
           limit: int | None = None, seed: int | None = None) -> list[Instance]:
    """Filter by instance id or repo, then optionally take a random (seeded) or leading sample."""
    chosen = instances
    if ids:
        wanted = set(ids)
        missing = wanted - {i.instance_id for i in instances}
        if missing:
            raise ValueError(f"not in the dataset: {', '.join(sorted(missing))}")
        chosen = [i for i in chosen if i.instance_id in wanted]
    if repos:
        chosen = [i for i in chosen if i.repo in repos]
    if seed is not None:
        chosen = random.Random(seed).sample(chosen, len(chosen))
    return chosen[:limit] if limit else chosen
