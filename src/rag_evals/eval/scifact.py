"""BEIR SciFact loader: 5,183 abstracts, 300 test claims with expert relevance labels.

Source: https://github.com/beir-cellar/beir (CC BY-SA 4.0 via the original SciFact release).
"""

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"


@dataclass(frozen=True)
class Corpus:
    docs: dict[str, tuple[str, str]]  # id -> (title, text)
    queries: dict[str, str]  # id -> text
    qrels: dict[str, set[str]]  # query id -> relevant doc ids


def download(dest: Path) -> Path:
    target = dest / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SCIFACT_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            resolved = (dest / member).resolve()
            if not resolved.is_relative_to(dest.resolve()):
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(dest)
    return target


def load(root: Path, split: str = "test") -> Corpus:
    docs: dict[str, tuple[str, str]] = {}
    with (root / "corpus.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            docs[str(row["_id"])] = (row.get("title", ""), row["text"])
    queries: dict[str, str] = {}
    with (root / "queries.jsonl").open() as fh:
        for line in fh:
            row = json.loads(line)
            queries[str(row["_id"])] = row["text"]
    qrels: dict[str, set[str]] = {}
    with (root / "qrels" / f"{split}.tsv").open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if int(row["score"]) > 0:
                qrels.setdefault(str(row["query-id"]), set()).add(str(row["corpus-id"]))
    return Corpus(docs=docs, queries={q: queries[q] for q in qrels}, qrels=qrels)
