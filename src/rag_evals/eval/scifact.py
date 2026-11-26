"""BEIR SciFact loader: 5,183 abstracts, 300 test claims with expert relevance labels.

Source: https://github.com/beir-cellar/beir (CC BY-SA 4.0 via the original SciFact release).

The canonical zip lives on a university server that is sometimes unreachable,
so the download falls back to the BEIR mirror on Hugging Face and writes the
same on-disk layout (corpus.jsonl, queries.jsonl, qrels/test.tsv).
"""

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
HF_BASE = "https://huggingface.co/datasets/BeIR"
HF_FILES = {
    "corpus": f"{HF_BASE}/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet",
    "queries": f"{HF_BASE}/scifact/resolve/main/queries/queries-00000-of-00001.parquet",
}
HF_QRELS = f"{HF_BASE}/scifact-qrels/resolve/main/{{split}}.tsv"


@dataclass(frozen=True)
class Corpus:
    docs: dict[str, tuple[str, str]]  # id -> (title, text)
    queries: dict[str, str]  # id -> text
    qrels: dict[str, set[str]]  # query id -> relevant doc ids


def _fetch(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data: bytes = resp.read()
    return data


def _from_ukp(dest: Path) -> None:
    with zipfile.ZipFile(io.BytesIO(_fetch(SCIFACT_URL, timeout=30))) as zf:
        for member in zf.namelist():
            if not (dest / member).resolve().is_relative_to(dest.resolve()):
                raise ValueError(f"unsafe path in archive: {member}")
        zf.extractall(dest)


def _parquet_to_jsonl(payload: bytes, target: Path) -> int:
    import pyarrow.parquet as pq

    rows = pq.read_table(io.BytesIO(payload)).to_pylist()
    with target.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({"_id": str(row["_id"]), "title": row.get("title") or "", "text": row["text"]}) + "\n")
    return len(rows)


def _from_hugging_face(target: Path) -> None:
    (target / "qrels").mkdir(parents=True, exist_ok=True)
    _parquet_to_jsonl(_fetch(HF_FILES["corpus"], timeout=120), target / "corpus.jsonl")
    _parquet_to_jsonl(_fetch(HF_FILES["queries"], timeout=120), target / "queries.jsonl")


def download(dest: Path, splits: tuple[str, ...] = ("test",)) -> Path:
    target = dest / "scifact"
    if not (target / "corpus.jsonl").exists():
        dest.mkdir(parents=True, exist_ok=True)
        try:
            _from_ukp(dest)
        except OSError as exc:
            print(f"SciFact zip unavailable ({exc}); using the Hugging Face mirror")
            _from_hugging_face(target)
    for split in splits:
        qrels = target / "qrels" / f"{split}.tsv"
        if not qrels.exists():
            qrels.parent.mkdir(parents=True, exist_ok=True)
            qrels.write_bytes(_fetch(HF_QRELS.format(split=split), timeout=120))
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
