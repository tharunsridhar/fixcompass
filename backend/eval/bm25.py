"""Rank the files of one commit against an issue by keywords. No model is used."""

import json
import re
import sqlite3
import subprocess
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import config
from rank_bm25 import BM25Okapi

MAX_FILE_BYTES = 200_000  # starting value
TOKENIZER_VERSION = 1  # change it whenever tokenize changes, so old cache entries are not used
CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, with camelCase and snake_case split apart."""
    return [part.lower() for chunk in re.findall(r"[^\W_]+", text) for part in CAMEL.split(chunk) if part]


def _git(repo_dir: str, *args: str, data: bytes | None = None) -> bytes:
    done = subprocess.run(["git", "-C", repo_dir, *args], input=data, capture_output=True)
    if done.returncode != 0:
        raise ValueError(f"git {args[0]} failed: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def list_blobs(repo_dir: str, sha: str) -> list[tuple[str, str]]:
    """(path, blob id) for every ordinary file small enough to rank. Links are left out."""
    if not re.fullmatch(r"[0-9a-fA-F]{40}", sha):
        raise ValueError("A commit id must be 40 hexadecimal characters.")
    found = []
    for entry in _git(repo_dir, "ls-tree", "-r", "-l", "-z", "--full-tree", sha).split(b"\0"):
        if not entry:
            continue
        details, path = entry.split(b"\t", 1)
        mode, kind, blob, size = details.split()
        if kind == b"blob" and mode != b"120000" and int(size) <= MAX_FILE_BYTES:
            found.append((path.decode("utf-8", "replace"), blob.decode("ascii")))
    return found


def read_blobs(repo_dir: str, blobs: list[str]) -> dict[str, bytes]:
    """Read many files with a single git process."""
    output = _git(repo_dir, "cat-file", "--batch", data="".join(f"{blob}\n" for blob in blobs).encode())
    contents, position = {}, 0
    for blob in blobs:
        end = output.index(b"\n", position)
        header = output[position:end].split()
        if len(header) != 3:
            raise ValueError(f"git could not read the file {blob}")
        size = int(header[2])
        contents[blob] = output[end + 1 : end + 1 + size]
        position = end + 2 + size
    return contents


def _tokens_for(repo_dir: str, blobs: list[str], cache_dir: Path) -> dict[str, list[str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_dir / f"tokens-v{TOKENIZER_VERSION}.sqlite")) as database:
        database.execute("CREATE TABLE IF NOT EXISTS tokens (blob TEXT PRIMARY KEY, words TEXT NOT NULL)")
        found: dict[str, list[str]] = {}
        missing = []
        for blob in dict.fromkeys(blobs):
            row = database.execute("SELECT words FROM tokens WHERE blob = ?", (blob,)).fetchone()
            if row is None:
                missing.append(blob)
            else:
                found[blob] = json.loads(row[0])
        if missing:
            for blob, content in read_blobs(repo_dir, missing).items():
                binary = b"\0" in content
                found[blob] = [] if binary else tokenize(content.decode("utf-8", "replace"))
                database.execute(
                    "INSERT OR REPLACE INTO tokens VALUES (?, ?)", (blob, json.dumps(found[blob]))
                )
            database.commit()
    return found


@dataclass
class Index:
    paths: list[str]
    words: list[set[str]]
    model: BM25Okapi | None


@lru_cache(maxsize=4)
def build_index(repo_dir: str, sha: str, cache_dir: Path) -> Index:
    files = list_blobs(repo_dir, sha)
    tokens = _tokens_for(repo_dir, [blob for _, blob in files], cache_dir)
    ranked = [(path, tokens[blob]) for path, blob in files if tokens[blob]]
    model = BM25Okapi([words for _, words in ranked]) if ranked else None
    return Index([path for path, _ in ranked], [set(words) for _, words in ranked], model)


def rank_files(
    repo_dir: str | Path,
    sha: str,
    query: str,
    k: int = 5,
    *,
    cache_dir: Path | None = None,
    keep: Callable[[str], bool] | None = None,
) -> list[str]:
    """The k files of commit sha that match the query best, best first. keep limits which may be named."""
    index = build_index(str(repo_dir), sha, Path(cache_dir or config.CACHE_DIR).resolve())
    wanted = tokenize(query)
    if index.model is None or not wanted:
        return []
    scores = index.model.get_scores(wanted)
    distinct = set(wanted)
    # In a very small repository BM25 can score every file zero, so shared words break ties.
    order = sorted(
        (i for i, path in enumerate(index.paths) if keep is None or keep(path)),
        key=lambda i: (-scores[i], -len(distinct & index.words[i]), index.paths[i]),
    )
    return [index.paths[i] for i in order[:k]]
