"""Knowledge base loading, chunking, and BM25 retrieval.

The Data Retriever agent owns *query strategy*; this module owns *search*.
Keeping the ranking maths in plain Python means it is deterministic, unit
testable without an API key, and cheap enough to call several times per turn.

Chunking assumes the markdown-ish layout of ``knowledge_base.txt``:

    # Document Title
    ## Section Heading
    A paragraph.

    Another paragraph.

One chunk per paragraph, tagged with its section, which gives the Report
Generator something concrete to cite.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# BM25 free parameters. k1 controls term-frequency saturation, b controls how
# much a chunk is penalised for being long. These are the standard defaults and
# there is no tuning signal in a corpus this small that would justify moving
# them.
_K1 = 1.5
_B = 0.75

# Deliberately minimal: only words frequent enough to distort IDF on a corpus
# of a few dozen chunks. An aggressive list would strip meaningful policy terms.
_STOPWORDS = frozenset(
    """
    a an and are as at be been but by can do does for from had has have how i
    if in into is it its me my of on or our so than that the their them then
    there these they this to was were what when where which who why will with
    you your
    """.split()
)

# Keeps "4,500" and "99.5" intact — the knowledge base is full of thresholds
# and splitting them would make numeric questions unanswerable.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")

# Consonants English does not double before -ed/-ing. Porter's step-1b guard:
# without it, "called" -> "call" -> "cal" would stop matching "call".
_NO_UNDOUBLE = frozenset("lsz")


def _undouble(word: str) -> str:
    if len(word) > 2 and word[-1] == word[-2] and word[-1] not in _NO_UNDOUBLE:
        return word[:-1]
    return word


def stem(token: str) -> str:
    """Strip common English inflections so query and corpus wording can differ.

    A deliberately small subset of Porter: plurals, then -ing/-ed. It exists to
    close the gap between "hotel cap" and "Hotels are capped", which is the
    normal case for a question phrased in the user's own words rather than the
    handbook's.

    Not exhaustive — "handling"/"handle" and "approved"/"approval" still miss.
    Those residual gaps are why the Data Retriever is an agent that can
    reformulate a query rather than a single function call.
    """
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token

    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("s") and not token.endswith(("ss", "us")):
        token = token[:-1]

    if token.endswith("ing") and len(token) > 4:
        token = _undouble(token[:-3])
    elif token.endswith("ed") and len(token) > 3:
        token = _undouble(token[:-2])

    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation, drop stopwords, stem.

    Used for both indexing and querying — they must agree or nothing matches.
    """
    return [
        stem(token)
        for token in _TOKEN_RE.findall(text.lower())
        if token not in _STOPWORDS
    ]


@dataclass(frozen=True)
class Chunk:
    """One retrievable paragraph plus the headings it lives under."""

    chunk_id: str
    document: str
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.chunk_id}] {self.section}"


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def load_chunks(path: str | Path) -> list[Chunk]:
    """Parse a knowledge base file into paragraph chunks.

    Raises FileNotFoundError when the file is missing, rather than silently
    returning an empty corpus — a retriever that finds nothing because its
    corpus failed to load is a confusing failure to debug from the outside.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"knowledge base not found: {path}")

    document = path.stem
    section = "(unsectioned)"
    chunks: list[Chunk] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        # Join wrapped lines so a chunk is one clean paragraph of prose.
        text = " ".join(line.strip() for line in buffer).strip()
        buffer.clear()
        if text:
            chunks.append(
                Chunk(
                    chunk_id=f"S{len(chunks) + 1}",
                    document=document,
                    section=section,
                    text=text,
                )
            )

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()

        if not line:
            flush()
            continue

        if line.startswith("## "):
            flush()
            section = line[3:].strip()
            continue

        if line.startswith("# "):
            flush()
            document = line[2:].strip()
            continue

        buffer.append(line)

    flush()
    return chunks


class KnowledgeBase:
    """In-memory BM25 index over a list of chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        # Section headings are indexed with the body. "Travel Policy" often
        # appears only in the heading, and a question phrased as "what is the
        # travel policy" would otherwise score zero against every chunk.
        self._term_freqs: list[Counter[str]] = [
            Counter(tokenize(f"{c.section} {c.text}")) for c in chunks
        ]
        self._lengths = [sum(tf.values()) for tf in self._term_freqs]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._idf = self._compute_idf()

    @classmethod
    def from_file(cls, path: str | Path) -> "KnowledgeBase":
        return cls(load_chunks(path))

    @property
    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def outline(self) -> list[tuple[str, int]]:
        """Section names in document order, with paragraph counts.

        Shown to the Data Retriever so it plans queries against the corpus that
        exists rather than the one it imagines. Without this it has to guess the
        handbook's vocabulary — searching "Tokyo" when the text says "Japan".
        """
        counts: dict[str, int] = {}
        for chunk in self._chunks:
            counts[chunk.section] = counts.get(chunk.section, 0) + 1
        return list(counts.items())

    def _compute_idf(self) -> dict[str, float]:
        n = len(self._chunks)
        doc_freq: Counter[str] = Counter()
        for tf in self._term_freqs:
            doc_freq.update(tf.keys())

        # Standard BM25+ style IDF with a floor. Without the floor, a term
        # appearing in more than half the chunks gets a negative weight and can
        # actively push the right answer down the ranking.
        return {
            term: max(math.log((n - df + 0.5) / (df + 0.5) + 1.0), 0.01)
            for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int = 4) -> list[SearchHit]:
        """Return up to ``top_k`` hits ordered by descending BM25 score.

        Chunks scoring zero are dropped, so an off-topic question yields an
        empty list instead of confidently irrelevant text. That empty result is
        what lets the Report Generator say "not covered" honestly.
        """
        terms = tokenize(query)
        if not terms or not self._chunks:
            return []

        scored: list[SearchHit] = []
        for chunk, tf, length in zip(self._chunks, self._term_freqs, self._lengths):
            score = 0.0
            for term in terms:
                freq = tf.get(term)
                if not freq:
                    continue
                norm = freq + _K1 * (
                    1 - _B + _B * (length / self._avg_length if self._avg_length else 1.0)
                )
                score += self._idf.get(term, 0.0) * (freq * (_K1 + 1)) / norm
            if score > 0:
                scored.append(SearchHit(chunk=chunk, score=score))

        scored.sort(key=lambda hit: hit.score, reverse=True)
        return scored[:top_k]


def format_snippets(hits: list[SearchHit]) -> str:
    """Render hits as the raw context block passed between the two agents."""
    if not hits:
        return (
            "NO_MATCH: the knowledge base contains no passage matching this query. "
            "Try different keywords, or report that the topic is not covered."
        )

    return "\n\n".join(
        f"[{hit.chunk.chunk_id}] (section: {hit.chunk.section} | relevance: {hit.score:.2f})\n"
        f"{hit.chunk.text}"
        for hit in hits
    )
