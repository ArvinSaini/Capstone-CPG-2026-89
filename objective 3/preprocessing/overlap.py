"""Near-duplicate detection between two sets of judgments with word shingles."""
import hashlib
import re

_WORD = re.compile(r"[a-z0-9]+")


def _words(text):
    return _WORD.findall((text or "").lower())


def _h(gram):
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")


def shingle_hashes(text, n=8):
    w = _words(text)
    return {_h(" ".join(w[i:i + n])) for i in range(len(w) - n + 1)}


def sketch(text, n=8, k=200):
    return sorted(shingle_hashes(text, n))[:k]


class OverlapIndex:
    def __init__(self, docs, n=8, k=200):
        self.n = n
        self.size = {}
        self.postings = {}
        for doc_id, text in docs:
            if doc_id in self.size:
                raise ValueError(f"duplicate judgment ID {doc_id!r}: the sketches would merge")
            sk = sketch(text, n, k)
            self.size[doc_id] = len(sk)
            for h in sk:
                self.postings.setdefault(h, []).append(doc_id)

    def scan(self, text):
        w = _words(text)
        hits = {}
        seen = set()
        for i in range(len(w) - self.n + 1):
            h = _h(" ".join(w[i:i + self.n]))
            if h in seen:
                continue
            seen.add(h)
            for doc_id in self.postings.get(h, ()):
                hits[doc_id] = hits.get(doc_id, 0) + 1
        return {d: c / self.size[d] for d, c in hits.items() if self.size[d]}


def find_matches(index, corpus, threshold=0.5):
    out = []
    for key, split, text in corpus:
        for doc_id, share in index.scan(text).items():
            if share >= threshold:
                out.append({"legal_id": doc_id, "o3_doc": key, "o3_split": split,
                            "containment": round(share, 4)})
    return out
