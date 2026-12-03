"""PDF text extraction, PDF discovery, the stated-outcome rule and word chunking."""
import random
import re
from pathlib import Path

import numpy as np

try:
    import fitz
    PDF_BACKEND = "pymupdf"
except ImportError:
    PDF_BACKEND = None
    print("WARNING: PyMuPDF not found. Install it with: pip install pymupdf")


def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        if PDF_BACKEND == "pymupdf":
            import fitz
            doc = fitz.open(pdf_path)
            for page in doc:
                page_text = page.get_text()
                if page_text:
                    text += page_text + "\n"
            doc.close()
        else:
            raise RuntimeError("PyMuPDF not available.")
    except Exception as e:
        print(f"  [WARN] Could not read {pdf_path}: {e}")
    return text.strip()


def extract_judgment_label(text):
    tail = text[-500:].lower() if len(text) > 500 else text.lower()
    accept_patterns = [
        r"appeal\s+allowed\.", r"appeals\s+allowed\.", r"petition\s+allowed\.",
        r"petitions\s+allowed\.", r"appeal\s+accepted\.", r"appeals\s+accepted\.",
        r"petition\s+accepted\.", r"petitions\s+accepted\.",
        r"appeal\s+partly\s+allowed\.", r"appeals\s+partly\s+allowed\.",
    ]
    reject_patterns = [
        r"appeal\s+dismissed\.", r"appeals\s+dismissed\.", r"petition\s+dismissed\.",
        r"petitions\s+dismissed\.", r"appeal\s+rejected\.", r"appeals\s+rejected\.",
        r"petition\s+rejected\.", r"petitions\s+rejected\.",
        r"appeal\s+disposed\.", r"appeals\s+disposed\.",
        r"petition\s+disposed\.", r"petitions\s+disposed\.",
    ]
    for pattern in accept_patterns:
        if re.search(pattern, tail):
            return 1
    for pattern in reject_patterns:
        if re.search(pattern, tail):
            return 0

    tail_long = text[-3000:].lower() if len(text) > 3000 else text.lower()
    sentences = re.split(r'\.\s+', tail_long)
    sentences = [s for s in sentences if len(s) > 10]
    sentences.reverse()
    for sentence in sentences[:20]:
        has_appeal = bool(re.search(r'\b(appeal|petition|appeals|petitions)\b', sentence))
        has_not = bool(re.search(r'\b(not|no)\b', sentence))
        if not has_appeal:
            continue
        has_accept = bool(re.search(
            r'\b(allowed|accepted|granted|succeeded|succeeds|in favour of|favor of)\b', sentence))
        has_reject = bool(re.search(
            r'\b(dismissed|rejected|disposed|failed|fails|upheld|affirmed|lacks merit|devoid of merit)\b', sentence))
        if has_not and (has_accept or has_reject):
            continue
        if has_accept and not has_reject:
            return 1
        if has_reject and not has_accept:
            return 0
    return -1


class DataController:

    def __init__(self, max_files=None, year_range=(1950, 2026), months=None,
                 train_frac=0.80, val_frac=0.10, test_frac=0.10,
                 seed=42, min_text_length=50):
        self.max_files = max_files
        self.year_range = year_range
        self.months = months
        self.train_frac = train_frac
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.seed = seed
        self.min_text_length = min_text_length
        assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6

    def discover_pdfs(self, dataset_root):
        all_pdfs = []
        root = Path(dataset_root)
        if not root.exists():
            raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

        for year_dir in sorted(root.iterdir()):
            if not year_dir.is_dir():
                continue
            try:
                year = int(year_dir.name)
            except ValueError:
                continue
            if self.year_range is not None:
                if year < self.year_range[0] or year > self.year_range[1]:
                    continue
            for month_dir in sorted(year_dir.iterdir()):
                if not month_dir.is_dir():
                    continue
                try:
                    month = int(month_dir.name)
                except ValueError:
                    month = self._month_name_to_num(month_dir.name)
                    if month is None:
                        continue
                if self.months is not None and month not in self.months:
                    continue
                for pdf_path in sorted(month_dir.glob("*.pdf")):
                    all_pdfs.append(str(pdf_path))

        random.seed(self.seed)
        random.shuffle(all_pdfs)
        if self.max_files is not None:
            all_pdfs = all_pdfs[:self.max_files]
        print(f"[DataController] Discovered {len(all_pdfs)} PDFs "
              f"(max_files={self.max_files}, year_range={self.year_range}, months={self.months})")
        return all_pdfs

    @staticmethod
    def _month_name_to_num(name):
        import calendar
        name_lower = name.strip().lower()
        for i in range(1, 13):
            if (name_lower == calendar.month_name[i].lower()
                    or name_lower == calendar.month_abbr[i].lower()
                    or name_lower == str(i)
                    or name_lower == f"{i:02d}"):
                return i
        return None


def smart_split_chunks(text, max_chunks, chunk_size=400):
    words = text.split()
    raw_chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk.strip():
            raw_chunks.append(chunk)
    total = len(raw_chunks)
    if total <= max_chunks:
        return raw_chunks

    start_count = 2
    end_count = 5
    middle_count = max_chunks - start_count - end_count
    middle_start = start_count
    middle_end = total - end_count

    middle = []
    if middle_end > middle_start and middle_count > 0:
        indices = np.linspace(middle_start, middle_end - 1, middle_count, dtype=int)
        seen = set()
        for idx in indices:
            if idx not in seen:
                seen.add(idx)
                middle.append(raw_chunks[idx])

    selected = raw_chunks[:start_count] + middle + raw_chunks[-end_count:]
    selected = list(dict.fromkeys(selected))
    return selected[:max_chunks]
