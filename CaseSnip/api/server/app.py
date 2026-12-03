"""CaseSnip model service. The website calls it from the browser.

    POST /api/analyse   a judgment PDF (multipart: file, top_k, long_docs). The reply is
                        two JSON lines: the ratio paragraphs and the outcome first, then
                        {"areas": ...}, which takes longer
    GET  /api/sample    the bundled sample result
    GET  /api/health    whether the models are loaded

An upload is checked, written to a temporary file, read once and deleted.
"""
import asyncio
import json
import logging
import os
import re
import tempfile
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from casesnip.areas import AreasPredictor, assemble_areas, citation_evidence
from casesnip.layers import load_tokenizer
from casesnip.outcome import OutcomePredictor, decide_outcome
from casesnip.ratio import NoParagraphs, RatioPredictor
from casesnip.text import MIN_TEXT_CHARS, NoText, extract_text, pdf_title
from casesnip.title import case_title

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "server", "sample-result.json")
SITE_URL = os.environ.get("RATIO_SITE_URL", "https://casesnip.vercel.app")
# the site on Vercel (production and preview addresses) and the local preview server
ORIGIN_REGEX = os.environ.get(
    "RATIO_ORIGIN_REGEX",
    r"https://casesnip(-[a-z0-9-]+)*\.vercel\.app|http://(127\.0\.0\.1|localhost):8766")
W = os.path.join(ROOT, "weights")
RATIO_WEIGHTS = os.environ.get("RATIO_WEIGHTS", os.path.join(W, "o3_ratio_integral_lex_s101_fp32.pt"))
OUTCOME_WEIGHTS = os.environ.get("RATIO_O1_WEIGHTS", os.path.join(W, "o1_outcome_integral_hidden1_fp32.pt"))
AREAS_WEIGHTS = os.environ.get("RATIO_O2_WEIGHTS", os.path.join(W, "o2_areas_integral_pars_s101_fp32.pt"))
AREAS_THRESHOLDS = os.environ.get("RATIO_O2_THRESHOLDS", os.path.join(W, "o2_thresholds.json"))

MAX_BYTES = 20 * 1024 * 1024
MAX_BODY = MAX_BYTES + 256 * 1024          # the file plus multipart overhead
MAX_WAITING = int(os.environ.get("RATIO_MAX_WAITING", "4"))
RATE_LIMIT = int(os.environ.get("RATIO_RATE_LIMIT", "10"))       # analyses per client ...
RATE_WINDOW = int(os.environ.get("RATIO_RATE_WINDOW", "600"))    # ... in this many seconds
# proxies in front of the server that add to X-Forwarded-For
PROXY_HOPS = int(os.environ.get("RATIO_PROXY_HOPS", "1"))

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
    "Strict-Transport-Security": "max-age=31536000",
}
WARM_UP = "\n".join(f"{i}. The court considered the submissions made on behalf of the parties "
                    f"and the evidence on record in this matter at some length." for i in range(1, 9))

log = logging.getLogger("ratio")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def cpu_budget():
    """CPUs this container may use. Inside a container os.cpu_count() reports the host's
    cores, and starting that many threads makes inference much slower."""
    if os.environ.get("RATIO_THREADS", "").isdigit():
        return max(1, int(os.environ["RATIO_THREADS"]))
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:   # cgroup v2: "200000 100000" means 2 CPUs
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if quota != "max":
            n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        try:   # cgroup v1
            quota = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
            period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
            if quota > 0:
                n = min(n, max(1, round(quota / period)))
        except (OSError, ValueError):
            pass
    return max(1, min(n, 8))


class Models:
    """The three models. Only the ratio extractor is required: if the outcome or areas
    model fails to load, the site still gets the ratio paragraphs."""

    def __init__(self):
        self.ratio = None
        self.outcome = None
        self.areas = None
        self.error = None

    def load(self):
        threads = cpu_budget()
        torch.set_num_threads(threads)
        log.info("using %d CPU threads", threads)
        tokenizer = load_tokenizer()
        t0 = time.perf_counter()
        self.ratio = RatioPredictor(RATIO_WEIGHTS, tokenizer)
        self.ratio.predict(WARM_UP)   # the first call is slow, so make it before any visitor does
        log.info("ratio model loaded in %.1f s", time.perf_counter() - t0)
        for name, build in (("outcome", lambda: OutcomePredictor(OUTCOME_WEIGHTS, tokenizer)),
                            ("areas", lambda: AreasPredictor(AREAS_WEIGHTS, AREAS_THRESHOLDS, tokenizer))):
            t0 = time.perf_counter()
            try:
                setattr(self, name, build())
                log.info("%s model loaded in %.1f s", name, time.perf_counter() - t0)
            except Exception:
                log.exception("%s model failed to load; continuing without it", name)
        if self.outcome:
            self.outcome.predict(WARM_UP)
        if self.areas:
            self.areas.probs(WARM_UP)

    def read(self, path, top_k, long_docs):
        """The ratio paragraphs, case title and outcome for one PDF, and its text."""
        text = extract_text(path)
        if len(text) < MIN_TEXT_CHARS:
            raise NoText("no extractable text")
        result = self.ratio.predict(text, top_k, long_docs)
        result["case"] = case_title(text, pdf_title(path))
        try:
            result["outcome"] = decide_outcome(text, self.outcome.predict if self.outcome else None)
        except Exception as e:
            log.error("outcome model failed: %s", type(e).__name__)
            result["outcome"] = decide_outcome(text, None)
        return result, text

    def read_areas(self, text):
        """The areas of law with their citations, or None."""
        if not (self.areas and text):
            return None
        try:
            probs = self.areas.probs(text)
            return assemble_areas(probs, self.areas.thresholds, citation_evidence(text)) if probs else None
        except Exception as e:
            log.error("areas model failed: %s", type(e).__name__)
            return None


models = Models()


@asynccontextmanager
async def lifespan(app):
    try:
        await run_in_threadpool(models.load)
    except Exception as e:   # keep serving; /api/analyse reports the problem
        models.error = type(e).__name__
        log.exception("model failed to load")
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def error(status, code, message):
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status,
                        headers={"Cache-Control": "no-store"})


def client_ip(request):
    # Each proxy appends the address it received the request from, so only the entries on
    # the right were added by our own proxies. Anything further left can be forged.
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    if PROXY_HOPS and len(hops) >= PROXY_HOPS:
        return hops[-PROXY_HOPS]
    return request.client.host if request.client else "unknown"


class RateLimiter:
    def __init__(self, limit, window):
        self.limit, self.window = limit, window
        self.hits = defaultdict(deque)

    def allow(self, key):
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        if len(self.hits) > 10000:   # drop clients that have gone quiet
            for k in [k for k, v in self.hits.items() if not v or now - v[-1] > self.window]:
                del self.hits[k]
        return True


limiter = RateLimiter(RATE_LIMIT, RATE_WINDOW)
slot = asyncio.Semaphore(1)       # one judgment at a time
waiting = 0


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.url.path == "/api/analyse" and request.method == "POST":
        size = request.headers.get("content-length")
        if size is None:
            return error(411, "INTERNAL", "Upload size missing.")
        if not size.isdigit() or int(size) > MAX_BODY:
            return error(413, "TOO_LARGE", "This file is larger than 20 MB.")
    response = await call_next(request)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def display_name(name):
    """The uploaded file's name without any path or control characters."""
    base = re.split(r"[\\/]", name or "")[-1]
    base = re.sub(r"[\x00-\x1f\x7f]", "", base).strip()
    return (base or "judgment.pdf")[:160]


@app.get("/", response_class=HTMLResponse)
async def home():
    return (f'<!doctype html><meta charset="utf-8"><title>CaseSnip API</title>'
            f'<p>This is the CaseSnip model service. The website is at '
            f'<a href="{SITE_URL}">{SITE_URL}</a>.</p>')


@app.get("/api/health")
async def health():
    return {"status": "ok", "model": models.ratio is not None,
            "models": {"ratio": models.ratio is not None, "outcome": models.outcome is not None,
                       "areas": models.areas is not None}}


@app.get("/api/sample")
async def sample():
    return FileResponse(SAMPLE, media_type="application/json")


@app.post("/api/analyse")
async def analyse(request: Request, file: UploadFile = File(...),
                  top_k: int = Form(3), long_docs: str = Form("window")):
    global waiting
    if models.ratio is None:
        return error(503, "INTERNAL", "The model is not available right now.")
    if not limiter.allow(client_ip(request)):
        return error(429, "BUSY", "Too many requests. Please try again in a few minutes.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return error(413, "TOO_LARGE", "This file is larger than 20 MB.")
    if not data.startswith(b"%PDF-"):
        return error(415, "NOT_PDF", "Please choose a PDF file.")
    top_k = min(5, max(1, int(top_k)))
    long_docs = long_docs if long_docs in ("window", "first") else "window"
    if waiting >= MAX_WAITING:
        return error(429, "BUSY", "Several people are using CaseSnip right now.")

    waiting += 1
    queued = True
    t0 = time.perf_counter()
    path = None
    try:
        async with slot:
            waiting -= 1
            queued = False
            fd, path = tempfile.mkstemp(suffix=".pdf")
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            del data
            result, text = await run_in_threadpool(models.read, path, top_k, long_docs)
    except NoText:
        return error(422, "NO_TEXT", "No extractable text in this PDF.")
    except NoParagraphs:
        return error(422, "NO_PARAGRAPHS", "Not enough paragraphs to analyse.")
    except ValueError as e:
        log.warning("analyse rejected: %s", type(e).__name__)
        return error(422, "NO_PARAGRAPHS", "This document could not be analysed.")
    except Exception as e:
        log.error("analyse failed: %s", type(e).__name__)
        return error(500, "INTERNAL", "Something went wrong on our side.")
    finally:
        if queued:
            waiting -= 1
        if path and os.path.exists(path):
            os.remove(path)
    result = {"file": display_name(file.filename), **result, "areas_pending": True}
    log.info("analysed %d paragraphs in %.1f s", result["document"]["n_paragraphs"], time.perf_counter() - t0)

    async def lines():
        # The areas step waits for the CPU like any other job. Only the text is kept until
        # it has run; the upload is already deleted.
        yield json.dumps(result) + "\n"
        async with slot:
            areas = await run_in_threadpool(models.read_areas, text)
        yield json.dumps({"areas": areas}) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store"})


# added last so that it is outermost: early rejections (411, 413) then carry CORS headers too
app.add_middleware(CORSMiddleware, allow_origin_regex=ORIGIN_REGEX, allow_methods=["GET", "POST"],
                   allow_headers=["*"], allow_credentials=False, max_age=600)
