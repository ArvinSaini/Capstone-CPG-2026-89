// CaseSnip front end.
// The API address is set in the page with <meta name="ratio-api" content="..."> ("same-origin"
// when the site and the API are served together). It cannot be changed from the address bar.
// With no address set, the site shows the bundled sample result (data/sample-result.json).

const API_SETTING = (document.querySelector('meta[name="ratio-api"]')?.content || '').trim();
const API = API_SETTING === 'same-origin' ? location.origin : API_SETTING.replace(/\/$/, '');

const MAX_BYTES = 20 * 1024 * 1024;
const TIMEOUT_MS = 330000;          // waking a sleeping model (up to ~4 min) plus the reading
const WAKE_MAX_MS = 240000;

// The model service sleeps when idle, so wake it only when the visitor is about to upload:
// opening the file picker, dragging a file over the folder, or choosing a file.
let woken = false;
function wakeModel() {
  if (!API || woken) return;
  woken = true;
  fetch(`${API}/api/health`, { cache: 'no-store' }).catch(() => {});
}
const SAMPLE_URL = 'data/sample-result.json';

const EVIDENCE = [   // measured on 973 Supreme Court test judgments
  { name: 'Read the last three paragraphs', spine: 'Last three', map: 0.314, p1: 12.7, colour: '#8a7b63' },
  { name: 'Most typical paragraphs (no training)', spine: 'Most typical', map: 0.321, p1: 23.3, colour: '#6f6a5c' },
  { name: 'Paragraphs read without context', spine: 'No context', map: 0.495, p1: 45.7, colour: '#3f5d6e' },
  { name: 'Attention-only variant', spine: 'Attention only', map: 0.513, p1: 48.3, colour: '#2B5343' },
  { name: 'CaseSnip', spine: 'CaseSnip', map: 0.514, p1: 48.6, colour: '#A9332B', ours: true },
];
const FLAG = ['var(--tape)', 'var(--green)', 'var(--brass)'];

const ERRORS = {
  NOT_PDF: 'Please choose a PDF file.',
  TOO_LARGE: 'This file is larger than 20 MB. Please upload a smaller PDF.',
  NO_TEXT: "We couldn't read any text in this PDF. It looks like a scanned image; run it through OCR first and upload the result.",
  NO_PARAGRAPHS: "We couldn't find enough paragraphs in this document to analyse.",
  TIMEOUT: 'This is taking longer than expected. Please try again in a minute.',
  BUSY: 'Several people are using CaseSnip right now. Please try again in a moment.',
  INTERNAL: 'Something went wrong on our side. Please try again in a minute.',
  NETWORK: "We couldn't reach the server. Check your connection and try again.",
};

const $ = (s, root = document) => root.querySelector(s);
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const html = document.documentElement;
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) node.append(c);
  return node;
}
const wait = (ms, signal) => new Promise((resolve, reject) => {
  const t = setTimeout(resolve, ms);
  signal?.addEventListener('abort', () => { clearTimeout(t); reject(new DOMException('cancelled', 'AbortError')); });
});

// judgment text helpers
const SMALL_WORDS = new Set(['and', 'of', 'the', 'vs', 'v', 'in', 'for', 'on', 'by', 'to', 'at']);

// "Ram_Rattan_And_Ors_vs_State_Of_Uttar_Pradesh_on_26_November,_1976.pdf" -> parts
function caseName(file) {
  const base = String(file || 'Judgment').split(/[\\/]/).pop().replace(/\.pdf$/i, '').replace(/_/g, ' ').trim();
  const m = base.match(/^(.*?)\s+on\s+(\d{1,2}\s+\w+,?\s+\d{4})$/i);
  const raw = m ? m[1] : base;
  const title = raw.split(' ').map((w, i) => (i && SMALL_WORDS.has(w.toLowerCase()) ? w.toLowerCase() : w)).join(' ');
  const parties = title.split(/\s+(?:vs\.?|v\.|versus)\s+/i);
  return {
    raw, title,
    parties: parties.length === 2 ? parties : null,
    date: m ? m[2].replace(/,?\s+(\d{4})$/, ', $1') : null,
    rawDate: m ? m[2] : null,
  };
}

// The title the server read from the PDF; the file name if it found none.
const titleOf = (d) => (d && d.case && typeof d.case.title === 'string' && d.case.title) || d?.file;

// Removes the page headers Indian Kanoon prints into its PDFs.
function cleaner(file) {
  const { raw, rawDate } = caseName(file);
  const esc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const pats = [/\s*Indian Kanoon\s*-\s*https?:\/\/indiankanoon\.org\/doc\/\d+\/?\s*\d*\s*/g];
  if (rawDate) pats.unshift(new RegExp(`\\s*${esc(raw)}\\s+on\\s+${esc(rawDate)}\\s+Indian Kanoon\\s*-\\s*https?:\\/\\/indiankanoon\\.org\\/doc\\/\\d+\\/?\\s*\\d*\\s*`, 'g'));
  return (text) => pats.reduce((t, p) => t.replace(p, ' '), String(text)).replace(/\s{2,}/g, ' ').trim();
}

function rels(paragraphs) {
  const s = paragraphs.map((p) => p.score).filter((x) => typeof x === 'number');
  const lo = Math.min(...s), hi = Math.max(...s);
  return paragraphs.map((p) => (typeof p.score !== 'number' ? null : hi > lo ? (p.score - lo) / (hi - lo) : 0.5));
}

// Build a log line from parts: plain strings, or ['b', text] for emphasis. No HTML.
function rich(parts) {
  const span = el('span');
  for (const part of [].concat(parts)) span.append(Array.isArray(part) ? el('b', { text: String(part[1]) }) : String(part));
  return span;
}
const flagList = (ratio) => ratio.map((r) => `¶${r.para_no}`).join(', ');

// Check the shape of a result before showing it (an odd reply must not break the page).
const okCites = (c) => Array.isArray(c) && c.every((x) => x && typeof x.name === 'string' && Number.isFinite(+x.count));
const okAreas = (a) => a == null || (typeof a === 'object' && Array.isArray(a.predicted)
  && a.predicted.every((x) => x && typeof x.area === 'string' && okCites(x.citations))
  && (a.also_cited == null || (Array.isArray(a.also_cited)
    && a.also_cited.every((x) => x && typeof x.area === 'string' && okCites(x.citations)))));

function validResult(d) {
  const okPara = (p) => p && typeof p.text === 'string' && Number.isFinite(+p.index);
  return d && typeof d === 'object' && d.document && Array.isArray(d.paragraphs) && d.paragraphs.every(okPara)
    && Array.isArray(d.ratio) && d.ratio.length > 0 && d.ratio.every((r) => okPara(r) && Number.isFinite(+r.rank))
    && d.summary && Array.isArray(d.summary.para_nos)
    && (d.outcome == null || typeof d.outcome === 'object') && okAreas(d.areas)
    && (d.case == null || (typeof d.case === 'object' && typeof d.case.title === 'string'));
}

// outcome and areas of law
const AREA_NAMES = {
  constitutional: 'Constitutional', criminal: 'Criminal', civil: 'Civil', tax: 'Tax', service: 'Service',
  property: 'Property', family: 'Family', corporate: 'Corporate', arbitration: 'Arbitration', consumer: 'Consumer',
};
const SHORT_NAMES = {
  ipc: 'IPC', crpc: 'CrPC', cpc: 'CPC', 'ni act': 'NI Act', 'mv act': 'MV Act', 'ndps act': 'NDPS Act',
  'pocso act': 'POCSO Act', pmla: 'PMLA', 'sarfaesi act': 'SARFAESI Act', ibc: 'IBC', uapa: 'UAPA',
  tada: 'TADA', pota: 'POTA', 'id act': 'ID Act',
};
const SMALL = new Set(['of', 'the', 'and', 'for', 'in', 'on', 'to']);
const titleCase = (t) => t.split(' ').map((w, i) => (i && SMALL.has(w) ? w : w.charAt(0).toUpperCase() + w.slice(1))).join(' ');
const areaName = (a) => AREA_NAMES[a] || titleCase(a);

// One piece of evidence, in words: what the judgment cites or names, and how often.
function evidence(c) {
  const n = `×${c.count}`;
  if (c.kind === 'article') return `Article ${c.name} ${n}`;
  if (c.kind === 'short') return `${SHORT_NAMES[c.name] || c.name.toUpperCase()} ${n}`;
  if (c.kind === 'office') return `${c.name === 'tax office' ? 'a tax authority named' : 'a company registrar or liquidator named'} ${n}`;
  if (c.kind === 'docket') return `filed as a ${c.name.split(' ')[0]} matter ${n}`;
  return `${titleCase(c.name)} ${n}`;
}

// The outcome: the judgment's own words, or the outcome model's guess, or nothing.
function outcomeOf(data) {
  const o = data.outcome;
  if (o && (o.source === 'judgment' || o.source === 'model') && (o.label === 'allowed' || o.label === 'dismissed')) {
    const what = /petition/i.test(o.evidence || '') ? 'Petition' : 'Appeal';
    if (o.source === 'judgment') {
      return { stamp: `${what} ${o.label}`, guess: false,
        line: o.evidence ? [['b', 'Outcome'], ' · the judgment ends: "', o.evidence, '"']
          : [['b', 'Outcome'], ' · stated at the end of the judgment'] };
    }
    const pct = Number.isFinite(+o.confidence) && o.confidence !== null ? ` (${Math.round(o.confidence * 100)}% sure)` : '';
    return { stamp: `Likely ${o.label}`, guess: true,
      line: [['b', 'Outcome'], ' · not stated in the usual closing words. The outcome model read the whole judgment and suggests ',
        ['b', o.label], `${pct}.`] };
  }
  const legacy = { accepted: 'Appeal allowed', dismissed: 'Appeal dismissed' }[data.document?.stated_verdict];
  return legacy ? { stamp: legacy, guess: false, line: null } : null;
}

let samplePromise = null;
const loadSample = () => (samplePromise ||= fetch(SAMPLE_URL).then((r) => {
  if (!r.ok) throw Object.assign(new Error('sample'), { code: 'INTERNAL' });
  return r.json();
}));

// views
const views = { home: $('#view-home'), reading: $('#view-reading'), result: $('#view-result') };
let current = 'home';
function show(name) {
  for (const [k, v] of Object.entries(views)) v.hidden = k !== name;
  current = name;
  window.scrollTo({ top: 0, behavior: 'instant' });
}

document.addEventListener('click', (e) => {
  const a = e.target.closest('[data-home]');
  if (!a) return;
  if (current !== 'home') {
    e.preventDefault();
    show('home');
    const target = a.getAttribute('href');
    if (target && target.startsWith('#') && target !== '#top') $(target)?.scrollIntoView();
  }
  if (a.hasAttribute('data-focus-upload')) {
    e.preventDefault();
    $('#top').scrollIntoView({ behavior: 'smooth' });
    setTimeout(() => $('#file').focus({ preventScroll: true }), 350);
  }
});

// cause-list ticker
{
  const track = $('#ticker');
  [...track.children].forEach((c) => track.append(c.cloneNode(true)));   // so the loop has no gap
}

// the shelf of law reports
{
  const shelf = $('#shelf');
  const max = 0.6;
  const books = EVIDENCE.map((r) => el('div', {
    class: `book${r.ours ? ' is-ours' : ''}`, style: `background:${r.colour}`, 'data-h': String(r.map / max),
    title: `${r.name}: ${r.map.toFixed(3)}`,
  }, el('span', { class: 'b-val', text: r.map.toFixed(2) }), el('span', { class: 'b-name', text: r.spine })));
  shelf.append(...books);
  const raise = () => books.forEach((b, i) => setTimeout(() => { b.style.height = `${+b.dataset.h * 100}%`; }, reduceMotion ? 0 : i * 120));
  new IntersectionObserver((entries, obs) => {
    if (entries.some((e) => e.isIntersecting)) { raise(); obs.disconnect(); }
  }, { threshold: 0.35 }).observe(shelf);
  $('#ev-rows').append(...EVIDENCE.map((r) => el('tr', { class: r.ours ? 'is-ours' : null },
    el('td', { text: r.name }), el('td', { text: r.map.toFixed(3) }), el('td', { text: `${r.p1.toFixed(1)}%` }))));
}

// the live court record (a replay of a real run)
const record = (() => {
  const log = $('#rec-log'), rows = $('#rec-rows'), status = $('#rec-status');
  let run = 0;

  function setStatus(text, cls) { status.textContent = text; status.className = `pill pill-live ${cls || ''}`; }
  function line(no, parts) {
    log.querySelector('.cursor')?.classList.remove('cursor');
    const li = el('li', { class: 'cursor' }, el('time', { text: String(no).padStart(2, '0') }), rich(parts));
    log.append(li);
    return li;
  }

  async function play() {
    const me = ++run;
    const alive = () => me === run;
    const speed = reduceMotion ? 0 : 1;
    const pause = (ms) => wait(ms * speed);
    const data = await loadSample();
    if (!alive()) return;
    const clean = cleaner(titleOf(data));
    const r = rels(data.paragraphs);
    const doc = data.document;
    const unit = doc.numbering === 'fallback' ? 'passage' : 'paragraph';
    const name = caseName(titleOf(data));

    log.replaceChildren(); rows.replaceChildren(); rows.scrollTop = 0;
    $('#rec-read').textContent = '0'; $('#rec-head').textContent = '…'; $('#rec-chosen').textContent = '0';
    setStatus('Reading', 'is-reading');
    let n = 0;
    line(++n, ['Judgment received: ', ['b', name.parties ? `${name.parties[0]} v. ${name.parties[1]}` : name.title]]);
    await pause(700); if (!alive()) return;
    if (doc.headnote_found) {
      line(++n, ["Editor's headnote found and ", ['b', 'set aside'], ' before reading']);
      $('#rec-head').textContent = 'set aside';
    } else { line(++n, 'No editor\'s headnote in this file'); $('#rec-head').textContent = 'none'; }
    await pause(700); if (!alive()) return;
    line(++n, `${doc.n_paragraphs} ${unit}s found${doc.numbering === 'fallback' ? ' (no printed numbers; about 120 words each)' : ''}`);
    await pause(600); if (!alive()) return;
    line(++n, `Reading each ${unit} against the rest of the judgment…`);

    const items = data.paragraphs.map((p, i) => {
      const li = el('li', {},
        el('span', { class: 'r-no', text: `¶${p.para_no}` }),
        el('span', { class: 'r-text', text: clean(p.text).slice(0, 140) }),
        el('span', { class: 'r-bar' }, el('i')),
        el('span', { class: 'r-rank', style: p.rank ? `background:${FLAG[p.rank - 1]}` : null, text: p.rank ? String(p.rank) : '' }));
      return { li, p, rel: r[i] };
    });
    for (let i = 0; i < items.length; i++) {
      if (!alive()) return;
      const { li, rel } = items[i];
      rows.append(li);
      rows.scrollTop = rows.scrollHeight;
      requestAnimationFrame(() => { li.querySelector('.r-bar i').style.width = `${Math.max(4, (rel ?? 0) * 100)}%`; });
      $('#rec-read').textContent = String(i + 1);
      await pause(230);
    }
    if (!alive()) return;
    await pause(500);
    line(++n, 'Scores ranked within this judgment');
    await pause(700); if (!alive()) return;
    const top = [...data.ratio].sort((a, b) => a.rank - b.rank);
    for (const t of top) {
      const it = items.find((x) => x.p.index === t.index);
      it?.li.classList.add('is-top');
      $('#rec-chosen').textContent = String(t.rank);
      await pause(420); if (!alive()) return;
    }
    const first = items.find((x) => x.p.rank);
    if (first) rows.scrollTop = first.li.offsetTop - 60;
    line(++n, ['Flagged ', ['b', flagList(top)]]);
    setStatus('Ruled', 'is-done');
    log.querySelector('.cursor')?.classList.remove('cursor');
    await wait(7000);
    if (alive() && inView) play();
  }

  let inView = false;
  new IntersectionObserver((entries) => {
    const was = inView;
    inView = entries.some((e) => e.isIntersecting);
    if (inView && !was && !log.children.length) play().catch(() => setStatus('Unavailable'));
  }, { threshold: 0.3 }).observe($('#record'));
  $('#rec-replay').addEventListener('click', () => play().catch(() => setStatus('Unavailable')));
  return { play };
})();

// the case folder (upload)
const fileInput = $('#file');
const folder = $('#upload');
let chosen = null;

function setError(msg) {
  const box = $('#form-error');
  box.hidden = !msg;
  box.textContent = msg || '';
}
function choose(file) {
  setError('');
  if (!file) return;
  const isPdf = file.type === 'application/pdf' || /\.pdf$/i.test(file.name);
  if (!isPdf) return setError(ERRORS.NOT_PDF);
  if (file.size > MAX_BYTES) return setError(ERRORS.TOO_LARGE);
  chosen = file;
  wakeModel();
  $('#chosen-name').textContent = `${file.name} · ${(file.size / 1048576).toFixed(1)} MB`;
  $('#chosen').hidden = false;
  folder.classList.remove('is-filed');
  void folder.offsetWidth;
  folder.classList.add('is-filed');   // the tape comes off, the RECEIVED stamp lands
}
function clearChoice() {
  chosen = null;
  fileInput.value = '';
  $('#chosen').hidden = true;
  $('#chosen-name').textContent = 'Drop a judgment PDF here';
  folder.classList.remove('is-filed');
}
fileInput.addEventListener('click', wakeModel);   // the file picker is opening: intent to upload
fileInput.addEventListener('change', () => choose(fileInput.files[0]));
$('#clear-file').addEventListener('click', clearChoice);
folder.addEventListener('dragenter', wakeModel);
['dragenter', 'dragover'].forEach((t) => folder.addEventListener(t, (e) => { e.preventDefault(); folder.classList.add('is-over'); }));
['dragleave', 'drop'].forEach((t) => folder.addEventListener(t, () => folder.classList.remove('is-over')));
folder.addEventListener('drop', (e) => { e.preventDefault(); choose(e.dataTransfer.files[0]); });
folder.addEventListener('submit', (e) => { e.preventDefault(); if (chosen) analyse(chosen); });
$('#try-sample').addEventListener('click', () => analyse(null));

// reading: the clerk's log
function clerkLog(target) {
  const t0 = performance.now();
  return (parts, { live = false } = {}) => {
    target.querySelector('.cursor')?.classList.remove('cursor');
    const s = ((performance.now() - t0) / 1000).toFixed(1);
    target.append(el('li', { class: live ? 'cursor' : null }, el('time', { text: `+${s}s` }), rich(parts)));
  };
}

let abort = null;

// Wait, in the background, until the model service answers with its model loaded.
async function backendReady(signal) {
  const t0 = performance.now();
  for (;;) {
    try {
      const r = await fetch(`${API}/api/health`, { cache: 'no-store', signal });
      if (r.ok && (await r.json()).model) return;
    } catch (err) {
      if (err.name === 'AbortError') throw err;   // otherwise: still asleep, try again
    }
    if (performance.now() - t0 > WAKE_MAX_MS) throw Object.assign(new Error('asleep'), { code: 'TIMEOUT' });
    await wait(3000, signal);
  }
}

async function fetchResult(file, signal) {
  if (!file || !API) {   // the sample is served with the site, so it works even while the model sleeps
    await wait(4200, signal);
    return { data: await loadSample(), sample: true, previewOfUpload: !!file };
  }
  await backendReady(signal);
  const body = new FormData();
  body.append('file', file);
  body.append('top_k', '3');
  body.append('long_docs', 'window');
  let res;
  try {
    res = await fetch(`${API}/api/analyse`, { method: 'POST', body, signal });
  } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw Object.assign(new Error('network'), { code: 'NETWORK' });
  }
  if (!res.ok) {
    let code = res.status === 429 ? 'BUSY' : 'INTERNAL';
    try { code = (await res.json()).error?.code || code; } catch (_) { /* not JSON */ }
    throw Object.assign(new Error(code), { code });
  }
  if (!(res.headers.get('content-type') || '').includes('ndjson')) return { data: await res.json(), sample: false };
  const { first, later } = await readLines(res);
  return { data: first, sample: false, areas: later };
}

// The server sends two JSON lines: the ratio and outcome first, then {"areas": ...}.
// Resolves with the first; `later` resolves with the areas (or null) when they arrive.
async function readLines(res) {
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  const next = async () => {
    for (;;) {
      const i = buffer.indexOf('\n');
      if (i >= 0) {
        const line = buffer.slice(0, i);
        buffer = buffer.slice(i + 1);
        if (line.trim()) return JSON.parse(line);
        continue;
      }
      const { value, done } = await reader.read();
      if (done) {
        const rest = buffer.trim();
        buffer = '';
        return rest ? JSON.parse(rest) : null;
      }
      buffer += decoder.decode(value, { stream: true });
    }
  };
  let first;
  try { first = await next(); } catch (err) {
    if (err.name === 'AbortError') throw err;
    throw Object.assign(new Error('bad result'), { code: 'INTERNAL' });
  }
  const later = next().then((x) => (x && okAreas(x.areas) ? x.areas ?? null : null)).catch(() => null);
  return { first, later };
}

async function analyse(file) {
  setError('');
  $('#reading-file').textContent = file ? file.name : 'Sample judgment';
  const logEl = $('#reading-log');
  logEl.replaceChildren();
  const say = clerkLog(logEl);
  show('reading');
  abort = new AbortController();
  const gavel = prepareGavel();   // built quietly while the judgment is read
  // The log starts moving as soon as the visitor clicks, even if the model service is still
  // starting. Real figures are written only once the result is in.
  const CORE_MS = 3600;
  const steps = [
    [0, ['Folder received: ', ['b', file ? file.name : 'sample judgment']]],
    [700, 'Extracting the text from the PDF'],
    [1700, "Looking for the court's paragraph numbers"],
    [2700, "Checking for an editor's headnote"],
    [3150, 'Reading how the judgment ends'],
    [CORE_MS, 'Reading each paragraph in context…'],
    [11000, 'Comparing each paragraph with the rest of the judgment…'],
    [21000, 'Weighing the paragraphs against each other…'],
    [33000, 'Scoring every paragraph…'],
    [47000, 'Ranking the paragraphs within this judgment…'],
    [75000, 'Still working on it…'],
  ];
  const t0 = performance.now();
  const timers = steps.map(([ms, text]) => setTimeout(() => say(text, { live: true }), ms));
  const timeout = setTimeout(() => abort.abort('timeout'), TIMEOUT_MS);
  try {
    const out = await fetchResult(file, abort.signal);
    if (!validResult(out.data)) throw Object.assign(new Error('bad result'), { code: 'INTERNAL' });
    const elapsed = performance.now() - t0;
    if (elapsed < CORE_MS + 300) await wait(CORE_MS + 300 - elapsed);   // the core stages always show in full
    timers.forEach(clearTimeout);
    const d = out.data.document || {};
    const unit = d.numbering === 'fallback' ? 'passages' : 'paragraphs';
    say(`${Number(d.n_paragraphs) || out.data.paragraphs.length} ${unit} read${d.headnote_found ? "; editor's headnote set aside" : ''}`);
    await wait(450);
    say(['Flagged ', ['b', flagList(out.data.ratio)]]);
    await wait(650);
    // The areas can arrive before or after the gavel lands. Keep them on the result either way.
    let onScreen = false;
    if (out.areas) {
      out.areas.then((areas) => {
        out.data.areas = areas;
        delete out.data.areas_pending;
        if (onScreen && lastResult === out.data) renderAreas(out.data);   // still this judgment
      });
    }
    await reveal(gavel, () => {
      render(out.data, out);
      onScreen = true;
      show('result');
      positionFlags();
    });
  } catch (err) {
    timers.forEach(clearTimeout);
    gavel.then((g) => g?.destroy());
    show('home');
    if (err.name === 'AbortError') {
      if (abort.signal.reason === 'timeout') setError(ERRORS.TIMEOUT);
    } else {
      setError(ERRORS[err.code] || ERRORS.INTERNAL);
    }
  } finally {
    clearTimeout(timeout);
  }
}
$('#cancel').addEventListener('click', () => abort?.abort('user'));

// the result
let lastResult = null;

function render(data, { sample = false, previewOfUpload = false } = {}) {
  lastResult = data;
  const doc = data.document || {};
  const fallback = doc.numbering === 'fallback';
  const unit = fallback ? 'Passage' : 'Paragraph';
  const name = caseName(titleOf(data));
  const clean = cleaner(titleOf(data));
  const roles = Array.isArray(data.case?.roles) && data.case.roles.length === 2 ? data.case.roles : ['Appellant', 'Respondent'];
  const textOf = (p) => clean(p.text);

  // the caption: a cause title, with rubber stamps
  $('#r-docket').textContent = ['Judgment', name.date && `decided ${name.date}`].filter(Boolean).join(' · ');
  $('#r-title').replaceChildren(...(name.parties
    ? [el('p', { class: 'p' }, name.parties[0], el('span', { class: 'role', text: roles[0] })),
       el('p', { class: 'v', text: 'versus' }),
       el('p', { class: 'p' }, name.parties[1], el('span', { class: 'role', text: roles[1] }))]
    : [el('p', { class: 'p', text: name.title })]));
  const outcome = outcomeOf(data);
  $('#r-stamps').replaceChildren(
    outcome ? el('span', { class: `stamp stamp-verdict${outcome.guess ? ' stamp-guess' : ''}`, text: outcome.stamp }) : '',
    doc.headnote_found ? el('span', { class: 'stamp stamp-head', text: 'Headnote set aside' }) : '');
  $('#r-outcome').hidden = !outcome?.line;
  $('#r-outcome').replaceChildren(...(outcome?.line ? [rich(outcome.line)] : []));

  renderAreas(data);

  const chips = [
    sample && ['Sample result', 'is-sample'],
    [`${doc.n_paragraphs} ${fallback ? 'passages' : 'paragraphs'}`],
    typeof data.seconds === 'number' && [`read in ${data.seconds.toFixed(1)} s`],
    (data.scoring?.windows?.length || 0) > 1 && [`read in ${data.scoring.windows.length} overlapping parts`],
  ].filter(Boolean);
  $('#r-meta').replaceChildren(...chips.map(([t, c]) => el('span', { class: c || null, text: t })));

  // the three reasons, flagged
  $('#r-reasons').replaceChildren(...data.ratio.map((r, i) => {
    const pct = Math.round(clamp01(Number(r.position) || 0) * 100);
    const text = textOf(r);
    const long = text.length > 900;
    const quote = el('blockquote', { class: long ? 'is-clamped' : null, text });
    return el('article', { class: 'reason', 'data-reveal': String(3 + i) },
      el('span', { class: 'r-flag', text: String(r.rank) }),
      el('p', { class: 'where' }, el('b', { text: `${unit} ${r.para_no}` }),
        el('span', { class: 'track', 'aria-hidden': 'true' }, el('i', { style: `left:${pct}%` })),
        `${pct}% of the way through`),
      quote,
      el('div', { class: 'tools' },
        long && el('button', { class: 'link', type: 'button', text: 'Show more', onclick: (e) => {
          e.target.textContent = quote.classList.toggle('is-clamped') ? 'Show more' : 'Show less';
        } }),
        el('button', { class: 'link', type: 'button', text: 'Copy', onclick: (e) => copy(`${unit} ${r.para_no}: ${text}`, e.target) }),
        el('button', { class: 'link', type: 'button', text: 'Show in judgment ↓', onclick: () => jump(r.index) })));
  }));

  // the same paragraphs in reading order
  const byNo = new Map(data.paragraphs.map((p) => [p.para_no, p]));
  $('#r-summary').replaceChildren(...data.summary.para_nos.map((no) =>
    el('p', {}, el('sup', { text: `¶${no}` }), byNo.has(no) ? textOf(byNo.get(no)) : '')));

  // notes from the server, without the technical ones
  const notes = (data.caveats || [])
    .filter((c) => !/--\w/.test(c) && !/outcome model/i.test(c))
    .map((c) => c.replace(/\s*\(the extractor was trained[^)]*\)/, '')
      .replace(/'para' numbers are ~120-word sentence groups counted from 1/, 'passages are groups of about 120 words, counted from 1'));
  if (sample) notes.unshift(previewOfUpload
    ? "The model isn't connected in this preview, so this is the bundled sample result, not the file you chose."
    : 'This is a bundled sample: a real run of the model on a Supreme Court judgment.');
  if (data.paragraphs.some((p) => /indiankanoon\.org\/doc/.test(p.text))) {
    notes.push('Page headers printed into the PDF by Indian Kanoon are hidden from the text shown here.');
  }
  if (data.outcome?.source === 'model') {
    notes.push("The outcome shown is the outcome model's guess: this judgment does not state it in the usual closing words. Check the judgment itself.");
  }
  notes.push('A research prototype trained on Supreme Court judgments with headnotes (mostly 1950s to 1990s). Not legal advice.');
  $('#r-notes').replaceChildren(...notes.map((n) => el('li', { text: n })));

  // the whole judgment, marked up like a brief
  const r = rels(data.paragraphs);
  const shade = (i) => (r[i] === null ? 0 : 0.5 * clamp01((r[i] - 0.45) / 0.55) ** 1.4);
  $('#r-judgment').replaceChildren(...data.paragraphs.map((p, i) => {
    const a = p.rank ? 0.55 : shade(i);
    return el('div', { class: `jp${p.rank ? ' is-top' : ''}${r[i] === null ? ' is-unread' : ''}`, id: `p-${p.index}` },
      el('span', { class: 'no', text: `¶${p.para_no}` }),
      el('p', {}, a > 0.01 ? el('mark', { style: `--a:${a.toFixed(3)}`, text: textOf(p) }) : textOf(p)));
  }));
  $('#r-flags').replaceChildren(...[...data.ratio].sort((a, b) => a.rank - b.rank).map((t) => el('button', {
    type: 'button', class: `f-${t.rank}`, 'data-index': String(t.index), title: `${unit} ${t.para_no}`,
    text: String(t.rank), onclick: () => jump(t.index),
  })));
  onlyTop = false;
  $('#toggle-top').textContent = 'Show only the flagged paragraphs';
}

// The areas-of-law strip: the areas with their evidence, or "still reading", or nothing.
function renderAreas(data) {
  const box = $('#r-areas');
  const areas = data.areas;
  if (data.areas_pending) {
    box.hidden = false;
    box.replaceChildren(el('p', { class: 'areas-label', text: 'Areas of law' }),
      el('p', { class: 'areas-wait', text: 'Reading the whole judgment for its areas of law…' }));
    return;
  }
  box.hidden = !areas;
  box.replaceChildren(...(areas ? [
    el('p', { class: 'areas-label', text: 'Areas of law' }),
    el('ul', { class: 'areas' }, ...(areas.predicted.length
      ? areas.predicted.map((a) => el('li', { class: 'area' },
        el('span', { class: 'area-name', text: areaName(a.area) }),
        el('span', { class: 'area-why', text: a.citations.length
          ? a.citations.slice(0, 3).map(evidence).join(' · ')
          : 'nothing cited for it: read from the reasoning' })))
      : [el('li', { class: 'area is-none', text: 'No area of law stood out.' })])),
    (areas.also_cited || []).length ? el('p', { class: 'areas-also', text: 'Also cited, not treated as an area here: '
      + areas.also_cited.map((a) => `${areaName(a.area)} (${a.citations.slice(0, 2).map(evidence).join(', ')})`).join('; ') }) : '',
  ] : []));
}

// Put each flag tab on the brief's edge, level with its paragraph.
function positionFlags() {
  const brief = $('.brief');
  if (!brief || views.result.hidden) return;
  document.querySelectorAll('#r-flags button').forEach((b) => {
    const p = $(`#p-${b.dataset.index}`);
    b.style.top = p ? `${p.offsetTop}px` : '0';
    b.hidden = !p || p.hidden;
  });
}
new ResizeObserver(() => positionFlags()).observe($('#r-judgment'));
document.fonts?.ready.then(positionFlags);

let onlyTop = false;
$('#toggle-top').addEventListener('click', (e) => {
  onlyTop = !onlyTop;
  document.querySelectorAll('#r-judgment .jp:not(.is-top)').forEach((n) => { n.hidden = onlyTop; });
  e.target.textContent = onlyTop ? 'Show the whole judgment' : 'Show only the flagged paragraphs';
  positionFlags();
});

function jump(index) {
  const node = $(`#p-${index}`);
  if (!node) return;
  node.hidden = false;
  node.scrollIntoView({ behavior: 'smooth', block: 'center' });
  node.classList.remove('is-flash');
  void node.offsetWidth;
  node.classList.add('is-flash');
}

async function copy(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    const old = button.textContent;
    button.textContent = 'Copied';
    setTimeout(() => { button.textContent = old; }, 1400);
  } catch (_) { /* clipboard unavailable */ }
}
$('#copy-summary').addEventListener('click', (e) => copy($('#r-summary').innerText, e.target));
$('#print').addEventListener('click', () => window.print());

// downloads
function download(name, type, content) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = el('a', { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const stem = () => caseName(titleOf(lastResult)).title.replace(/[^\w]+/g, '_').slice(0, 80) || 'judgment';
$('#dl-json').addEventListener('click', () => lastResult
  && download(`${stem()}.ratio.json`, 'application/json', JSON.stringify(lastResult, null, 2)));
$('#dl-md').addEventListener('click', () => {
  if (!lastResult) return;
  const d = lastResult;
  const clean = cleaner(titleOf(d));
  const unit = d.document?.numbering === 'fallback' ? 'Passage' : 'Paragraph';
  const o = outcomeOf(d);
  const plain = (parts) => (parts || []).map((x) => (Array.isArray(x) ? x[1] : x)).join('');
  const areaLine = d.areas?.predicted?.length
    ? d.areas.predicted.map((a) => `${areaName(a.area)}${a.citations.length
      ? ` (${a.citations.slice(0, 3).map(evidence).join(', ')})` : ' (read from the reasoning)'}`).join('; ')
    : null;
  const md = [
    `# ${caseName(titleOf(d)).title}`, '',
    ...(o ? [`**${o.stamp}**${o.line ? `: ${plain(o.line).replace(/^Outcome · /, '')}` : ''}`, ''] : []),
    ...(areaLine ? [`**Areas of law:** ${areaLine}`, ''] : []),
    '## The ratio, flagged', '',
    ...d.ratio.flatMap((r) => [`**${r.rank}. ${unit} ${r.para_no}** (${Math.round(r.position * 100)}% of the way through)`, '', `> ${clean(r.text)}`, '']),
    '## In reading order', '',
    ...d.summary.para_nos.map((no) => `¶${no} ${clean(d.paragraphs.find((p) => p.para_no === no)?.text || '')}\n`),
    '---', '_CaseSnip · research prototype · not legal advice_', '',
  ].join('\n');
  download(`${stem()}.ratio.md`, 'text/markdown', md);
});

// the gavel
const GAVEL_URL = '../gavel-reveal/gavel_reveal.js';
const noReveal = new URLSearchParams(location.search).has('noreveal');   // ?noreveal skips the gavel

// Build the gavel scene in the background (after the reading screen has painted).
function prepareGavel() {
  if (noReveal) return Promise.resolve(null);
  return wait(300)
    .then(() => import(GAVEL_URL))
    .then((m) => m.createGavelReveal())
    .catch(() => null);
}

// Show the result. The gavel swings in over the reading screen and the result replaces it at
// the moment of impact. Without the gavel (reduced motion, no WebGL, or not ready in time)
// the result is shown directly.
async function reveal(gavelPromise, showResult) {
  const g = await Promise.race([gavelPromise, wait(5000).then(() => null)]);
  gavelPromise.then((late) => { if (late && late !== g) late.destroy(); });
  if (!g) { showResult(); return; }
  g.start({
    results: $('#results'),
    onImpact: showResult,   // the gavel lands: the reading screen becomes the result
    onDone: positionFlags,
    shake: () => document.querySelectorAll('.site-head'),   // the result sections shake by themselves
  });
}

// fetch the gavel module and three.js while the visitor reads the home page
(window.requestIdleCallback || ((f) => setTimeout(f, 1500)))(() => { if (!noReveal) import(GAVEL_URL).catch(() => {}); });

// #sample opens the sample result directly
const fromHash = () => { if (location.hash === '#sample') analyse(null); };
fromHash();
window.addEventListener('hashchange', fromHash);
