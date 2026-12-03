"""Markdown and HTML reports for a single-judgment prediction."""
import html
import os


def _pct(x):
    return f"{100 * x:.0f}%"


def _flat(text):
    return " ".join((text or "").split())


def _model_line(r):
    m, d, s = r["model"], r["document"], r["scoring"]
    bits = [f"Model: **{m['name'].upper()}**"]
    if m.get("kept_epoch"):
        bits.append(f"kept epoch {m['kept_epoch']}")
    if m.get("val_map") is not None:
        bits.append(f"val MAP {m['val_map']:.4f}")
    bits += [f"{d['n_paragraphs']} paragraphs ({d['numbering']} numbering)",
             s["mode"]]
    if r.get("seconds") is not None:
        bits.append(f"{r['seconds']} s")
    return ", ".join(bits)


def _outcome_line(r):
    o, stated = r.get("outcome"), r["document"].get("stated_verdict")
    parts = []
    if o:
        parts.append(f"Predicted by the outcome classifier: **{o['predicted'].upper()}** "
                     f"(confidence {o['confidence']:.2f}).")
    else:
        parts.append("Outcome model not loaded (pass --judge).")
    parts.append(f"Verdict stated in the text: {stated or 'not found by the pattern rule'}.")
    return " ".join(parts)


def _faith_rows(f):
    k, rnd = f.get("k", "k"), f["random"]
    return [
        ("full judgment", f"{f['p_full']:.3f}", ""),
        (f"without the {k} extracted paragraphs", f"{f['p_without_extracted']:.3f}",
         f"{-f['comprehensiveness']:+.3f}  (comprehensiveness {f['comprehensiveness']:+.3f})"),
        (f"without {k} random paragraphs (mean of {rnd['draws']})",
         f"{f['p_full'] - rnd['comprehensiveness']:.3f}", f"{-rnd['comprehensiveness']:+.3f}"),
        (f"only the {k} extracted paragraphs", f"{f['p_only_extracted']:.3f}",
         f"{-f['sufficiency']:+.3f}  (sufficiency {f['sufficiency']:+.3f})"),
        (f"only {k} random paragraphs (mean of {rnd['draws']})",
         f"{f['p_full'] - rnd['sufficiency']:.3f}", f"{-rnd['sufficiency']:+.3f}"),
    ]


def _faith_reading(f):
    if f["shown"]:
        return ("Reading: deleting the extracted paragraphs moves the judge more than "
                "deleting random ones, and they alone keep more of its confidence than "
                "random ones do; for this judgment they behave like the reasons for "
                "the result.")
    return ("Reading: on this judgment the extracted paragraphs do not beat random "
            "paragraphs on both counts, so faithfulness is not shown here.")


def to_markdown(r):
    name = os.path.basename(r["file"])
    out = [f"# Ratio decidendi: {name}", "", _model_line(r), "",
           "## Outcome", "", _outcome_line(r), "",
           f"## Main reasons for the decision (top {len(r['ratio'])} paragraphs, ranked)", ""]
    for p in r["ratio"]:
        out += [f"### {p['rank']}. Para {p['para_no']}  (score {p['score']:+.3f}, "
                f"at {_pct(p['position'])} of the judgment)", ""]
        out += ["> " + _flat(p["text"]), ""]
    reading = sorted(r["ratio"], key=lambda p: p["index"])
    out += ["## Extractive summary (the same paragraphs in reading order)", "",
            "Paras " + ", ".join(str(p["para_no"]) for p in reading) + ":", ""]
    for p in reading:
        out += [_flat(p["text"]), ""]
    f = r.get("faithfulness")
    if f:
        out += [f"## Is this the reason for the decision? (judge confidence in "
                f"'{f.get('class', 'its prediction')}')", "",
                "| text the judge reads | confidence | change |", "|---|---|---|"]
        out += [f"| {a} | {b} | {c} |" for a, b, c in _faith_rows(f)]
        out += ["", _faith_reading(f), ""]
    ref = r.get("reference")
    if ref:
        rm, rl = ref["rouge_model"], ref["rouge_last_k"]
        out += ["## Against the editor's headnote (removed before scoring)", "",
                "| | ROUGE-1 | ROUGE-2 | ROUGE-L | silver AP | silver P@1 |",
                "|---|---|---|---|---|---|",
                f"| this model | {rm['rouge1']:.3f} | {rm['rouge2']:.3f} | {rm['rougeL']:.3f} "
                f"| {ref['silver_model']['ap']:.3f} | {ref['silver_model']['p@1']:.3f} |",
                f"| last-k paragraphs | {rl['rouge1']:.3f} | {rl['rouge2']:.3f} "
                f"| {rl['rougeL']:.3f} | {ref['silver_last_k']['ap']:.3f} "
                f"| {ref['silver_last_k']['p@1']:.3f} |", "",
                "Silver paragraphs (most headnote-similar): paras "
                + ", ".join(str(n) for n in ref["silver_para_nos"]), "",
                "Headnote:", "", "> " + _flat(ref["headnote"]), ""]
    if r.get("caveats"):
        out += ["## Caveats", ""] + [f"- {c}" for c in r["caveats"]] + [""]
    return "\n".join(out)


_CSS = """
:root{--bg:#f6f3ec;--card:#fffdf8;--ink:#2b2418;--faint:#7a6f5e;--rule:#ddd3c1;
--hot:181,98,32;--pick:#9a4f12;--ok:#3f6b35;--warn:#8a5a1a}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#1b1813;--card:#24201a;
--ink:#ece4d4;--faint:#a99d88;--rule:#3a342a;--hot:226,140,70;--pick:#e39a55;--ok:#8fbf7f;--warn:#e0b060}}
:root[data-theme=dark]{--bg:#1b1813;--card:#24201a;--ink:#ece4d4;--faint:#a99d88;--rule:#3a342a;
--hot:226,140,70;--pick:#e39a55;--ok:#8fbf7f;--warn:#e0b060}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 Georgia,'Times New Roman',serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.5rem;margin:0 0 4px}h2{font-size:1.1rem;margin:28px 0 8px}
.meta{color:var(--faint);font:13px/1.5 system-ui,sans-serif}
.card{background:var(--card);border:1px solid var(--rule);border-radius:8px;padding:14px 16px;margin:12px 0}
.outcome{font-size:1.15rem}.outcome b{color:var(--pick)}
table{border-collapse:collapse;width:100%;font:14px/1.4 system-ui,sans-serif}
td,th{border-bottom:1px solid var(--rule);padding:6px 8px;text-align:left}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.verdict{font:14px/1.5 system-ui,sans-serif;margin-top:8px}
.para{position:relative;padding:8px 12px 8px 64px;margin:6px 0;border-radius:6px;
border-left:4px solid transparent;background:rgba(var(--hot),var(--a))}
.para .no{position:absolute;left:10px;top:8px;width:46px;color:var(--faint);
font:12px/1.3 system-ui,sans-serif}
.para.picked{border-left-color:var(--pick)}
.badge{display:inline-block;background:var(--pick);color:var(--card);border-radius:10px;
padding:0 8px;font:bold 12px/1.6 system-ui,sans-serif;margin-right:6px}
.unscored{opacity:.55}
ul.caveats{font:13px/1.5 system-ui,sans-serif;color:var(--faint)}
"""


def _alpha(score, lo, hi):
    if score is None or hi <= lo:
        return 0.0
    return round(0.04 + 0.36 * (score - lo) / (hi - lo), 3)


def to_html(r):
    e = html.escape
    name = os.path.basename(r["file"])
    scored = [p["score"] for p in r["paragraphs"] if p["score"] is not None]
    lo, hi = (min(scored), max(scored)) if scored else (0.0, 0.0)
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Ratio decidendi: {e(name)}</title><style>{_CSS}</style></head><body><main>",
             f"<h1>Ratio decidendi: {e(name)}</h1>",
             f"<div class='meta'>{e(_model_line(r).replace('**', ''))}</div>",
             f"<div class='card outcome'>{_outcome_line(r).replace('**', '<b>', 1).replace('**', '</b>', 1)}</div>"]
    parts.append(f"<h2>Main reasons for the decision (top {len(r['ratio'])})</h2>")
    for p in r["ratio"]:
        parts.append(f"<div class='card'><span class='badge'>#{p['rank']}</span>"
                     f"<span class='meta'>Para {e(str(p['para_no']))}, score {p['score']:+.3f}, "
                     f"at {_pct(p['position'])} of the judgment</span>"
                     f"<p>{e(_flat(p['text']))}</p></div>")
    f = r.get("faithfulness")
    if f:
        rows = "".join(f"<tr><td>{e(a)}</td><td class='num'>{e(b)}</td><td class='num'>{e(c)}</td></tr>"
                       for a, b, c in _faith_rows(f))
        parts.append(f"<h2>Is this the reason for the decision?</h2><div class='card'>"
                     f"<table><tr><th>text the judge reads</th><th class='num'>confidence in "
                     f"'{e(str(f.get('class', 'its prediction')))}'</th><th class='num'>change</th></tr>{rows}</table>"
                     f"<div class='verdict'>{e(_faith_reading(f))}</div></div>")
    ref = r.get("reference")
    if ref:
        rm, rl = ref["rouge_model"], ref["rouge_last_k"]
        parts.append("<h2>Against the editor's headnote (removed before scoring)</h2><div class='card'>"
                     "<table><tr><th></th><th class='num'>ROUGE-1</th><th class='num'>ROUGE-L</th><th class='num'>silver AP</th></tr>"
                     f"<tr><td>this model</td><td class='num'>{rm['rouge1']:.3f}</td>"
                     f"<td class='num'>{rm['rougeL']:.3f}</td><td class='num'>{ref['silver_model']['ap']:.3f}</td></tr>"
                     f"<tr><td>last-k paragraphs</td><td class='num'>{rl['rouge1']:.3f}</td>"
                     f"<td class='num'>{rl['rougeL']:.3f}</td><td class='num'>{ref['silver_last_k']['ap']:.3f}</td></tr>"
                     f"</table><p class='meta'>Headnote: {e(_flat(ref['headnote']))}</p></div>")
    parts.append("<h2>The whole judgment, shaded by score</h2>")
    for p in r["paragraphs"]:
        cls = "para picked" if p["rank"] else ("para unscored" if p["score"] is None else "para")
        badge = f"<span class='badge'>#{p['rank']}</span>" if p["rank"] else ""
        score = "not read" if p["score"] is None else f"{p['score']:+.2f}"
        parts.append(f"<div class=\"{cls}\" style='--a:{_alpha(p['score'], lo, hi)}'>"
                     f"<span class='no'>{e(str(p['para_no']))}<br>{score}</span>"
                     f"{badge}{e(_flat(p['text']))}</div>")
    if r.get("caveats"):
        parts.append("<h2>Caveats</h2><ul class='caveats'>"
                     + "".join(f"<li>{e(c)}</li>" for c in r["caveats"]) + "</ul>")
    parts.append("</main></body></html>")
    return "\n".join(parts)
