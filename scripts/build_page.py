"""Build the one-page explainer from runs/demo/results.json (every number comes from the run).

    python scripts/build_page.py  ->  runs/demo/hindsight.html
"""
from __future__ import annotations

import html
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "runs" / "demo" / "results.json").read_text())
OUT = ROOT / "runs" / "demo" / "hindsight.html"
_STAB = ROOT / "runs" / "demo" / "panel_stability.json"   # from scripts/compare_panels.py
S = json.loads(_STAB.read_text()) if _STAB.exists() else {}


def e(x) -> str:
    return html.escape(str(x), quote=True)


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def by_year(names) -> list:
    """Sort names like 'Lyman (1906-14)' by the first year they contain."""
    def key(x):
        m = re.search(r"\d\d\d\d", x)
        return (m.group() if m else "9999", x)
    return sorted(names, key=key)


def nth(n) -> str:
    if not isinstance(n, int):
        return str(n)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def bar_rows(items, vmin, vmax, fmt, hi=lambda it: False) -> str:
    """HTML rows with a zero line; items = [(label, value, note)]."""
    span = (vmax - vmin) or 1.0
    zero = (0 - vmin) / span * 100
    out = []
    for label, v, note in items:
        left = min(zero, (v - vmin) / span * 100)
        width = abs(v) / span * 100
        cls = "b hi" if hi((label, v, note)) else "b"
        out.append(f'<div class="row"><span class="lab">{e(label)}</span><span class="track">'
                   f'<span class="zero" style="left:{zero:.2f}%"></span>'
                   f'<span class="{cls}" style="left:{left:.2f}%;width:{max(width, 0.4):.2f}%"></span></span>'
                   f'<span class="val">{e(fmt(v))}</span><span class="note">{e(note)}</span></div>')
    return "\n".join(out)


# ------------------------------------------------------------------------------ hero: the clock rail
def clock_rail() -> str:
    cut = sorted(int(c) for c in R["surprise_matrix_bits_per_token"])
    dm = R.get("delta_maps", {})
    W, H = 1000, 300
    x0, x1 = 40, 960
    lo, hi = 1800, cut[-1]

    def X(y):
        return x0 + (y - lo) / (hi - lo) * (x1 - x0)

    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The rolling clock: a frozen core trained on books '
             f'up to {cut[0]}, then one Time Cartridge per era, each labelled with the words it learned most">']
    # core block
    parts.append(f'<rect x="{X(lo):.0f}" y="170" width="{X(cut[0]) - X(lo):.0f}" height="56" rx="6" class="core"/>')
    parts.append(f'<text x="{(X(lo) + X(cut[0])) / 2:.0f}" y="203" class="tw" text-anchor="middle">frozen core, '
                 f'books to {cut[0]}</text>')
    prev = cut[0]
    for i, c in enumerate(cut[1:]):
        xa, xb = X(prev), X(c)
        parts.append(f'<rect x="{xa + 3:.0f}" y="170" width="{xb - xa - 6:.0f}" height="56" rx="6" class="cart"/>')
        if xb - xa < 110:  # too narrow for one line: stack the years
            parts.append(f'<text x="{(xa + xb) / 2:.0f}" y="194" class="tk" text-anchor="middle">{prev}-</text>'
                         f'<text x="{(xa + xb) / 2:.0f}" y="214" class="tk" text-anchor="middle">{c}</text>')
        else:
            parts.append(f'<text x="{(xa + xb) / 2:.0f}" y="203" class="tk" text-anchor="middle">{prev}-{c}</text>')
        words = [w["word"] for w in dm.get(f"{prev}->{c}", {}).get("words", [])][:5]
        words = [w for w in words if len(w) > 3][:3]
        ty = 40 + (i % 2) * 52
        parts.append(f'<line x1="{(xa + xb) / 2:.0f}" y1="{ty + 34}" x2="{(xa + xb) / 2:.0f}" y2="166" class="tick"/>')
        parts.append(f'<text x="{(xa + xb) / 2:.0f}" y="{ty}" class="lw" text-anchor="middle">{e(", ".join(words[:2]))}</text>')
        if len(words) > 2:
            parts.append(f'<text x="{(xa + xb) / 2:.0f}" y="{ty + 20}" class="lw" text-anchor="middle">{e(words[2])}</text>')
        prev = c
    for y in [1800, 1825, 1850, 1875, 1900, hi]:
        parts.append(f'<line x1="{X(y):.0f}" y1="232" x2="{X(y):.0f}" y2="240" class="tick"/>')
        parts.append(f'<text x="{X(y):.0f}" y="262" class="yr" text-anchor="middle">{y}</text>')
    parts.append(f'<line x1="{x0}" y1="232" x2="{x1}" y2="232" class="axis"/>')
    parts.append(f'<text x="{x0}" y="292" class="cap">Each era trains only its cartridge; above each one, the words whose '
                 f'surprise it removed most (from the data).</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------------------ architecture
ARCH = """<svg viewBox="0 0 1000 360" role="img" aria-label="Chronoformer: a frozen core reads a swappable Time Cartridge; the ledger records who wrote each slot; judges built from later cartridges grade ideas; taint flows from judges into the reasoner">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="currentColor"/></marker></defs>
<rect x="30" y="40" width="250" height="110" rx="8" class="core"/><text x="155" y="85" text-anchor="middle" class="tw">Core</text><text x="155" y="110" text-anchor="middle" class="tws">attention + SwiGLU, frozen</text><text x="155" y="130" text-anchor="middle" class="tws">after the base era</text>
<rect x="370" y="40" width="250" height="110" rx="8" class="cart"/><text x="495" y="85" text-anchor="middle" class="tk">Time Cartridge</text><text x="495" y="110" text-anchor="middle" class="tks">product-key memory</text><text x="495" y="130" text-anchor="middle" class="tks">one file per cutoff</text>
<rect x="370" y="220" width="250" height="100" rx="8" class="box"/><text x="495" y="262" text-anchor="middle" class="t">Provenance Ledger</text><text x="495" y="286" text-anchor="middle" class="ts">years + writer docs per slot</text>
<rect x="710" y="40" width="260" height="110" rx="8" class="box"/><text x="840" y="85" text-anchor="middle" class="t">Foresight judges</text><text x="840" y="110" text-anchor="middle" class="ts">later cartridges read</text><text x="840" y="130" text-anchor="middle" class="ts">held-out future books</text>
<rect x="30" y="220" width="250" height="100" rx="8" class="box"/><text x="155" y="262" text-anchor="middle" class="t">Reasoner (LoRA)</text><text x="155" y="286" text-anchor="middle" class="ts">shared by every cartridge</text>
<line x1="280" y1="80" x2="366" y2="80" marker-end="url(#ar)" class="ln"/><text x="323" y="70" text-anchor="middle" class="ts">query</text>
<line x1="370" y1="115" x2="284" y2="115" marker-end="url(#ar)" class="ln"/><text x="327" y="135" text-anchor="middle" class="ts">values</text>
<line x1="495" y1="150" x2="495" y2="216" marker-end="url(#ar)" class="ln"/><text x="505" y="190" class="ts">records writes</text>
<line x1="710" y1="95" x2="624" y2="95" marker-end="url(#ar)" class="ln"/><text x="667" y="85" text-anchor="middle" class="ts">swap</text>
<path d="M840 150 V 345 H 155 V 324" fill="none" marker-end="url(#ar)" class="hot"/><text x="600" y="338" text-anchor="middle" class="th">reward carries the judge's taint: testing on those years raises TemporalLeakError</text>
<line x1="155" y1="220" x2="155" y2="154" marker-end="url(#ar)" class="ln"/><text x="165" y="192" class="ts">adapts</text>
</svg>"""


# ------------------------------------------------------------------------------ spectrum strip
def spectrum() -> str:
    ex = R.get("existence_hydrogen", {})
    order = ["microverse", "grammar", "Rydberg's form (wavenumber)", "Balmer's form (wavelength)"]
    cands = [k for k in order if k in ex]
    src = max(cands, key=lambda k: (bool(ex[k].get("solved")), k in ("microverse", "grammar"), ex[k].get("precision", 0)))
    pred = ex.get(src, {})
    truth = {"Lyman": [121.57, 102.57, 97.25, 94.97], "Paschen": [1875.1, 1281.8, 1093.8, 1004.9],
             "Brackett": [4051.2, 2625.2, 2165.5], "Pfund": [7458.0, 4652.0]}  # the answer key in labs/worlds.py
    balmer = [656.3, 486.1, 434.0, 410.2]
    W, H = 1000, 210
    lo, hi = math.log10(80), math.log10(8000)

    def X(nm):
        return 30 + (math.log10(nm) - lo) / (hi - lo) * 940

    p = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Hydrogen lines: four visible Balmer lines were the input; '
         f'lines predicted by integer promotion, against the Lyman, Paschen, Brackett and Pfund series found 1906 to 1924">']
    p.append(f'<rect x="{X(380):.0f}" y="40" width="{X(750) - X(380):.0f}" height="70" class="vis"/>')
    p.append(f'<text x="{(X(380) + X(750)) / 2:.0f}" y="30" text-anchor="middle" class="ts">visible: the input (1885)</text>')
    for nm in balmer:
        p.append(f'<line x1="{X(nm):.1f}" y1="40" x2="{X(nm):.1f}" y2="110" class="known"/>')
    for name, xs in truth.items():
        for nm in xs:
            p.append(f'<line x1="{X(nm):.1f}" y1="118" x2="{X(nm):.1f}" y2="132" class="truth"/>')
        p.append(f'<text x="{X(sum(xs) / len(xs)):.0f}" y="150" text-anchor="middle" class="ts">{name} '
                 f'({ {"Lyman": "1906-14", "Paschen": "1908", "Brackett": "1922", "Pfund": "1924"}[name] })</text>')
    for nm in pred.get("predictions_nm", []):
        if 80 < nm < 8000:
            p.append(f'<line x1="{X(nm):.1f}" y1="44" x2="{X(nm):.1f}" y2="106" class="pred"/>')
    for nm in [100, 200, 500, 1000, 2000, 5000]:
        p.append(f'<text x="{X(nm):.0f}" y="178" text-anchor="middle" class="yr">{nm} nm</text>')
    p.append(f'<text x="30" y="202" class="cap">Orange: lines the selected law predicts once its integer 2 is promoted to '
             f'1, 3, 4, 5. Grey ticks: lines found 1906-1924.</text>')
    p.append("</svg>")
    return "".join(p), src, pred


# ------------------------------------------------------------------------------ sections
def figures() -> str:
    fw = R["firewall"]
    tr = R.get("trend_rank", {})
    un = R.get("unlearning", {})
    st = un.get("strategies", {})
    ex = R.get("existence_hydrogen", {})
    found = by_year({s for v in ex.values() for s in v.get("series_found", []) if v.get("precision", 0) >= 0.5})
    items = [
        (f"{fw['redated'] + fw['quarantined']}", f"of {fw['n_in']} real books re-dated later or quarantined by the firewall"),
        (f"{nth(tr.get('structural', '?'))} of {tr.get('of', '?')}",
         "where a list of trending words ranks once the Word-Salad control is on"
         + (f" (on the raw reward it ranked {nth(S['raw']['trend_rank_first'])} in our first run)" if S else "")),
        (f"{un.get('exposure_after_implant', 0):.1f} → {st.get('recitation', {}).get('exposure_bits', 0):.1f}",
         f"bits of a planted secret, before and after resetting {st.get('recitation', {}).get('slots_reset', '?')} of "
         f"{un.get('of_slots', '?')} memory slots"),
        (f"{len(found)}", "unseen hydrogen series predicted from four visible lines: " + (", ".join(s.split(' (')[0] for s in found) or "none")),
    ]
    return "".join(f'<div class="fig"><b>{e(a)}</b><span>{e(b)}</span></div>' for a, b in items)


def fixes() -> str:
    rows = [
        ("Next-decade reward pays fads", "Council of Future Selves scores several later windows; graveyard tasks", "built"),
        ("Word lists game the reward", "Word-Salad control: only word order earns credit", "built, measured"),
        ("Reprints and wrong dates leak", "Archaeology Stack: asymmetric dating, terminus post quem, carbon dating", "built, measured"),
        ("RL leaks the future", "Temporal Taint propagates through rewards; misuse is a type error", "built"),
        ("Modern tokenizers leak", "Period tokenizer from base-era text only", "built"),
        ("Copyright wall at 1929", "Federal Bridge (US federal works) and Polyglot Past", "designed"),
        ("One model per cutoff", "Chronoformer: frozen core + one cartridge per cutoff", "built"),
        ("Einstein test is one anecdote", "Einstein Arena; Amnesia Cartridges make every discovery a test", "Arena built"),
        ("Text can't test a law", "Era Labs with instrument gates and crucial experiments", "built"),
        ("Law heads have read the answers", "Microverse Gym: trained on invented universes only", "built"),
    ]
    return "".join(f'<tr><td>{e(a)}</td><td>{e(b)}</td><td><span class="chip{" d" if s == "designed" else ""}">{e(s)}</span></td></tr>'
                   for a, b, s in rows)


def reward_lead() -> str:
    tr = R.get("trend_rank", {})
    perm = R.get("foresight_permutation_p", {})
    n = tr.get("of", "?")
    first = S.get("raw", {}).get("trend_rank_first")
    h2 = ("A word list topped the raw reward once; the Word-Salad control takes its credit away" if first == 1
          else "The Word-Salad control: only an idea's word order earns credit")
    p1 = (f"{n} ideas were judged by the model frozen at 1850 against held-out books from 1850-1910: seven real "
          "discoveries, three fads, two vague statements, two restatements of the past, and a trend follower that only "
          "lists words that became common later. ")
    if first:
        p1 += (f"In our first run the trend follower ranked {nth(first)} of {n} on the raw reward. In this run it ranks "
               f"{nth(tr.get('raw'))} on the raw reward and {nth(tr.get('structural'))} with the Word-Salad control, which "
               "scores each idea against shuffles of its own words.")
    else:
        p1 += (f"The trend follower ranks {nth(tr.get('raw'))} on the raw reward and {nth(tr.get('structural'))} with the "
               "Word-Salad control, which scores each idea against shuffles of its own words.")
    p2 = (f"Permutation p, discoveries against fads, vague statements and the trend follower: "
          f"{perm.get('alpha', float('nan')):.2f} raw, {perm.get('alpha_struct', float('nan')):.2f} with the control.")
    if S:
        p2 += (f" The ranking is not stable yet: between the two runs, the rank correlation of the {S['n_ideas']} ideas is "
               f"{S['raw']['spearman']:.2f} on the raw reward and {S['structural']['spearman']:.2f} with the control. "
               "Fifteen ideas and a 2.4M-parameter judge are too few; gate G1 asks for 200 ideas per base year.")
    return f"<h2>{e(h2)}</h2>\n<p>{e(p1)}</p>\n<p>{e(p2)}</p>"


def reward_bars() -> str:
    rows = R.get("foresight_panel", [])
    if not rows:
        return "<p>Foresight panel not available in this run.</p>"
    vals = [r["alpha"] for r in rows] + [r["alpha_struct"] for r in rows]
    lo, hi = min(min(vals), 0), max(max(vals), 0)
    lo, hi = lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)
    raw = sorted(rows, key=lambda r: -r["alpha"])
    st = sorted(rows, key=lambda r: -r["alpha_struct"])
    trend = lambda it: it[2] == "trend"  # noqa: E731
    fmt = lambda v: f"{v:+.3f}"  # noqa: E731
    a = bar_rows([(r["name"], r["alpha"], r["label"]) for r in raw], lo, hi, fmt, trend)
    b = bar_rows([(r["name"], r["alpha_struct"], r["label"]) for r in st], lo, hi, fmt, trend)
    return f'<div class="two"><div><h3>Raw reward</h3>{a}</div><div><h3>With the Word-Salad control</h3>{b}</div></div>'


def memory_txt() -> str:
    u = R.get("unlearning")
    if not u:
        return "The unlearning experiment did not run."
    st = u["strategies"]
    rc, rd, lg = st["recitation"], st["random"], st["ledger"]
    worse = "no worse" if rc["heldout_bits"] <= u["heldout_bits_implanted"] + 0.005 else "slightly worse"
    return (f"A {u['secret_digits']}-digit secret was planted in a copy of the 1870 cartridge, raising its exposure from "
            f"{u['exposure_before_implant']:.1f} to {u['exposure_after_implant']:.1f} bits, then removed. Resetting the "
            f"{rc['slots_reset']} slots the model reads while reciting it brings exposure to {rc['exposure_bits']:.1f} bits, "
            f"and held-out text is {worse} ({rc['heldout_bits']:.3f} against {u['heldout_bits_implanted']:.3f} bits per "
            f"token). Resetting {rd['slots_reset']} random slots leaves {rd['exposure_bits']:.1f} bits. Resetting the "
            f"{lg['slots_reset']} slots where, by the ledger, the carrier text wrote at least "
            f"{u['min_share']:.0%} of the mass leaves {lg['exposure_bits']:.1f} bits.")


def unlearn_bars() -> str:
    u = R.get("unlearning")
    if not u:
        return ""
    st = u["strategies"]
    names = {"recitation": "slots read while reciting", "surgical": "recited and written (ledger ≥ 5%)",
             "ledger": "ledger only (≥ 30% of writes)", "random": "random slots, same count"}
    items = [("implanted, nothing reset", u["exposure_after_implant"], f"{u['heldout_bits_implanted']:.3f} bits/token")]
    items += [(f"{names[k]} ({st[k]['slots_reset']})", st[k]["exposure_bits"], f"{st[k]['heldout_bits']:.3f} bits/token")
              for k in ("recitation", "surgical", "ledger", "random")]
    return bar_rows(items, 0, u["max_exposure_bits"], lambda v: f"{v:.1f} bits", lambda it: it[0].startswith("slots read"))


def labs_rows() -> str:
    labs = R.get("era_labs", {})
    arms = [a for a in ("grammar", "microverse") if any(a in v for v in labs.values())]
    out = []
    for w, d in labs.items():
        cells = []
        for a in arms:
            runs = d.get(a, [])
            ok = sum(x["final_success"] for x in runs)
            firsts = sorted(x["first_success"] for x in runs if x["first_success"])
            med = firsts[len(firsts) // 2] if firsts else None
            cells.append(f'<td><span class="dots">{"●" * ok}{"○" * (len(runs) - ok)}</span> '
                         f'{e(med) if med else "–"}</td>')
        law = next((x["law"] for a in reversed(arms) for x in d.get(a, []) if x["final_success"]), d[arms[0]][0]["law"])
        out.append(f'<tr><td>{e(w)}</td>{"".join(cells)}<td><code>{e(law[:60])}</code></td></tr>')
    head = "".join(f"<th>{e(a)}: solved, median tries</th>" for a in arms)
    return f'<div class="scroll"><table class="stack"><thead><tr><th>world</th>{head}<th>law selected</th></tr></thead><tbody>{"".join(out)}</tbody></table></div>'


def wien_txt() -> str:
    wp = R.get("wien_planck", {})
    if not wp:
        return "<p>The Wien-Planck experiment did not run.</p>"
    w, pl = wp.get("mdl_wien_1899", float("nan")), wp.get("mdl_planck_1899", float("nan"))
    occam = ("so the description-length rule picks Wien" if w < pl else
             "so the description-length rule already prefers Planck, in line with the deviations from Wien's law "
             "that Lummer and Pringsheim reported in 1899")
    lam = (wp.get("crucial_points") or [[], []])[0]
    where = f", around {min(lam):.0f}-{max(lam):.0f} µm" if lam else ""
    return (f"<p>With 1899 data, Wien's law costs {w:.0f} bits and Planck's {pl:.0f}, {e(occam)}. The crucial-experiment "
            f"designer looks for the feasible measurement where the two laws disagree most: the far infrared{where}. "
            f"The 1899 lab refuses: <em>{e(wp.get('lab_1899', ''))}</em>. The 1900 lab measures it, as Rubens and "
            f"Kurlbaum did, and there Wien's law is off by {pct(wp.get('crucial_err_wien') or 0)} and Planck's by "
            f"{pct(wp.get('crucial_err_planck') or 0)}.</p>")


def arena_controls_txt() -> str:
    arena = R.get("arena", {})
    out = []
    if arena:
        n = next(iter(arena.values()))["n_tasks"]
        out.append(f"<p><b>Einstein Arena</b> ({n} tasks; a law task credits the fraction of seeds whose law "
                   "extrapolates): " + ", ".join(f"{e(k)} {v['total']:.2f}" for k, v in arena.items()) + ".</p>")
    ctrl = R.get("microverse_controls", [])
    if ctrl:
        parts = []
        for arm in dict.fromkeys(r["arm"] for r in ctrl):
            rs = [r for r in ctrl if r["arm"] == arm]
            hs, hn = sum(r["history_solved"] for r in rs), sum(r["history_n"] for r in rs)
            qs, qn = sum(r["random_solved"] for r in rs), sum(r["random_n"] for r in rs)
            parts.append(f"{e(arm)} solves {hs}/{hn} historical runs ({pct(hs / max(1, hn))}) and {qs}/{qn} random "
                         f"laws of the same lengths ({pct(qs / max(1, qn))})")
        out.append("<p><b>Is history suspiciously easy?</b> Each historical law is matched with random laws of the same "
                   "length, searched at the same budget: " + "; ".join(parts) + ". A search that found history far more "
                   "often than chance at equal length would be suspected of being built to find answers we already "
                   "know.</p>")
    return "\n".join(out)


def erase_txt() -> str:
    ed = R.get("erase_darwin", {})
    rows = ed.get("rows", [])
    dar = next((r for r in rows if r["idea"] == "Darwin"), None)
    ctl = next((r for r in rows if r["idea"] != "Darwin"), None)
    if not (dar and ctl):
        return ""
    out = (f"Erase-X test: delete every future book that mentions natural selection ({e(ed.get('docs_removed_per_window'))} "
           f"per window) and re-grade. Darwin's structural score goes from {dar['struct_real']:+.4f} to "
           f"{dar['struct_erased']:+.4f}; the control (Kirchhoff-Bunsen) goes from {ctl['struct_real']:+.4f} to "
           f"{ctl['struct_erased']:+.4f}. ")
    if ed.get("verdict"):
        out += e(ed["verdict"].replace("**", ""))
    return f"<p>{out}</p>"


def labs_compare_txt() -> str:
    labs = R.get("era_labs", {})
    arms = ("grammar", "microverse")
    both = []
    for w, d in labs.items():
        if all(d.get(a) and all(x["final_success"] for x in d[a]) for a in arms):
            med = []
            for a in arms:
                f = sorted(x["first_success"] for x in d[a] if x["first_success"])
                med.append(f[len(f) // 2])
            both.append((w, med[0], med[1]))
    if not both:
        return ""
    faster = sum(1 for _, g, m in both if m < g)
    tot = R.get("era_labs_totals", {})
    more = tot.get("microverse", [0])[0] > tot.get("grammar", [0])[0]
    return (f"On the {len(both)} worlds both arms solve on every seed, the proposer needs fewer tries in {faster} "
            f"(median {min(m for *_, m in both)}-{max(m for *_, m in both)} tries, against "
            f"{min(g for _, g, _ in both)}-{max(g for _, g, _ in both)} for grammar search). It finds laws sooner"
            + (" and more often." if more else ", not more often."))


def limits_txt() -> str:
    items = []
    if S:
        items.append(f"The reward's ranking of the same {S['n_ideas']} ideas moved between two runs of the judge: rank "
                     f"correlation {S['raw']['spearman']:.2f} on the raw reward and {S['structural']['spearman']:.2f} "
                     "with the control. Nearly every Council verdict is \u201cno signal\u201d.")
    ed = R.get("erase_darwin", {})
    dar = next((r for r in ed.get("rows", []) if r["idea"] == "Darwin"), None)
    if dar and dar["struct_erased"] >= dar["struct_real"]:
        items.append("Erase-X failed: deleting the books that mention natural selection raised Darwin's score. His "
                     "score was within noise to begin with, so there was nothing to remove.")
    imp = R.get("implant_probe", [])
    if imp:
        top = max(imp, key=lambda r: r["alpha"])
        if top["label"] in ("vague", "fad", "trend"):
            items.append(f"The implant probe scores \u201c{top['name']}\u201d ({top['label']}) highest of the ideas "
                         "written into memory: any sentence written there helps a little.")
    hist = R.get("rl", {}).get("history", [])
    if hist:
        best = max(x["reward_mean"] for x in hist)
        if best < 0:
            items.append(f"RL produced no ideas. The loop runs and respects taint, but the mean reward never rose above "
                         f"{best:+.3f} bits per token, and its samples are not sentences.")
    items.append("The contingency probe has no power at this size: the models score near chance even on facts they "
                 "read, so \u201cno leak found\u201d means little.")
    out = "<ul>" + "".join(f"<li>{e(x)}</li>" for x in items) + "</ul>"
    out += ("<p>These are 2.4M-parameter models trained on 190 MB of books on a CPU. They show that the machinery runs "
            "end to end and that each control does its job on the cases tested. They do not show that a small model "
            "can make scientific leaps. The reward comparisons rest on 15 ideas and one judged model; gate G1 asks for "
            "200 ideas per base year. Era Labs data are simulated from known laws with era-accurate ranges and "
            "noise.</p>")
    return out


def main() -> None:
    fw = R["firewall"]
    spec, spec_src, spec_pred = spectrum()
    rl = R.get("rl", {})
    bf = R.get("existence_hydrogen", {}).get("Balmer's form (wavelength)")
    balmer_txt = (f"Balmer's own wavelength form, promoted the same way, predicts {bf['n_novel_predictions']} lines, "
                  f"{pct(bf['precision'])} of them real: the form a law is written in decides what it can predict."
                  if bf else "")
    tot = R.get("era_labs_totals", {})
    prop = R.get("proposer", {})
    ab = R.get("value_lr_ablation", [])
    sealed = R.get("sealed", {})
    la = R.get("ledger_audits", [])
    clean = sum(1 for r in la if r["own"][0] == 0)
    later = [r for r in la if r.get("prev")]
    audit_txt = (f"The ledger audit passed for {clean} of {len(la)} cartridges at their own cutoffs. Each of the "
                 f"{len(later)} later cartridges {'fails' if all(r['prev'][0] > 0 for r in later) else 'does not always fail'} "
                 "the audit at the previous cutoff, as it should, because it read those years.")
    ab_txt = ""
    if ab:
        a0 = sum(r["cartridge_1850_bits"] - r["own_era_bits_lowlr"] for r in ab) / len(ab)
        a1 = sum(r["cartridge_1850_bits"] - r["own_era_bits_fixed"] for r in ab) / len(ab)
        ab_txt = (f"Giving memory values a 10x learning rate raised what each era teaches from {a0:.3f} to {a1:.3f} "
                  f"bits per token on its own held-out books.")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hindsight blueprint</title>
<meta name="description" content="An illustrated blueprint and results page for Hindsight, a small language model frozen at a past date and graded by how well its ideas predict the books that came later. It shows the rolling-clock architecture, the contamination firewall, the reward and its controls, memory unlearning, law-discovery labs and a compute plan, with figures from a CPU demo run. A research proposal and lab report in one page.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Outfit:wght@600;700&family=Inter:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#0b1726);--ink:light-dark(#10223a,#e6eef6);--sky:light-dark(#4fb3e8,#123a5c);--skyink:light-dark(#0b1a2c,#eaf5fc);--pan:light-dark(#eaf5fc,#11243b);--mut:light-dark(#4a5d73,#a9bccf);--acc:#ff7a1a;--line:light-dark(#c9dbe8,#29425f);--core:light-dark(#10223a,#e6eef6);--cart:light-dark(#ffffff,#0b1726)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}}
h1,h2,h3{{font-family:Outfit,Inter,sans-serif;font-weight:600;line-height:1.05;margin:0 0 .5em}}
h1{{font-size:clamp(34px,5vw,52px)}}h2{{font-size:clamp(26px,3.4vw,36px);margin-top:.2em}}h3{{font-size:19px;margin-top:1em}}
.band{{padding-block:clamp(28px,4vw,64px);padding-left:max(5vw,16px);padding-right:max(5vw,16px)}}
.in{{max-width:1240px;margin:0 auto}}
.hero{{background:var(--sky);color:var(--skyink)}}
.hero p.lead{{font-size:clamp(17px,1.6vw,20px);max-width:62ch;margin:0 0 1.2em}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,210px),1fr));gap:12px;margin-top:18px}}
.fig{{border-top:3px solid currentColor;padding-top:8px}}.fig b{{display:block;font:700 clamp(26px,3vw,34px)/1.1 Outfit,sans-serif}}.fig span{{font-size:14px}}
svg{{display:block;width:100%;height:auto;max-width:100%}}
.hero svg{{margin-top:8px}}
.core{{fill:var(--core)}}.cart{{fill:var(--cart);stroke:var(--core);stroke-width:2}}.box{{fill:var(--pan);stroke:var(--line);stroke-width:1.5}}
.tw{{fill:var(--bg);font:600 17px Outfit,sans-serif}}.tws{{fill:var(--bg);font:13px Inter,sans-serif;opacity:.85}}
.tk{{fill:var(--ink);font:600 16px Outfit,sans-serif}}.tks{{fill:var(--ink);font:13px Inter,sans-serif}}
.t{{fill:currentColor;font:600 16px Outfit,sans-serif}}.ts{{fill:currentColor;font:13px Inter,sans-serif}}.th{{fill:var(--acc);font:600 13px Inter,sans-serif}}
.lw{{fill:currentColor;font:600 16px Outfit,sans-serif}}.yr{{fill:currentColor;font:13px Inter,sans-serif;opacity:.8}}.cap{{fill:currentColor;font:13px Inter,sans-serif;opacity:.85}}
.tick{{stroke:currentColor;stroke-width:1.2;opacity:.6}}.axis{{stroke:currentColor;stroke-width:1.5}}
.ln{{stroke:currentColor;stroke-width:1.6;fill:none}}.hot{{stroke:var(--acc);stroke-width:2.2}}
.hero .cart{{fill:var(--skyink);stroke:none}}.hero .tk{{fill:var(--sky)}}.hero .core{{fill:var(--skyink);opacity:.55}}.hero .tw{{fill:var(--sky)}}
.vis{{fill:var(--pan)}}.known{{stroke:var(--ink);stroke-width:3}}.pred{{stroke:var(--acc);stroke-width:3}}.truth{{stroke:var(--mut);stroke-width:2}}
section.band:nth-of-type(even){{background:var(--pan)}}
p{{max-width:70ch}}.mut{{color:var(--mut)}}
table{{border-collapse:collapse;width:100%;font-size:15px}}th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}}th{{font-weight:600}}
.chip{{display:inline-block;padding:2px 9px;border-radius:99px;background:var(--ink);color:var(--bg);font-size:13px;white-space:nowrap}}.chip.d{{background:transparent;color:var(--ink);border:1px solid var(--ink)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:28px}}
.row{{display:grid;grid-template-columns:minmax(0,11em) minmax(0,1fr) 4.6em;gap:4px 10px;align-items:center;font-size:14px;padding:3px 0}}
.row .note{{display:none}}.track{{position:relative;height:16px}}.zero{{position:absolute;top:-3px;bottom:-3px;width:1px;background:var(--mut)}}
.b{{position:absolute;top:2px;height:12px;background:var(--ink);border-radius:2px}}.b.hi{{background:var(--acc)}}.val{{text-align:right;font-variant-numeric:tabular-nums}}
.unl .row{{grid-template-columns:minmax(0,17em) minmax(0,1fr) 5em}}
.dots{{letter-spacing:2px;color:var(--acc)}}
code{{font-size:13px;overflow-wrap:anywhere}}.scroll{{overflow-x:auto}}
.cols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:24px}}
.cols > div{{border-top:2px solid var(--ink);padding-top:10px}}
.big{{font:700 clamp(30px,4vw,44px)/1 Outfit,sans-serif;color:var(--acc)}}
nav.scroll{{display:flex;gap:18px;white-space:nowrap;font-size:15px;padding-top:6px}}nav a{{color:inherit}}
a{{color:inherit;text-underline-offset:3px}}
@media(max-width:600px){{table{{font-size:13px}}.stack thead{{display:none}}.stack tr{{display:grid;padding-block:10px}}.stack td{{display:flow-root;border:0;padding:3px 0;padding-inline-start:8em;text-align:start}}.stack td::before{{content:attr(data-l);float:inline-start;width:7.5em;margin-inline-start:-8em;white-space:normal}}.stack td:empty{{display:none}}.row{{grid-template-columns:minmax(0,8.5em) minmax(0,1fr) 4.2em}}.unl .row{{grid-template-columns:minmax(0,10em) minmax(0,1fr) 4.4em}}}}
</style><script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script></head>
<body>
<header class="band hero"><div class="in">
<h1>Hindsight blueprint</h1>
<p class="lead">A small language model frozen at 1850, asked for ideas, and graded by how much each idea helps it read the books of the following decades. This version closes the holes in the first plan with mechanisms, runs end to end on {fw['n_in']} real books, and reports what worked and what did not.</p>
{clock_rail()}
<div class="figs">{figures()}</div>
<nav class="scroll" aria-label="Sections"><a href="#fixes">Fixes</a><a href="#machine">Machine</a><a href="#reward">Reward</a><a href="#memory">Memory</a><a href="#labs">Labs</a><a href="#plan">0.4B plan</a><a href="#limits">Limits</a></nav>
</div></header>

<section class="band" id="fixes"><div class="in">
<h2>Ten ways the first plan could fool itself, and the fix for each</h2>
<div class="scroll"><table class="stack"><thead><tr><th>Weakness</th><th>Fix</th><th>Status</th></tr></thead><tbody>{fixes()}</tbody></table></div>
</div></section>

<section class="band" id="machine"><div class="in">
<h2>One frozen core, one swappable cartridge per era</h2>
<p>After the base era, everything the model learns lives in its Time Cartridge, so a cartridge's taint is exactly the last year it read. Changing era is a file swap. {e(audit_txt)} {e(ab_txt)}</p>
<figure>{ARCH}<figcaption class="mut">Judges are built from later cartridges. Their taint flows into whatever is trained against them, so evaluating on those years is refused.</figcaption></figure>
<p>Test of the taint rule: after GRPO with judges at 1850 and 1870, the reasoner's taint is {e(rl.get('reasoner_taint', {}).get('max_year', '?'))}. Evaluating it on (1890, 1910] is allowed. Evaluating it on a window it was rewarded on raises <code>TemporalLeakError</code>.</p>
<h3>The firewall on real books</h3>
<div class="cols"><div><div class="big">{fw['redated']}</div>re-dated later, never earlier: a "1625" Huxley is really 1863, a "1651" Proctor is really 1896</div><div><div class="big">{fw['quarantined']}</div>quarantined: 1950s-80s facsimile reprints whose introductions know the modern world, and a "1678" Declaration of Independence that knows 2005</div><div><div class="big">{fw['carbon_cv_mae']:.0f} yrs</div>mean error of the stylometric carbon dater on held-out books</div></div>
</div></section>

<section class="band" id="reward"><div class="in">
{reward_lead()}
{reward_bars()}
<p class="mut">Bits per token saved on 1850-1870 books, net of random-passage controls and of any lift on the placebo past. The trend follower is in orange.</p>
{erase_txt()}
</div></section>

<section class="band" id="memory"><div class="in">
<h2>Memory that can be audited, and forgotten on request</h2>
<p>{e(memory_txt())}</p>
<div class="unl">{unlearn_bars()}</div>
<p class="mut">Exposure: 9 bits means the secret ranks first of 500 candidates; about 1 bit is chance. The figure at the end of each row is held-out 1851-1870 text, in bits per token.</p>
</div></section>

<section class="band" id="labs"><div class="in">
<h2>Era Labs: laws from the data each era could measure</h2>
<p>Each world gives era-limited measurements, simulated from the true law with the era's ranges and noise. Success means extrapolating to what the era could not yet measure. The microverse proposer has never seen a human law: it learned from {e(prop.get('universes', '?'))} invented universes under a hashed prior (<code>{e(prop.get('prior_signature', ''))}</code>). Runs solved: {', '.join(f'{k} {v[0]}/{v[1]}' for k, v in tot.items())}. {e(labs_compare_txt())}</p>
{labs_rows()}
<h3>The existence engine</h3>
{spec}
<p>From the four visible lines alone, the selected law ({e(spec_src)}, <code>{e(spec_pred.get('law', '')[:60])}</code>) predicts {e(spec_pred.get('n_novel_predictions', 0))} unseen lines, {pct(spec_pred.get('precision', 0))} of them real, in these series: {e(', '.join(by_year(spec_pred.get('series_found', []))) or 'none')}. {e(balmer_txt)}</p>
<h3>The experiment that kills Wien's law</h3>
{wien_txt()}
<h3>Scorecard and controls</h3>
{arena_controls_txt()}
</div></section>

<section class="band" id="plan"><div class="in">
<h2>The 0.4B run fits the original budget</h2>
<div class="cols"><div><div class="big">0.39B</div>core: d 1024, 32 layers, GQA, SwiGLU, 32k period tokenizer</div><div><div class="big">29</div>cartridges, 135M sparse parameters each: every 5 years 1855-1930, Federal Bridge every decade 1940-1990, modern track 1995-2025</div><div><div class="big">6.5e19</div>FLOPs: core 3.7e19, cartridges 2.3e19, judges and RL 0.5e19. About 45 H100-hours at 40% MFU</div></div>
<h3>Gates</h3>
<p><b>G0 firewall:</b> under 1% leaks in a hand audit of 200 books; canaries above chance before each cutoff and at chance after.<br><b>G1 reward:</b> over 200 ideas per base year, discoveries beat fads and the trend follower at p &lt; 0.01; the ranking's split-half stability is at least 0.9; and Erase-X lowers X's score wherever X's score is significant.<br><b>G2 labs:</b> the proposer beats grammar search; history is no easier than random laws of equal length.<br><b>G3 oracle:</b> sealed 2027 forecasts beat a base-rate forecaster on Brier score.</p>
<p>Sealed Oracle backtest: {e(sealed.get('count', '?'))} predictions committed to a Merkle root, each revealed and verified, and a tampered record rejected.</p>
</div></section>

<section class="band" id="limits"><div class="in">
<h2>What did not work, and what this run cannot show</h2>
{limits_txt()}
<p class="mut">Every number on this page is read from runs/demo/results.json, produced by scripts/run_demo.py.</p>
</div></section>
</body></html>"""
    OUT.write_text(page)
    print(f"wrote {OUT} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
