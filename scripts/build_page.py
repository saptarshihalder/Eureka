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
_JR, _JP = ROOT / "reports" / "jump_1899.json", ROOT / "reports" / "jump_predictions.json"   # scripts/jump_test.py
JR = json.loads(_JR.read_text()) if _JR.exists() else {}
JP = json.loads(_JP.read_text()) if _JP.exists() else {}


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
    if JR and JP:
        mu = JP["predictions"]["muon"]
        got = [r["measured"] for r in JR["results"] if r["id"].startswith("muon")]
        items.append((f"{mu['value']:.1f} ± {mu['sigma']:.1f}",
                      "times longer a circulating muon lives, as the symbolic jump engine predicts from data dated 1899 "
                      f"or earlier; CERN measured {min(got):.1f} in 1977"))
    return "".join(f'<div class="fig"><b>{e(a)}</b><span>{e(b)}</span></div>' for a, b in items)


FIXES = [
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
        ("Test ideas give away their answers", "Period-vocabulary rule, a blind word-count baseline, and pre-registration", "built, measured"),
        ("The in-context reward is unstable", "Prospective Influence: the idea's gradient against the future books', knowable directions removed", "built; failed its test"),
        ("Being talked about is not being right", "Stance contrast: score an idea against its own negation", "built; failed its test"),
        ("Loss probes cannot rule out a leak", "Replay audit: hashed recipe, data, weights and checkpoints; anyone can rerun it, segment by segment", "built, measured"),
        ("Search misses laws that repair old ones", "Structured search with paradigm repair", "built, measured"),
        ("A search prior built from hindsight", "Prior check on random laws of equal length; a hybrid search that leaves the simple families when the era's own data reject them", "built, measured"),
        ("Only ideas were graded, not connections", "Swanson engine: which concepts will meet", "built, measured"),
        ("Rounding noise hides small leaks across hardware", "Routing witness: the memory's slot choices are recorded, checked by the auditor and replayed", "built, measured"),
        ("Nothing tests the jump itself", "Jump engine: bend the symmetry algebra only when 1899 data demand it; predictions registered before scoring", "built, measured"),
]


def fixes() -> str:
    rows = FIXES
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
    arms = [a for a in ("grammar", "microverse", "structured", "hybrid") if any(a in v for v in labs.values())]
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
    pc = R.get("prior_check", {})
    st, hy = pc.get("structured"), pc.get("hybrid")
    if st and hy:
        txt = (f"One-sided Fisher test that history is easier: structured p = {st['p_history_easier']:.2g}"
               + (" (flagged)" if st["flagged"] else "") + f", hybrid p = {hy['p_history_easier']:.2g}"
               + (" (flagged)" if hy["flagged"] else "") + ". ")
        if st["flagged"]:
            txt += ("The structured families are the shapes physicists already knew laws take, so part of their Era "
                    "Labs score is built in. ")
        txt += (f"The hybrid keeps the structured law only when it fits the era's own data within the noise; it "
                f"escalated on {hy.get('escalated_random', 0)} of {hy['random'][1]} random laws and "
                f"{hy.get('escalated_history', 0)} of {hy['history'][1]} historical runs, and raises the random-law "
                f"score from {st['random'][0]} to {hy['random'][0]} of {hy['random'][1]}. "
                + ("The gap narrows but does not close: some laws fit a simple family within the noise and still fail "
                   "to extrapolate, and no test on the era's data can see that." if hy["flagged"] else
                   "At this sample size the gap closes."))
        out.append(f"<p>{e(txt)}</p>")
    hc = R.get("hybrid_confirmation")
    if hc:
        sv, H, n = hc["solved"], hc["H"], hc["n_laws"]
        txt = (f"The switch level was chosen after looking at these controls, so the hybrid was then tested again, "
               f"pre-registered, on {n} fresh random laws. It solves {sv['hybrid']} of them and the structured search "
               f"alone {sv['structured']}: {hc['discordant']['hybrid_only']} gained, {hc['discordant']['structured_only']} "
               f"lost (p = {H['HC1']['p']:.0e}). The gap with history "
               + (f"remains ({hc['history'][0]} of {hc['history'][1]} against {sv['hybrid']} of {n}, p = {H['HC2']['p']:.0e}): "
                  "the search still finds the laws we know more often than laws nobody knows, so gate G2 is not met."
                  if H["HC2"]["passed"] else
                  f"is no longer significant ({hc['history'][0]} of {hc['history'][1]} against {sv['hybrid']} of {n})."))
        out.append(f"<p>{e(txt)}</p>")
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


def repair_txt() -> str:
    sp = R.get("structured_planck")
    planck = R.get("era_labs", {}).get("planck", {}).get("structured", [])
    if not sp or not planck:
        return ""
    r0 = planck[0]
    return (f"The structured search screens straight lines in transformed coordinates, power laws and exponentials by "
            f"least squares, in a fixed order of simplicity. On Planck it does something new: it starts from the law "
            f"it selected itself on the 1899 data, {sp['law_1899']}, which fails the 1900 far-infrared test, and "
            f"tries the edits physicists tried. "
            + (f"After {r0['first_success']} hypotheses it holds {r0['law']}, which extrapolates: exp(-u) has "
               "become 1/(exp(u) - 1), the step Planck took in October 1900." if r0["final_success"] else
               "The repair did not find a law that extrapolates.")
            + (f" Wherever the radiance is at least 0.1% of its peak, it is within {sp['max_dev_vs_truth']:.1%} of "
               f"the simulator's law (the noise is 3%)." if sp.get("max_dev_vs_truth") is not None else ""))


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


def judge_section() -> str:
    c = R.get("pi_confirmation")
    sel = R.get("pi_selection", [])
    if not c:
        return ""
    res, H = c["results"], c["results"]["H"]
    rows = [("Good ideas (discoveries, ahead of their time) above bad (fads, vague, trend lists)", f"AUC {H['H1']['auc']:.2f}, p = {H['H1']['p']:.2f}", H["H1"]["passed"]),
            ("Beats the word-count baseline", f"{H['H2']['auc_pi']:.2f} against {H['H2']['auc_lexical']:.2f}", H["H2"]["passed"]),
            ("Split-half reliability at least 0.9", f"{H['H3']['spearman']:.2f}", H["H3"]["passed"]),
            ("Discoveries above restatements of the past", f"AUC {H['H4']['auc']:.2f}", H["H4"]["passed"]),
            ("Attribution points at the books that mention the idea", f"{H['H5']['above_half']} of {H['H5']['n']}, p = {H['H5']['p']:.3f}", H["H5"]["passed"])]
    body = "".join(f'<tr><td>{e(a)}</td><td>{e(b)}</td><td><span class="chip{"" if ok else " d"}">{"passed" if ok else "failed"}</span></td></tr>'
                   for a, b, ok in rows)
    mb = res["pi"]["mean_by_label"]
    dev_lex = sel[0]["dev_auc_lexical"] if sel else None
    n_pass = sum(v["passed"] for v in H.values())
    lead = (f"The judge was tested the way a drug is: {res['n_items']} items, written only in words the books up to "
            "1850 use, with the panel, the settings and five hypotheses hashed and published before a single item "
            f"was scored. {n_pass} of 5 passed.")
    why = ""
    if dev_lex is not None:
        why += (f"On the first panel, a word count with no model at all scored {dev_lex:.2f}: modern phrasing gave the "
                f"answers away. On the period-worded panel it scores {res['lexical']['auc_good_bad']:.2f}, and so does "
                "nothing else here: the in-context judge reaches "
                f"{res['in_context']['auc_good_bad']:.2f}. ")
    if mb["fad"] > mb["discovery"]:
        why += (f"Fads score well above discoveries (mean z {mb['fad']:+.2f} against {mb['discovery']:+.2f}): the "
                "books after 1850 discuss the hollow earth and the canals of Mars at length, and a reward for "
                "predicting the future's text pays for being talked about. The fix tried next is a stance "
                "contrast: score each idea against its own negation, so that the topic cancels.")
    out = (f'<h2>The judge, tested before it was trusted</h2><p>{e(lead)}</p>'
           f'<div class="scroll"><table class="stack"><thead><tr><th>Pre-registered hypothesis</th><th>Measured</th>'
           f'<th>Result</th></tr></thead><tbody>{body}</tbody></table></div><p>{e(why)}</p>')
    sc = R.get("stance_confirmation")
    if sc:
        HS, mbs = sc["H"], sc["mean_by_label"]["pi_stance"]
        rows2 = [("Stance, gradient judge: good ideas above bad", f"AUC {HS['HS1']['auc']:.2f}, p = {HS['HS1']['p']:.2f}", HS["HS1"]["passed"]),
                 ("Stance, gradient judge: discoveries above fads", f"AUC {HS['HS2']['auc']:.2f}, p = {HS['HS2']['p']:.2f}", HS["HS2"]["passed"]),
                 ("Stance, in-context judge: good ideas above bad", f"AUC {HS['HS3']['auc']:.2f}, p = {HS['HS3']['p']:.2f}", HS["HS3"]["passed"]),
                 ("Stance beats the word-count stance", f"{HS['HS4']['auc_pi']:.2f} against {HS['HS4']['auc_lexical']:.2f}", HS["HS4"]["passed"]),
                 ("Check on the negations: word counts cannot tell them apart", f"AUC {HS['HS5']['auc']:.2f}, p = {HS['HS5']['p']:.2f}", HS["HS5"]["passed"])]
        body2 = "".join(f'<tr><td>{e(a)}</td><td>{e(b)}</td><td><span class="chip{"" if ok else " d"}">{"passed" if ok else "failed"}</span></td></tr>'
                        for a, b, ok in rows2)
        n2 = sum(HS[k]["passed"] for k in ("HS1", "HS2", "HS3", "HS4"))
        lead2 = ("So each idea was paired with a negation that changes as few words as possible, and the judges scored "
                 "the difference. The negations were written after the first results were known, on the same panel, so "
                 "this second test is weaker than the first; it was pre-registered all the same.")
        verdict = (f"{n2} of the 4 hypotheses about the judges passed. "
                   + (f"Discoveries now score above fads (mean {mbs['discovery']:+.4f} against {mbs['fad']:+.4f}). "
                      if mbs["discovery"] > mbs["fad"] else
                      f"Fads still score at or above discoveries (mean {mbs['fad']:+.4f} against {mbs['discovery']:+.4f}). ")
                   + ("Cancelling the topic was the missing step, at least on this panel."
                      if HS["HS1"]["passed"] and HS["HS2"]["passed"] else
                      "Cancelling the topic does not rescue the judge at this size: a 2.4M-parameter model keeps "
                      "little of whether an idea was asserted or denied. The 0.4B plan repeats the test on a fresh panel."))
        out += (f'<p>{e(lead2)}</p><div class="scroll"><table class="stack"><thead><tr><th>Pre-registered hypothesis</th>'
                f'<th>Measured</th><th>Result</th></tr></thead><tbody>{body2}</tbody></table></div><p>{e(verdict)}</p>')
    return out


def links_section() -> str:
    sw = R.get("swanson")
    if not sw:
        return ""
    comb = sw["rows"][-1]
    sim = next((r for r in sw["rows"] if r["score"] == "model similarity"), None)
    # bars start at chance (AUC 0.5)
    bars = bar_rows([(r["score"].replace(" (trained on 1830 -> 1850)", ""), r["auc"] - 0.5, "") for r in sw["rows"]], 0.0,
                    max(r["auc"] for r in sw["rows"]) - 0.5 + 0.02, lambda v: f"{v + 0.5:.2f}",
                    hi=lambda it: it[0].startswith("combiner"))
    top = ", ".join(f"{a} + {b}{' *' if ok else ''}" for a, b, ok in sw["top"][:10])
    return (f'<h2>Which ideas will meet?</h2><p>The Swanson engine reads the concept graph of the books up to 1850 and '
            f'ranks the {sw["pairs"]:,} concept pairs never yet linked by how likely they are to share a sentence by '
            f'1870; {sw["base_rate"]:.1%} do. Its weights were fitted on the 1830-1850 slice and frozen. It reaches '
            f'AUC {comb["auc"]:.2f}, and its top 1000 pairs hold {comb["p1000"] / sw["base_rate"]:.0f} times the base '
            f'rate of real future links.' + (f' The language model\'s own similarity of the two words scores '
            f'{sim["auc"]:.2f}: at this size the graph does the work.' if sim else '') + f'</p>{bars}'
            f'<p class="mut">AUC over all unlinked pairs; bars start at 0.5, which is chance. Top predictions '
            f'(* = linked by 1870): {e(top)}.</p>')


_SUP = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")


def sci(v: float, digits: int = 0) -> str:
    """6e-07 -> 6\u00d710\u207b\u2077"""
    m, ex = f"{v:.{digits}e}".split("e")
    return f"{m}\u00d710{str(int(ex)).translate(_SUP)}"


def replay_section() -> str:
    la = R.get("leak_audit_after_training")
    if not la:
        return ""
    tr = la["trials"]
    clean = [t for t in tr if t["kind"] == "clean"]
    fut = [t for t in tr if t["kind"] == "future"]
    plac = [t for t in tr if t["kind"] == "placebo"]
    fa = sum(t["p_future"] < 0.05 for t in clean) + sum(x["p_future"] < 0.05 for x in la["loo"])
    n_null = len(clean) + len(la["loo"])
    sizes = sorted({t["exposure_tokens"] for t in fut})
    n_at = {e: sum(t["exposure_tokens"] == e for t in fut) for e in sizes}
    miss_at = {e: sum(t["exposure_tokens"] == e and t["p_future"] >= 0.05 for t in fut) for e in sizes}
    missed = ", ".join((f"{miss_at[e]} of {n_at[e]} leaks of {e:,} tokens" if miss_at[e] < n_at[e] else
                        f"leaks of {e:,} tokens") for e in sizes if miss_at[e])
    one, sg = la["one_sequence"], la["segments"]
    k = one["step"] // sg["every"]
    floor = max(x["rel_dist"] for x in sg["honest_1_thread"])
    leak1 = sg["leaked_1_thread"][0]["rel_dist"]
    txt = (f"Can a test on the trained model show that it never saw the future? We planted leaks in the 1850 "
           f"cartridge and tried. Loss-based tests, calibrated against {len(la['replicas'])} cartridges retrained "
           f"with fresh seeds, catch big leaks but "
           + (f"miss {missed}, " if missed else "")
           + f"raise {fa} false alarm{'s' if fa != 1 else ''} in {n_null} audits of clean cartridges, and "
           + ("flag unseen books from 1807-1830 as readily as books from 1851-1870. " if any(t["p_future"] < 0.05 or t["p_contrast"] < 0.05 for t in plac)
              else "cannot tell books from just before the cutoff from books just after it. ")
           + "So the firewall checks the process instead. Each training run records its recipe, the hashes of its "
           f"dated data and of the weights it produced, and a hashed checkpoint every {sg['every']} steps. Rerunning it "
           f"on the same software is bit-exact: the honest cartridge {'passes' if la['replay_honest']['passed'] else 'FAILS'}. "
           f"A cartridge whose training differed in a single sequence of {one['tokens']} tokens from a book of "
           f"{one['year']}, out of {one['of_tokens']:,}, with every random draw the same, "
           f"{'fails' if not la['replay_forged']['passed'] else 'PASSES'}"
           + (", and replaying segment by segment points to the segment that holds it"
              if all((x["rel_dist"] == 0.0) == (n != k) for n, x in enumerate(sg["leaked_same_threads"])) else "")
           + f"; the loss test gives it p = {one['p_future']:.2f}.")
    wfloor = max(x["rel_dist"] for x in sg["witness_honest_1_thread"])
    wleak = sg["witness_leaked_1_thread"][0]["rel_dist"]
    txt2 = (f"Different hardware rounds differently, so a replay elsewhere lands near the checkpoints, not on them. "
            f"Replayed on one thread instead of {sg['threads']}, honest segments land up to {sci(floor)} of their "
            f"movement away and the one-sequence leak {sci(leak1)}"
            + (": too close to tell apart. " if leak1 < 10 * floor else ". ")
            + ("The culprit is the memory: each token reads its top 16 slots, and a rounding difference can flip a "
               "near-tie. " if floor > 10 * wfloor else "")
            + f"So the trainer also publishes every slot choice, a routing witness, and the auditor replays with it after "
            f"checking that each choice was a near-tie under its own arithmetic. Then honest segments land within "
            f"{sci(wfloor)} and the leak lands {wleak / max(wfloor, 1e-30):,.0f} times further, although its forger "
            "published a clean-looking witness. A tolerance is still a gap a forger can use (Fang et al. 2023), so it "
            "is recorded with the proof and set from the measured floor of the hardware that runs the audit.")
    sr = R.get("segment_replay")
    if sr:
        one_l = [x for x in sr["leaks"] if x["sequences"] == 1]
        txt2 += (f" Over {sr['noise_floor_witness']['n']} honest segment replays on other thread counts the witnessed "
                 f"floor is {sci(sr['noise_floor_witness']['max'])} (plain: {sci(sr['noise_floor_plain']['max'])}), and "
                 f"every one-sequence leak, at the first, middle or last step of its segment, lands at least "
                 f"{min(x['witness']['margin_over_floor'] for x in one_l):,.0f} times above it.")
    return f"<h3>A time lock you can check</h3><p>{e(txt)}</p><p>{e(txt2)}</p>"


def ladder() -> str:
    """The four corners of the family the engine finds, and the step the 1899 data take."""
    h = {r["algebra"]: r["H2"] for r in JP["survey"]["algebras"]}
    k = JP["kappa"]

    def bends(n):
        return "rigid" if n == 0 else f"bends {n} way{'s' if n != 1 else ''}"

    def node(x, y, name, n, hot=False, w=160, ht=66):
        return (f'<rect class="box{" hot" if hot else ""}" x="{x}" y="{y}" width="{w}" height="{ht}" rx="8"/>'
                f'<text class="t" x="{x + w // 2}" y="{y + ht * 0.42:.0f}" text-anchor="middle">{e(name)}</text>'
                f'<text class="ts" x="{x + w // 2}" y="{y + ht * 0.76:.0f}" text-anchor="middle">{e(bends(n))}</text>')

    def marker(i):
        return (f'<defs><marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                'orient="auto-start-reverse"><path d="M0,0L10,5L0,10z" fill="currentColor"/></marker></defs>')
    taken = JP["decisions"]["kappa"]["jump"]
    nh = h["Newton-Hooke, expanding"]
    label = (f"The family of space-time algebras the engine finds. Galilei {bends(h['Galilei'])}, Poincare "
             f"{bends(h['Poincare'])}, Newton-Hooke {bends(nh)}, de Sitter {bends(h['de Sitter'])}. "
             + ("The 1899 data take the step from Galilei to Poincare, adding an invariant speed; "
                if taken else "The 1899 data take no step; ")
             + "the step that adds a cosmological time stays a bound.")
    hot = " hot" if taken else ""
    v = ('<line class="ln" x1="{x}" y1="76" x2="{x}" y2="190" stroke-dasharray="6 5" marker-end="url(#jan)"/>'
         '<text class="ts" x="{tx}" y="128" text-anchor="{a}">+ τ</text>'
         '<text class="ts" x="{tx}" y="146" text-anchor="{a}">bound only</text>')
    narrow = (
        f'<svg class="fig-n" viewBox="0 0 360 320" role="img" aria-label="{e(label)}">' + marker("jan")
        + node(8, 10, "Galilei", h["Galilei"], w=132, ht=60) + node(220, 10, "Poincaré", h["Poincare"], taken, w=132, ht=60)
        + node(8, 196, "Newton–Hooke", nh, w=132, ht=60) + node(220, 196, "de Sitter", h["de Sitter"], w=132, ht=60)
        + f'<line class="ln{hot}" x1="144" y1="40" x2="214" y2="40" marker-end="url(#jan)"/>'
        '<text class="ts" x="179" y="30" text-anchor="middle">+ c*</text>'
        + (f'<text class="th" x="179" y="60" text-anchor="middle">taken</text>'
           f'<text class="th" x="179" y="77" text-anchor="middle">{k["z_vs_galilei"]:.0f}σ</text>' if taken else '')
        + '<line class="ln" x1="144" y1="226" x2="214" y2="226" marker-end="url(#jan)"/>'
        '<text class="ts" x="179" y="216" text-anchor="middle">+ c*</text>'
        + v.format(x=74, tx=84, a="start") + v.format(x=286, tx=276, a="end")
        + '<text class="ts" x="8" y="288">c*: an invariant speed</text>'
        '<text class="ts" x="8" y="308">τ: a cosmological time scale</text></svg>')
    return (
        f'<figure><svg class="fig-w" viewBox="0 0 640 300" role="img" aria-label="{e(label)}">' + marker("jar")
        + node(20, 30, "Galilei", h["Galilei"]) + node(460, 30, "Poincaré", h["Poincare"], taken)
        + node(20, 204, "Newton–Hooke", nh) + node(460, 204, "de Sitter", h["de Sitter"])
        + f'<line class="ln{" hot" if taken else ""}" x1="184" y1="63" x2="452" y2="63" marker-end="url(#jar)"/>'
        '<text class="ts" x="318" y="52" text-anchor="middle">+ an invariant speed</text>'
        + (f'<text class="th" x="318" y="86" text-anchor="middle">taken: {k["z_vs_galilei"]:.0f}σ in 1886, 1887 agrees</text>'
           if taken else '')
        + '<line class="ln" x1="184" y1="237" x2="452" y2="237" marker-end="url(#jar)"/>'
        '<text class="ts" x="318" y="226" text-anchor="middle">+ an invariant speed</text>'
        '<line class="ln" x1="100" y1="100" x2="100" y2="196" stroke-dasharray="6 5" marker-end="url(#jar)"/>'
        '<text class="ts" x="112" y="144">+ a cosmological time</text><text class="ts" x="112" y="162">bound only</text>'
        '<line class="ln" x1="540" y1="100" x2="540" y2="196" stroke-dasharray="6 5" marker-end="url(#jar)"/>'
        '<text class="ts" x="528" y="144" text-anchor="end">+ a cosmological time</text>'
        '<text class="ts" x="528" y="162" text-anchor="end">bound only</text>'
        '</svg>' + narrow + '<figcaption class="mut">Each corner is a possible symmetry of space and time; an arrow adds one new '
        'constant. The engine takes a step only when one experiment needs the constant and a second agrees on its '
        'value.</figcaption></figure>')


def jump_rows() -> str:
    R_ = {r["id"]: r for r in JR["results"]}
    P = JP["predictions"]

    def verdict(*ids):
        rs = [R_[i] for i in ids]
        ok = all(r["pass"] for r in rs)
        z = ", ".join(f"{r['z']:+.1f}σ".replace("-", "−") for r in rs if r.get("z") is not None and abs(r["z"]) < 1000)
        if ok:
            return f"pass{f' ({z})' if z else ''}"
        return "fails, as registered" if all(r["expected"] == "fail" for r in rs) else "FAILS"
    mp, mm = R_["muon+"], R_["muon-"]
    re_, rs_ = R_["rest_energy"], R_["redshift"]
    so, pr, ca = R_["deflection_sobral"], R_["deflection_principe"], R_["deflection_cassini"]
    la = R_["lambda"]
    rows = [
        ("How much longer muons live circulating at p = 29.3 mc (CERN 1977)",
         f"{P['muon']['value']:.1f} ± {P['muon']['sigma']:.1f} (Galilei: 1)",
         f"{mp['measured']:.2f} (μ⁺), {mm['measured']:.2f} (μ⁻)", verdict("muon+", "muon-")),
        ("Mass lost times c², over the gamma-ray energy (2005)",
         f"{P['rest_energy']['value']:.3f} ± {P['rest_energy']['sigma']:.3f} (electromagnetic mass, 1902–1905: 4/3)",
         f"{re_['measured']:.7f} ± {re_['sigma_meas']:.7f}", verdict("rest_energy")),
        ("Frequency shift of gamma rays falling 22.5 m (1960)", f"{P['redshift']['value'] * 1e15:.2f}×10⁻¹⁵",
         f"({rs_['measured'] * 1e15:.2f} ± {rs_['sigma_meas'] * 1e15:.2f})×10⁻¹⁵", verdict("redshift")),
        ("Starlight bent at the Sun's limb (1919)", f"{so['predicted']:.3f}″",
         f"{so['measured']:.2f} ± {so['sigma_meas']:.2f}″ (Sobral), {pr['measured']:.2f} ± {pr['sigma_meas']:.2f}″ (Príncipe)",
         verdict("deflection_sobral", "deflection_principe")),
        ("Space curvature, PPN γ (Cassini 2003)", f"{ca['predicted']:.0f}", f"{ca['measured']:.5f} ± {ca['sigma_meas']:.5f}",
         verdict("deflection_cassini")),
        ("Mercury's extra 43″ per century", "unexplained", "curvature (general relativity)", verdict("mercury")),
        ("The cosmological constant", f"below {sci(P['lambda']['lambda_bound_m-2'], 2)} m⁻²",
         f"{sci(la['measured'], 2)} m⁻² (Planck 2018)",
         f"pass, {la['orders_of_magnitude_below_bound']:.0f} orders of magnitude below the bound" if la["pass"] else verdict("lambda")),
    ]
    return "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td><td>{e(c)}</td><td>{e(d)}</td></tr>" for a, b, c, d in rows)


def jump_section() -> str:
    if not (JR and JP):
        return ""
    k, con, cs = JP["kappa"], JP["consilience_1887"], JP["invariant_speed_km_s"]
    sv = JP["survey"]
    h = {r["algebra"]: r["H2"] for r in sv["algebras"]}
    dims = ", one with ".join(d["dimension"].replace("^2", "²") for d in sv["directions_from_galilei"])
    items_ = json.loads((ROOT / "configs" / "jump_inputs_1899.json").read_text())["items"]
    n_in, n_q = len(items_), sum("quote" in v for v in items_.values())
    fc = JP["derived"]["frame_changes"]
    any_a = fc["any motion a(t)"]
    cf = {w["kc2_true"]: w for w in JP["counterfactual"]["worlds"]}
    others = [w for kk, w in cf.items() if kk > 0]
    lead = ("Zahavy (ICML 2026) argues that language models can run the deductive half of discovery but not the "
            "abductive jump from experience to new axioms, with Einstein's road to general relativity as the case "
            "study. The jump engine tries two jumps on that road, the kinematics of special relativity and the "
            "equivalence principle, as a mechanical search. It is a separate symbolic program, not the language "
            f"model: linear algebra and sympy, reading only {n_in} inputs dated 1899 or earlier, each stored with "
            f"its date and source, {n_q} with the sentence they are quoted from.")
    p1 = (f"Rule one: bend the symmetry. From rotations, parity, time reversal and the Jacobi identity alone, the "
          "engine finds every possible algebra of time and space translations, boosts and rotations (the family "
          "Bacry and Lévy-Leblond classified in 1968) and counts the ways each can be bent. Galilei's algebra, "
          f"Newton's Corollary V, bends {h['Galilei']} ways, each adding one constant, one with the units of {dims}; Poincaré's "
          f"bends {h['Poincare']} way and de Sitter's is rigid. The drag of light by moving water (1886), with "
          f"Lorentz's dispersion term (1895), puts the first constant at κc² = {k['kc2']:.3f} ± {k['sigma']:.3f}, "
          f"{k['z_vs_galilei']:.0f}σ from Galilei, and the 1887 null result agrees with that value "
          f"({abs(con['z']):.1f}σ; Galilean kinematics with a resting ether misses it by {abs(con['z_galilean_ether']):.0f}σ). "
          f"So the engine takes the step. Its invariant speed comes out at {cs['value']:,.0f} ± {cs['sigma']:,.0f} "
          f"km/s, against Michelson's {cs['light_speed_1879']:,} km/s for light, which it was never told to equate. "
          "Only Mercury's orbit bears on the second constant, and one experiment cannot meet the rule, so that "
          "constant stays a bound.")
    p2 = ("Rule two: enlarge the symmetry. Searching the changes of frame of Newton's equations, the engine finds "
          "that uniform motions are always symmetries, and that every accelerated change of frame is one "
          + ("exactly when inertial over gravitational mass is the same for all bodies" if any_a["symmetry"] == "only if" else "always")
          + ". Eötvös had checked that to 5×10⁻⁸ in 1890. Promoted to light and clocks, this is the equivalence principle.")
    reg = JR["prereg"]["created_utc"][:10]
    coef = JP["derived"]["rest_energy_coefficient"]
    p3 = (f"{'Every outcome landed as registered' if JR['as_registered'] else 'Not every outcome landed as registered'}: "
          f"the predictions, thresholds and expected failures were hashed and pushed on {reg}, before the scorer "
          "read a single later measurement. The two muon rows and the rest-energy row share one κ, so they are one "
          f"test, not three. The algebra also gives Thomas's factor of {JP['derived']['thomas_factor']:.2f} (1926) "
          + ("and a rest energy of exactly mc*², with c* its invariant speed" if coef == 1 else
             f"and a rest energy of {coef} mc*², with c* its invariant speed")
          + ", where the electromagnetic theories of the electron of 1902–1905 gave m = (4/3)E/c².")
    g = cf.get(0.0, {})
    cov = [w["muon_2sigma_coverage_when_jumped"] for w in others]
    p4 = ("What it does not show. It is not the language model and says nothing about what language models can do. "
          "Its search space and rules were written in 2026 by someone who knew the answers, and the later "
          "measurements were known too, so registering in advance fixes the predictions but cannot make the test "
          f"blind. In {g.get('worlds', 0)} simulated Galilean worlds it takes the step {g.get('jump_rate', 0):.0%} "
          f"of the time; in worlds with other invariant speeds it takes it {min(w['jump_rate'] for w in others):.0%} "
          f"to {max(w['jump_rate'] for w in others):.0%} of the time, and its 2σ muon interval then holds the true "
          f"value {min(cov):.0%} to {max(cov):.0%} of the time. So the rule follows the data, but that does not show "
          "anyone in 1899 would have chosen it. The ingredients are old: Lorentz's ether theory fits the same "
          "data, von Laue tied the water drag to velocity addition in 1907, and Newton's sixth corollary already "
          "treats a uniform field like a change of frame. Where relativity needed curved space it fails: half the "
          "bending of light, none of Mercury. And no program can reach the discoveries that needed new "
          "observations, which is most of what was found after 1899.")
    return (f"<h2>The jump test: 1899 data, later measurements</h2><p>{e(lead)}</p>{ladder()}<p>{e(p1)}</p><p>{e(p2)}</p>"
            '<h3>Registered predictions, scored</h3>'
            '<div class="scroll"><table class="stack"><thead><tr><th>Question</th><th>Engine, from 1899 inputs</th>'
            f'<th>Measured later</th><th>Verdict</th></tr></thead><tbody>{jump_rows()}</tbody></table></div>'
            f"<p>{e(p3)}</p><p>{e(p4)}</p>")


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
    c = R.get("pi_confirmation")
    if c:
        H = c["results"]["H"]
        failed = [k for k, v in H.items() if not v["passed"]]
        if failed:
            items.append(f"The judge failed {len(failed)} of its 5 pre-registered hypotheses ({', '.join(failed)}). At "
                         "2.4M parameters, no judge here tells a discovery from a fad.")
    sc = R.get("stance_confirmation")
    if sc:
        failed = [k for k in ("HS1", "HS2", "HS3", "HS4") if not sc["H"][k]["passed"]]
        if failed:
            items.append(f"The stance contrast, meant to fix that, failed {len(failed)} of its 4 pre-registered "
                         f"hypotheses about the judges ({', '.join(failed)}).")
    hc = R.get("hybrid_confirmation")
    if hc and hc["H"]["HC2"]["passed"]:
        items.append(f"Even the hybrid law search finds history more easily than fresh random laws "
                     f"({hc['history'][0]} of {hc['history'][1]} against {hc['solved']['hybrid']} of {hc['n_laws']}, "
                     "pre-registered): gate G2 is not met.")
    if JR and JP:
        items.append("The jump engine is symbolic, not the language model, and its search space was chosen by someone "
                     "who knew relativity. It misses half the bending of light and all of Mercury's anomaly, because "
                     "nothing in it curves space, and the cosmological constant it allows is bounded "
                     f"{next(r for r in JR['results'] if r['id'] == 'lambda')['orders_of_magnitude_below_bound']:.0f} "
                     "orders of magnitude above the real value.")
    st = R.get("prior_check", {}).get("structured")
    if st and st["flagged"]:
        items.append(f"The structured law search solves {st['history'][0]} of {st['history'][1]} historical laws but "
                     f"{st['random'][0]} of {st['random'][1]} random laws of the same length: its families encode "
                     "what physicists already knew, so its Era Labs score is partly built in.")
    out = "<ul>" + "".join(f"<li>{e(x)}</li>" for x in items) + "</ul>"
    out += ("<p>These are 2.4M-parameter models trained on 190 MB of books on a CPU. They show that the machinery runs "
            "end to end and that each control does its job on the cases tested. They do not show that a small model "
            "can make scientific leaps. The confirmation rests on 70 items and one judged model; gate G1 asks for "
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
<meta name="description" content="An illustrated blueprint and results page for Hindsight, a small language model frozen at a past date and graded by how well its ideas predict the books that came later. It shows the rolling-clock architecture, the contamination firewall and replay audit, the reward and its controls, a pre-registered test of the idea judge, memory unlearning, law-discovery labs, concept link prediction, a symbolic engine that derives relativity's kinematics and the equivalence principle from 1899 data and is scored against later measurements, and a compute plan. A research proposal and lab report in one page.">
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
.fig-n{{display:none}}@media(max-width:600px){{figure{{margin-inline:0}}.fig-w{{display:none}}.fig-n{{display:block;max-width:420px}}}}
</style><script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script></head>
<body>
<header class="band hero"><div class="in">
<h1>Hindsight blueprint</h1>
<p class="lead">A small language model frozen at 1850, asked for ideas, and graded by how much each idea helps it read the books of the following decades. This version closes the holes in the first plan with mechanisms, runs end to end on {fw['n_in']} real books, tests its own judge against a pre-registered panel, and reports what worked and what did not.{' A separate symbolic engine tries the jump itself, from 1899 data to the kinematics of relativity and the equivalence principle, and is scored against later measurements.' if JR and JP else ''}</p>
{clock_rail()}
<div class="figs">{figures()}</div>
<nav class="scroll" aria-label="Sections"><a href="#fixes">Fixes</a><a href="#machine">Machine</a><a href="#reward">Reward</a><a href="#judge">Judge test</a><a href="#memory">Memory</a><a href="#labs">Labs</a><a href="#links">Links</a><a href="#jump">Jump test</a><a href="#plan">0.4B plan</a><a href="#limits">Limits</a></nav>
</div></header>

<section class="band" id="fixes"><div class="in">
<h2>{len(FIXES)} ways the plan could fool itself, and the fix for each</h2>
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

<section class="band" id="judge"><div class="in">
{judge_section()}
</div></section>

<section class="band" id="memory"><div class="in">
<h2>Memory that can be audited, and forgotten on request</h2>
<p>{e(memory_txt())}</p>
<div class="unl">{unlearn_bars()}</div>
<p class="mut">Exposure after each reset: 9 bits means the secret ranks first of 500 candidates; about 1 bit is chance.</p>
{replay_section()}
</div></section>

<section class="band" id="labs"><div class="in">
<h2>Era Labs: laws from the data each era could measure</h2>
<p>Each world gives era-limited measurements, simulated from the true law with the era's ranges and noise. Success means extrapolating to what the era could not yet measure. The microverse proposer has never seen a human law: it learned from {e(prop.get('universes', '?'))} invented universes under a hashed prior (<code>{e(prop.get('prior_signature', ''))}</code>). Runs solved: {', '.join(f'{k} {v[0]}/{v[1]}' for k, v in tot.items())}. {e(labs_compare_txt())}</p>
{labs_rows()}
<p>{e(repair_txt())}</p>
<h3>The existence engine</h3>
{spec}
<p>From the four visible lines alone, the selected law ({e(spec_src)}, <code>{e(spec_pred.get('law', '')[:60])}</code>) predicts {e(spec_pred.get('n_novel_predictions', 0))} unseen lines, {pct(spec_pred.get('precision', 0))} of them real, in these series: {e(', '.join(by_year(spec_pred.get('series_found', []))) or 'none')}. {e(balmer_txt)}</p>
<h3>The experiment that kills Wien's law</h3>
{wien_txt()}
<h3>Scorecard and controls</h3>
{arena_controls_txt()}
</div></section>

<section class="band" id="links"><div class="in">
{links_section()}
</div></section>

<section class="band" id="jump"><div class="in">
{jump_section()}
</div></section>

<section class="band" id="plan"><div class="in">
<h2>The 0.4B run fits the original budget</h2>
<div class="cols"><div><div class="big">0.39B</div>core: d 1024, 32 layers, GQA, SwiGLU, 32k period tokenizer</div><div><div class="big">29</div>cartridges, 135M sparse parameters each: every 5 years 1855-1930, Federal Bridge every decade 1940-1990, modern track 1995-2025</div><div><div class="big">6.5e19</div>FLOPs: core 3.7e19, cartridges 2.3e19, judges and RL 0.5e19. About 45 H100-hours at 40% MFU</div></div>
<h3>Gates</h3>
<p><b>G0 firewall:</b> under 1% leaks in a hand audit of 200 books; canaries above chance before each cutoff and at chance after; every cartridge's training record replays to its weight hashes.<br><b>G1 reward:</b> over 200 pre-registered ideas per base year in period vocabulary, discoveries beat fads and the trend follower on the stance-contrast reward at p &lt; 0.01; the reward beats the word-count baseline; split-half stability is at least 0.9; and Erase-X lowers X's score wherever X's score is significant.<br><b>G1b links:</b> the core's concept similarity adds at least 0.02 AUC to the Swanson engine's graph.<br><b>G2 labs:</b> the proposer beats grammar search; history is no easier than random laws of equal length.<br><b>G3 oracle:</b> sealed 2027 forecasts beat a base-rate forecaster on Brier score.</p>
<p>Sealed Oracle backtest: {e(sealed.get('count', '?'))} predictions committed to a Merkle root, each revealed and verified, and a tampered record rejected.</p>
</div></section>

<section class="band" id="limits"><div class="in">
<h2>What did not work, and what this run cannot show</h2>
{limits_txt()}
<p class="mut">Every number on this page is read from runs/demo/results.json, produced by scripts/run_demo.py, except the jump test's, which come from reports/jump_predictions.json and reports/jump_1899.json, produced by scripts/jump_test.py.</p>
</div></section>
</body></html>"""
    OUT.write_text(page)
    print(f"wrote {OUT} ({len(page) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
