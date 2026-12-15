"""Choose the Prospective Influence settings on the 15-idea development panel, by label-free criteria.

    python scripts/pi_select.py params=head whiten=1 rank=8 trend=1 cpd=12

params: all | noemb | cartridge | blocks | head. Prints the dev-panel scores, then the two
label-free criteria the choice is made on:
  split-half reliability  Spearman correlation of the scores computed on two random halves of the future books
  Chrono-AUC              do sentences from (held-out) future books score above sentences from past books?
The dev-panel AUC (good ideas above bad) is printed for transparency but is not used to choose.
Each run appends a record to reports/pi_selection.json.
"""
import json, sys, time, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import numpy as np, torch
import run_demo as RD
from hindsight.clock import Window
from hindsight.reward.influence import (PIConfig, ProspectiveInfluence, LexicalFuture, sentences, auc, spearman)
from hindsight.reward.foresight import trend_follower_idea

def alloc(ctx):
    past = sorted(ctx.eval_docs[1850], key=lambda d: d.year)
    tgt, nul, prb = [], [], []
    for i, d in enumerate(past):
        (tgt, nul, prb, tgt)[i % 4].append(d)   # 12 / 6 / 5 interleaved by year
    return tgt, nul, prb

def build(ctx, cfg):
    t = 1850; cuts = [1870, 1890, 1910]
    wins = [Window(a, b) for a, b in zip([t] + cuts[:-1], cuts)]
    fut = [ctx.docs_between(w.start, w.end, 'eval') + ctx.docs_between(w.start, w.end, 'train') for w in wins]
    tgt, nul, prb = alloc(ctx)
    t0 = time.time()
    J = ProspectiveInfluence(ctx.model(t), ctx.tok, t, tgt, nul, prb, wins, fut, cfg)
    print(f'build {time.time()-t0:.1f}s', flush=True)
    return J, tgt, nul, prb, fut

def main():
    args = dict(a.split('=') for a in sys.argv[1:])
    cfg = PIConfig(params=args.get('params', 'noemb'), whiten=args.get('whiten', '1') == '1',
                   null_rank=int(args.get('rank', 8)), trend=args.get('trend', '1') == '1',
                   chunks_per_doc=int(args.get('cpd', 12)))
    ctx = RD.Ctx()
    rec = {'args': args, 'config': cfg.to_dict()}
    t1 = time.time()
    J, tgt, nul, prb, fut = build(ctx, cfg)
    older = ctx.docs_between(1790, 1830, 'train'); recent = ctx.docs_between(1830, 1850, 'train')
    ideas = RD.IDEAS_1850 + [('trend', 'trend follower', trend_follower_idea(older, recent))]
    lex = LexicalFuture(ctx.docs_between(-10000, 1850, 'train') + ctx.docs_between(-10000, 1850, 'eval'),
                        [d for f in fut for d in f])
    t0 = time.time()
    rows = []
    for lab, name, text in ideas:
        s = J.score(text)
        rows.append((lab, name, s))
        print(f'{name:28s} {lab:9s} z={["%+.1f" % z for z in s.z]} zs={["%+.1f" % z for z in s.z_struct]} '
              f'zraw={["%+.1f" % z for z in s.z_raw]} plc={s.z_placebo:+.1f} S={s.score:+.2f} SS={s.score_struct:+.2f} '
              f'lex={lex.score(text):+.2f} {s.verdict}', flush=True)
    print(f'scored in {time.time()-t0:.1f}s')
    good = [r for r in rows if r[0] in ('discovery', 'ahead')]; bad = [r for r in rows if r[0] in ('fad', 'vague', 'trend')]
    for key in ('score', 'score_struct'):
        rec[f'dev_auc_{key}'] = round(auc([getattr(r[2], key) for r in good], [getattr(r[2], key) for r in bad]), 3)
        print(key, 'dev AUC good>bad', rec[f'dev_auc_{key}'])
    rec['dev_auc_lexical'] = round(auc([lex.score(r[2].idea) for r in good], [lex.score(r[2].idea) for r in bad]), 3)
    print('rawz', 'dev AUC', round(auc([np.mean(r[2].z_raw) for r in good], [np.mean(r[2].z_raw) for r in bad]), 3))
    print('lex dev AUC', round(auc([lex.score(r[2].idea) for r in good], [lex.score(r[2].idea) for r in bad]), 3))
    # split-half reliability (label-free)
    A, B = J.split_halves(seed=1)
    full = {r[1]: r[2] for r in rows}
    sa, sb = {}, {}
    for half, store in ((A, sa), (B, sb)):
        J.set_subset(half)
        for lab, name, text in ideas:
            store[name] = J.score(text)
    names = [r[1] for r in rows]
    for key in ('score', 'score_struct'):
        rec[f'split_half_{key}'] = round(spearman([getattr(sa[n], key) for n in names], [getattr(sb[n], key) for n in names]), 3)
        print('split-half spearman', key, rec[f'split_half_{key}'])
    for w in range(3):
        print(' window', w, 'z', round(spearman([sa[n].z[w] for n in names], [sb[n].z[w] for n in names]), 3),
              'zs', round(spearman([sa[n].z_struct[w] for n in names], [sb[n].z_struct[w] for n in names]), 3))
    # Chrono-AUC: targets from half A, future probe sentences from half-B books, past from probe books
    J.set_subset(A)
    rng = random.Random(3)
    fs = []
    for w in range(3):
        bdocs = [J.docs[w][i] for i in B[w]]
        ss = sentences(bdocs); rng.shuffle(ss); fs += ss[:20]
    ps = sentences(prb); rng.shuffle(ps); ps = ps[:60]
    lexA = LexicalFuture(ctx.docs_between(-10000, 1850, 'train') + ctx.docs_between(-10000, 1850, 'eval'),
                         [J.docs[w][i] for w in range(3) for i in A[w]])
    F = [J.score(s) for s in fs]; P = [J.score(s) for s in ps]
    for key in ('score', 'score_struct'):
        rec[f'chrono_auc_{key}'] = round(auc([getattr(x, key) for x in F], [getattr(x, key) for x in P]), 3)
        print('Chrono-AUC', key, rec[f'chrono_auc_{key}'])
    print('Chrono-AUC rawz', round(auc([np.mean(x.z_raw) for x in F], [np.mean(x.z_raw) for x in P]), 3))
    rec['chrono_auc_lexical'] = round(auc([lexA.score(s) for s in fs], [lexA.score(s) for s in ps]), 3)
    print('Chrono-AUC lexical', rec['chrono_auc_lexical'])
    rec['wall_s'] = round(time.time() - t1, 1)
    out = ROOT / 'reports' / 'pi_selection.json'
    runs = json.loads(out.read_text()) if out.exists() else []
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(runs + [rec], indent=1))

if __name__ == "__main__":
    main()
