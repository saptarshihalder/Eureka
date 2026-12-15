import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hindsight.clock import Clock, Taint, TemporalLeakError, Window, assert_clean, prequential_windows  # noqa: E402
from hindsight.data.document import Document, Person  # noqa: E402
from hindsight.data.firewall import FirewallReport, resolve_dates, strip_boilerplate, terminus_post_quem  # noqa: E402
from hindsight.labs.expr import Expr, canonical_ok, fit_law, mutate, promote_integers  # noqa: E402
from hindsight.model.chronoformer import ChronoConfig, Chronoformer, ProvenanceLedger  # noqa: E402
from hindsight.oracle.sealed import Prediction, reveal, seal, verify  # noqa: E402


# ------------------------------------------------------------------------------ clock
def test_taint_blocks_evaluation_on_seen_years():
    t = Taint().absorb(1870, "text").merge(Taint().absorb(1890, "reward"), "rl")
    assert t.max_year == 1890
    assert_clean(t, Window(1890, 1910))
    with pytest.raises(TemporalLeakError):
        assert_clean(t, Window(1870, 1890))


def test_prequential_windows_end_before_cutoff():
    ws = prequential_windows(1890, 20, 1850)
    assert ws == [Window(1850, 1870), Window(1870, 1890)]
    assert all(w.end <= 1890 for w in ws)


def test_clock_eras_are_contiguous():
    c = Clock([1850, 1870, 1890])
    eras = c.eras()
    assert eras[1] == Window(1850, 1870) and c.era_of(1870) == Window(1850, 1870) and c.era_of(1871) == Window(1870, 1890)


# ------------------------------------------------------------------------------ firewall
def test_boilerplate_and_footer_removed():
    raw = "Produced by Someone\n\nTHE BOOK\n\nReal text here.\n\nSee http://www.gutenberg.org\n\nEnd of the Project Gutenberg EBook of X\nlicence"
    clean, removed = strip_boilerplate(raw)
    assert "gutenberg" not in clean.lower() and "Real text here." in clean and removed


def test_tpq_reads_title_page_and_roman_numerals_but_not_durations():
    assert terminus_post_quem("TITLE\n\nLONDON\nMDCCCLXIII\n\nbody text " * 2)[0] == 1863
    tpq, _ = terminus_post_quem("x " * 3000 + "it lasted 1950 years, then 1950 years more")
    assert tpq is None


def test_asymmetric_dating_never_moves_earlier():
    d = Document("d1", "EVIDENCE\n\nBy T. H.\n\n1863\n\n" + "words " * 500, claimed_year=1625,
                 people=[Person("Huxley", 1825, 1895)])
    resolve_dates([d], FirewallReport())
    assert d.year == 1863 and d.decision == "redate" and "claimed_before_people_alive" in d.flags
    e = Document("d2", "plain text " * 500, claimed_year=1700, people=[Person("A", 1650, 1720)])
    resolve_dates([e], FirewallReport())
    assert e.year == 1700 and e.decision == "accept"


# ------------------------------------------------------------------------------ laws
def test_kepler_exponent_snaps_to_three_halves():
    a = np.array([0.387, 0.723, 1.0, 1.524, 5.203, 9.537])
    T = a ** 1.5 * (1 + np.random.default_rng(0).normal(0, 0.004, 6))
    law = fit_law(Expr.parse("pow x0 C"), a[None], T, 0.004 * T)
    assert law.fixed[0] and law.consts[0] == 1.5


def test_integer_promotion_predicts_lyman_from_balmer_wavenumbers():
    n = np.array([3.0, 4, 5, 6])
    lam = 364.56 * n ** 2 / (n ** 2 - 4)
    law = fit_law(Expr.parse("mul C sub inv 4 inv sq x0"), n[None], lam, np.full(4, 0.02), target="1/y")
    preds = [v.predict(np.array([[2.0]]))[0] for _, old, new, v in promote_integers(law) if new == 1.0]
    assert preds and abs(preds[0] - 121.57) / 121.57 < 0.003


def test_grammar_hygiene():
    assert not canonical_ok(("add", "C", "C"))
    assert not canonical_ok(("exp", "log", "x0"))
    rng = __import__("random").Random(0)
    e = Expr.parse("mul C pow x0 C")
    for _ in range(50):
        e = mutate(e, rng, 1)
        assert canonical_ok(e.tokens)


# ------------------------------------------------------------------------------ model
def _tiny():
    torch.manual_seed(0)
    return Chronoformer(ChronoConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64,
                                     max_seq_len=16, memory_layers=(1,), mem_n_keys=8, mem_heads=1, mem_topk=4,
                                     mem_key_dim=16))


def test_cartridge_training_leaves_core_frozen_and_swaps():
    m = _tiny()
    core_before = [p.detach().clone() for p in m.core_parameters()]
    cart0 = m.cartridge_state()
    opt = torch.optim.Adam(m.set_trainable("cartridge"), lr=1e-2)
    x = torch.randint(0, 64, (4, 16))
    for _ in range(3):
        m(x[:, :-1], x[:, 1:]).backward()
        opt.step()
        opt.zero_grad()
    assert all(torch.equal(a, b) for a, b in zip(core_before, m.core_parameters()))
    out1 = m(x).detach()
    m.load_cartridge(cart0)
    assert not torch.allclose(out1, m(x).detach())


def test_ledger_audit_and_unlearning():
    m = _tiny()
    led = ProvenanceLedger(m)
    led.attach()
    x = torch.randint(0, 64, (2, 16))
    years = torch.full((2, 16), 1860)
    led.set_context(years, torch.zeros((2, 16), dtype=torch.long), ["leaky"])
    m(x)
    led.clear_context()
    assert led.audit(1860)["clean"] and not led.audit(1850)["clean"]
    owned = led.slots_owned_by("leaky", 0.5)
    assert owned
    layer, slot, _ = owned[0]
    m.reset_slots(layer, [slot])
    assert float(m.blocks[layer].mem.values[slot].detach().abs().sum()) == 0.0


# ------------------------------------------------------------------------------ oracle
def test_sealed_predictions_reveal_and_detect_tampering():
    preds = [Prediction(f"claim {i}", "rule", "2030-01-01", 0.1 * i, "m", 1885.0) for i in range(5)]
    commit, vault = seal(preds)
    for i in range(5):
        assert verify(commit.root, reveal(vault, i))
    r = reveal(vault, 2)
    r.record["probability"] = 0.99
    assert not verify(commit.root, r)


# ------------------------------------------------------------------------------ arena
def test_arena_solvers():
    from hindsight.arena.tasks import moseley_gap_solver, postulate_selection

    assert moseley_gap_solver()["missing_Z"] == [43, 61, 72, 75]
    assert postulate_selection()["choice"] == "relativity principle + constancy of c"


# ------------------------------------------------------------------------------ added in v2
def test_ledger_state_roundtrip_preserves_audit_and_owners():
    m = _tiny()
    led = ProvenanceLedger(m)
    led.attach()
    x = torch.randint(0, 64, (2, 16))
    led.set_context(torch.full((2, 16), 1860), torch.zeros((2, 16), dtype=torch.long), ["doc-a"])
    m(x)
    led.clear_context()
    back = ProvenanceLedger.from_state(m, led.state())
    assert back.audit(1850) == led.audit(1850)
    assert back.slots_owned_by("doc-a", 0.5) == led.slots_owned_by("doc-a", 0.5)


def test_memory_values_get_their_own_learning_rate():
    from hindsight.data.shards import TokenStream
    from hindsight.train.pretrain import TrainConfig, train_lm

    m = _tiny()
    n = 4000
    stream = TokenStream(np.random.default_rng(0).integers(0, 64, n).astype(np.int32), np.full(n, 1860, np.int16),
                         np.zeros(n, np.int32), ["d"], Taint().absorb(1860, "test"))
    seen = {}
    orig = torch.optim.AdamW

    class Spy(orig):
        def __init__(self, groups, **kw):
            super().__init__(groups, **kw)
            seen["mults"] = sorted(g["mult"] for g in self.param_groups)

    torch.optim.AdamW = Spy
    try:
        train_lm(m, stream, TrainConfig(steps=2, batch_size=2, seq_len=8, value_lr_mult=10.0, log_every=1),
                 trainable="cartridge", log=lambda s: None)
    finally:
        torch.optim.AdamW = orig
    assert seen["mults"][-1] == 10.0 and seen["mults"][0] == 1.0


def test_council_verdicts():
    from hindsight.reward.foresight import council_verdict

    assert council_verdict([3.0, 2.5, 2.2], 0.0) == "durable"
    assert council_verdict([3.0, 0.2], 0.0) == "fades (fad-like)"
    assert council_verdict([0.5, 2.5], 0.0) == "ahead of its time"
    assert council_verdict([2.5], 3.0) == "restates the past"
    assert council_verdict([0.5, 0.4], 0.0) == "no signal"


def test_hidden_integer_in_free_constant_rydberg_form_predicts_new_series():
    from hindsight.arena.tasks import grade_existence_hydrogen, hidden_integers, predicted_series
    from hindsight.labs.worlds import WORLDS

    d = WORLDS["balmer"].data(0)
    law = fit_law(Expr.parse("sub C div C sq x0"), d.X, d.y, d.sigma, target="1/y")  # no literal 4 anywhere
    assert hidden_integers(law)[0] == (2, "reciprocal")
    g = grade_existence_hydrogen(predicted_series(law))
    assert g["solved"] and "Lyman (1906-14)" in g["series_found"] and "Paschen (1908)" in g["series_found"]
    balmer_form = fit_law(Expr.parse("mul C div sq x0 sub sq x0 4"), d.X, d.y, d.sigma)
    assert not grade_existence_hydrogen(predicted_series(balmer_form))["solved"]  # Balmer's own dead end
