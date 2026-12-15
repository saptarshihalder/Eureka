"""Hindsight: train on the past, get graded by the future.

A time-locked discovery engine for sub-1B models. Package map:

    clock      eras, windows, Temporal Taint Tracking (the reward-channel firewall)
    data       period corpora, the Archaeology Stack firewall, canaries, period tokenizer
    model      Chronoformer: frozen reasoning core + swappable Time Cartridges + reasoner LoRA
    train      rolling-clock pretraining, prequential RL for the reasoner
    reward     Delta Maps, Foresight Alpha v2: Council of Future Selves, Word-Salad control,
               Implant probes, Erase-X counterfactual futures
    labs       Era Labs (instrument-limited physics), Microverse gym, law search
    audit      leak probes: contingency canaries, secret-sharer exposure, memorise-then-forget
               (recitation-trace unlearning, audited by the provenance ledger)
    oracle     sealed (hash-committed) predictions
    arena      Einstein Arena tasks, hint-bit scoring, leaderboard
"""

__version__ = "0.2.0"
