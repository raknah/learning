"""motorbci - foundational building blocks for the NMA motor-cortex RNN / neural-
manifold project (base model: Feulner & Clopath, 2021).

This package gives you the ENGINE only - it contains no learning rule and no
'run the whole experiment' function. You assemble the pieces yourself in the
notebook so every step is visible:

    config     : Config - all parameters in one object
    task       : make_stimuli / make_targets (+ plot)   - the reaching task
    rnn        : RNN - the network dynamics (step / simulate); no learning inside
    bci        : random_decoder / feedback_weights / fit_manifold_decoder
    manifold   : compute_manifold / participation_ratio / subspace_alignment
    plotting   : quick figures

You write the training loop (baseline FORCE is provided in the notebook) and any
perturbations yourself.
"""
from .config import Config
from .rnn import RNN
from . import task, bci, manifold, plotting
__all__ = ["Config", "RNN", "task", "bci", "manifold", "plotting"]
