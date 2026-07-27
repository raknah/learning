"""manifold.py - the neural manifold = the low-dimensional subspace the population
activity explores. Estimated with PCA of the trial-by-trial firing rates, and
summarised with a few interpretable numbers.

    participation_ratio : a soft count of "how many dimensions matter"
    var_ratio / cum_var : the variance spectrum behind that number (plot it!)
    subspace_alignment  : did a perturbation ROTATE the manifold vs baseline?
"""
import numpy as np
from .config import Config
from .rnn import RNN

def collect_activity(net: RNN, cfg: Config, stimulus, rng):
    """Simulate manifold_trials reaches (no learning) and stack the post-cue rates."""
    ntstart = cfg.pulse_steps; points = cfg.tsteps - ntstart
    order = rng.integers(0, cfg.n_targets, size=cfg.manifold_trials)
    per_trial = np.zeros((cfg.manifold_trials, points, net.N))
    for t in range(cfg.manifold_trials):
        z = net.simulate(stimulus[order[t]]); per_trial[t] = z[ntstart:, :]
    activity = per_trial.reshape(cfg.manifold_trials*points, net.N)
    return activity, per_trial, order

def participation_ratio(eigvals):
    """PR = (sum lambda)^2 / sum(lambda^2). Continuous 'effective dimensionality'."""
    ev = np.asarray(eigvals, float); ev = ev[ev > 0]
    return float(ev.sum()**2 / np.sum(ev**2))

def compute_manifold(net: RNN, cfg: Config, stimulus, rng):
    """PCA of the population activity + summary metrics. Returns a dict."""
    activity, per_trial, order = collect_activity(net, cfg, stimulus, rng)
    cov = np.cov(activity.T)
    evals, evecs = np.linalg.eigh(cov)             # symmetric eigensolver
    idx = np.argsort(evals)[::-1]                  # largest variance first
    evals, evecs = evals[idx].real, evecs[:, idx].real
    total = evals[evals > 0].sum()
    var_ratio = evals/total if total > 0 else evals
    pcs = per_trial @ evecs[:, :cfg.reduced_dim]   # activity in manifold coords
    return {"eigvals": evals, "evecs": evecs, "var_ratio": var_ratio,
            "cum_var": np.cumsum(var_ratio),
            "participation_ratio": participation_ratio(evals),
            "dim_90pct": int(np.searchsorted(np.cumsum(var_ratio), 0.90)+1),
            "pcs": pcs, "order": order, "activity": activity}

def subspace_alignment(evecs_a, evecs_b, dim):
    """Mean squared cosine of principal angles between two top-`dim` PC subspaces.
    1.0 = same subspace, 0.0 = orthogonal (activity moved into new dimensions)."""
    s = np.linalg.svd(evecs_a[:, :dim].T @ evecs_b[:, :dim], compute_uv=False)
    return float(np.mean(s**2))
