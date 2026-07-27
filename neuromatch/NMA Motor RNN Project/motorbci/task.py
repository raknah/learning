"""task.py - the centre-out reaching task (6 targets) + plot helpers.
Each trial one target is cued by a brief input pulse; the network must produce a
2-D velocity that moves a cursor from centre to that target (cf. Sadtler 2014 BCI).

Shapes:
    stimulus : (n_targets, tsteps, n_targets)  one-hot input pulse per target
    target   : (n_targets, tsteps, 2)          desired (x, y) coordinate over time
"""
import numpy as np
import matplotlib.pyplot as plt
from .config import Config

def make_stimuli(cfg: Config):
    """One-hot cue pulses: target j is signalled by input channel j ON for pulse_steps."""
    stimulus = np.zeros((cfg.n_targets, cfg.tsteps, cfg.n_targets))
    for j in range(cfg.n_targets):
        stimulus[j, :cfg.pulse_steps, j] = 1.0
    return stimulus

def make_targets(cfg: Config):
    """Desired cursor coords; targets equally spaced on a circle of radius target_max."""
    phis = np.linspace(0, 2*np.pi, cfg.n_targets, endpoint=False)
    rs = np.zeros(cfg.tsteps); rs[cfg.pulse_steps:] = cfg.target_max
    traj = np.zeros((cfg.n_targets, cfg.tsteps, 2))
    for j in range(cfg.n_targets):
        traj[j, :, 0] = rs*np.cos(phis[j]); traj[j, :, 1] = rs*np.sin(phis[j])
    return traj

def plot_targets(target, ax=None):
    """Scatter the reach endpoints so you can see the 6-target ring."""
    ax = ax or plt.gca()
    ax.plot(target[:, -1, 0], target[:, -1, 1], 'o')
    for j in range(target.shape[0]):
        ax.annotate(str(j), (target[j, -1, 0], target[j, -1, 1]))
    ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
    ax.set_title('reach targets'); return ax
