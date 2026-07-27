"""plotting.py - small matplotlib helpers that take the dict from
manifold.compute_manifold (or a dict of them). Read them, change them - they are
short on purpose."""
import numpy as np
import matplotlib.pyplot as plt

def plot_activity(z_rec, n_units=8, ax=None):
    """Firing rates of a few units over one simulated trial - 'see the dynamics'."""
    ax = ax or plt.gca()
    ax.plot(z_rec[:, :n_units])
    ax.set_xlabel('timestep'); ax.set_ylabel('firing rate z'); ax.set_title('RNN activity')
    return ax

def plot_variance(man, k=30, ax=None, label=None):
    """Cumulative variance explained vs #PCs for ONE manifold dict."""
    ax = ax or plt.gca()
    cum = man["cum_var"][:k]
    ax.plot(np.arange(1, len(cum)+1), cum, marker='.', label=label)
    ax.axhline(0.9, ls='--', c='grey', lw=1)
    ax.set_xlabel('number of principal components'); ax.set_ylabel('cumulative variance')
    ax.set_title('manifold dimensionality'); return ax

def plot_manifold_2d(man, n_targets=6, ax=None, title=''):
    """Project post-cue activity onto PC1-PC2, colour by reach target."""
    ax = ax or plt.gca(); pcs, order = man["pcs"], man["order"]
    cmap = plt.get_cmap('hsv')
    for t in range(pcs.shape[0]):
        ax.plot(pcs[t, :, 0], pcs[t, :, 1], color=cmap(order[t]/n_targets), alpha=0.6, lw=1)
    ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_title(f'manifold {title}'); return ax

def plot_pr_bar(mans_by_label, ax=None):
    """Bar chart of participation ratio across a dict {label: manifold_dict}."""
    ax = ax or plt.gca(); labels = list(mans_by_label)
    ax.bar(range(len(labels)), [mans_by_label[l]["participation_ratio"] for l in labels])
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel('participation ratio'); ax.set_title('effective dimensionality'); return ax
