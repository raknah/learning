"""bci.py - the linear BCI: decode 2-D cursor velocity from RNN firing rates,
and the feedback weights that carry the readout error back into the network.
Linear because real BCIs are linear filters - which is what makes the manifold
framing meaningful (the decoder can only read directions inside the population's
low-dimensional activity subspace)."""
import numpy as np
import sklearn.linear_model as lm
from .config import Config
from .rnn import RNN

def random_decoder(net: RNN, cfg: Config, rng):
    """Small random feedforward decoder D : rates -> (x, y). Used as the starting
    'recording device' before/while learning."""
    SCALE, DENOM = 0.04, 0.2
    D = rng.standard_normal((cfg.n_output, net.N))
    D *= (SCALE*(cfg.target_max/DENOM))/np.linalg.norm(D)
    return D

def feedback_weights(decoder):
    """Feedback = pseudo-inverse of the decoder: maps a 2-D output error onto the
    N units (how the baseline FORCE rule spreads error across the population)."""
    return np.linalg.pinv(decoder)

def fit_manifold_decoder(pcs, target, order, n_output=2):
    """Least-squares decoder from the leading PCs of activity to target coords -
    the 'within-manifold' readout. Returns (weights, mse).
    pcs   : (trials, points, reduced_dim)
    target: (n_targets, points, 2);  order: (trials,) which target each trial used"""
    n_trials, n_t, n_dim = pcs.shape
    X = pcs.reshape(n_trials*n_t, n_dim)
    Y = np.zeros((n_trials*n_t, n_output))
    for j in range(n_trials):
        Y[j*n_t:(j+1)*n_t, :] = target[order[j]]
    reg = lm.LinearRegression(); reg.fit(X, Y)
    return reg.coef_, float(np.mean((reg.predict(X)-Y)**2))
