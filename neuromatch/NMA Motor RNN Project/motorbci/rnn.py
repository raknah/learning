"""rnn.py - the recurrent 'motor-cortex' network the BCI reads from.

One Euler step of the dynamics:
    tau dr/dt = -r + W @ z + W_in @ ext (+ noise);   z = phi(r)
r = internal state (filtered synaptic drive / membrane potential); z = firing rate.

This class deliberately contains NO learning rule - it only knows how to RUN.
You drive it from the notebook (net.step / net.simulate) and write the training
loop yourself. Everything you might perturb is a public attribute:

    net.W          (N x N)    recurrent weights   -> edit for connectivity / Dale
    net.W_in       (N x n_in) input weights
    net.phi        function   nonlinearity, default np.tanh
                              -> reassign for non-negative rates, e.g.
                                 net.phi = lambda r: np.maximum(0.0, r)
    net.noise_std  float      per-step private noise -> raise to add noise
"""
import numpy as np
from .config import Config

class RNN:
    def __init__(self, cfg: Config, rng=None):
        self.cfg = cfg
        self.N = cfg.N; self.tau = cfg.tau; self.dt = cfg.dt
        self.N_in = cfg.n_targets; self.noise_std = cfg.noise_std
        self.rng = rng if rng is not None else np.random.default_rng(cfg.seed)

        mask = self.rng.random((self.N, self.N)) < cfg.p     # sparse connectivity
        np.fill_diagonal(mask, False)                        # no self-connections
        self.mask = mask
        self.W = (cfg.g / np.sqrt(cfg.K)) * self.rng.standard_normal((self.N, self.N)) * mask
        self.W_in = (self.rng.random((self.N, self.N_in)) - 0.5) * 2.0
        self.phi = np.tanh                                   # firing-rate nonlinearity

    def initial_state(self):
        """Random starting state; returns (r, z)."""
        r = (self.rng.random(self.N) - 0.5) * 2.0
        return r, self.phi(r)

    def step(self, r, z, ext):
        """Advance ONE timestep. Returns new (r, z). ext has shape (N_in,)."""
        drive = self.W @ z + self.W_in @ ext
        if self.noise_std > 0:
            drive = drive + self.noise_std * self.rng.standard_normal(self.N)
        r = r + (self.dt / self.tau) * (-r + drive)
        return r, self.phi(r)

    def simulate(self, ext_trial, r0=None):
        """Run one whole trial with NO learning.
        ext_trial : (tsteps, N_in). Returns z_rec : (tsteps, N) firing rates."""
        tsteps = ext_trial.shape[0]
        r, z = (self.initial_state() if r0 is None else (r0, self.phi(r0)))
        z_rec = np.zeros((tsteps, self.N)); z_rec[0] = z
        for t in range(1, tsteps):
            r, z = self.step(r, z, ext_trial[t]); z_rec[t] = z
        return z_rec

    def plastic_index(self):
        """For each unit, indices of its existing (nonzero) incoming weights.
        A training loop that respects the sparsity mask updates only these."""
        return [np.where(self.W[i, :] != 0)[0] for i in range(self.N)]
