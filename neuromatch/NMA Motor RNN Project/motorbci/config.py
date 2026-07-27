"""config.py - all parameters for one run, in a single object (no scattered globals).
Defaults reproduce the baseline reaching model of Feulner & Clopath (2021).
Change a parameter with cfg.copy_with(...), which returns a NEW Config."""
from dataclasses import dataclass, asdict
import numpy as np

@dataclass
class Config:
    seed: int = 2
    dt: float = 0.01          # integration step (s)
    T: float = 2.0            # trial duration (s)
    pulse_dur: float = 0.2    # how long the target cue is shown at trial start (s)
    N: int = 800              # number of rate units
    g: float = 1.5            # recurrent gain (chaos knob)
    p: float = 0.1            # connection probability (sparsity)
    tau: float = 0.1          # unit time constant (s)
    noise_std: float = 0.0    # private per-unit input noise (0 = none)
    n_targets: int = 6        # reach directions (= number of input channels)
    n_output: int = 2         # readout dims (x, y velocity)
    target_max: float = 0.2   # reach radius on screen
    delta: float = 20.0       # FORCE baseline: initial RLS rate is 1/delta
    n_train_trials: int = 80  # trials of learning
    manifold_trials: int = 50 # trials simulated to estimate the covariance
    reduced_dim: int = 10     # how many leading PCs count as "the manifold"
    label: str = "baseline"

    @property
    def tsteps(self): return int(round(self.T / self.dt))
    @property
    def pulse_steps(self): return int(round(self.pulse_dur / self.dt))
    @property
    def time(self): return np.arange(0, self.T, self.dt)
    @property
    def K(self): return max(1, int(self.p * self.N))

    def copy_with(self, **changes):
        d = asdict(self); d.update(changes); return Config(**d)
