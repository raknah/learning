# Motor-cortex RNN, BCI & the neural manifold

Neuromatch project. We take the RNN + BCI reaching model of **Feulner & Clopath (2021)**,
perturb it **one change at a time** along two arms — network **architecture** and the
**learning rule** — and ask how each change reshapes the **neural manifold** (the
low-dimensional subspace the population activity explores).

This repo gives you the **building blocks** and shows the whole pipeline running step by step.
It does **not** do the experiment for you: there is no learning rule except the baseline FORCE,
and no "run everything" function. You assemble the pieces so every stage is visible, then make
your own changes.

## Two ways to use this

**A. Git / local (if your team is comfortable with GitHub)**
```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb   # run from the repo root so `motorbci` imports
```
`analysis.ipynb` imports the `motorbci` package sitting next to it.

**B. Colab (no git needed)**
Upload **`motor_RNNs_COLAB.ipynb`** to [colab.research.google.com](https://colab.research.google.com)
and run top to bottom. It is fully self-contained — Section 0 writes the `motorbci` building
blocks into the Colab session, so there is nothing to clone or install. Share it like a Google
Doc (Share → add teammates as Editors).

Both notebooks contain the **same** sections and produce the same results; they differ only in
Section 0 (import a package vs. write it into Colab).

## Repository layout

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── PROJECT_PLAN.md          # question, roles, timeline, hypotheses, honest caveats
├── motorbci/                # the ENGINE (no learning rule, no auto-runner)
│   ├── config.py            #   Config: all parameters in one object
│   ├── task.py              #   make_stimuli / make_targets (+ plot)
│   ├── rnn.py               #   RNN: dynamics only (step / simulate); nothing learns inside
│   ├── bci.py               #   random_decoder / feedback_weights / fit_manifold_decoder
│   ├── manifold.py          #   compute_manifold / participation_ratio / subspace_alignment
│   └── plotting.py          #   quick figures
├── analysis.ipynb           # local version (imports motorbci)
├── motor_RNNs_COLAB.ipynb   # self-contained Colab version
└── motor_RNNs.ipynb         # original reference notebook (Feulner & Clopath)
```

## How the pieces fit

`RNN` only knows how to **run** (`net.step`, `net.simulate`). Everything you perturb is a public
attribute: `net.W`, `net.W_in`, `net.phi` (nonlinearity, default `np.tanh`), `net.noise_std`.
You write the training loop yourself — the baseline **FORCE** rule is provided, in full, inside
the notebook (Section 4) as your template.

The notebook runs: build the task → build & simulate the RNN → set up the BCI decoder → train
with FORCE → compute the manifold. Then two **YOUR TASK** sections:

- **Section 6 (architecture team):** modify the network object, re-train, compare the manifold.
- **Section 7 (learning-rule team):** fill in the `train_custom` skeleton with a biologically
  plausible rule (calls `net.step`), compare to the FORCE baseline.

## Turning this into a git repo

```bash
cd "NMA Motor RNN Project"
git init
git add .
git commit -m "Foundational building blocks: RNN, BCI, task, manifold + baseline FORCE"
# then create an empty repo on GitHub and:
git remote add origin <your-repo-url>
git push -u origin main
```
`.gitignore` already excludes `__pycache__`, checkpoints, and saved `.npy`/`results/`.

## Building blocks reference

Everything you have to experiment with. Descriptive only — behaviour, signatures, shapes.

**`Config`** — one object holding all parameters (`N, g, p, tau, dt, T, pulse_dur, noise_std,
n_targets, n_output, target_max, delta, n_train_trials, manifold_trials, reduced_dim, seed`).
Derived properties: `.tsteps`, `.pulse_steps`, `.time`, `.K`. `cfg.copy_with(**changes)` returns a
new Config.

**`RNN(cfg, rng=None)`** — the network. Public attributes you can read or overwrite:
- `net.W` `(N, N)` recurrent weights · `net.W_in` `(N, n_targets)` input weights
- `net.phi` the nonlinearity (callable, default `np.tanh`; reassign to change it)
- `net.noise_std` per-step private-noise scale
Methods:
- `net.initial_state()` → `(r, z)` random start
- `net.step(r, z, ext)` → `(r, z)` advance one timestep; `ext` shape `(n_targets,)`
- `net.simulate(ext_trial, r0=None)` → `z_rec` `(tsteps, N)`; runs a trial, no learning
- `net.plastic_index()` → list; per unit, indices of its existing (nonzero) incoming weights.
- Note: nothing in the class learns. `train_force` (defined in the notebook) modifies `net.W` in
  place; it does not preserve any structure you impose on `W` (e.g. a sign pattern) as it updates.

**`task`** — `make_stimuli(cfg)` → `(n_targets, tsteps, n_targets)`;
`make_targets(cfg)` → `(n_targets, tsteps, 2)`; `plot_targets(target, ax=None)`.

**`bci`** — `random_decoder(net, cfg, rng)` → `(2, N)`; `feedback_weights(decoder)` → `(N, 2)`
(the pseudo-inverse); `fit_manifold_decoder(pcs, target, order, n_output=2)` → `(weights, mse)`.

**`manifold`** — `compute_manifold(net, cfg, stimulus, rng)` → dict with keys
`eigvals, evecs, var_ratio, cum_var, participation_ratio, dim_90pct, pcs, order, activity`;
`participation_ratio(eigvals)` → float; `subspace_alignment(evecs_a, evecs_b, dim)` → float in
[0,1] (1 = same subspace, 0 = orthogonal); `collect_activity(net, cfg, stimulus, rng)` →
`(activity, per_trial, order)`.

**`plotting`** — `plot_activity(z_rec, n_units=8, ax=None)`, `plot_variance(man, k=30, ax=None,
label=None)`, `plot_manifold_2d(man, n_targets=6, ax=None, title='')`, `plot_pr_bar(mans_by_label,
ax=None)`.
