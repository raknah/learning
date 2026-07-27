# Worklog — session 2026-07-08

Context note for future sessions: read this first when Shankar asks for help with the
analysis. It records what the project is, what was built, and the technical facts learned.

## Project decision

NMA group project (Shankar + 1 computer scientist + 3 others, equal contribution required,
~3 weeks). Base model: **Feulner & Clopath (2021)**, PLoS Comp Biol — an RNN that drives a
linear BCI to perform a 6-target centre-out reaching task, trained with FORCE.

**Question:** perturb the base model **one change at a time** along two arms and measure how each
change reshapes the **neural manifold** (PCA subspace of population activity).
- **Architecture arm** (2 people): e.g. Dale's law, non-negative rates, noise, connectivity.
- **Learning-rule arm** (2 people): replace FORCE (biologically implausible) with plausible rules
  (reward-modulated Hebbian — Hoerzer/Legenstein/Maass 2014; node perturbation — Miconi 2017).
- Shankar + CS: shared infrastructure + cross-condition comparison.

Framing agreed as honest: **not novel to the field** (pitch as a systematic sensitivity
analysis); **"biological realism" is not a single axis** (each perturbation = a specific
mechanistic manipulation with its own directional hypothesis); always **confirm the network still
solved the task before interpreting its manifold**.

## What was built (this folder)

Refactored the original monolithic `motor_RNNs.ipynb` into a clean, importable **engine** plus two
step-by-step notebooks. Deliberately contains **no learning rule except baseline FORCE** and **no
auto-runner** — the students write perturbations and new learning rules themselves.

```
motorbci/            engine only: config, task, rnn, bci, manifold, plotting
analysis.ipynb       local/git version (imports motorbci)
motor_RNNs_COLAB.ipynb  self-contained Colab version (writes motorbci via %%writefile)
motor_RNNs.ipynb     original reference (kept)
README.md            usage (git + Colab) + full API reference
PROJECT_PLAN.md      question, roles, timeline, hypotheses, caveats, references
requirements.txt, .gitignore
```
Both notebooks verified to execute end-to-end with 0 errors (local against on-disk package; Colab
from a bare directory). Notebooks are bilingual (EN + 中文) with EDIT-HERE banners in Sections 6/7.

## Base workflow (notebook Sections 1–5)

1. **task**: `make_stimuli` (one-hot cue per target), `make_targets` (desired 2-D cursor path) = the intent.
2. **RNN**: sparse random recurrent net = model motor cortex. State `r` (membrane-like), rate `z = phi(r)`, default `phi = tanh`. Untrained = noise.
3. **BCI**: linear `decoder` (rates → 2-D cursor velocity) + `feedback = pinv(decoder)`.
4. **train_force** (defined in the notebook): RLS/FORCE adjusts `net.W` so the decoded cursor tracks the target.
5. **manifold.compute_manifold**: PCA of trained activity → participation ratio, variance spectrum; `subspace_alignment` compares two conditions' subspaces (1 = same, 0 = orthogonal).

Where the teams work: **Section 6** (architecture — modify a fresh `net2`), **Section 7**
(learning rule — fill the `train_custom` skeleton, calling `net.step`).

## Technical facts learned (important for analysis)

- `train_force` modifies `net.W` **in place** and does **not** preserve any structure imposed on
  `W` (e.g. a Dale sign pattern) — FORCE reintroduces mixed signs. To keep a constraint during
  training, re-apply it after each weight update, or train only the readout with recurrent W frozen.
- `FAST=True` (N=150, 15 trials) is for iteration only; it **undertrains** (baseline final_loss
  ≈ 5.6, unstable PR). Converged baseline is N=800/80 trials, final_loss ≈ 0.45. **Report results
  at `FAST=False`, averaged over several seeds.**
- Worked example (architecture, softplus non-negative rates, FAST settings): baseline PR ≈ 4.96,
  dim90 = 12; softplus PR ≈ 1.04, dim90 = 1, alignment_to_baseline ≈ 0.16, but final_loss rose
  5.6 → 13 (trained worse) — so that PR collapse is not yet a clean biology claim; must re-check at
  FAST=False.
- Reproducibility: build each condition from a fresh `np.random.default_rng(seed)` so conditions
  are seed-matched; re-running a single training cell is not idempotent (net keeps training).

## Open next steps (analysis phase)

- Each person: write directional hypothesis → run their perturbation at FAST=False over ≥3 seeds →
  produce manifold figures (PR, variance spectrum, subspace alignment) + task-success check.
- Consider Shankar's earlier idea: a second performance axis beyond reach MSE — decoding target
  identity from manifold-mode activations ("goal-legibility"), cross-validated.
- Verify all non-Feulner references before citing (currently listed from memory).
