# Homomorphism Autoencoder: our replication

Replication of Keurti et al., *Homomorphism Autoencoder: Learning Group Structured Representations from Observed Transitions* (ICML 2023).
Advanced AI Topics, UM6P. Ahmed Amine Lahlou & Salma Zouhairi.

## What is here
| Path | Content |
|---|---|
| `HAE_our_implementation.ipynb` | Our implementation of HAE (PyTorch, written from the paper) and every experiment we ran with it (E1–E6). |
| `results/` | The CSVs recorded from our Kaggle runs, one per experiment, plus `reference_official_code.csv` (the unchanged official code on the same data, for comparison). |
| `results/figures/` | Figures from the final run (E6): `fig3_ours_s*` (paper Fig. 3, our plotting), `official_style_ours_s*/` (the same models drawn with the official plotting functions), `twostep_ours_s*`, `long_ours_s*`, `training_curves_ours`, `long_rollout_error_ours`. The across-seed comparisons with the official code are in `results/earlier_runs/figures_run2/`. |
| `results/earlier_runs/figures_E1/` | Per-seed figures of the earlier E1 run (raw moves, 2-step): ρ matrices and latent of each seed; the collapsed seeds (3, 4, 5, 6, 9, 10, see `earlier_runs/E1_first_run.csv`) map every image to one point. |
| `results/figures/collapse_example.png` | Collapse example from the notebook cell of the same name: our code, raw moves, seed 3, epoch 4 (BCE ≈ 673): every input reconstructs to the same blurred image. |
| `requirements.txt` | Python packages. |
| `results/ablations_summary.csv` | Ablation collapse counts (official code unless stated); per-run data in `results/reference_official_code_ablations_all_runs.csv`. |
| `make_slide_figures.py` | Redraws two slide figures from `results/` (no training): the bar chart of successful runs (final run) and the official-style panel of our seed-1 model. |
| `make_metrics_table.py` | Redraws the metrics table of the slides (official code vs ours: mean ± std over 10 seeds) from `results/`. |

## The claim we test
From images and scrambled actions only, HAE learns a latent space where x and y moves act as rotations on two separate 2D blocks, ρ(identity) ≈ I, and the latent of all 1,024 positions forms a torus (paper Sec. 6.1, Fig. 3).

## Experiments (our code)
Numbers from the final run of the notebook (`results/`). Earlier runs are kept in `results/earlier_runs/`: GPU training is not bit-exact, so which seeds fail changes between runs, but the rates stay similar.

| Exp. | Setting | Final run | Earlier run |
|---|---|---|---|
| E1 | our sampler, raw moves, PyTorch default φ init; ablations: 1-step, no exp map, no reconstruction | 2-step 6/10 OK; 1-step 3/5; no exp 4/5; no reconstruction: trivial solution ρ ≈ 0 (5/5) | 2-step 4/10; 1-step 3/5; no exp 4/5; no reconstruction 5/5 trivial |
| E2 | 6 seeds that collapsed in the earlier E1, 20 epochs: official φ init vs official BCE form | inconclusive: control 3/6, φ init 3/6, BCE form 3/6 | control 0/6, φ init 3/6, BCE form 0/6 |
| E3 | φ initialised exactly like the official code, raw moves | 5/10 OK (1 collapse, 4 NaN) | 5/10 OK (1 collapse, 4 NaN) |
| E4 | official training set (data seed 42, moves ÷10), 20 epochs | 4/10 OK (too short) | 4/10 OK |
| E5 | same, 101 epochs | 7/10 OK | 8/10 OK |
| E6 | final matched setting: moves ÷10, new data per seed, 101 epochs, all figures | **10/10 OK** | **10/10 OK** (twice) |
| E7 | as E6 but default φ init (separates ÷10 from φ) | **10/10 OK** | n/a |

**Main finding:** the claim reproduces (E6: torus latent, x and y on disjoint 2D blocks in 10/10 runs, every time). The key detail missing from the paper: the official dataset class divides the moves by 10 (`normalize_actions=True`). With raw integer moves, our implementation collapses in about half of the runs. With ÷10, the φ init does not matter (E6 official init 10/10, E7 default init 10/10).

Compared with the official code (10 seeds, same data, same metrics, run twice), the errors are in the same range: median homomorphism error 0.136–0.148 over our three runs vs 0.134–0.140 for the official code.

## How to run
1. Open the notebook on Kaggle or Colab with a GPU (T4) and Internet on. Keep `results/` next to the notebook.
2. Run the cells up to **SMOKE OK**.
3. Save Version → Save & Run All: every experiment runs, E1 to E7, all seeds (≈ 5 h 15 on a T4). Each one saves its CSV to `outputs/` after every run.
4. Section 10 prints the recorded results from `results/` without training.

The official repository (https://github.com/hamzakeurti/homomorphismvae) is cloned only to use its dataset class in E4–E6, so we train on exactly the same trajectories as the official code. The model, losses, training and metrics are ours.
