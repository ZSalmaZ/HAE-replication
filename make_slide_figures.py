"""Draws the two slide figures from the recorded results in results/ (no training).
1) runs_progress.png: successful runs per setting, counted from the final-run CSVs.
2) panel_ours_s1.png: the official-style plots of our seed-1 model (made by the notebook), placed side by side.
The metrics table is drawn by make_metrics_table.py."""
import os, glob
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.image as mpimg

R = "results"
ok = lambda f, cond=None: (lambda d: int((d.verdict == "OK").sum()))(
    (lambda d: d[d.condition == cond] if cond else d)(pd.read_csv(f"{R}/{f}")))
stages = ["Raw moves,\ndefault φ init", "Raw moves,\nofficial φ init", "Moves ÷ 10, official φ,\none dataset", "Moves ÷ 10, official φ,\nnew data per seed", "Moves ÷ 10, default φ,\nnew data per seed"]
counts = [ok("E1_first_run.csv", "base_2step"), ok("E3_official_phi_init.csv"),
          ok("E5_official_data42_101ep.csv"), ok("E6_final.csv"), ok("E7_div10_default_phi.csv")]
fig, ax = plt.subplots(figsize=(9, 3.8))
bars = ax.bar(stages, counts, width=0.6, color=["#bbbbbb"] * 3 + ["#d9541e"] * 2)
for b, v in zip(bars, counts):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.2, f"{v}/10", ha="center", fontsize=11)
ax.tick_params(axis="x", labelsize=8.5)
ax.set_ylim(0, 11.5); ax.set_ylabel("successful runs (out of 10)")
ax.set_title("Our implementation, 10 seeds, 101 epochs", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("runs_progress.png", dpi=200); plt.close()
print("counts:", dict(zip([s.replace("\n", " ") for s in stages], counts)))

d = f"{R}/figures/official_style_ours_s1"
P = {k: glob.glob(f"{d}/ours_s1_{k}.png")[0] for k in
     ["manifold_colour_x_marker_y", "rho_identity", "rho_x_plus1", "rho_x_minus1", "rho_y_plus1", "rho_y_minus1"]}
cross = {(0, 1): "rho_y_plus1", (1, 0): "rho_x_minus1", (1, 1): "rho_identity", (1, 2): "rho_x_plus1", (2, 1): "rho_y_minus1"}
fig = plt.figure(figsize=(18, 7)); gs = fig.add_gridspec(3, 6, width_ratios=[1.2, 1.2, 1.2, 1, 1, 1])
a = fig.add_subplot(gs[:, :3]); a.imshow(mpimg.imread(P["manifold_colour_x_marker_y"])); a.axis("off")
for (r, c), k in cross.items():
    a = fig.add_subplot(gs[r, 3 + c]); a.imshow(mpimg.imread(P[k])); a.axis("off")
plt.tight_layout(); plt.savefig("panel_ours_s1.png", dpi=150); plt.close()
print("saved runs_progress.png, panel_ours_s1.png")

