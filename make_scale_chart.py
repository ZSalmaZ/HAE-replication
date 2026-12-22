"""Slide chart: effect of the action scale, all runs with new data per seed (our implementation, 10 seeds, 101 epochs).
Counts are read from the recorded CSVs in results/ (no training)."""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
R = "results"
ok = lambda f, cond=None: (lambda d: int((d.verdict == "OK").sum()))(
    (lambda d: d[d.condition == cond] if cond else d)(pd.read_csv(f"{R}/{f}")))
raw = [ok("E1_first_run.csv", "base_2step"), ok("E3_official_phi_init.csv")]      # default φ, official φ
div = [ok("E7_div10_default_phi.csv"), ok("E6_final.csv")]
x = np.arange(2); w = 0.36
fig, ax = plt.subplots(figsize=(7.5, 4))
b1 = ax.bar(x - w / 2, raw, w, color="#bbbbbb", label="raw moves")
b2 = ax.bar(x + w / 2, div, w, color="#d9541e", label="moves ÷ 10")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.2, f"{int(b.get_height())}/10", ha="center", fontsize=12)
ax.set_xticks(x, ["default φ init", "official φ init"], fontsize=11)
ax.set_ylim(0, 13); ax.set_ylabel("successful runs (out of 10)")
ax.set_title("Our implementation, 10 seeds, 101 epochs, new data per seed", fontsize=11)
ax.legend(frameon=False, loc="upper center", ncol=2)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("scale_chart.png", dpi=200, facecolor="white"); plt.close()
print("raw:", raw, "÷10:", div)
