"""Draws the metrics table of the slides from results/ (no training):
official code vs our implementation, final setting, 10 seeds, mean ± std over the successful seeds."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
plt.rcParams["font.family"] = "DejaVu Serif"
R = "results/"
ours = pd.read_csv(R + "earlier_runs/E6_run1.csv")
off = pd.read_csv(R + "reference_official_code.csv").query("run == 'run1'")

def col(d):
    k = d[d.verdict == "OK"]
    out = [f"{len(k)}/{len(d)}", f"{int(k.disjoint.sum())}/{len(k)}"]
    for c in ["homomorphism_err", "homomorphism_err_active", "identity_err_active"]:
        out.append(f"{k[c].mean():.3f} ± {k[c].std():.3f}")
    return out

labels = ["Successful runs", "x / y on disjoint 2D blocks", "Homomorphism error",
          "Homomorphism error, active dims", "Identity error, active dims"]
A, B = col(off), col(ours)
dark, purple, grey = "#263238", "#8b7fd6", "#7d878c"
fig, ax = plt.subplots(figsize=(13, 5.4), dpi=200); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
x0, x1, x2 = 0.02, 0.60, 0.85
ax.text(x1, 0.93, "Official code", ha="center", va="center", fontsize=22, fontweight="bold", color=dark)
ax.text(x2, 0.93, "Ours", ha="center", va="center", fontsize=22, fontweight="bold", color=dark)
ax.plot([x0, 0.99], [0.855, 0.855], color=dark, lw=4, solid_capstyle="butt")
ys = [0.75, 0.61, 0.47, 0.33, 0.19]
for lab, a, b, y in zip(labels, A, B, ys):
    ax.text(x0, y, lab, va="center", fontsize=19, color=dark)
    for x, v in ((x1, a), (x2, b)):
        ax.text(x, y, v, ha="center", va="center", fontsize=20, color=dark, fontweight="bold")
ax.plot([x0, 0.99], [0.105, 0.105], color=purple, lw=2.5)
ax.text(x0, 0.03, "Errors: mean ± standard deviation over the 10 seeds.", fontsize=13, color=grey, style="italic", va="center")
fig.savefig("metrics_table.png", facecolor="white", bbox_inches="tight", pad_inches=0.05)
