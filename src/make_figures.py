"""Step 24: figures from saved score files (skips any split whose scores do not exist yet)."""
import os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from sklearn.metrics import precision_recall_curve, average_precision_score
os.makedirs("results/figures", exist_ok=True)
STY = {"B0": ("#7a7a7a", "-"), "B1": ("#1f77b4", "--"), "B2": ("#d95f02", "-")}
SETS = [("Validation", "val"), ("Test", "test"), ("Stress A", "stress_A"), ("Stress B (1%)", "stress_B_scaled")]
def f(split, m): return f"results/scores_{split}_{m}.csv"
have = [(t, s) for t, s in SETS if all(os.path.exists(f(s, m)) for m in STY)]
if not have: raise SystemExit("no score files yet")
fig, axs = plt.subplots(1, len(have), figsize=(4.2 * len(have), 3.8), squeeze=False)
for ax, (title, s) in zip(axs[0], have):
    for m, (c, ls) in STY.items():
        d = pd.read_csv(f(s, m)); p, r, _ = precision_recall_curve(d.label, d.score)
        ax.plot(r, p, color=c, ls=ls, lw=2, label=f"{m} (AP {average_precision_score(d.label, d.score):.3f})")
    ax.set(title=title, xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02)); ax.legend(loc="lower left", fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("results/figures/pr_curves.png", dpi=200)
rows = []
for title, path, key in (("Test", "results/final_test.json", lambda j: j["models"]), ("Stress A", "results/stress_eval.json", lambda j: j["parts"]["A"]["models"]),
                         ("Stress B (1%)", "results/stress_eval.json", lambda j: j["parts"]["B_scaled"]["models"])):
    if os.path.exists(path):
        for m, r in key(json.load(open(path))).items(): rows.append((title, m, r["frozen_0.1pct_fpr"]["recall"] if "frozen_0.1pct_fpr" in r else r["recall"]))
if rows:
    d = pd.DataFrame(rows, columns=["set", "model", "recall"]).pivot(index="set", columns="model", values="recall")
    ax = d.plot.bar(figsize=(6, 4), color=[STY[m][0] for m in d.columns], rot=0); ax.axhline(0.9, color="k", ls=":", lw=1); ax.set(ylabel="Recall at frozen 0.1%-FPR threshold", ylim=(0, 1.02))
    plt.tight_layout(); plt.savefig("results/figures/recall_at_frozen_threshold.png", dpi=200)
print("figures written to results/figures/")
