"""Plot tool-use accuracy (new skill) against prior-ability score (old skills), one point per method."""
import json, os
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(__file__), "..", "results")
load = lambda f: json.load(open(os.path.join(R, f)))
b = load("01_baselines.json")
pts = [("Base", b["base"], "#7f7f7f", (-70, 10)),
       ("SFT seed 0 (1k, 1 epoch)", b["sft"], "#1f77b4", (8, -4)),
       ("SFT seed 1", load("04_sft_seed1.json")["sft"], "#6baed6", (8, -14)),
       ("SFT strong (3.9k, 2 epochs)", load("03_sft_strong.json")["sft_strong"], "#d62728", (8, -4)),
       ("SDFT forward KL (1k)", load("02_sdft.json")["sdft"], "#2ca02c", (8, -18))]

fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
for name, m, c, off in pts:
    ax.scatter(m["prior_avg"], m["tool_acc"], s=90, color=c, zorder=3)
    ax.annotate(f'{name}\n({m["prior_avg"]:.3f}, {m["tool_acc"]:.3f})', (m["prior_avg"], m["tool_acc"]),
                textcoords="offset points", xytext=off, fontsize=8)
ax.set_xlabel("Prior-ability score (avg of MMLU, HellaSwag, IFEval)  →  less forgetting")
ax.set_ylabel("Tool-use accuracy (new skill)")
ax.set_title("Qwen2.5-0.5B: new skill vs old skills")
ax.set_xlim(0.32, 0.40); ax.set_ylim(0.10, 0.45)
ax.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(R, "tradeoff.png")
fig.savefig(out); print("saved", out)
