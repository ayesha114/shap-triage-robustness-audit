"""Figures for the revised manuscript.
Fig. 1 (architecture) and Fig. 2 (methodology): grayscale, 600 DPI.
Figs. 3-5 (results): colour (validated categorical palette), 600 DPI. All numbers come from the run's CSV outputs."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES, OUT = sys.argv[1], sys.argv[2]
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.linewidth": 0.6, "axes.edgecolor": "#444444", "axes.labelcolor": "#111111",
                     "xtick.color": "#333333", "ytick.color": "#333333", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42})
# validated categorical palette (slots in fixed order) + neutral for baselines
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
NEUTRAL, INK, GRID = "#9a9a9a", "#111111", "#e7e7e7"
G1, G2, G3, G4 = "#111111", "#555555", "#bdbdbd", "#ececec"          # grayscale for the diagrams

def save(fig, name):
    for ext in ("pdf", "png"): fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
def clean(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=0.5); ax.set_axisbelow(True)
def tag(ax, t): ax.text(-0.02, 1.03, t, transform=ax.transAxes, fontsize=8.5, weight="bold", ha="right", va="bottom")

def rbox(ax, x, y, w, h, txt, fc="#ffffff", ec=G1, ls="-", fs=7.2, bold=False, tc=G1, lw=0.7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.8", fc=fc, ec=ec, lw=lw, ls=ls))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal", linespacing=1.1)
def arr(ax, p, q, c=G1, ls="-", lw=0.7, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6.5, lw=lw, color=c, ls=ls, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))

# ======================================================= Fig. 1: system architecture (grayscale)
fig, ax = plt.subplots(figsize=(7.16, 2.55)); ax.set_xlim(0, 100); ax.set_ylim(0, 36); ax.axis("off")
for i, t in enumerate(["Inpatient claims", "Outpatient claims", "Beneficiaries"]):          # predictors only
    rbox(ax, 0.5, 21.4 - i * 6.2, 13.5, 4.6, t, fc=G4, fs=6.8)
    arr(ax, (14.3, 23.7 - i * 6.2), (17.6, 17.8), c=G2, lw=0.55)
rbox(ax, 17.8, 14.0, 12.5, 7.6, "Provider\naggregation\n(90 features)", fs=6.9)
# labels are used only as the training target of the risk model, never as an input to feature construction
rbox(ax, 17.8, 27.4, 12.5, 6.0, "Provider labels\n(target $y$)", fc="#ffffff", ec=G2, ls=(0, (2.2, 1.4)), fs=6.8, tc=G2)
arr(ax, (30.6, 30.4), (33.7, 30.0), c=G2, ls=(0, (2, 1.4)))
ax.text(32.15, 32.2, "training\nonly", fontsize=5.6, color=G2, ha="center", va="bottom", linespacing=1.0)
arr(ax, (30.6, 19.4), (33.7, 26.6)); arr(ax, (30.6, 16.2), (33.7, 13.0))
rbox(ax, 34.0, 25.0, 11.5, 7.0, "XGBoost\nrisk model")
rbox(ax, 34.0, 9.0, 11.5, 7.0, "TreeSHAP\nattribution")
arr(ax, (39.75, 24.7), (39.75, 16.3))
rbox(ax, 49.5, 25.0, 12.0, 7.0, "Risk score\n(prioritization)", fc=G4)
arr(ax, (45.8, 28.5), (49.2, 28.5))
rbox(ax, 49.5, 14.0, 12.0, 6.6, "Group-SHAP\nshares")
rbox(ax, 49.5, 3.0, 12.0, 6.6, "SHAP-driver\nquery")
arr(ax, (45.8, 13.6), (49.2, 17.3)); arr(ax, (45.8, 11.4), (49.2, 6.3))
rbox(ax, 66.0, 25.0, 13.5, 7.0, "K-means\narchetypes", fc=G4)
arr(ax, (61.8, 18.6), (65.7, 26.6))
rbox(ax, 66.0, 14.0, 13.5, 6.6, "Policy KB\n(26 concepts)", fc=G4)
rbox(ax, 66.0, 1.8, 13.5, 9.0, "Hybrid retriever\n" + r"$\alpha\,\hat{s}+(1-\alpha)\,\hat{b}$", lw=0.9)
arr(ax, (72.75, 13.7), (72.75, 11.1))
arr(ax, (61.8, 6.3), (65.7, 6.3))
rbox(ax, 84.0, 1.8, 15.0, 9.0, "Constrained LLM\nQwen2.5-7B")
arr(ax, (79.8, 6.3), (83.7, 6.3)); ax.text(81.75, 7.2, "top-6", fontsize=6.0, color=G2, ha="center")
rbox(ax, 84.0, 17.0, 15.0, 7.0, "Audit\nnarrative", fc=G4)
arr(ax, (91.5, 11.1), (91.5, 16.7))
save(fig, "fig1_architecture")

# ======================================================= Fig. 2: provider size (colour)
st = pd.read_csv(f"{RES}/table_size_strata.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.8), gridspec_kw={"wspace": 0.55})
q = np.arange(5); lab = [f"Q{i}" for i in range(1, 6)]
a.bar(q, st.positive_rate * 100, width=0.62, color=BLUE, edgecolor="white", lw=0.8)
for i, v in enumerate(st.positive_rate * 100): a.text(i, v + 0.7, f"{v:.1f}", ha="center", fontsize=6.2, color=INK)
a.set_xticks(q, lab); a.set_ylabel("Flagged providers (%)"); a.set_xlabel("Size quintile"); a.set_ylim(0, 31); clean(a); tag(a, "(a)")
bw = 0.38
b.bar(q - bw / 2, st.AUC_model, bw, color=BLUE, edgecolor="white", lw=0.8, label="XGBoost (OOF)")
b.bar(q + bw / 2, st.AUC_claimcount_only, bw, color=ORANGE, edgecolor="white", lw=0.8, label="Claim count only")
b.set_xticks(q, lab); b.set_ylim(0.5, 1.09); b.set_ylabel("ROC AUC within quintile"); b.set_xlabel("Size quintile"); clean(b)
b.legend(fontsize=5.8, loc="upper center", ncol=2, handlelength=1.0, columnspacing=0.6, handletextpad=0.3); tag(b, "(b)")
save(fig, "fig2_size_strata")

# ======================================================= Fig. 3: archetype robustness (colour)
kk = pd.read_csv(f"{RES}/table_cluster_k_indices.csv"); cn = pd.read_csv(f"{RES}/table_compositional_null_999.csv")
jac = [0.596, 0.628, 0.814, 0.785]          # bootstrap Jaccard per cluster (notebook R4 output, K = 4)
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.16, 1.85), gridspec_kw={"wspace": 0.42, "width_ratios": [1.25, 1.25, 0.9]})
K = kk.K
a.fill_between(K, kk.null_silhouette_mean - 2 * kk.null_silhouette_sd, kk.null_silhouette_mean + 2 * kk.null_silhouette_sd, color=ORANGE, alpha=0.15, lw=0)
a.fill_between(K, cn.dirichlet_mean - 2 * cn.dirichlet_sd, cn.dirichlet_mean + 2 * cn.dirichlet_sd, color=AQUA, alpha=0.15, lw=0)
a.plot(K, kk.silhouette, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=0.8, label="Observed shares")
a.plot(K, kk.null_silhouette_mean, color=ORANGE, lw=1.6, ls=(0, (3, 1.5)), marker="s", ms=4, mec="white", mew=0.8, label="Column permutation")
a.plot(K, cn.dirichlet_mean, color=AQUA, lw=1.6, ls=(0, (1.2, 1.2)), marker="D", ms=3.8, mec="white", mew=0.8, label="Dirichlet (sum-preserving)")
a.set_xlabel("Number of clusters K"); a.set_ylabel("Silhouette"); a.set_xticks(K); a.set_ylim(0.07, 0.215); clean(a)
a.legend(fontsize=5.8, loc="upper right", handlelength=2.0); tag(a, "(a)")
b.fill_between(K, cn.gauss_clr_mean - 2 * cn.gauss_clr_sd, cn.gauss_clr_mean + 2 * cn.gauss_clr_sd, color=ORANGE, alpha=0.15, lw=0)
b.plot(K, cn.sil_clr, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=0.8, label="Observed (CLR)")
b.plot(K, cn.gauss_clr_mean, color=ORANGE, lw=1.6, ls=(0, (3, 1.5)), marker="s", ms=4, mec="white", mew=0.8, label="Gaussian null (CLR)")
b.axvline(4, color=NEUTRAL, lw=0.6, ls=":")
b.set_xlabel("Number of clusters K"); b.set_ylabel("Silhouette (log-ratio space)"); b.set_xticks(K); b.set_ylim(0.07, 0.215); clean(b)
b.legend(fontsize=5.8, loc="upper right", handlelength=2.0); tag(b, "(b)")
cc = np.arange(4)
c.bar(cc, jac, width=0.6, color=BLUE, edgecolor="white", lw=0.8)
c.axhline(0.75, color=INK, lw=0.7, ls=(0, (3, 1.5))); c.axhline(0.6, color=NEUTRAL, lw=0.7, ls=":")
c.text(3.42, 0.75, " 0.75", fontsize=5.8, color=INK, va="center", ha="left", clip_on=False)
c.text(3.42, 0.60, " 0.60", fontsize=5.8, color="#555555", va="center", ha="left", clip_on=False)
for i, j in enumerate(jac): c.text(i, j + 0.02, f"{j:.2f}", ha="center", fontsize=6.0)
c.set_xticks(cc, [f"C{i}" for i in cc]); c.set_ylim(0, 1); c.set_ylabel("Bootstrap Jaccard"); c.set_xlabel("Cluster (K = 4)"); clean(c); tag(c, "(c)")
save(fig, "fig3_archetypes")

# ======================================================= Fig. 4: retrieval (colour)
tb = pd.read_csv(f"{RES}/table10_retrieval_backends.csv")
piv = tb.pivot_table(index=["backend", "cohort"], columns="method", values="Unique_concepts")
d = (piv["hybrid"] - piv["pure"]).unstack("cohort")
order = ["tfidf", "sbert-minilm", "bge-small", "bge-base"]; names = ["TF-IDF", "MiniLM", "BGE-small", "BGE-base"]
d = d.loc[order]; cols = list(d.columns)
rel = pd.read_csv(f"{RES}/table_relevance_with_ci.csv").set_index("method")
fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.95), gridspec_kw={"wspace": 0.62, "width_ratios": [0.95, 1.25]})
y = np.arange(len(order))
a.axvline(0, color=NEUTRAL, lw=0.8)
a.scatter(d[cols[0]], y - 0.13, marker="o", s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=3, label="Paper cohort")
a.scatter(d[cols[1]], y + 0.13, marker="D", s=22, color=ORANGE, edgecolor="white", lw=0.8, zorder=3, label="Held-out cohort")
a.set_yticks(y, names, fontsize=6.6); a.set_xlabel("Δ unique concepts\n(hybrid − pure)"); a.set_xlim(-6.5, 3.5); a.invert_yaxis()
clean(a, grid="x"); a.legend(fontsize=5.8, loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=1, handletextpad=0.2); tag(a, "(a)")
meth = ["random", "pure", "mmr", "hybrid", "rule_only"]; mlab = ["Random", "Pure", "MMR", "Hybrid", "Rule"]
x = np.arange(len(meth)); bw = 0.38
for off, col, lo, hi, colr, lab_ in [(-bw / 2, "ref_ndcg", "ref_lo", "ref_hi", BLUE, "AI-assisted reference"),
                                     (bw / 2, "llm_ndcg", "llm_lo", "llm_hi", ORANGE, "Qwen2.5 judge")]:
    v = rel.loc[meth, col].values; e = np.vstack([v - rel.loc[meth, lo].values, rel.loc[meth, hi].values - v])
    b.bar(x + off, v, bw, color=colr, edgecolor="white", lw=0.8, label=lab_)
    b.errorbar(x + off, v, yerr=e, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, capthick=0.6)
b.set_xticks(x, mlab, fontsize=6.2, rotation=35, ha="right", rotation_mode="anchor"); b.set_ylim(0.45, 1.04); b.set_ylabel("nDCG@6 (95% CI)"); clean(b)
b.legend(fontsize=5.8, loc="lower left", bbox_to_anchor=(-0.05, 1.02), ncol=1, handlelength=1.0, handletextpad=0.3); tag(b, "(b)")
save(fig, "fig4_retrieval")
print("figures written to", OUT)
