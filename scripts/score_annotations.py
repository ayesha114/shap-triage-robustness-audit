"""Score the filled annotation sheet: inter-annotator agreement, per-method relevance (mean of A and B),
Wilcoxon tests over providers, and agreement between the AI-assisted reference ratings and the LLM judge.  Usage: python score_annotations.py ../data"""
import sys, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from scipy.stats import wilcoxon, spearmanr
D = sys.argv[1] if len(sys.argv) > 1 else "../data"
f = pd.read_csv(f"{D}/annotation_sheet_filled.csv"); key = pd.read_csv(f"{D}/annotation_key_DO_NOT_SHARE.csv")
f = f.merge(pd.read_csv(f"{D}/annotation_llm_judge.csv")[["item_id", "relevance_LLM"]], on="item_id")
f["rel"] = f[["relevance_A", "relevance_B"]].mean(axis=1)
print("weighted kappa (A vs B): %.3f | exact agreement: %.3f" % (cohen_kappa_score(f.relevance_A, f.relevance_B, weights="quadratic"), (f.relevance_A == f.relevance_B).mean()))
M = ["random", "pure", "mmr", "hybrid", "rule_only"]
def score(col):
    rel = f.set_index("item_id")[col].astype(float); tab, per = {}, {}
    for m in M:
        k = key[key.method == m].copy(); k["rel"] = k.item_id.map(rel); nd = {}
        for p, d in k.groupby("provider"):
            ideal = sorted(rel[f.provider.values == p].values, reverse=True)[:6]
            nd[p] = sum(r / np.log2(rk + 1) for r, rk in zip(d.rel, d["rank"])) / sum(r / np.log2(i + 2) for i, r in enumerate(ideal))
        tab[m] = dict(mean_relevance=k.rel.mean(), highly_relevant=(k.rel >= 2).mean(), nDCG_at_6=np.mean(list(nd.values()))); per[m] = pd.Series(nd)
    return pd.DataFrame(tab).T.round(3), per
H, per = score("rel"); print(H)
for a, b in [("hybrid", "pure"), ("hybrid", "mmr"), ("rule_only", "hybrid"), ("pure", "random")]:
    print(f"nDCG@6 {a} vs {b}: diff {(per[a] - per[b]).mean():+.3f}, Wilcoxon p = {wilcoxon(per[a], per[b]).pvalue:.1e}")
hr = f.rel.round().astype(int)
print("AI-assisted reference vs LLM judge: weighted kappa %.3f, Spearman %.3f" % (cohen_kappa_score(hr, f.relevance_LLM, weights="quadratic"), spearmanr(f.rel, f.relevance_LLM)[0]))
