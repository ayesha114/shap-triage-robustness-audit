# Beyond Predictive Reproducibility: A Multi-Seed Robustness Audit of SHAP-Guided Healthcare Provider Triage

Code, results and paper source for a reconstruction-based robustness audit of a SHAP-guided provider audit-triage pipeline
(risk model → SHAP → explanation clusters → policy retrieval → LLM narrative) on the public Kaggle Medicare provider dataset.

> The original study's feature list, knowledge base, rule weights and language models were not available, so these
> components are **reconstructed**. Results describe the reconstructed pipeline, not the unavailable original implementation.

## Main findings

| Question | Result |
|---|---|
| RQ1 Predictive performance | XGBoost CV ROC AUC 0.951, PR AUC 0.747 (reported 0.951 / 0.736); Precision@100 = 0.76, Lift@100 = 8.1 |
| RQ2 Provider size | Flag rate 0.7% (smallest quintile) → 27.6% (largest); within-quintile ROC AUC 0.81–0.96 |
| RQ3 Explanation archetypes | Retraining ARI 0.28–0.42; on a fixed held-out cohort ARI 0.37–0.51 and no cluster reaches bootstrap Jaccard 0.75 |
| RQ4 SHAP-guided retrieval | Diversity gain in 1 of 8 encoder–cohort settings; after retraining, hybrid retrieval keeps the same top-6 concepts for 49% of providers |
| RQ5 Narratives | Unsupported peer comparisons in 37 of 50 Qwen2.5-7B reports despite high format compliance |

Retrieval relevance ratings are **AI-assisted** (two GPT-5 rating passes, manually reviewed by one author); they are not
independent human judgments of audit utility.

## Repository structure

```
notebook/Paper_Implementation.ipynb   Full pipeline and all audits (cells R0–R8), with outputs of the final run
results/                              All result tables (CSV), figures, run_config.json, generated narratives (llm_reports.jsonl)
annotations/                          Blinded rating sheet, filled AI-assisted ratings, method key, LLM-judge ratings, rubric
paper/                                LaTeX source (IEEE conference format), figures, Supplementary_Material.pdf
scripts/                              Offline analyses: composition-aware nulls, Holm adjustment, rating scores, figures
```

## Reproducing the results

1. Open `notebook/Paper_Implementation.ipynb` on Kaggle.
2. Add the dataset **rohitrox/healthcare-provider-fraud-detection-analysis** as input (Input → Add Input).
3. Settings: Accelerator **GPU T4 x2**, Internet **on**.
4. In cell R0, set `LLM_BACKEND = "local"` to regenerate the Qwen2.5-7B narratives and LLM-judge ratings
   (the saved notebook uses `"none"` because its last run only added cell R8).
5. Run **Save Version → Save & Run All**. All outputs are written to `/kaggle/working/outputs` and zipped as `all_outputs.zip`.

Offline analyses (no GPU needed) run on the CSV files in `results/` and `annotations/`:

```
cd results
python ../scripts/offline_analyses.py ../annotations/annotation_sheet_filled.csv   # Holm adjustment, relevance CIs, rating agreement
python ../scripts/null999.py high_risk_group_shap_shares.csv 999 199              # composition-aware nulls (slow)
cd ..
python scripts/score_annotations.py annotations                                    # driver-alignment scores per method
python scripts/make_figures.py results paper/figures                               # regenerate all figures
```

Software: Python 3.13, scikit-learn 1.6.1, XGBoost 3.4.1, SHAP 0.54.1, sentence-transformers, transformers.
Ten split seeds (0–9) and a fixed reference seed are used; repeated complete runs produced identical results.

## Data

The dataset is publicly available on Kaggle:
https://www.kaggle.com/datasets/rohitrox/healthcare-provider-fraud-detection-analysis
It is **not redistributed** here. Its `PotentialFraud` field is a weak, provider-level label; model outputs are
audit-prioritization scores, not fraud determinations.

## Citation

If you use this code, please cite the paper (citation details will be added after publication).
