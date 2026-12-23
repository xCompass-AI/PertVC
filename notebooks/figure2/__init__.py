"""Matched sample runs for the model comparisons in manuscript Figure 2."""

ROSTER = {
    "H1 single": [
        "ContextMean",
        "Linear",
        "GEARS",
        "STAMP",
        "STATE",
        "scFoundation",
        "scGPT",
        "PertVC",
    ],
    "H1 multi": [
        "ContextMean",
        "PerturbMean",
        "GEARS",
        "STAMP",
        "STATE",
        "scFoundation",
        "scGPT",
        "PertVC",
    ],
    "Norman": ["ContextMean", "Linear", "GEARS", "scFoundation", "scGPT", "PertVC"],
}
COHORT = {"H1 single": "H1", "H1 multi": "H1_multi", "Norman": "Norman"}
COLUMNS = {
    "overlap_at_N": "DE Overlap@N",
    "de_spearman_sig": "DE Spearman",
    "roc_auc": "DE ROC-AUC",
    "discrimination_score_cosine": "PDS (cosine)",
    "pearson_delta": "Pearson (delta)",
}
METRICS = [*COLUMNS.values(), "wMSE"]
