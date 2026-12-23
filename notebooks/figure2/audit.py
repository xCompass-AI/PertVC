"""Compare metric ranks to the visible information in manuscript Figure 2."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import METRICS


def rank_band(r):
    if pd.isna(r):
        return None
    return str(int(r)) if r <= 3 else ("4-6" if r <= 6 else "7+")


def compare(scores, output):
    paper = pd.read_csv(
        Path(__file__).with_name("paper_bars.csv"), dtype={"paper_rank_band": str}
    )
    raw = scores.melt(
        id_vars=["scenario", "method"],
        value_vars=METRICS,
        var_name="metric",
        value_name="score",
    )
    detail = paper[paper.metric != "Mean rank"].merge(
        raw, how="outer", validate="one_to_one", indicator=True
    )
    assert len(detail) == 204 and (detail._merge == "both").all()
    detail = detail.drop(columns="_merge")
    # Compare like-for-like rosters. Preserve locally available scores for paper hatches separately.
    usable = detail.paper_status.eq("shown") & np.isfinite(detail.score)
    oriented = detail.score * np.where(detail.metric == "wMSE", -1, 1)
    better = oriented.where(usable)
    groups = [detail.scenario, detail.metric]
    by = better.groupby(groups)
    detail["sample_rank"] = by.rank(method="min", ascending=False)
    detail["sample_rank_all"] = oriented.groupby(groups).rank(
        method="min", ascending=False
    )
    span = by.transform("max") - by.transform("min")
    detail["sample_minmax"] = (better - by.transform("min")) / span.replace(0, np.nan)
    widths = detail.paper_bar_px.groupby(groups)
    detail["paper_minmax_approx"] = (detail.paper_bar_px - widths.transform("min")) / (
        widths.transform("max") - widths.transform("min")
    ).replace(0, np.nan)
    # A missing model can change the sample minimum or maximum for the whole metric.
    missing = detail.paper_status.eq("shown") & detail.score.isna()
    detail["complete_roster"] = ~missing.groupby(groups).transform("any")
    detail["minmax_abs_diff"] = (
        (detail.sample_minmax - detail.paper_minmax_approx)
        .abs()
        .where(detail.complete_roster)
    )
    detail["sample_rank_band"] = detail.sample_rank.map(rank_band)
    readable = usable & detail.paper_rank_band.notna()
    detail["band_match"] = detail.sample_rank_band.eq(detail.paper_rank_band).where(
        readable
    )
    detail.to_csv(output / "metric_audit.tsv", sep="\t", index=False)

    winners = []
    for (scenario, metric), g in detail.groupby(["scenario", "metric"], sort=False):
        observed = set(g.loc[g.sample_rank.eq(1), "method"])
        reference = set(g.loc[g.paper_rank_band.eq("1"), "method"])
        winners.append(
            {
                "scenario": scenario,
                "metric": metric,
                "paper_winners": ", ".join(sorted(reference)),
                "sample_winners": ", ".join(sorted(observed)),
                "exact_match": (observed == reference)
                if observed and reference
                else None,
                "complete_roster": bool(g.complete_roster.all()),
            }
        )
    winners = pd.DataFrame(winners)
    winners.to_csv(output / "metric_winners.tsv", sep="\t", index=False)

    combined = detail.assign(
        panel=detail.scenario.replace(
            dict.fromkeys(["cmbs0", "cmbs1", "cmbs2"], "Norman overall")
        )
    )
    result = (
        combined.groupby(["panel", "method"], sort=False)
        .agg(
            sample_mean_rank=("sample_rank", "mean"),
            n_metrics=("sample_rank", "count"),
            sample_mean_rank_all=("sample_rank_all", "mean"),
            n_metrics_all=("sample_rank_all", "count"),
        )
        .reset_index()
    )
    result["sample_order"] = result.groupby("panel").sample_mean_rank.rank(method="min")
    result["sample_order_all"] = result.groupby("panel").sample_mean_rank_all.rank(
        method="min"
    )
    ref_order = paper[paper.metric.eq("Mean rank")].rename(
        columns={"scenario": "panel"}
    )
    ref_order["paper_order_from_bar"] = ref_order.groupby("panel").paper_bar_px.rank(
        ascending=False, method="min"
    )
    result = result.merge(
        ref_order[["panel", "method", "paper_rank_band", "paper_order_from_bar"]],
        validate="one_to_one",
    )
    result.to_csv(output / "mean_ranks.tsv", sep="\t", index=False)
    return detail, winners, result
