"""Recheck of the main results with Atlassian Confluence Cloud left out.

Why: in Confluence Cloud most sprint issues are closed without a resolution
date (59% of its closed sprint issues in our TAWOS export; every other project
is at or near 0%). The burndown counts an issue as done only from its
resolution date, so those sprints look like nothing ever got finished. That
inflates the project's Poor rate (76% against 9% to 48% elsewhere) and gives
the models an easy "this project is always Poor" signal.

Two versions are run:

  refit grade   Confluence Cloud removed before the grade is cut, so the cut
                points are refitted on the remaining training sprints. This is
                the honest version and the one to report.
  same grade    the original labels, with the Confluence Cloud rows dropped.
                Shows the effect of the rows alone, cut points unchanged.

Everything else (models, splits, bootstrap, seed) is exactly as in
run_experiments.py. Leave-one-project-out now has 7 folds and the bootstrap
resamples 7 projects.

    python -m advai.run_without_confluence_cloud
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import advai
from advai.paper_features import add_tag, build_table
from advai.run_experiments import SEED, evaluate

EXCLUDE = "Atlassian Confluence Cloud"
OUT_PREFIX = "no_confluence_cloud"


def refit_labels(daily: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The critique's grade, cut at the paper's class shares on the remaining training sprints."""
    end = build_table(daily[daily["project"] != EXCLUDE], 1.0)
    main, cuts_main = add_tag(end, "score")
    pace, cuts_pace = add_tag(end, "pace")
    labels = pd.DataFrame({"sprint_id": end["sprint_id"], "tag_main": main["TAG"], "tag_pace": pace["TAG"]})
    return labels, {"main": [round(float(c), 4) for c in cuts_main],
                    "pace only": [round(float(c), 4) for c in cuts_pace]}


def main():
    frame = pd.read_csv(advai.DATA / "early_warning_frame.csv", parse_dates=["start_date"])
    daily = pd.read_csv(advai.DATA / "burndown_daily.csv", parse_dates=["start_date"])
    kept = frame[frame["project"] != EXCLUDE].copy()

    labels, cuts = refit_labels(daily)
    refit = kept.drop(columns=["tag_main", "tag_pace"]).merge(labels, on="sprint_id", how="inner")
    assert len(refit) == len(kept), "every kept row needs a refitted label"

    all_res, all_dif = [], []
    for version, f in (("refit grade", refit), ("same grade", kept)):
        res, dif = evaluate(f, np.random.default_rng(SEED))
        res.insert(0, "version", version)
        dif.insert(0, "version", version)
        all_res.append(res)
        all_dif.append(dif)
    res, dif = pd.concat(all_res), pd.concat(all_dif)
    res.to_csv(advai.RESULTS / f"{OUT_PREFIX}_results.csv", index=False)
    dif.to_csv(advai.RESULTS / f"{OUT_PREFIX}_differences.csv", index=False)

    # how the labels moved for the sprints that stayed
    moved = kept[["sprint_id", "checkpoint", "tag_main", "tag_pace"]].merge(
        labels, on="sprint_id", suffixes=("_old", "_new"))
    info = {
        "excluded_project": EXCLUDE,
        "rows": len(refit),
        "by_checkpoint": refit.groupby("checkpoint").size().to_dict(),
        "refit_cut_points": cuts,
        "poor_rate_refit": {str(cp): {"main": round(float((g["tag_main"] == 0).mean()), 3),
                                      "pace only": round(float((g["tag_pace"] == 0).mean()), 3)}
                            for cp, g in refit.groupby("checkpoint")},
        "share_of_kept_rows_whose_poor_flag_changed": {
            "main": round(float(((moved["tag_main_old"] == 0) != (moved["tag_main_new"] == 0)).mean()), 3),
            "pace only": round(float(((moved["tag_pace_old"] == 0) != (moved["tag_pace_new"] == 0)).mean()), 3)},
        "bootstrap": 2000, "seed": SEED,
    }
    (advai.RESULTS / f"{OUT_PREFIX}_summary.json").write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
