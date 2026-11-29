# Plan (written before any result of this project was run)

1 Nov 2026. Option 1 of the CSBP711 final project: close the gap I found in my paper critique. (The wording was tidied later the same day; the content is unchanged.)

## The gap

Pérez Castillo et al. (Information, 2024) grade a sprint as Poor, Fair, Good or Excellent from 11 burndown features (R1 to R11) taken at the end of the sprint. They pitch it as a way to catch sprints that need "immediate intervention", but they never test it before the sprint is over. In my critique (github.com/hani-ziad/AdvAI_critique), the same features on TAWOS lost most of their accuracy when only the first 25% of the sprint was visible (.77 down to .51), and one feature, "% done", carried almost all of the signal.

## Research question

A quarter or halfway into a sprint, can we tell which sprints will end Poor? And does adding what Jira already knows (the team's recent history and the sprint's scope changes, from my Assignment 1 and Software Engineering pipeline) beat the paper's burndown-only features?

## Data and target

- TAWOS, 8 open-source Jira projects, the 1,691 sprints with committed work (the same group as Assignment 1).
- Target: whether the sprint ends Poor, using the grade from the critique (main grade: half pace, half final completion, cut at the paper's class sizes on the training sprints). As a check, the "pace only" grade.
- At each checkpoint I keep only the sprints still open at that moment, as in Phase 3.

## Models (all trained on the same data)

1. The base rate and "% done so far" (no learning: the less that's done, the higher the risk).
2. The paper's method: SVM on R1 to R11 computed from the days seen so far, trained on the 4 grades as in the paper, with its Poor probability as the score.
3. My Assignment 1 winner: the Phase 1 random forest (300 trees, depth 5, leaf 3, balanced) on its planning-time features plus project, retrained for this target.
4. Mine: gradient boosting (Phase 2 settings) on R1 to R11 + Phase 3 sprint-state features + Phase 2 history features + project, with a random forest on the same features as a check.

## Evaluation

- Main split: the Assignment 1 time split (the first 70% of each project's sprints for training, the last 30% for testing), seed 42. Second split: leave one project out.
- Main metric: PR-AUC for Poor. It copes with the class balance and reads as "how clean are the alarms". I also report ROC-AUC and the precision when 80% of Poor sprints are caught.
- Uncertainty: a bootstrap over the 8 projects in the test set (2,000 resamples), for each model and for the difference between mine and the paper's method.
- Secondary: 4-grade macro F1 for the paper's SVM, the Assignment 1 RF and mine.

## What counts as an answer

Mine beats the paper's method at a checkpoint if the bootstrap interval of the PR-AUC difference sits above zero. If it doesn't, I report that. Later, if there's time: the MariaDB outside check, and Shapley explanations of what triggers an alarm.

## Change after the first run (1 Nov 2026)

After the first run I noticed that "mine against the paper's method" changes two things at once, the algorithm and the features. So I added one control model, gradient boosting on R1 to R11 only, to show the gain from the extra features on its own. Nothing else in the plan changed, and the results of the original five models stayed the same.

## Change after a data error was found (8 Nov 2026)

While rechecking my paper critique I found that in Atlassian Confluence Cloud 59% of the closed sprint issues have no resolution date. Every other project is at or near 0%. The burndown reads "done" from the resolution date, so those sprints look unfinished and 76% of them are graded Poor. This affects the target and the R1-R11 features of that project, so the original results lean on a data error.

I reran everything with that project left out (`advai/run_without_confluence_cloud.py`). Models, splits, seed and bootstrap are unchanged. The grade's cut points are refitted on the remaining training sprints ("refit grade"), and as a check I also kept the original labels and only dropped the rows ("same grade"). The 7-project refit-grade run is now the main result, and the original 8-project run stays in the repository and the README for comparison. I made this change before writing up and after seeing the first results, and the README says so.

## Check added after the Software Engineering audit (8 Nov 2026)

The audit of my Software Engineering paper showed that ranking scores pooled over projects can mostly reflect which project a sprint belongs to. I added `advai/audit_checks.py`, which rescores the main comparison inside each project and adds two no-learning rules ("issues still open" and "nothing finished yet"). Models, splits, grade and seed are unchanged, and the pooled PR-AUCs reproduce exactly. Within projects, on the time split, my model is not clearly better than "% done" or the paper's method. Across projects it keeps a small gain. The README now reports both. This analysis was added after seeing the results.

## Limit noted after the journal work (14 Nov 2026)

While adding a second data source to my journal paper I found that public Jira hides private and deleted issues. In the 7 projects used here a median of 22% of issue numbers since the first sprint issue are missing (0.4% to 41%). Hidden sprint issues are missing from the burndowns, so the grade and "% done" may be off. Nothing was rerun, because the missing issues cannot be recovered. The journal also found that a team's past record does not help rank its own later sprints, which fits the within-project result above.

## Limit noted after the journal work (29 Nov 2026)

Jira keeps only the last date an issue was resolved. Replaying every resolution event in the TAWOS database for my journal paper, 3.7% of committed issues in the 7 projects used here were resolved by the planned end but carry a later final date (0.1% in LSST to 16% in Apache Mesos). The burndowns count them as done only from that later date. Nothing was rerun here.
