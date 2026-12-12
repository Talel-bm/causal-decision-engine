# PROGRESS (handoff)

<!-- /handoff OVERWRITES this file at the end of every session (max 30 lines). It is not a diary:
     history lives in git log and docs/MISTAKES.md. The SessionStart hook shows it to the next session. -->

Updated 2026-12-11. All tasks T-001..T-021 are [review]; nothing is [todo].
- AC-12 timing (measured 2026-12-11, i7-7500U, 2 cores): hillstrom-full 395 s + criteo-short 2,407 s = 46.7 min.
- Headline results committed: results/criteo-short/, results/hillstrom-full/ (D-010, D-011).
- Bugs fixed while producing them: D-012 (tie order), D-013 (OPE on training rows); see MISTAKES #3, #4.
- Pushed 2026-12-11: public repo github.com/Talel-bm/causal-decision-engine, branch main (= feat/t-021-readme
  with author emails rewritten to the GitHub noreply address). Local feat/* branches are not pushed.
- Waiting on the human: review of red zones T-007/T-008; "Consequences" of D-001..D-013; README prose;
  Hillstrom licence; whether Criteo's coarse propensities (few distinct e(x)) need a new engagement score.
- Not committed, safe to delete: results/*-rowid-tiebreak, *-ope-leak, *-killed*, criteo-slice, criteo-full, smoke-look.
