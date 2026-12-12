# Agent eval results

Manual model-behavior evals for `POST /v1/agent/message` (see `README.md`). Each run block is
appended by `--write-results`; add short hand-written notes under a block when something is worth
remembering (prompt change, model swap, suspected scenario bug).

Pass = every deterministic check of every checked turn passed in that run. `N/N` = runs passed.

No baseline is checked in: results depend on the model and the prompt at the time of the run, and
this repository ships neither a pinned model snapshot nor a recorded transcript. Run it yourself
with your own key — `results.md` starts empty on purpose.

---

<!--
Example block produced by `--write-results`:

## Run — YYYY-MM-DD

**Model:** `...`
**Runs per scenario:** 3
**Scope:** all scenarios
**Judge:** off
**Usage:** 165 calls, 600000 in / 12000 out tokens
**Summary:** 44/45 scenarios fully passing; 134/135 runs passed

| Scenario | Pass | Failure (first run that failed) |
|---|---|---|
| add-explicit-folder | 3/3 |  |

Notes:
- ...
-->
