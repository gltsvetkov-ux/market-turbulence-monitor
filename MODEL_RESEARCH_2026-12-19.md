# MTM v2 research candidate — 2026-12-19

**Draft only.** No production deployment, forecast-ledger rewriting, order execution,
PAPER signal activation, Credit Pulse modification, schedule change or model-version
replacement. signal_eligible is always false. The published legacy model remains
unchanged (the only legacy code diff is a lazy import for offline tests).

## Reproducible data and actual execution

- GitHub base commit bdf61494b813f5a302b612c29c2bd88e3d3b6bc6.
- Snapshot timestamp 2026-12-18T22:52:07.290506+00:00; 1,258 daily observations
  for each market, 2021-12-20–2026-12-18. Yahoo continuous proxies, not certified.
- Run locally with Python, numpy and pandas (no network needed):
  python -m unittest discover -s tests -v (26 tests passed, including 11 new);
  python scripts/candidate_risk.py > research_results.json;
  python -m py_compile scripts/*.py tests/*.py (passed).
- Contract history tool: python scripts/contract_research.py path/to/manifest.json.
  See module docstring and regression test for expected structure. It rejects
  missing sessions/contract overlap and excludes sessions without elapsed final
  availability cutoffs. The calendar/schedule/availability assertions must be
  independently verified; structural checks are NOT a source certification.
- IBKR historic daily Last (not official settlements), 600s delayed, Dec 2026 and
  Mar 2027 CME contracts, 64 bars for each of the four contracts between
  2026-09-21 and 2026-12-18 after trading-date normalization.
  IBKR timestamps denote session starts; the Nov 25 23:00 UTC session was
  mapped to Nov 27 (CME holiday settlement date and prices match the proxy).
  This mapping is a documented sensitivity assumption, not a universal rule.
  Contract data is not redistributed in this repository. Requests for older
  two-year contract histories returned INVALID_ARGUMENT; several shorter
  histories succeeded, but did not cover a full verified five-year chain.
- CME customary Dec equity roll date: Dec 14 (not Dec 18).
  Source: https://www.cmegroup.com/trading/equity-index/rolldates.html
  Holiday source: https://www.cmegroup.com/tools-information/holiday-calendar/files/2026/thanksgiving-holiday-settlement-times-2026.pdf

## Prospective archive, v1, from launch

14 frozen forecasts, 12 matured, 9 events, two pending. These are stored outcomes;
no retroactive probability/outcome changes. Recomputed metrics (lower is better):

| Market | n/events | v1 Brier | baseline Brier | v1 log loss | baseline log loss |
|---|---:|---:|---:|---:|---:|
| ES | 6/5 | .58552 | .53669 | 1.54156 | 1.36813 |
| NQ | 6/4 | .47396 | .44846 | 1.26178 | 1.17428 |
| Combined | 12/9 | .52974 | .49257 | 1.40167 | 1.27120 |

Combined Brier skill -7.55%; market outcomes co-move, so don't treat the 12
records as independent. All 14 frozen reference closes differ from the
latest same-date history by more than tick tolerance; this can arise from
unfinished snapshots, vendor revisions or different contracts. Do not infer the
cause from the discrepancy alone. The 12 existing outcomes also match a
read-only recomputation using latest close anchors and the IBKR same-contract
return chain. That confirms event-label sensitivity for this sample, not v1
point-in-time inputs. Two pending rows must not be graded early.

## Candidate and comparable historical metrics

Fixed research rule: scale each mature historical five-close minimum log return
by current trailing 20-session volatility / its own anchor volatility; weight
each historical observation by exponential recency (252-session half life);
average the resulting tail probability 1:1 with a smoothed recency-weighted
unconditional event frequency. No additional feature tuning or external macro
factors. All parameters defined before computing results in this run; historical
data previously examined, so results are exploratory. Use only labels ending
strictly before the forecast date. Compare all methods on identical rows.
Daily windows overlap; paired moving-block bootstrap length 20 sessions, 2,000
draws; intervals are approximate (remaining serial dependence and selection
bias possible). Also report original v1 nonoverlapping comparable sample,
last chronological 20% (not pristine), regime-specific descriptive loss, reliability
bins, and warning diagnostics at 35% (illustrative, not a trading threshold).

| Market / sample | n | Baseline Brier / LL | v1 calibrated Brier / LL | v2 Brier / LL |
|---|---:|---|---|---|
| ES daily | 1048 | .15753 / .49671 | .15930 / .51179 | .15276 / .48573 |
| NQ daily | 1042 | .14665 / .47189 | .14836 / .48854 | .13857 / .44935 |
| ES nonoverlap comparable | 169 | .15779 / .49747 | .16126 / .52174 | .15280 / .48739 |
| NQ nonoverlap comparable | 168 | .14548 / .46811 | .14924 / .49293 | .13956 / .45023 |
| ES last 20% daily | 210 | .16360 / .50927 | .16931 / .53298 | .15762 / .49398 |
| NQ last 20% daily | 209 | .17608 / .53864 | .18403 / .57501 | .17049 / .52340 |

Daily v2 skill +3.03% ES / +5.51% NQ vs baseline; +4.11% / +6.60% vs
v1 calibrated Brier. Daily 95% Brier gain intervals:
ES [-.00189, .00988]; NQ [.00171, .01418]. On nonoverlapping comparable
samples and the last 20%, both intervals cross zero. The weaker recency-only
candidate and uncalibrated legacy are also included in the script. Existing
additive calibration is worse than raw and baseline on common samples.
Regime caveat: NQ elevated regime (131 daily windows) v2 Brier .17066 vs
baseline .16750. At 35%, v2 reduces false alerts (ES 55, NQ 37 vs 65/58 v1)
but misses 172/161 of 191/169 events. This is not a validated alert policy.

## Roll sensitivity study (actually executed)

Using IBKR contract-specific closes on the most recent 64 sessions and the
CME December 14 roll, forward-chain same-contract returns instead of dividing
prices from different expirations. At the roll, prior-day spread was +0.902%
ES / +1.050% NQ. On Dec 18, proxy return +2.456% ES / +2.703% NQ vs
+1.532% / +1.627% on the chain. Thus a material spread is baked into the
proxy move. Compared with proxy alone, hybrid historical evaluation (only
the last 63 returns replaced; older data remain unverified) reproduced the
reported Brier/log loss to five decimals. After this sensitivity adjustment,
v2 experimental probabilities were 31.92% ES / 31.80% NQ vs v1 20.08% /
18.85%. Neither is a validated trade signal. The final session price is not
an official exchange settlement; full-history roll quality and time availability
are still unresolved.

## Priority / acceptance / invalidation

1. **P0 data and grading.** Confirm exchange calendar, per-contract finalized
   session close/settlement timestamp, CME trade-date mapping, frozen anchor
   and roll overlap for every eligible session; compare a second independent
   contract-level source. No missing or duplicate dates; unexplained
   discrepancy of a tick or more must quarantine that window. Use an
   explicitly versioned ledger on the quality-approved chain; never rewrite v1.
   Exact inclusive event boundary, wait five subsequent finalized sessions,
   quarantine revisions. False alarms from roll gaps are the principal benefit.
2. **P1 candidate:** freeze version and parameters before prospective scoring.
   Use at least 100 nonoverlapping completed forecasts per market, multiple
   regimes, paired calendar-block intervals, both Brier and log loss below
   causal unconditional baseline and lower 95% Brier-gain bound > 0 for each
   market, with acceptable calibration and reasonable regime consistency.
   This minimum is a proposed review floor, not a statistically justified
   guarantee. Score a pristine sample; avoid repeated testing until the planned
   checkpoint. An interval crossing zero, degraded log loss or persistent
   regime underperformance prevents promotion. Monitor drift in event rate,
   predicted rate, reliability and input distributions. Do not substitute
   lower aggregate error for a tradable strategy.
3. **P2 external factors:** evaluate Cboe VIX term structure, MOVE and breadth
   only if timestamps/availability, vintage/revisions and licensing are verified.
   Compare each incremental factor on identical untouched windows; reject if
   gain vanishes or risk of leakage is unresolved.
4. **No production eligibility:** even after probability validation, separate
   execution, costs, risk and PAPER protocol are necessary before considering
   trading. Legacy/v2 probabilities are not trade recommendations.

The draft preserves old files and versioned forecasts; it is a candidate research
implementation and quality gate, not a deployed fix for the existing refresh job.
