"""Research-only, point-in-time contract stitching; no data download or production writes."""
import math
import pandas as pd
import numpy as np


def event_label(anchor, future, threshold):
    """Inclusive downside threshold, exactly five subsequent completed sessions."""
    if len(future) != 5 or not (0 < threshold < 1):
        raise ValueError("Expected five future closes and a fractional threshold")
    a = float(anchor)
    f = np.asarray(future, dtype=float)
    if not math.isfinite(a) or a <= 0 or not np.isfinite(f).all() or (f <= 0).any():
        raise ValueError("Invalid close")
    boundary = a * (1 - threshold)
    minimum = float(min(f))
    return int(minimum <= boundary or math.isclose(minimum, boundary, rel_tol=1e-12))


def checked_series(series, sessions=None):
    """A session calendar must be supplied independently for gap certification."""
    p = pd.Series(series, dtype=float).copy()
    p.index = pd.DatetimeIndex(p.index)
    if (p.index.hasnans or p.index.tz is not None or not p.index.equals(p.index.normalize())
            or p.index.has_duplicates or not p.index.is_monotonic_increasing):
        raise ValueError("Expected unique ordered session dates, not timestamps")
    if len(p) == 0 or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Missing or invalid close")
    if sessions is not None:
        expected = pd.DatetimeIndex(sessions)
        if not p.index.equals(expected):
            raise ValueError("Missing, additional or unordered exchange session")
    return p


def stitch_contracts(contracts, schedule, sessions):
    """Forward-chain same-contract simple returns using a predeclared roll schedule.

    contracts: mapping contract ID -> daily close series
    schedule: sorted (effective session, ID), effective from that session's return
    sessions: independently supplied ordered trading dates, all finalized
    No retrospective price rebasing, interpolation or cross-contract price ratios.
    Both old and new contract prices on the previous session are needed to audit
    a roll, including the spread. Missing inputs hard-fail.
    """
    s = pd.DatetimeIndex(sessions)
    if (len(s) < 2 or s.hasnans or s.tz is not None or not s.equals(s.normalize())
            or s.has_duplicates or not s.is_monotonic_increasing):
        raise ValueError("Invalid exchange session calendar")
    schedule = [(pd.Timestamp(d), k) for d, k in schedule]
    if not schedule or schedule != sorted(schedule) or len({d for d, _ in schedule}) != len(schedule):
        raise ValueError("Invalid roll schedule")
    if schedule[0][0] > s[0] or any(d not in s for d,_ in schedule if s[0]<d<=s[-1]):
        raise ValueError("No initial contract")
    parsed = {k: checked_series(v) for k, v in contracts.items()}
    active = [next(k for d,k in reversed(schedule) if d <= day) for day in s]
    if any(k not in parsed for k in active):
        raise ValueError("Missing contract")
    def close(k, day):
        try:
            return float(parsed[k].loc[day])
        except KeyError as e:
            raise ValueError(f"Missing close for {k} on {day.date()}") from e
    close(active[0], s[0])
    chain = [100.0]
    rolls = []
    for i in range(1, len(s)):
        k, old = active[i], active[i-1]
        prev, today = s[i-1], s[i]
        start, end = close(k, prev), close(k, today)
        if k != old:
            old_close = close(old, prev)
            rolls.append({"date": str(today.date()), "old": old, "new": k,
                          "prior_close_spread_pct": 100*(start/old_close-1)})
        chain.append(chain[-1] * end/start)
    return pd.Series(chain, index=s, name="roll_neutral_index"), rolls


def filter_finalized(series, session_cutoffs, as_of):
    """Use authoritative per-session UTC availability cutoffs, including holidays.

    Never infer finality from a date label or local wall-clock heuristic. A cutoff
    means the selected source's final close is available, not merely that the
    exchange closed. Reject unknown session dates and nonmonotone availability.
    """
    p = checked_series(series)
    cutoffs = pd.Series(session_cutoffs)
    cutoffs.index = pd.DatetimeIndex(cutoffs.index)
    if (cutoffs.index.hasnans or cutoffs.index.tz is not None or not cutoffs.index.equals(cutoffs.index.normalize())
            or cutoffs.index.has_duplicates or not cutoffs.index.is_monotonic_increasing):
        raise ValueError("Invalid cutoff calendar")
    if not all(cutoffs.get(day) is not None for day in p.index):
        raise ValueError("Missing session cutoff")
    ts = pd.Timestamp(as_of)
    if ts.tzinfo is None:
        raise ValueError("as_of must be timezone aware")
    ends = [pd.Timestamp(cutoffs[day]) for day in p.index]
    if any(t.tzinfo is None or pd.isna(t) for t in ends) or not pd.DatetimeIndex(ends).is_monotonic_increasing:
        raise ValueError("Invalid session cutoff")
    eligible = [end <= ts for end in ends]
    result = p.loc[eligible]
    if result.empty:
        raise ValueError("No completed session")
    expected = cutoffs.loc[(cutoffs.index >= p.index[0])].index[
        [pd.Timestamp(t) <= ts for t in cutoffs.loc[cutoffs.index >= p.index[0]]]]
    return checked_series(result, expected)


def audit_ledger(snapshot, ledger, tick=.25):
    """Read-only audit; a changed anchor is not retroactively overwritten.

    Recomputed outcomes using latest history are sensitivity checks, not a
    replacement for frozen outcomes. Unknown roll/finality remain unverified.
    """
    result = []
    seen = set()
    for r in ledger["forecasts"]:
        key = (r["market"], r["forecast_date"])
        if key in seen:
            raise ValueError("Duplicate forecast")
        seen.add(key)
        market = snapshot["markets"][r["market"]]
        h = pd.Series([x["close"] for x in market["history"]],
                      index=[x["date"] for x in market["history"]])
        h = checked_series(h)
        day = pd.Timestamp(r["forecast_date"])
        ref = float(r["reference_close"])
        if not math.isfinite(ref) or ref <= 0:
            raise ValueError("Invalid frozen reference")
        latest = float(h.loc[day]) if day in h.index else None
        row = dict(market=key[0], forecast_date=key[1], recorded_outcome=r["outcome"],
                   reference_difference_pct=None if latest is None else 100*(latest/ref-1),
                   reference_changed=None if latest is None else abs(latest-ref)>=tick/2,
                   outcome_latest_reference=None, outcome_frozen_reference=None,
                   matured_date_matches=None)
        if latest is not None:
            i = h.index.get_loc(day)
            if i+5 < len(h):
                f = h.iloc[i+1:i+6]
                threshold = float(r["threshold_pct"])/100
                row["outcome_latest_reference"] = event_label(latest, f, threshold)
                row["outcome_frozen_reference"] = event_label(ref, f, threshold)
                row["matured_date_matches"] = str(h.index[i+5].date()) == r["outcome_matured_on"]
        result.append(row)
    return result
