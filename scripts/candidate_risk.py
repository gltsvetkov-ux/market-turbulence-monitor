"""MTM v2 research candidate; independent offline walk-forward. Never emits trades."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
try:
    from .quality_series import checked_series, event_label, audit_ledger
except ImportError:
    from quality_series import checked_series, event_label, audit_ledger

VERSION = "mtm-research-v2-2026-12-19"
HORIZON = 5
NAMES = ("baseline", "legacy_raw", "legacy_calibrated", "recent_base", "scaled_vol")
THRESHOLDS = {"ES": .02, "NQ": .03}


def forecasts(series, market):
    """Daily, expanding origin. Each fitted observation ends strictly before t.

    Legacy reproduces v1's regime/anchor rule for a fixed input window.
    Candidate: conditional empirical downside distribution scaled by 20-session
    realized volatility, weighted by age (half-life 252 sessions) and shrunk 1:1
    toward a recent empirical base rate. No tuned parameters or labels from t+.
    """
    p = checked_series(series)
    values = p.to_numpy()
    threshold = THRESHOLDS[market]
    logret = pd.Series(np.diff(np.log(values), prepend=np.nan))
    vol = logret.rolling(20).std().to_numpy()
    bucket = np.full(len(p), -1)
    loss = np.full(len(p), np.nan)
    y = np.full(len(p), np.nan)
    for t in range(80, len(p)):
        prior = vol[max(20,t-252):t]
        prior = prior[np.isfinite(prior)]
        if len(prior)<60 or not np.isfinite(vol[t]):
            continue
        pct = np.mean(prior <= vol[t])
        bucket[t] = 2 if pct>=.8 else 1 if pct>=.6 else 0
        if t+5 < len(p):
            f = values[t+1:t+6]
            loss[t] = np.log(min(f)/values[t])
            y[t] = event_label(values[t], f, threshold)
    records, old_cal = [], []
    for t in range(80,len(p)):
        if bucket[t] < 0:
            continue
        eligible = np.flatnonzero((np.arange(len(p)) + 5 < t) & np.isfinite(y))
        if len(eligible)<120:
            continue
        matches = eligible[bucket[eligible]==bucket[t]]
        if len(matches)<25:
            # Preserve exact common support for the legacy comparison.
            continue
        base = float(np.mean(y[eligible]))
        raw = float((sum(y[matches])+20*base)/(len(matches)+20))
        cal = [z for z in old_cal if z[0]+5<t]
        corrected = raw
        if len(cal)>=40:
            bias = np.mean([a-b for _,a,b in cal])
            corrected = float(np.clip(raw+np.clip(bias*len(cal)/(len(cal)+40),-.15,.15),.001,.999))
        weights = np.exp2(-(t-eligible)/252)
        recent = float((np.dot(weights,y[eligible])+1)/(weights.sum()+2))
        good = eligible[vol[eligible]>1e-12]
        if len(good)>=120 and vol[t]>1e-12:
            w = np.exp2(-(t-good)/252)
            scaled = loss[good] / vol[good] * vol[t]
            empirical = float((np.dot(w,scaled <= np.log1p(-threshold))+1)/(w.sum()+2))
            candidate = .5*empirical+.5*recent
        else:
            candidate = recent
        records.append(dict(date=str(p.index[t].date()), index=t, outcome=None if not np.isfinite(y[t]) else int(y[t]),
                            regime=int(bucket[t]), calibration_samples=len(cal),
                            baseline=base, legacy_raw=raw, legacy_calibrated=corrected,
                            recent_base=recent, scaled_vol=candidate))
        if t%5==0 and np.isfinite(y[t]):
            old_cal.append((t,y[t],raw))
    return records


def metrics(rows, *, block=20, seed=20261219, reps=2000, bootstrap=True):
    """Paired moving-block bootstrap on daily windows; overlap is not IID."""
    rows = [r for r in rows if r["outcome"] is not None]
    if not rows:
        return {"n":0}
    y = np.array([r["outcome"] for r in rows], dtype=float)
    base = np.array([r["baseline"] for r in rows])
    bl = (base-y)**2
    n=len(rows)
    block=min(block,n)
    rng=np.random.default_rng(seed)
    draws = rng.integers(0,n-block+1,size=(reps,math.ceil(n/block)))[:,:,None]+np.arange(block)
    draws=draws.reshape(reps,-1)[:,:n]
    output={"n":n,"events":int(y.sum()),"event_rate":float(y.mean()),"first":rows[0]["date"],"last":rows[-1]["date"],
            "block_length":block if bootstrap else None,"bootstrap_reps":reps if bootstrap else 0,"models":{}}
    def logs(prob):
        q=np.clip(prob,1e-6,1-1e-6)
        return -(y*np.log(q)+(1-y)*np.log1p(-q))
    base_ll=logs(base)
    for name in NAMES:
        p=np.array([r[name] for r in rows])
        b=(p-y)**2
        ll=logs(p)
        diff=bl-b
        ci=np.quantile(diff[draws].mean(axis=1),[.025,.975]).tolist() if bootstrap else None
        ll_ci=np.quantile((base_ll-ll)[draws].mean(axis=1),[.025,.975]).tolist() if bootstrap else None
        reliability=[]
        for low,high in zip([0,.1,.2,.3,.4,.5],[.1,.2,.3,.4,.5,1.000001]):
            sel=(p>=low)&(p<high)
            if np.any(sel):
                reliability.append({"lower":low,"upper":min(1,high),"n":int(sel.sum()),"mean_p":float(p[sel].mean()),"event_rate":float(y[sel].mean())})
        alert=p>=.35
        output["models"][name]={"brier":float(b.mean()),"log_loss":float(ll.mean()),
            "brier_skill":float(1-b.mean()/bl.mean()) if bl.mean()>0 else None,
            "brier_gain_ci95":ci,"log_loss_gain_ci95":ll_ci,
            "mean_probability":float(p.mean()),"reliability":reliability,"alerts_35pct":int(alert.sum()),
            "false_alerts_35pct":int((alert & (y==0)).sum()),
            "missed_events_35pct":int(((~alert) & (y==1)).sum())}
    return output


def evaluate(series, market):
    rows=forecasts(series,market)
    scored=[r for r in rows if r["outcome"] is not None]
    holdout=scored[int(len(scored)*.8):]
    comparable=[r for r in scored if r["calibration_samples"]>=40 and r["index"]%5==0]
    current=rows[-1] if rows and rows[-1]["date"]==str(series.index[-1].date()) else None
    return {"version":VERSION,"research_only":True,"signal_eligible":False,
            "all_daily":metrics(scored),"chronological_last_20pct_not_pristine":metrics(holdout),
            "legacy_nonoverlapping_comparable":metrics(comparable,block=4),
            "regimes":{str(k):metrics([r for r in scored if r["regime"]==k],bootstrap=False) for k in range(3)},
            "current":current}


def ledger_metrics(ledger):
    rows=[r for r in ledger["forecasts"] if r["outcome"] is not None]
    def group(rs):
        if not rs: return {"n":0}
        y=np.array([r["outcome"] for r in rs])
        out={"n":len(rs),"events":int(y.sum())}
        for name,key in [("model","calibrated_probability"),("baseline","baseline_probability")]:
            p=np.array([r[key] for r in rs])
            if not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.isin(y,[0,1]).all():
                raise ValueError("Invalid ledger scores")
            q=np.clip(p,1e-6,1-1e-6)
            out[name]={"brier":float(np.mean((p-y)**2)),"log_loss":float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))),
                       "mean_probability":float(p.mean())}
        return out
    return {"recorded_outcomes_not_independently_certified":group(rows),
            "by_market":{m:group([r for r in rows if r["market"]==m]) for m in THRESHOLDS}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot",default="data.json")
    parser.add_argument("--ledger",default="prospective_forecasts.json")
    args=parser.parse_args()
    snapshot=json.loads(Path(args.snapshot).read_text())
    ledger=json.loads(Path(args.ledger).read_text())
    result={"version":VERSION,"source":snapshot["source"],"generated_at":snapshot["generated_at"],
            "data_certified":False,"signal_eligible":False,
            "warning":"Archived proxy data; contract rolls and point-in-time availability unverified. Historical tests not pristine.",
            "prospective":ledger_metrics(ledger),"ledger_audit":audit_ledger(snapshot,ledger),"markets":{}}
    for market in THRESHOLDS:
        h=snapshot["markets"][market]["history"]
        p=checked_series(pd.Series([x["close"] for x in h],index=[x["date"] for x in h]))
        result["markets"][market]=evaluate(p,market)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
