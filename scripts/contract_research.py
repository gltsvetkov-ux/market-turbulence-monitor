"""Offline evaluation of contract-level histories supplied by the researcher.

The manifest must include a source description, an independently sourced session
calendar with final-availability cutoffs (UTC ISO timestamps), an explicit
as-of time, and per-market dated closes per contract and predeclared roll rules.
Date normalization from vendor timestamps must happen outside this tool using
the exchange trade-date convention. No guessing at vendor date labels.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
try:
    from .candidate_risk import evaluate
    from .quality_series import checked_series, stitch_contracts, filter_finalized
except ImportError:
    from candidate_risk import evaluate
    from quality_series import checked_series, stitch_contracts, filter_finalized


def run(manifest):
    for k in ("source", "calendar_source", "roll_schedule_source"):
        if not isinstance(manifest.get(k),str) or not manifest[k].strip():
            raise ValueError(f"Missing provenance: {k}")
    # Preserve list order and reject duplicate dates instead of dictionary collapse.
    calendar=manifest["sessions"]
    dates=[d["date"] for d in calendar]
    cutoffs=pd.Series([d["final_available_at"] for d in calendar],index=pd.DatetimeIndex(dates))
    marker=pd.Series(1.,index=pd.DatetimeIndex(dates))
    final=filter_finalized(marker,cutoffs,manifest["as_of"]).index
    output={"source":manifest["source"],"calendar_source":manifest["calendar_source"],
            "roll_schedule_source":manifest["roll_schedule_source"],"as_of":manifest["as_of"],
            "research_only":True,"signal_eligible":False,"data_certified":False,
            "note":"Structural quality gates passed; provenance, settlement and availability assertions need independent verification.",
            "markets":{}}
    for market in ("ES","NQ"):
        m=manifest["markets"][market]
        contracts={}
        for k,records in m["contracts"].items():
            contracts[k]=checked_series(pd.Series([r["close"] for r in records],index=[r["date"] for r in records]))
        schedule=[(r["effective_date"],r["contract"]) for r in m["schedule"]]
        chain,rolls=stitch_contracts(contracts,schedule,final)
        output["markets"][market]={"rolls":rolls,"sessions":len(chain),
            "first":str(chain.index[0].date()),"last":str(chain.index[-1].date()),
            "evaluation":evaluate(chain,market)}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    args=parser.parse_args()
    print(json.dumps(run(json.loads(Path(args.manifest).read_text())),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
