import unittest
from copy import deepcopy
import numpy as np
import pandas as pd
from scripts.candidate_risk import forecasts, evaluate, ledger_metrics, VERSION, NAMES
from scripts.contract_research import run
from scripts.quality_series import event_label, checked_series, filter_finalized, stitch_contracts, audit_ledger


class QualityTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.date_range('2026-12-10', periods=6, freq='B')

    def test_exact_five_session_threshold_is_inclusive(self):
        self.assertEqual(event_label(100, [101,99,98,100,101], .02),1)
        self.assertEqual(event_label(100, [101,99,98.0001,100,101], .02),0)
        self.assertEqual(event_label(100, [100,100,100,100,97], .03),1)
        with self.assertRaises(ValueError):
            event_label(100, [99]*4, .02)

    def test_roll_gap_does_not_create_return_or_event(self):
        a,b = pd.Series([100.]*6,index=self.days),pd.Series([90.]*6,index=self.days)
        chain,rolls=stitch_contracts({'a':a,'b':b},[(self.days[0],'a'),(self.days[2],'b')],self.days)
        np.testing.assert_allclose(chain,100)
        self.assertEqual(event_label(chain.iloc[0],chain.iloc[1:],.02),0)
        self.assertAlmostEqual(rolls[0]['prior_close_spread_pct'],-10)

    def test_actual_return_on_roll_day_preserved(self):
        a=pd.Series([100.]*6,index=self.days)
        b=pd.Series([110.,110.,105.6,105.6,105.6,105.6],index=self.days)
        chain,_=stitch_contracts({'a':a,'b':b},[(self.days[0],'a'),(self.days[2],'b')],self.days)
        self.assertAlmostEqual(chain.iloc[2],96)
        self.assertEqual(event_label(chain.iloc[0],chain.iloc[1:],.02),1)

    def test_missing_overlap_or_session_fails(self):
        a=pd.Series([100.]*6,index=self.days)
        b=pd.Series([90.]*6,index=self.days).drop(self.days[1])
        with self.assertRaises(ValueError):
            stitch_contracts({'a':a,'b':b},[(self.days[0],'a'),(self.days[2],'b')],self.days)
        with self.assertRaises(ValueError):
            checked_series(a.drop(self.days[2]),self.days)
        with self.assertRaises(ValueError):
            checked_series(pd.concat([a,a.iloc[-1:]]))

    def test_unfinalized_bar_and_holiday_cutoff(self):
        p=pd.Series([100.]*6,index=self.days)
        ends={d: d.tz_localize('UTC')+pd.Timedelta(hours=22 if i!=3 else 18) for i,d in enumerate(self.days)}
        self.assertEqual(len(filter_finalized(p,ends,ends[self.days[-1]]-pd.Timedelta(seconds=1))),5)
        self.assertEqual(len(filter_finalized(p,ends,ends[self.days[3]])),4)
        with self.assertRaises(ValueError):
            filter_finalized(p.drop(self.days[2]),ends,ends[self.days[-1]])
        with self.assertRaises(ValueError):
            filter_finalized(p.iloc[:-1],ends,ends[self.days[-1]])

    def test_contract_manifest_is_fail_closed_and_research_only(self):
        dates=[str(d.date()) for d in self.days]
        closes=[{"date":d,"close":100.} for d in dates]
        m={"contracts":{"first":closes},"schedule":[{"effective_date":dates[0],"contract":"first"}]}
        manifest={"source":"synthetic test","calendar_source":"synthetic test",
            "roll_schedule_source":"synthetic test","as_of":dates[-1]+"T23:00:00Z",
            "sessions":[{"date":d,"final_available_at":d+"T22:00:00Z"} for d in dates],
            "markets":{"ES":m,"NQ":m}}
        out=run(manifest)
        self.assertEqual(out["markets"]["ES"]["sessions"],6)
        self.assertFalse(out["signal_eligible"])
        self.assertFalse(out["data_certified"])
        broken=deepcopy(manifest)
        broken["markets"]["ES"]["contracts"]["first"].pop(2)
        with self.assertRaises(ValueError):
            run(broken)

    def test_ledger_audit_preserves_original_and_distinguishes_revision(self):
        h=[{'date':str(d.date()),'close':v} for d,v in zip(self.days,[100,100,100,100,100,98.5])]
        snap={'markets':{'ES':{'history':h}}}
        ledger={'forecasts':[{'market':'ES','forecast_date':h[0]['date'],'reference_close':101,
                            'threshold_pct':2,'outcome':1,'outcome_matured_on':h[-1]['date']}]}
        original=deepcopy(ledger)
        a=audit_ledger(snap,ledger)[0]
        self.assertTrue(a['reference_changed'])
        self.assertEqual(a['outcome_frozen_reference'],1)
        self.assertEqual(a['outcome_latest_reference'],0)
        self.assertEqual(ledger,original)


class CandidateTests(unittest.TestCase):
    def synthetic(self,n=800):
        r=np.random.default_rng(42).normal(.0002,.011,n)
        return pd.Series(100*np.exp(np.cumsum(r)),index=pd.date_range('2022-01-03',periods=n,freq='B'))

    def test_prefix_and_future_shock_do_not_change_any_forecast(self):
        p=self.synthetic()
        t=650
        earlier=forecasts(p.iloc[:t+1],'ES')[-1]
        altered=p.copy()
        altered.iloc[t+1:]*=.6
        for data in (p,altered):
            at=next(x for x in forecasts(data,'ES') if x['index']==t)
            for name in NAMES:
                self.assertEqual(earlier[name],at[name])
            self.assertEqual(earlier['calibration_samples'],at['calibration_samples'])
        self.assertIsNone(earlier['outcome'])

    def test_append_future_changes_label_not_prediction(self):
        p=self.synthetic(760)
        t=700
        later=p.copy()
        later.iloc[t+1:t+6]=p.iloc[t]*.8
        a=next(x for x in forecasts(p,'NQ') if x['index']==t)
        b=next(x for x in forecasts(later,'NQ') if x['index']==t)
        self.assertEqual(b['outcome'],1)
        for k in NAMES:
            self.assertEqual(a[k],b[k])

    def test_current_research_only_and_comparable_metrics(self):
        r=evaluate(self.synthetic(),'ES')
        self.assertEqual(r['version'],VERSION)
        self.assertFalse(r['signal_eligible'])
        self.assertTrue(r['research_only'])
        self.assertIsNone(r['current']['outcome'])
        scores=r['all_daily']
        self.assertGreater(scores['n'],300)
        self.assertEqual(scores['models']['baseline']['brier_skill'],0.)
        for k in NAMES:
            self.assertLessEqual(scores['models'][k]['brier'],1)
            self.assertGreaterEqual(scores['models'][k]['log_loss'],0)
            lo,hi=scores['models'][k]['brier_gain_ci95']
            self.assertLessEqual(lo,hi)

    def test_known_prospective_scores(self):
        a={'market':'ES','outcome':1,'calibrated_probability':.2,'baseline_probability':.3}
        b={'market':'NQ','outcome':0,'calibrated_probability':.2,'baseline_probability':.3}
        v=ledger_metrics({'forecasts':[a,b,{'market':'ES','outcome':None}]})
        x=v['recorded_outcomes_not_independently_certified']
        self.assertEqual(x['n'],2)
        self.assertAlmostEqual(x['model']['brier'],.34)
        self.assertAlmostEqual(x['baseline']['brier'],.29)
        self.assertAlmostEqual(x['model']['log_loss'],-np.log(.2*.8)/2)


if __name__=='__main__':
    unittest.main()
