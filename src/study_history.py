"""Reanalyse archived results without changing any historical selection or gate."""
from study_common import *
import re

def run():
 out=ROOT/'historical';out.mkdir(parents=True,exist_ok=True);base=ART/'results/historical_reuse_bounded_stats'
 p=pd.read_csv(base/'paired.csv');p=p[(p.split=='test')&(p.family=='p0.05')&(p.baseline=='nonreuse')].copy()
 p['saving']=1-p.c_total/p.base_cost;p.to_csv(out/'cases.csv',index=False)
 c=p.groupby(['dataset','H'])[['c_total','base_cost','mase','base_mase','iscore','base_iscore','coverage']].mean().reset_index();c['saving']=1-c.c_total/c.base_cost;c['contribution']=(c.base_cost-c.c_total)/(c.base_cost-c.c_total).sum()
 c['leave_out_saving']=[1-(c.c_total.sum()-x.c_total)/(c.base_cost.sum()-x.base_cost) for x in c.itertuples()];c.to_csv(out/'robustness.csv',index=False)
 feasible=p[p.validation_feasible&p.baseline_validation_feasible]
 summary=dict(pooled=1-p.c_total.sum()/p.base_cost.sum(),both_feasible_cases=len(feasible),both_feasible_saving=1-feasible.c_total.sum()/feasible.base_cost.sum(),median_cell_saving=float(c.saving.median()),geometric_mean_ratio=float(np.exp(np.log(c.c_total/c.base_cost).mean())),infeasible_comparators=int((~p.baseline_validation_feasible).sum()),dominant_cell=c.loc[c.contribution.idxmax(),['dataset','H','contribution','leave_out_saving']].to_dict())
 # Rebuild the exact reported mean-stream / median-round statistic in every resample.
 rng=np.random.default_rng(2026121301);nb=5000;draws=np.zeros((nb,8,2));unc=[]
 for ci,(ds,H) in enumerate([(d,h) for d in DS for h in [24,96]]):
  units=[]
  for seed in SEEDS:
   st=f'{stem(ds,H,seed)}_wall';ep=ART/'results/historical_reuse_bounded_eval'/f'{st}.json';j=json.loads(ep.read_text());raw=pd.read_csv(ep.with_suffix('.csv'))
   z=raw[raw.method.isin(['p0.05',j['nonreuse_choice']])].pivot(index=['stream','rep'],columns='method',values='us_per_origin')
   units.append(np.stack([z.loc[k][['p0.05',j['nonreuse_choice']]].to_numpy() for k in sorted(raw.stream.unique())]))
  # Coordinate stream and round draws across seeds to retain shared workload/round dependence.
  ns=units[0].shape[0];nr=units[0].shape[1];seedidx=rng.integers(0,3,(nb,3));streamidx=rng.integers(0,ns,(nb,ns));roundidx=rng.integers(0,nr,(nb,ns,nr))
  for b in range(nb):
   costs=[]
   for ss in seedidx[b]:
    costs.append(np.median(units[ss][streamidx[b,:,None],roundidx[b]],axis=1).mean(axis=0))
   draws[b,ci]=np.mean(costs,axis=0)
  v=1-draws[:,ci,0]/draws[:,ci,1];cell=c[(c.dataset==ds)&(c.H==H)].iloc[0]
  unc.append(dict(dataset=ds,H=H,saving=float(cell.saving),lo=float(np.quantile(v,.025)),hi=float(np.quantile(v,.975)),probability_over_15=float((v>=.15).mean()),cost_verdict_flip_fraction=float(((v>=.15)!=(cell.saving>=.15)).mean())))
 v=1-draws[:,:,0].sum(1)/draws[:,:,1].sum(1);summary['paired_hierarchical_cost_interval']=np.quantile(v,[.025,.975]).tolist();summary['bootstrap_scope']='5000 paired seed/stream/round resamples, fixed cells; archived cost has no within-loop time blocks; three seed levels limit inference.'
 pd.DataFrame(unc).to_csv(out/'cost_uncertainty.csv',index=False);np.savez_compressed(out/'cost_draws.npz',costs=draws)
 # Expose method-only eligibility and preserve the primary rule.
 cells=pd.read_csv(base/'cells.csv');x=cells[(cells.split=='test')&(cells.family=='p0.05')&(cells.baseline=='nonreuse')].copy()
 summary['method_only_pass']=int((x.raw_four_conditions&x.validation_feasible).sum());summary['both_eligible_pass']=int(x.pass_all.sum());summary['raw_pass']=int(x.raw_four_conditions.sum())
 dump(out/'summary.json',summary)
 # One row per family candidate, including actual offline wall time.
 rows=[]
 for ds in DS:
  for H in [24,96]:
   for seed in SEEDS:
    path=ART/'results/historical_reuse_bounded'/f'{stem(ds,H,seed)}_wall_selection.json';d=json.loads(path.read_text())
    for n,case in d['cases'].items():rows.append(dict(dataset=ds,H=H,seed=seed,candidate=n,kind=case['kind'],audit_rate=case.get('policy',{}).get('p',0),calibration_options=len(d['calibration_options'][n]),seconds_case=d['seconds']))
 pd.DataFrame(rows).to_csv(out/'search_opportunities.csv',index=False)
if __name__=='__main__':run()
