"""Twenty fixed equal-count candidate subsets; no favorable subset selection."""
from study_common import *
from study_core import execute_group
from study_data import streams
import copy,argparse

def select():
 rows=[];chosen={}
 for ds in DS:
  for H in [24,96]:
   for seed in SEEDS:
    st=stem(ds,H,seed);d=json.loads((ART/'results/historical_reuse_bounded'/f'{st}_wall_selection.json').read_text());md=json.loads((ART/'results/historical_reuse_bounded_controls'/f'{st}_wall_selection.json').read_text())
    pools={'static':[n for n in md['cases'] if n.startswith('matched_')],'periodic':[n for n,c in d['cases'].items() if c['kind'] in ['periodic','age_periodic']],'p0':[n for n,c in d['cases'].items() if c['kind'] in ['adaptive','bounded'] and c['policy']['p']==0],'p0.05':[n for n,c in d['cases'].items() if c['kind'] in ['adaptive','bounded'] and c['policy']['p']==.05]}
    chosen[st]={};rng=np.random.default_rng([2026121302,DS.index(ds),H,seed])
    for rep in range(20):
     chosen[st][str(rep)]={}
     for family,pool in pools.items():
      candidates=sorted(rng.choice(pool,5,replace=False));metrics=md['metrics'] if family=='static' else d['metrics'];good=[n for n in candidates if metrics[n]['feasible']]
      name=min(good,key=lambda n:(metrics[n]['c_total'],metrics[n]['mase'],n)) if good else min(candidates,key=lambda n:(metrics[n]['violation'],metrics[n]['c_total'],n))
      case=(md['cases'] if family=='static' else d['cases'])[name];chosen[st][str(rep)][family]=dict(name=name,case=case,feasible=bool(good))
      rows.append(dict(dataset=ds,H=H,seed=seed,subset=rep,family=family,candidates=5,calibration_options=9,selected=name,feasible=bool(good),development_cost=metrics[name]['c_total'],development_mase=metrics[name]['mase']))
 dump(ROOT/'development/fairness.json',chosen);pd.DataFrame(rows).to_csv(ROOT/'historical/fairness_development.csv',index=False)
def evaluate():
 from study_evaluate import verify_freeze
 verify_freeze();choices=json.loads((ROOT/'development/fairness.json').read_text());out=ROOT/'fairness';out.mkdir(exist_ok=True)
 for ds in DS:
  for H in [24,96]:
   for seed in SEEDS:
    st=stem(ds,H,seed);p=out/f'{st}.csv'
    if p.exists():continue
    c=FrozenCase(ds,H,seed);Ss=streams(ds,H,'transfer',1024);N=min(s.n for s in Ss);Ss=[sliced(s,0,N) for s in Ss];rows=[];cache={}
    for rep,methods in choices[st].items():
     for family,m in methods.items():
      name=m['name']
      if name not in cache:
       c.cases[name]=m['case']
       with torch.inference_mode():o=execute_group(c,Ss,name)
       cache[name]=dict(quality=[scores(S,o['pred'][k],o['half'][k])[0] for k,S in enumerate(Ss)],queries=o['control'].queries,us_per_origin=o['elapsed_ns']/1000/(N*len(Ss)))
      z=cache[name]
      for k,metrics in enumerate(z['quality']):rows.append(dict(dataset=ds,H=H,seed=seed,subset=int(rep),family=family,selected=name,feasible=m['feasible'],stream=k,n=N,queries=int(z['queries'][k]),**metrics,us_per_origin=z['us_per_origin']))
    pd.DataFrame(rows).to_csv(p,index=False);print('FAIRNESS',st,len(cache),'distinct policies',flush=True)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','evaluate']);a=p.parse_args();torch.set_num_threads(1);select() if a.stage=='select' else evaluate()
