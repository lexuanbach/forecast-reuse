"""Repeated actual-call costs on the protocol's 128-origin serving window.

Uses already sealed method/calibration choices. The amended static comparison
requires timing every static candidate, not just the original selected one. Window quality is
recorded alongside window costs; neither is substituted for full transfer quality.
"""
from study_common import *
from study_evaluate import restore,query_for,verify_freeze
from study_data import streams
from study_core import execute_group
import time,copy

def main():
 torch.set_num_threads(1);verify_freeze();out=ROOT/'new_timing';out.mkdir(exist_ok=True)
 for chronos in [False,True]:
  for ds in DS:
   for H in ([24] if chronos else [24,96]):
    for seed in SEEDS:
     tag=stem(ds,H,seed)+('_chronos' if chronos else '');p=out/(tag+'.json')
     if p.exists():continue
     c,d=restore(ds,H,seed,chronos);Ss=streams(ds,H,'transfer',128);model=None
     if chronos:
      from models import ChronosBackbone
      model=ChronosBackbone(H)
     names=list(d['methods'])
     jobs=[(n,tr) for n in names for tr in ['qt','age']];rng=np.random.default_rng([2026121310,H,seed,DS.index(ds),int(chronos)]);rows=[];arrays={};quality=[]
     queries={}
     for name in names:
      c.cases[name]=d['methods'][name]['case'];queries[name]=query_for(c,Ss[0],name,d['methods'][name],model)
     for rep in range(-1,10):
      for jj in rng.permutation(len(jobs)):
       name,tracker=jobs[jj];m=d['methods'][name];case=copy.deepcopy(m['case']);pars=m[tracker]['chosen']['parameters'];case['cal']=pars if tracker=='qt' else dict(qscale=1.,gscale=1.);c.cases[name]=case;kwargs=copy.deepcopy(m['kwargs'])
       if tracker=='age':kwargs['age_interval']=pars
       with torch.inference_mode():o=execute_group(c,Ss,name,query=queries[name],**kwargs)
       if rep<0:continue
       rows.append(dict(dataset=ds,H=H,seed=seed,chronos=chronos,method=name,tracker=tracker,rep=rep,n=len(Ss)*128,us_per_origin=o['elapsed_ns']/1000/(len(Ss)*128),cpu_us_per_origin=o['cpu_ns']/1000/(len(Ss)*128),load1=os.getloadavg()[0]))
       arrays[f'{name}|{tracker}|{rep}']=o['latency_ns']
       if rep==0:
        for k,S in enumerate(Ss):quality.append(dict(dataset=ds,H=H,seed=seed,method=name,tracker=tracker,stream=k,**scores(S,o['pred'][k],o['half'][k])[0]))
      print('NEW TIMING',tag,rep,flush=True)
     pd.DataFrame(rows).to_csv(p.with_suffix('.csv'),index=False);pd.DataFrame(quality).to_csv(out/(tag+'_quality.csv'),index=False);np.savez_compressed(p.with_suffix('.npz'),**arrays);dump(p,dict(environment=environment(),source_sha256=sha(__file__),comparator_amendment_sha256=sha(PROTO/'amendment-002-final.json'),freeze_sha256=sha(PROTO/'freeze.json'),window=128,repetitions=10,scope='First 128 fresh origins, seeded state reset, actual requested forecasts; separate from 1024-origin and full-transfer quality. No selection changes.'))
if __name__=='__main__':main()
