#!/usr/bin/env python3
"""Recompute reported statistics or execute frozen policies on this host."""
from pathlib import Path
import argparse,os,sys,subprocess,shutil,json
A=Path(__file__).resolve().parent
os.environ.setdefault('P02_DATA_DIR',str(A/'data'))
os.environ['HF_HUB_OFFLINE']='1'
sys.path.insert(0,str(A/'src'))
STAGES={'transfer':('study_evaluate.py',['transfer']),'controls':('study_evaluate.py',['new']),'chronos':('study_evaluate.py',['chronos']),'dlinear':('study_long.py',['evaluate']),'fairness':('study_fairness.py',['evaluate']),'timing':('study_new_timing_complete.py',[]),'serving':('study_serving.py',['bench']),'openloop':('study_openloop.py',['open'])}
def call(script,args=(),env=None):subprocess.run([sys.executable,str(A/'src'/script),*args],cwd=A,env=env,check=True)
def smoke():
 import numpy as np,torch
 from study_common import FrozenCase,sliced,scores
 from study_data import streams
 from study_core import execute_group
 from models import ChronosBackbone
 torch.set_num_threads(1)
 c=FrozenCase('ETTh1',24,0);ss=streams('ETTh1',24,'transfer',64)
 for name in ['comparator','p0.05','p0','periodic']:
  with torch.inference_mode():a=execute_group(c,ss,name);b=execute_group(c,ss,name)
  assert np.array_equal(a['pred'],b['pred'])
  assert np.isfinite(a['pred']).all() and np.isfinite(a['half']).all()
  assert np.all(a['half']>=0)
  print(name,scores(ss[0],a['pred'][0],a['half'][0])[0])
 model=ChronosBackbone(24)
 with torch.inference_mode():y=model(torch.tensor(ss[0].X[:2],dtype=torch.float32),None)
 assert y.shape==(2,24) and torch.isfinite(y).all()
 print('Deterministic streaming execution and offline Chronos forward passed.')
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['verify','smoke','contract','reanalyze','run']);p.add_argument('--stage',choices=STAGES,default='transfer');p.add_argument('--output',type=Path);p.add_argument('--cell',nargs=3);p.add_argument('--quick',action='store_true');a=p.parse_args()
 from integrity import verify
 verify();print('Packaged inputs verified.',flush=True)
 if a.action=='verify':return
 if a.action=='smoke':smoke();return
 if a.output is None:raise SystemExit('--output NEW_DIRECTORY is required')
 out=a.output.resolve()
 if out.exists() and any(out.iterdir()):raise SystemExit('Choose a new empty output directory.')
 out.mkdir(parents=True,exist_ok=True)
 if a.action=='contract':
  import historical_reuse_bounded as bounded,historical_reuse_bounded_checks as checks
  bounded.OUT=out;bounded.PLAN=A/'protocols/contract-cases.json'
  checks.preflight();return
 if a.action=='run':
  for part in ['development','static_correction']:shutil.copytree(A/'results/study'/part,out/part)
  env=dict(os.environ,P02_REVISION_RESULTS=str(out));script,args=STAGES[a.stage];args=list(args)
  if a.cell:
   if a.stage not in ['transfer','controls','chronos','serving']:raise SystemExit('--cell is supported for transfer, controls, chronos and serving.')
   args+=['--cell',*a.cell]
  call(script,args,env);return
 # Copy only numerical inputs to a separate workspace. All analyses write there.
 work=out/'records';shutil.copytree(A/'results',work)
 os.environ['P02_REVISION_RESULTS']=str(work/'study')
 import config as C
 C.RESULTS=str(work)
 import study_common as common
 common.ART=A;common.ROOT=work/'study'
 import historical_guard as G
 G.ROOT=work
 import historical_reuse_bounded as B,historical_reuse_bounded_controls as M,historical_reuse_bounded_eval as E,historical_reuse_bounded_checks as I
 B.OUT=work/'historical_reuse_bounded';M.OUT=work/'historical_reuse_bounded_controls';E.OUT=work/'historical_reuse_bounded_eval';E.FREEZE=B.OUT/'all_selections_frozen.json';I.OUT=work/'unused_checks'
 import historical_reuse_bounded_stats as hs
 hs.OUT=work/'historical_reuse_bounded_stats'
 if not a.quick:hs.aggregate()
 import study_history as history
 history.ART=out;history.ROOT=work/'study'
 # History/statistics use ART/results; point to records without touching source inputs.
 history.ART=work.parent
 (out/'results').symlink_to(work,target_is_directory=True)
 history.run()
 import study_statistics as stats
 stats.ART=out
 if not a.quick:stats.historical_seasonal();stats.transfer()
 import study_render as base
 base.R=work/'study'
 import study_summarize as summary
 summary.R=base.R;summary.O=base.R/'statistics'
 for folder in ['new_controls','chronos']:summary.controls(folder)
 summary.long();summary.fairness();summary.serving();summary.openloop()
 for script in ['study_operating_points.py','study_matched_windows.py','study_serving_quality_summary.py','study_early_late.py','study_linked_results.py','study_figures.py']:
  call(script,env=dict(os.environ,P02_REVISION_RESULTS=str(work/'study')))
 print('Numerical reanalysis complete:',work)
if __name__=='__main__':main()
