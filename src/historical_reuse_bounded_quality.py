"""Independently recompute saved development quality before the global freeze."""
import argparse,json
import numpy as np
import torch
import sim
import historical_guard as G
import historical_reference as R
import historical_reuse_bounded as B
OUT=B.OUT/'quality_verification'

def metrics(S,pred,half,indices):
    error=np.abs(S.Y[indices]-pred[indices]);h=half[indices];n=error.size
    return dict(mase=float(np.sum(error,dtype=np.float64)/(n*S.scale)),iscore=float((np.sum(2*h,dtype=np.float64)+20*np.sum(np.maximum(error-h,0),dtype=np.float64))/(n*S.scale)),coverage=float(np.count_nonzero(error<=h)/n))
def verify(a):
    torch.set_num_threads(1);p=B.path(a);d=json.loads(p.read_text());z=np.load(p.with_suffix('.npz'));old=np.load(B.prior(a).with_suffix('.npz'));e=R.Engine(a,json.loads(R.dest(a).read_text())['metadata']);streams=[R.sub(S,S.n//2,S.n) for S in e.streams('val')]
    oldcases=json.loads(B.prior(a).read_text())['cases'];oldcount=0;error=0.;checks=[]
    for k,S in enumerate(streams):
        for name in oldcases:
            assert B.digest(old[f'{name}|stream{k}|pred'])==d['output_hashes'][f'{name}|stream{k}']['pred'];oldcount+=1
    names={key.split('|')[0] for key in z.files}
    for name in sorted(names):
        whole=[];blocks=[[] for _ in range(3)]
        for k,S in enumerate(streams):
            pred=z[f'{name}|stream{k}|pred'];half=z[f'{name}|stream{k}|half'];assert B.digest(half)==d['output_hashes'][f'{name}|stream{k}']['half'];whole.append(metrics(S,pred,half,slice(None)))
            for j,b in enumerate(d['boundaries'][k]):blocks[j].append(metrics(S,pred,half,np.array(b['indices'])))
        for rows,expected in [(whole,d['metrics'][name])]+list(zip(blocks,d['block_metrics'][name])):
            for key in ['mase','iscore','coverage']:
                delta=abs(float(np.mean([m[key] for m in rows]))-expected[key]);error=max(error,delta);assert delta<1e-10
        # Every recorded calibration option is recomputed on the first scored block.
        for option in d['calibration_options'][name]:
            rows=[]
            for k,S in enumerate(streams):
                pred=z[f'{name}|stream{k}|pred'];half=sim.calibrate(S,pred,'0','qt',dict(q0=e.old.arr['q0']*option['qscale'],gamma=e.old.sel['qt_gamma']*option['gscale']),e.U)['half'];rows.append(metrics(S,pred,half,np.array(d['boundaries'][k][0]['indices'])))
            for key in ['mase','iscore','coverage']:
                delta=abs(float(np.mean([m[key] for m in rows]))-option[key]);error=max(error,delta);assert delta<1e-10
        checks.append(name)
    OUT.mkdir(exist_ok=True);(OUT/p.name).write_text(json.dumps(dict(args=vars(a),passed=True,source_sha256=G.sha(__file__),selection_sha256=G.sha(p),max_quality_error=error,old_point_hashes_verified=oldcount,saved_methods_checked=checks,scope='All 40 archived candidate point hashes per stream and independently recomputed selected/control whole/block quality and first-block calibration options; no test data'),indent=2)+'\n');print('QUALITY VERIFIED',a.dataset,a.horizon,a.seed,error,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset');p.add_argument('horizon',type=int);p.add_argument('--seed',type=int,default=0);verify(p.parse_args())
