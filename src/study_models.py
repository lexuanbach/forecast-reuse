"""DLinear baseline, fitted only on the original training partition."""
from study_common import *
import torch.nn as nn
import torch.nn.functional as F
import data as D
from train import sample_windows
import time,argparse
class DLinear(nn.Module):
 def __init__(self,H):
  super().__init__();self.seasonal=nn.Linear(336,H);self.trend=nn.Linear(336,H)
  nn.init.constant_(self.seasonal.weight,1/336);nn.init.constant_(self.trend.weight,1/336);nn.init.zeros_(self.seasonal.bias);nn.init.zeros_(self.trend.bias)
 def forward(self,x):
  trend=F.avg_pool1d(F.pad(x[:,None],(12,12),mode='replicate'),25,stride=1)[:,0]
  return self.seasonal(x-trend)+self.trend(trend)
def path(ds,H,seed):return ART/'cache/study/models'/f'{stem(ds,H,seed)}_dlinear.pt'
def train(ds,H,seed):
 p=path(ds,H,seed)
 if p.exists():return
 torch.set_num_threads(1);torch.manual_seed(seed);torch.use_deterministic_algorithms(True);rng=np.random.default_rng([20261213,H,seed,DS.index(ds)])
 d=D.load(ds);m=DLinear(H);opt=torch.optim.Adam(m.parameters(),lr=.001);start=time.perf_counter()
 # Sampling and all 2500 updates use training observations exclusively.
 for step in range(2500):
  X,Y=sample_windows(d['series'],d['borders'][0],H,256,rng);x=torch.from_numpy(X.astype('float32'));y=torch.from_numpy(Y.astype('float32'));loss=(m(x)-y).square().mean();opt.zero_grad();loss.backward();opt.step()
 p.parent.mkdir(parents=True,exist_ok=True);torch.save(m.state_dict(),p);dump(p.with_suffix('.json'),dict(dataset=ds,H=H,seed=seed,steps=2500,seconds=time.perf_counter()-start,sha256=sha(p),source_sha256=sha(__file__),final_training_loss=float(loss.detach())))
 print('TRAIN DLinear',ds,H,seed,flush=True)
def query(ds,H,seed):
 m=DLinear(H);m.load_state_dict(torch.load(path(ds,H,seed),weights_only=True));m.eval()
 def call(X,ts):
  with torch.inference_mode():return m(torch.from_numpy(np.ascontiguousarray(X,dtype=np.float32))).numpy().astype(float)
 return call
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--horizons',nargs='+',type=int,default=[24,96,192,336]);a=p.parse_args()
 for ds in DS:
  for H in a.horizons:
   for seed in SEEDS:train(ds,H,seed)
