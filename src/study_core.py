"""Vectorised causal tenant state. Reference forecasts execute only for requested rows.

The scalar historical implementation remains the independent equivalence oracle.
A tenant owns its RNG, calibration, cache and pending comparisons. No test target
array is accepted by step(); mature outcomes come only from the current history.
"""
from study_common import *
import time
class BatchController:
 def __init__(self,K,H,stride,season,scale,case,tail,fit,q0,gamma,seeds,update=True,forgetting=.995,P0=None,innovation=None,gain=None,age_interval=None):
  self.K=K;self.H=H;self.stride=stride;self.season=season;self.scale=np.broadcast_to(scale,(K,)).copy();self.case=case;self.tail=tail;self.kind=case['kind'];self.update=update;self.forgetting=forgetting;self.innovation=innovation;self.gain=gain;self.age_interval=age_interval
  self.mu=np.asarray(fit['mu']);self.sd=np.asarray(fit['sd']);self.w=np.tile(fit['w'],(K,1));self.initial_w=self.w.copy();self.P=np.tile(np.eye(4) if P0 is None else P0,(K,1,1))
  self.i=np.zeros(K,int);self.origin=np.full(K,-10**12,dtype=np.int64);self.cache=np.zeros((K,H));self.rng=[np.random.default_rng(s) for s in seeds]
  self.h=np.arange(H);self.lags=(self.h+stride)//stride;self.delta=self.lags*stride-self.h;self.size=int(self.lags.max())+1
  self.yhist=np.zeros((K,self.size,H));self.hhist=np.zeros_like(self.yhist)
  self.pt=np.full((K,self.size),-10**12,dtype=np.int64);self.pphi=np.zeros((K,self.size,4));self.pc=np.zeros((K,self.size,H));self.pr=np.zeros_like(self.pc)
  cal=case['cal'] or dict(qscale=1.,gscale=1.);self.q=np.tile(np.asarray(q0)*cal['qscale'],(K,1));self.eta=gamma*cal['gscale']*np.asarray(q0)*cal['qscale']
  self.queries=np.zeros(K,int);self.audits=np.zeros(K,int);self.updates=np.zeros(K,int);self.max_pending=np.zeros(K,int);self.parts={k:0 for k in ['calibration','learner','policy','reference','storage']};self.last={}
  if self.kind=='static':
   self.cache=np.empty((K,0));self.pt=np.empty((K,0),dtype=np.int64);self.pphi=np.empty((K,0,4));self.pc=np.empty((K,0,H));self.pr=np.empty((K,0,H))
  if age_interval:
   W=age_interval['window'];self.residual=np.zeros((K,4,W,H));self.rcount=np.zeros((K,4),int);self.rptr=np.zeros((K,4),int);self.ahist=np.zeros((K,self.size),int);self.sighist=np.ones((K,self.size));self.cal_last=np.full(K,-1,int)
 def step(self,ids,history,ts,query,profile=False):
  ids=np.asarray(ids,int);x=np.asarray(history);ts=np.asarray(ts,int);K=len(ids);i=self.i[ids];H=self.H;h=self.h;clock=time.perf_counter_ns
  t0=clock() if profile else 0
  # Per-horizon interval feedback uses only already observed coordinates.
  js=i[:,None]-self.lags;valid=js>=0;slots=js%self.size
  truth=x[:,-self.delta]
  err=(np.abs(truth-self.yhist[ids[:,None],slots,h])>self.hhist[ids[:,None],slots,h]).astype(float)
  self.q[ids]+=self.eta*(err-.1)*valid
  if self.age_interval:
   # Fully matured issued forecasts supply residual vectors to their issuance-age bin.
   lag=int(np.ceil(H/self.stride));mi=i-lag;ok=mi>=0
   for a in np.flatnonzero(ok):
    j=ids[a];slot=mi[a]%self.size;age=lag*self.stride;yt=x[a,len(x[a])-age:len(x[a])-age+H]
    b=self.ahist[j,slot];v=np.abs(yt-self.yhist[j,slot])/self.sighist[j,slot];r=self.rptr[j,b]
    self.residual[j,b,r]=v;self.rcount[j,b]+=1;self.rptr[j,b]=(r+1)%self.age_interval['window']
  if profile:self.parts['calibration']+=clock()-t0;t0=clock()
  if self.kind=='static':
   # A static baseline does not pay for proposal construction, feature extraction,
   # RNG or learner work it never uses.
   pred=query(x[:,-336:],ts)
   if profile:self.parts['reference']+=clock()-t0;t0=clock()
   sig=np.abs(np.diff(x[:,-49:],axis=1)).mean(1)+1e-3;half=np.maximum(self.q[ids],0)*sig[:,None];aslot=i%self.size
   if self.age_interval:
    W=self.age_interval['window']
    for a,j in enumerate(ids):
     n=min(self.rcount[j,0],W)
     if n:half[a]=np.quantile(self.residual[j,0,:n],min(1,np.ceil(.9*(n+1))/n),axis=0,method='higher')*sig[a]*self.age_interval['multiplier']
    self.ahist[ids,aslot]=0;self.sighist[ids,aslot]=sig
   self.yhist[ids,aslot]=pred;self.hhist[ids,aslot]=half;self.i[ids]+=1;self.queries[ids]+=1
   self.last=dict(reuse=np.zeros(K,bool),audited=np.zeros(K,bool),need=np.ones(K,bool),age=np.zeros(K,int),score=np.zeros(K),phi=np.zeros((K,4)))
   if profile:self.parts['storage']+=clock()-t0
   return pred,half
  # Fixed stride implies at most one pending full-target comparison matures per step.
  lag=int(np.ceil(H/self.stride));mi=i-lag;slot=mi%self.size
  active=(mi>=0)&(self.pt[ids,slot]+H<=ts)&(self.pt[ids,slot]>-10**11)
  if active.any():
   jsid=ids[active];ss=slot[active];age=ts[active]-self.pt[jsid,ss];xx=x[active];yy=np.take_along_axis(xx,xx.shape[1]-age[:,None]+h,axis=1)
   gap=(np.abs(self.pc[jsid,ss]-yy).mean(1)-np.abs(self.pr[jsid,ss]-yy).mean(1))/self.scale[jsid];phi=self.pphi[jsid,ss]
   if self.update:
    P=self.P[jsid];w=self.w[jsid];px=np.einsum('kij,kj->ki',P,phi);gain=px/(self.forgetting+(phi*px).sum(1))[:,None]
    self.w[jsid]=w+gain*(gap-(phi*w).sum(1))[:,None];self.P[jsid]=(P-gain[:,:,None]*px[:,None,:])/self.forgetting
   self.updates[jsid]+=1;self.pt[jsid,ss]=-10**12
  if profile:self.parts['learner']+=clock()-t0;t0=clock()
  age=ts-self.origin[ids];eligible=(age>0)&(age<H);ca=np.clip(age,0,H-1);cache=self.cache[ids]
  shift=self.tail['correction']*(x[:,-1]-cache[np.arange(K),np.maximum(ca-1,0)])
  ix=ca[:,None]+h;keep=H-ca
  proposal=np.take_along_axis(cache,np.minimum(ix,H-1),axis=1)+shift[:,None]
  m=min(self.season,336);seasonal=x[:, -m:][:,h%m]
  tail=ix>=H
  if self.tail['tail']=='seasonal':proposal=np.where(tail,seasonal,proposal)
  elif self.tail['tail']!='hold':proposal=np.where(tail,cache[:,-1,None]+shift[:,None]+seasonal-seasonal[np.arange(K),np.maximum(keep-1,0)][:,None],proposal)
  if self.gain is not None:
   correction=np.asarray(self.gain);proposal+=(x[:,-1]-cache[np.arange(K),np.maximum(ca-1,0)])[:,None]*(correction[None,:]-self.tail['correction'])
  innovation=(x[:,-1]-cache[np.arange(K),np.maximum(ca-1,0)])/self.scale[ids]
  phi=(np.stack([np.ones(K),age/H,innovation,np.abs(innovation)],1)-self.mu)/self.sd
  score=(phi*self.w[ids]).sum(1);kind=self.kind;audited=np.zeros(K,bool)
  if kind=='static':reuse=np.zeros(K,bool)
  elif kind=='age_periodic':reuse=eligible&(age<self.case['cap']*self.stride)
  elif kind=='periodic':reuse=eligible&(i%self.case['period']!=0)
  else:
   policy=self.case['policy'];eps=policy['epsilon'];coins=np.array([self.rng[j].random() for j in ids]);audited=eligible&(coins<policy['p'])
   reuse=eligible if eps is None else eligible&(score<=eps)
   if self.innovation is not None:reuse=eligible&(np.abs(innovation)<=self.innovation)
   if kind=='bounded':reuse&=age<self.case['cap']*self.stride
  need=(~reuse)|audited
  if profile:self.parts['policy']+=clock()-t0;t0=clock()
  ref=np.zeros((K,H))
  if need.any():ref[need]=query(x[need,-336:],ts[need])
  if profile:self.parts['reference']+=clock()-t0;t0=clock()
  pred=np.where(reuse[:,None],proposal,ref);fresh=~reuse;self.cache[ids[fresh]]=ref[fresh];self.origin[ids[fresh]]=ts[fresh]
  aslot=i%self.size
  if audited.any():
   jsid=ids[audited];ss=aslot[audited];self.pt[jsid,ss]=ts[audited];self.pphi[jsid,ss]=phi[audited];self.pc[jsid,ss]=proposal[audited];self.pr[jsid,ss]=ref[audited]
  sig=np.abs(np.diff(x[:,-49:],axis=1)).mean(1)+1e-3;half=np.maximum(self.q[ids],0)*sig[:,None]
  binage=np.where(fresh,0,np.where(age/H<=.25,1,np.where(age/H<=.5,2,3)))
  if self.age_interval:
   W=self.age_interval['window']
   for a,j in enumerate(ids):
    b=binage[a];n=min(self.rcount[j,b],W)
    if n:half[a]=np.quantile(self.residual[j,b,:n],min(1,np.ceil(.9*(n+1))/n),axis=0,method='higher')*sig[a]*self.age_interval['multiplier']
   self.ahist[ids,aslot]=binage;self.sighist[ids,aslot]=sig
  self.yhist[ids,aslot]=pred;self.hhist[ids,aslot]=half;self.i[ids]+=1
  self.queries[ids]+=need;self.audits[ids]+=audited;self.max_pending[ids]=np.maximum(self.max_pending[ids],(self.pt[ids]>-10**11).sum(1))
  self.last=dict(reuse=reuse,audited=audited,need=need,age=np.where(fresh,0,age),score=score,phi=phi)
  if profile:self.parts['storage']+=clock()-t0
  return pred,half
 def state_bytes(self):return sum(v.nbytes for v in vars(self).values() if isinstance(v,np.ndarray))

def make(c,S,name,K=1,seeds=None,**kwargs):
 case=c.cases[name];seeds=seeds if seeds is not None else [[93019,c.a.seed,S.H,k,1] for k in range(K)]
 return BatchController(K,S.H,S.stride,S.season,S.scale,case,c.tail,c.fit,c.e.old.arr['q0'],c.e.old.sel['qt_gamma'],seeds,**kwargs)

def execute(c,S,name,seeds=None,profile=False,query=None,**kwargs):
 q=c.query(S,name) if query is None else query;control=make(c,S,name,seeds=seeds,**kwargs)
 P=np.empty_like(S.Y);F=np.empty_like(S.Y);decision=np.empty(S.n,np.int8);age=np.empty(S.n,int);score=np.empty(S.n);lat=np.empty(S.n,np.int64)
 history=getattr(S,'history',S.X);start=time.perf_counter_ns();cpu=time.process_time_ns()
 for i,t in enumerate(S.orig):
  t0=time.perf_counter_ns();p,h=control.step([0],history[i:i+1],[t],q,profile);lat[i]=time.perf_counter_ns()-t0
  P[i]=p[0];F[i]=h[0];decision[i]=int(not control.last['reuse'][0])+2*int(control.last['reuse'][0] and control.last['audited'][0]);age[i]=control.last['age'][0];score[i]=control.last['score'][0]
 elapsed=time.perf_counter_ns()-start;cpu=time.process_time_ns()-cpu
 return dict(pred=P,half=F,decision=decision,age=age,score=score,latency_ns=lat,elapsed_ns=elapsed,cpu_ns=cpu,control=control)

def execute_group(c,Ss,name,query=None,profile=False,seeds=None,**kwargs):
 """Homogeneous model/horizon group; clients retain independent causal state."""
 assert len({(s.H,s.stride,s.n) for s in Ss})==1
 K=len(Ss);S=Ss[0];control=make(c,S,name,K,seeds=seeds,**kwargs);control.scale=np.array([s.scale for s in Ss]);q=c.query(S,name) if query is None else query
 P=np.empty((K,S.n,S.H));F=np.empty_like(P);dec=np.empty((K,S.n),np.int8);age=np.empty((K,S.n),int);lat=np.empty(S.n,np.int64);ids=np.arange(K)
 X=np.stack([getattr(s,'history',s.X) for s in Ss]);T=np.stack([s.orig for s in Ss]);cpu=time.process_time_ns();start=time.perf_counter_ns()
 for i in range(S.n):
  t0=time.perf_counter_ns();P[:,i],F[:,i]=control.step(ids,X[:,i],T[:,i],q,profile);lat[i]=time.perf_counter_ns()-t0;dec[:,i]=(~control.last['reuse']).astype(np.int8)+2*(control.last['reuse']&control.last['audited']);age[:,i]=control.last['age']
 return dict(pred=P,half=F,decision=dec,age=age,latency_ns=lat,elapsed_ns=time.perf_counter_ns()-start,cpu_ns=time.process_time_ns()-cpu,control=control)
