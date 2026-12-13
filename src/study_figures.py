"""Reproduce empirical plots as PNG, with no TeX installation."""
from study_render import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,LogLocator,NullFormatter,NullLocator,FixedLocator
C=dict(blue='#0072B2',vermil='#D55E00',green='#009E73',purple='#CC79A7',gray='#6E6E6E',black='#000000')
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Times','DejaVu Serif'],'mathtext.fontset':'stix','pdf.fonttype':42,'font.size':8,'axes.titlesize':8,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.spines.top':False,'axes.spines.right':False})
F=R/'figures';F.mkdir(exist_ok=True)
# elsarticle [5p] two-column layout: \textwidth = 522 pt (figure*), \columnwidth = 252 pt (figure)
W=522/72.27;CW=252/72.27
COL={'comparator':C['black'],'p0.05':C['blue'],'p0':C['vermil'],'periodic':C['green'],'frozen_paid':C['purple'],'full':C['gray']}
MARK={'comparator':'o','p0.05':'D','p0':'s','periodic':'^','frozen_paid':'v','full':'x'}
LAB={'comparator':'Static comparator','p0.05':'Paid updates','p0':'Zero audit','periodic':'Periodic','frozen_paid':'Frozen weights','full':'Full depth'}
REF=dict(color=C['gray'],ls=(0,(4,2)),lw=.7,zorder=1)
def fig(h,ncols=1,nrows=1,width=None,**kw):
 fg,ax=plt.subplots(nrows,ncols,figsize=(width or W,h),layout='constrained',**kw);fg.get_layout_engine().set(w_pad=.02,h_pad=.02,wspace=.06);return fg,ax
def title(ax,tag,text):ax.set_title(f'({tag}) {text}',loc='left')
def save(fg,name):fg.savefig(F/(name+'.png'),dpi=300);plt.close(fg)
def plainlog(axis,ticks=None):
 # plain numbers on a log axis: given ticks (e.g. K values) or 1-2-5 decades
 axis.set_major_locator(FixedLocator(ticks) if ticks is not None else LogLocator(subs=(1,2,5)))
 axis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'));axis.set_minor_formatter(NullFormatter())
 if ticks is not None:axis.set_minor_locator(NullLocator())
def toplegend(fg,handles,ncol):fg.legend(handles=handles,loc='outside upper center',ncol=ncol,columnspacing=1.2,handletextpad=.4)

def historical():
 d=js(R/'diagnostics/finite_example.json')[0];z=np.load(R/'diagnostics/finite_example.npz');ev=d['event'];seq=d['first48'];x=np.arange(len(seq));score=np.array([v['score'] if v['score'] is not None else np.nan for v in seq]);eps=float(z['epsilon'])
 fg,(a,b)=fig(2.7,2)
 a.plot(x,score,color=C['black'],lw=.8,label='Predicted gap')
 a.axhline(eps,**REF,label=rf'$\varepsilon={eps:.4f}$')
 a.axvline(ev['i'],color=C['vermil'],ls=':',lw=.8)
 a.axvspan(ev['i']-.5,ev['i']+.5,color=C['vermil'],alpha=.10)
 a.scatter([ev['i']],[ev['score']],color=C['vermil'],marker='D',s=16,zorder=5,label='Selected refresh')
 a.set(xlabel='Forecast origin index',ylabel='Predicted scaled gap');title(a,'a',rf"Fitted gap, {d['dataset']}, $H={d['H']}$, seed {d['seed']}")
 lead=np.arange(1,len(z['truth'])+1)
 from study_common import FrozenCase
 from historical_reuse_adaptive import proposal
 c=FrozenCase(d['dataset'],d['H'],d['seed']);stream=c.streams('test')[d['stream']]
 rejected=proposal(stream.X[ev['i']],z['cache'],ev['age'],d['H'],stream.season,c.tail)
 b.plot(lead,rejected,color=C['vermil'],ls=':',lw=1.1,label='Rejected reuse proposal')
 b.plot(lead,z['truth'],color=C['black'],lw=.8,label='Target')
 b.plot(lead,z['pred'],color=C['blue'],ls='--',lw=1.1,marker='o',markevery=4,label='Issued reference')
 b.set(xlim=(1,len(lead)),xticks=[1,6,12,18,24],xlabel='Forecast lead (steps)',ylabel='Standardized value');title(b,'b',rf"Refresh at origin {ev['i']} (initial weights)")
 a.legend(loc='upper left',fontsize=8);b.legend(loc='best',fontsize=8);save(fg,'rewrite-qualitative')

 q=read(A/'results/historical_reuse_bounded_stats/query_rates.csv');q=q[q.method=='p0.05'].groupby(['dataset','H','seed'],as_index=False).query_fraction.mean();c=read(R/'historical/cases.csv').merge(q,on=['dataset','H','seed']);c['cost_ratio']=c.c_total/c.base_cost
 fg,(a,b)=fig(2.6,2);markers=dict(zip(DS,['o','s','D','^']))
 for row in c.itertuples():
  a.scatter(row.query_fraction,row.cost_ratio,marker=markers[row.dataset],facecolor=C['black'] if row.H==24 else 'white',edgecolor=C['black'],linewidths=.6,s=20,zorder=3)
  if not(row.validation_feasible and row.baseline_validation_feasible):a.scatter(row.query_fraction,row.cost_ratio,marker='x',color=C['vermil'],s=16,linewidths=.9,zorder=4)
 a.axhline(.85,**REF);a.text(.53,.86,'15% saving',ha='left',va='bottom',fontsize=7,color=C['black'])  # empty region above the line
 a.set(xlabel='Reference-query fraction',ylabel='Total / static cost');title(a,'a','All 24 historical cases')
 v=read(A/'results/historical_reuse_feasibility_diagnosis/frozen_choices.csv')
 for paid,offset,ls,name,color in [(True,-.13,'-','Paid',C['blue']),(False,.13,'--','Static',C['gray'])]:
  g=v[v.frozen_paid==paid];means=[]
  for j,col in enumerate(['first_block_coverage','second_block_coverage','third_block_coverage']):
   for H in (24,96):
    values=g[g.horizon==H][col].to_numpy();b.scatter(j+1+offset+np.linspace(-.065,.065,len(values)),values,marker='o',s=13,linewidths=.7,facecolors=color if H==24 else 'white',edgecolors=color,alpha=.95)
   means.append(g[col].median())
  b.plot(np.arange(1,4)+offset,means,ls=ls,color=color,lw=1.1,zorder=4)
 b.axhline(.88,**REF);b.text(2.5,.8815,'coverage guard .88',ha='center',va='bottom',fontsize=7,color=C['black'])  # gap between blocks 2 and 3
 b.set(xlabel='Development block',ylabel='Marginal coverage',xticks=[1,2,3]);title(b,'b','Coverage by block')
 h=[Line2D([],[],marker=markers[s],ls='',mfc='white',mec=C['black'],mew=.6,ms=4,label=s) for s in DS]
 h+=[Line2D([],[],marker='o',ls='',mfc=C['black'],mec=C['black'],ms=4,label='$H=24$'),Line2D([],[],marker='o',ls='',mfc='white',mec=C['black'],mew=.6,ms=4,label='$H=96$'),
     Line2D([],[],marker='x',ls='',color=C['vermil'],mew=.9,ms=4,label='Ineligible'),
     Line2D([],[],color=C['blue'],lw=1.1,label='Paid (median)'),Line2D([],[],color=C['gray'],ls='--',lw=1.1,label='Static (median)')]
 toplegend(fg,h,5);save(fg,'rewrite-mechanisms')

def systems():
 p=R/'statistics/serving_summary.csv'
 if not p.exists():return
 s=read(p);fg,(a,b)=fig(2.7,2)
 for imp,ls in [('scalar','--'),('vector','-')]:
  for name in ['comparator','p0.05','periodic','p0']:
   x=s[(s.implementation==imp)&(s.method==name)].sort_values('K');a.plot(x.K,x.us_per_origin,ls=ls,marker=MARK[name],color=COL[name],ms=3)
 a.set(xscale='log',yscale='log',xlabel='Logical tenants $K$',ylabel=r'Amortized wall time ($\mu$s/forecast)');title(a,'a','Scalar vs vectorized bookkeeping');Ks=sorted(s.K.unique());plainlog(a.xaxis,Ks);plainlog(a.yaxis)
 DODGE={'p0.05':.84,'periodic':1.,'p0':1.19}
 for name in ['p0.05','periodic','p0']:
  x=s[(s.implementation=='vector')&(s.method==name)].sort_values('K');b.errorbar(x.K*DODGE[name],100*x.saving,yerr=np.maximum(0,np.stack([100*(x.saving-x.lo),100*(x.hi-x.saving)])),marker=MARK[name],color=COL[name],ms=3,capsize=1.8,elinewidth=.7,lw=1)
 b.axhline(0,color=C['black'],lw=.6,ls=':');b.set(xscale='log',xlim=(.62,1700),xlabel='Logical tenants $K$',ylabel='Saving vs vectorized static (%)');title(b,'b','Conditional paired 95% intervals');plainlog(b.xaxis,Ks)
 b.text(1650,1.2,'zero saving',ha='right',va='bottom',fontsize=7,color=C['gray'])
 # first K whose paid-update interval lies above zero, labelled from the empty lower-right corner
 pz=s[(s.implementation=='vector')&(s.method=='p0.05')&(s.lo>0)].sort_values('K').iloc[0]
 b.annotate('first positive paid CI',xy=(pz.K*DODGE['p0.05'],100*pz.lo-.8),xytext=(pz.K*DODGE['p0.05'],-22),ha='center',va='top',fontsize=7,arrowprops=dict(arrowstyle='-|>,head_length=.35,head_width=.18',lw=.6,color=C['black'],shrinkA=1,shrinkB=0))
 h=[Line2D([],[],marker=MARK[n],color=COL[n],ms=3,label=LAB[n]) for n in ['comparator','p0.05','periodic','p0']]+[Line2D([],[],color=C['black'],ls='--',label='Scalar'),Line2D([],[],color=C['black'],ls='-',label='Vectorized')]
 toplegend(fg,h,6);save(fg,'revision-vectorization')
 p=R/'statistics/openloop_pooled.csv'
 if not p.exists():return
 x=read(p);fg,(a,b)=fig(2.7,2);names=['comparator','p0.05','periodic','p0','frozen_paid']
 for name in names:
  z=x[(x.batch==16)&(x.timeout_ms==1)&(x.method==name)].sort_values('load')
  a.plot(z.offered_rate,z.p99_ms,marker=MARK[name],color=COL[name],ms=3);
  if name in ['comparator','p0.05']:a.fill_between(z.offered_rate,z.p99_run_min,z.p99_run_max,color=COL[name],alpha=.10,lw=.5,edgecolor=COL[name],hatch='///' if name=='p0.05' else None)
  b.plot(z.offered_rate,100*z.slo_50_fraction,marker=MARK[name],mfc='none',color=COL[name],ms=4)
 a.set(yscale='log',xlabel='Offered requests/s (thousands)',ylabel='Pooled response p99 (ms)');title(a,'a',r'FIFO batch $\leq 16$, timeout 1 ms');plainlog(a.yaxis)
 b.set(xlabel='Offered requests/s (thousands)',ylabel='Requests within 50 ms (%)');title(b,'b','SLO attainment, same offered traces')
 for ax in [a,b]:
  ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v/1000:g}'))
  for rate in [22565.435238,45130.870476]:ax.axvline(rate,color=C['gray'],lw=.6,ls=':')
 b.axhline(99,color=C['gray'],lw=.6,ls='--');b.text(.02,.43,'99% target',transform=b.transAxes,fontsize=7);a.text(.02,.02,'Dotted guides: half / nominal load',transform=a.transAxes,fontsize=7)
 from matplotlib.patches import Patch
 toplegend(fg,[Line2D([],[],marker=MARK[n],color=COL[n],ms=3,label=LAB[n]) for n in names]+[Patch(facecolor=C['gray'],alpha=.2,label='Static run range'),Patch(facecolor=C['blue'],alpha=.2,hatch='///',label='Paid run range')],3);save(fg,'revision-openloop')
if __name__=='__main__':
 historical();systems()
 print('PNG figures rendered')
