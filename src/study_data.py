"""Explicit fresh-transfer partitions; no selection or evaluation occurs here."""
from study_common import *
import data as D,config as C
import zipfile,urllib.request
CACHE=ART/'cache/study'
def acquire():
 folder=CACHE/'weather2021';folder.mkdir(parents=True,exist_ok=True);rows=[]
 for part in ['a','b']:
  name=f'mpi_roof_2021{part}.zip';url='https://www.bgc-jena.mpg.de/wetter/data/'+name;p=folder/name
  if not p.exists():
   with urllib.request.urlopen(url,timeout=60) as response:p.write_bytes(response.read())
  with zipfile.ZipFile(p) as z:assert any(x.endswith('.csv') for x in z.namelist())
  rows.append(dict(url=url,file=str(p.relative_to(ART)),sha256=sha(p)))
 dump(ROOT/'acquisition.json',rows)
def source_series(ds,phase):
 d=D.load(ds);cfg=C.DATASETS[ds];tr,va,end=d['borders']
 if phase=='development':return [(d['cols'][ch],d['series'][ch],tr,va,float(d['scale'][ch])) for ch in d['eval_idx']],d
 if ds.startswith('ETT'):
  df=pd.read_csv(Path(C.DATA)/cfg['file']);col=cfg['target'];y=df[col].to_numpy(float);mu=y[:tr].mean();sd=y[:tr].std()+1e-8;y=(y-mu)/sd;ch=d['cols'].index(col)
  return [(col,y,end,len(y),float(d['scale'][ch]))],d
 if ds=='Electricity':
  return [(d['cols'][ch],d['series'][ch],va,end,float(d['scale'][ch])) for ch in range(len(d['cols'])) if ch not in d['eval_idx']],d
 frames=[]
 for part in ['a','b']:
  with zipfile.ZipFile(CACHE/'weather2021'/f'mpi_roof_2021{part}.zip') as z:
   with z.open(next(n for n in z.namelist() if n.endswith('.csv'))) as f:frames.append(pd.read_csv(f,encoding='latin1'))
 f=pd.concat(frames,ignore_index=True);f['Date Time']=pd.to_datetime(f['Date Time'],format='%d.%m.%Y %H:%M:%S');f=f.drop_duplicates('Date Time').set_index('Date Time').sort_index();target=cfg['target'];values=pd.to_numeric(f[target],errors='coerce').mask(lambda v:v<=-9998)
 raw,cols,_,_=D._load_weather(cfg);ch=cols.index(target);old=raw[ch];mu=old[:tr].mean();sd=old[:tr].std()+1e-8
 grid=pd.date_range('2021-01-01 00:10:00','2022-01-01 00:00:00',freq='10min');values=values.reindex(grid);missing=int(values.isna().sum());values=values.ffill().fillna(old[-1]);y=(np.r_[old,values.to_numpy()]-mu)/sd
 return [(target,y,len(old),len(y),float(d['scale'][ch]))],dict(d,fresh_missing_forward_filled=missing)
def streams(ds,H,phase,limit=None,stride_mult=1,regime='clean'):
 series,d=source_series(ds,phase);stride=d['stride']*stride_mult;out=[]
 for name,y,lo,hi,scale in series:
  if regime!='clean':
   yy=np.copy(y);n=min(hi-lo, (limit-1)*stride+H) if limit is not None else hi-lo;idx=np.arange(n);w=(idx>=n//2).astype(float) if regime=='abrupt' else np.clip((idx-.25*n)/(.5*n),0,1);m=yy[lo:lo+max(1,n//4)].mean();rng=np.random.default_rng(777)
   yy[lo:lo+n]=m+(1+.5*w)*(yy[lo:lo+n]-m)+w+w*.3*rng.standard_normal(n);y=yy
  orig=np.arange(lo,hi-H+1,stride)
  if phase=='development':
   mid=len(orig)//2;orig=orig[mid:]
  if limit is not None:orig=orig[:limit]
  S=simple_stream(y,orig,H,stride,d['season'],scale);S.name=name;out.append(S)
 return out
if __name__=='__main__':acquire()
