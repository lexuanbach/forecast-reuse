from pathlib import Path
import json,os
import numpy as np
import pandas as pd
A=Path(__file__).resolve().parents[1];R=Path(os.environ.get("P02_REVISION_RESULTS",str(A/"results/study")))
DS=["ETTh1","ETTm1","Electricity","Weather"]
def read(p):return pd.read_csv(p)
def js(p):return json.loads(Path(p).read_text())
def static_choice(ds,H,seed,tracker,chronos=False):
 tag=f"{ds}_H{H}_s{seed}"+("_chronos" if chronos else "")
 p=R/"static_correction"/(tag+".json")
 if not p.exists():p=R/"development"/(tag+".json")
 return js(p)["selected_static"][tracker]
