from pathlib import Path
import hashlib,json
A=Path(__file__).resolve().parents[1]
def verify():
 for name,digest in json.loads((A/'checksums.json').read_text()).items():
  p=A/name
  h=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
  if h!=digest:raise ValueError('Input changed: '+name)
 return True
