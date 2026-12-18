"""Фиксация воспроизводимых версий набора данных."""
import hashlib, json
from datetime import datetime, timezone
from src.config import ROOT, DATA, PROCESSED, REGIONS

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def main():
    version='v1'
    if (DATA/'raw'/'emiss'/'emiss_31533_long.csv').exists(): version='v2'
    if len(list((DATA/'raw'/'nasa_power').glob('*_2000_2025.json')))>=len(REGIONS) and len(list((DATA/'raw'/'open_meteo').glob('*_2000_2025.json')))>=len(REGIONS): version='v3'
    files=[]
    for p in sorted([*DATA.rglob('*.csv'),*DATA.rglob('*.json'),*DATA.rglob('*.sqlite')]):
        if 'versions' in p.parts: continue
        files.append({'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)})
    manifest={'version':version,'created_at':datetime.now(timezone.utc).isoformat(),'regions_in_registry':len(REGIONS),'start_year':2000,'end_year':2025,'files':files}
    out=DATA/'versions'/f'{version}_manifest.json'; out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{version}: {len(files)} файлов, манифест {out}')
if __name__=='__main__': main()
