import os as _os, sys as _sys
_ROOT=_os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA=_os.path.join(_ROOT,'data')
_sys.path.insert(0,_os.path.join(_ROOT,'audit','core'))
import json,urllib.request,time,sys
BASE="https://www.ebi.ac.uk/chembl/api/data/activity.json"
def fetch(stype,target="CHEMBL233"):
    out=[];off=0
    while True:
        url=f"{BASE}?target_chembl_id={target}&standard_type={stype}&limit=1000&offset={off}"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url,timeout=90) as r: d=json.load(r); break
            except Exception as e:
                if attempt==2: raise
                time.sleep(3)
        acts=d.get("activities",[])
        out+=acts
        tot=d["page_meta"]["total_count"]
        print(f"  {stype}: {len(out)}/{tot}",flush=True)
        off+=1000
        if off>=tot or not acts: break
    return out
all_data={}
for st in ["EC50","Emax","Efficacy"]:
    try: all_data[st]=fetch(st)
    except Exception as e: print("ERR",st,e); all_data[st]=[]
json.dump(all_data,open(DATA+'/chembl/raw_activities.json',"w"))
print({k:len(v) for k,v in all_data.items()})
