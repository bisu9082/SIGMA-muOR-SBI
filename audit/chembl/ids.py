import json,urllib.request
IDS=["CHEMBL596","CHEMBL38874","CHEMBL2443262","CHEMBL231779","CHEMBL363324",
     "CHEMBL2364605","CHEMBL70","CHEMBL8234","CHEMBL4467777","CHEMBL4452384",
     "CHEMBL4449152","CHEMBL5089366"]
for i in IDS:
    try:
        with urllib.request.urlopen(f"https://www.ebi.ac.uk/chembl/api/data/molecule/{i}.json",timeout=60) as r:
            m=json.load(r)
        print(f"  {i:14s} {str(m.get('pref_name')):28s} max_phase={m.get('max_phase')}")
    except Exception as e:
        print(f"  {i:14s} ERROR {e}")
# fentanyl by name
try:
    with urllib.request.urlopen("https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact=FENTANYL",timeout=60) as r:
        d=json.load(r)
    print("\n  이름으로 찾은 FENTANYL:",[m['molecule_chembl_id'] for m in d.get('molecules',[])])
except Exception as e: print("  name lookup ERROR",e)
