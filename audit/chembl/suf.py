import json,urllib.request
def q(url):
    with urllib.request.urlopen(url,timeout=60) as r: return json.load(r)
for nm in ["SUFENTANIL","CARFENTANIL"]:
    d=q(f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact={nm}")
    ids=[m['molecule_chembl_id'] for m in d.get('molecules',[])]
    print(f"  {nm}: {ids}")
    for i in ids:
        a=q(f"https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL233&standard_type=EC50&molecule_chembl_id={i}&limit=1")
        print(f"     {i} µOR EC50 레코드 수 = {a['page_meta']['total_count']}")
a=q("https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL233&standard_type=EC50&molecule_chembl_id=CHEMBL231779&limit=1")
print(f"  CHEMBL231779(APIXABAN) µOR EC50 레코드 수 = {a['page_meta']['total_count']}")
a=q("https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL233&molecule_chembl_id=CHEMBL231779&limit=1")
print(f"  CHEMBL231779(APIXABAN) µOR 전체 활성 레코드 수(모든 타입) = {a['page_meta']['total_count']}")
