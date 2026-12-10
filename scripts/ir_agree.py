import json,sys
sys.path.insert(0,"src")
from pathlib import Path
from evaluate import match,to_poly
R=Path.home()/"SolarDefect/runs"
a=json.load(open(R/"transplant2_20261124/ir_test_raw.json")); b=json.load(open(R/"transplant3_20261124/ir_test_raw.json"))
ta,tb,out=float(sys.argv[1]),float(sys.argv[2]),{}
n=0
for k in a:
    A=[o for o in a[k] if o["label"]=="hotspot" and o["score"]>=ta]; B=[o for o in b[k] if o["label"]=="hotspot" and o["score"]>=tb]
    keep={i for i,_ in match([to_poly(o["points"]) for o in A],[to_poly(o["points"]) for o in B])}
    out[k]=[dict(A[i],score=min(A[i]["score"],1.0)) for i in sorted(keep)]
    n+=len(keep)
json.dump(out,open(sys.argv[3],"w")); print(sys.argv[1:3],n)
