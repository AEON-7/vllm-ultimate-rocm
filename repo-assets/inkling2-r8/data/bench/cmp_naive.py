import json, difflib
cats=["agent","code","prose","math","extraction"]
R="./bench-work/results/"
D={t:json.load(open(R+t+".json"))["single"] for t in ["b0","naive_tp2","ident2"]}
SEP="\n<<C>>\n"
def norm(t): return t.replace(SEP,"").strip()
for ref in ["b0","ident2"]:
    n=0; sims=[]
    for c in cats:
        for x,y in zip(D[ref][c]["texts"],D["naive_tp2"][c]["texts"]):
            a,b=norm(x),norm(y); n+=a==b
            sims.append(round(difflib.SequenceMatcher(None,a,b).ratio(),2))
    print("naive vs",ref,"identical ignoring channel split:",n,"/30; similarity min/median/max",min(sims),sorted(sims)[15],max(sims))
for c in ["math","extraction","code"]:
    x=D["b0"][c]["texts"][1]; y=D["naive_tp2"][c]["texts"][1]
    print("==",c); print("B0   :",repr(x[:600])); print("NAIVE:",repr(y[:600]))
