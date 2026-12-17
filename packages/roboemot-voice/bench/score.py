"""Which words came out wrong, and which of them a low score would have flagged. Usage: score.py S"""
import sys,json,re,difflib,collections; S=sys.argv[1]
D=json.load(open(S+"/heard/"+(sys.argv[2] if len(sys.argv)>2 and not sys.argv[2].startswith("-") else "heard")+".json",encoding="utf8"))
norm=lambda w: re.sub(r"[’']", "'", w.lower())
W=re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
def wrong_words(e):
    ref=[norm(w) for w in W.findall(e["ref"])]; hyp=[norm(w) for w,_ in e["words"]]
    ok=set()
    for a,b,n in difflib.SequenceMatcher(None,ref,hyp,autojunk=False).get_matching_blocks():
        ok|=set(range(b,b+n))
    return [i not in ok for i in range(len(hyp))], ref!=hyp
rows=[]
for e in D:
    bad,err=wrong_words(e); rows.append((e,bad,err))
print("utterances",len(rows))
for cond in ("clean","noise","phone",None):
    R=[r for r in rows if cond in (None,r[0]["cond"])]
    print(f"\n== {cond or 'all'}: {sum(r[2] for r in R)}/{len(R)} utterances with a wrong word")
    for th in (.3,.5,.7,.85):
        tp=fp=fn=tn=0; caught=0; flagged_ok=0
        for e,bad,err in R:
            fl=[p<th for _,p in e["words"]]
            for b,f in zip(bad,fl): tp+=b and f; fp+=(not b) and f; fn+=b and not f; tn+=(not b) and not f
            caught+= err and any(f and b for f,b in zip(fl,bad)); flagged_ok+= (not err) and any(fl)
        n_err=sum(r[2] for r in R); n_ok=len(R)-n_err
        print(f"  below {th}: wrong words flagged {tp}/{tp+fn}, right words flagged {fp}/{fp+tn}; "
              f"utterances with an error caught {caught}/{n_err}, error-free ones with a flag {flagged_ok}/{n_ok}")
if "-v" in sys.argv:
    for e,bad,err in rows:
        if err: print(e["cond"],e["voice"][0],"|",e["ref"],"=>"," ".join(f"{w}({p:.2f})" if p<.85 or b else w for (w,p),b in zip(e["words"],bad)))
