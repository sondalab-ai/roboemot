"""Compare recognisers. Usage: tally.py NAME... [-v]"""
import sys,os,json,re,difflib; B=os.path.dirname(os.path.abspath(__file__))
W=re.compile(r"[^\W_]+(?:['’][^\W_]+)*"); n=lambda w: re.sub(r"[’']","'",w.lower())
def harmless(ref,hyp):
    j=lambda x: re.sub(r"\W","","".join(n(w) for w in W.findall(x))).replace("mom","mum")
    return j(ref)==j(hyp) or bool(re.search(r"\d",hyp)) and len(W.findall(ref))==len(W.findall(hyp))
def wer(ref,hyp):
    r=[n(w) for w in W.findall(ref)]; h=[n(w) for w in W.findall(hyp)]
    m=sum(b.size for b in difflib.SequenceMatcher(None,r,h,autojunk=False).get_matching_blocks()); return len(r)-m+max(0,len(h)-m),len(r)
names=[a for a in sys.argv[1:] if not a.startswith("-")]; D={k:json.load(open(f"{B}/{k}.json",encoding="utf8")) for k in names}
for k,d in D.items():
    print(f"\n{k}: {d['model']}  load {d['load_s']} s, {d['per_utterance_s']} s per line, GPU peak {d['gpu_peak_gb']} GB")
    for cond in ("clean","noise","phone",None):
        R=[r for r in d["results"] if cond in (None,r["cond"])]
        bad=[r for r in R if not harmless(r["ref"],r["hyp"])]; e=t=0
        for r in R: a,b=wer(r["ref"],r["hyp"]); e+=a; t+=b
        print(f"  {cond or 'all':6} harmful mistakes {len(bad):3}/{len(R)}  word errors {100*e/t:4.1f}%")
if "-v" in sys.argv and len(names)==2:
    a,b=(D[k]["results"] for k in names)
    for x,y in zip(a,b):
        ha,hb=harmless(x["ref"],x["hyp"]),harmless(y["ref"],y["hyp"])
        if ha!=hb: print(("FIXED " if hb else "BROKE ")+y["cond"],y["voice"],"|",x["ref"],"|",x["hyp"],"=>",y["hyp"])
