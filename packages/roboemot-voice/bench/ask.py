"""Gemma answers recognised lines, with or without marks on unsure words; Gemma then judges each answer against what was really said.
Usage: ask.py S OUT THRESHOLD(0 = no marks) [brain.py to use]"""
import sys,json,re,asyncio,dataclasses,difflib,collections,importlib.util; S,out,th=sys.argv[1:4]; th=float(th); sys.path[:0]=["."]
if len(sys.argv)>4:
    import voice_service; spec=importlib.util.spec_from_file_location("voice_service.brain",sys.argv[4]); m=importlib.util.module_from_spec(spec); sys.modules["voice_service.brain"]=m; spec.loader.exec_module(m)
from voice_service.config import Settings; from voice_service.brain import Brain; from voice_service.profile import Profile; from voice_service.memory import Session
import httpx
d=json.load(open("profile.json",encoding="utf8")); d.pop("format"); P=Profile(**d)
extra={"temperature":1.0,"top_p":.95,"top_k":64,"chat_template_kwargs":{"enable_thinking":False}}
s=dataclasses.replace(Settings(),llm_url="http://127.0.0.1:8899/v1",llm_key="",llm_model="default",llm_timeout=300,llm_extra=extra)
D=json.load(open(S+"/heard/heard2.json",encoding="utf8"))
W=re.compile(r"[^\W_]+(?:['’][^\W_]+)*"); n=lambda w: re.sub(r"[’']","'",w.lower())
def harmless(ref,hyp):  # spacing, numbers in digits, mum/mom
    j=lambda x: re.sub(r"\W","","".join(n(w) for w in W.findall(x))).replace("mom","mum")
    return j(ref)==j(hyp) or bool(re.search(r"\d",hyp)) and len(W.findall(ref))==len(W.findall(hyp))
def marked(e,th):
    return " ".join(f"{w}(?)" if p<th else w for w,p in e["words"]) if th else e["hyp"]
cases=[e for e in D if not harmless(e["ref"],e["hyp"])]                       # misheard in earnest
clean=[e for e in D if e["ref"]==e["hyp"] or harmless(e["ref"],e["hyp"])]
flag=[e for e in clean if any(p<.5 for _,p in e["words"])][:30]             # heard right, but a word looks unsure
JUDGE="""The person said: "{ref}"
A speech recogniser passed on: "{hyp}"
The assistant answered: "{reply}"
Pick one word. RIGHT: the answer fits what the person really said. ASKED: it asks them to repeat or checks what they meant. WRONG: it answers a different meaning, or treats a misheard word as real."""
async def main():
    b=Brain(s); sem=asyncio.Semaphore(2); R=[]
    async def one(kind,e):
        async with sem:
            q=Brain.question(marked(e,th),["neutral"],e["language"]); ses=Session(0); r=[]
            async for x in b.passages(q,ses,P,[],eager=True): r.append(x)
            reply=" ".join(x.text for x in r)
            j=(await b.http.post(s.llm_url+"/chat/completions",json={"model":"default","temperature":0,"max_tokens":5,"chat_template_kwargs":{"enable_thinking":False},
               "messages":[{"role":"user","content":JUDGE.format(ref=e["ref"],hyp=e["hyp"],reply=reply)}]})).json()["choices"][0]["message"]["content"].strip().upper()
            R.append(dict(kind=kind,ref=e["ref"],sent=marked(e,th),reply=reply,judge=(re.search(r"RIGHT|ASKED|WRONG",j) or [j])[0]))
            json.dump(R,open(f"{S}/heard/{out}.part.json","w",encoding="utf8"),ensure_ascii=False)
    await asyncio.gather(*(one("misheard",e) for e in cases),*(one("heard right",e) for e in flag))
    json.dump(R,open(f"{S}/heard/{out}.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
    for k in ("misheard","heard right"):
        c=collections.Counter(r["judge"] for r in R if r["kind"]==k); print(out,k,dict(c))
asyncio.run(main())
