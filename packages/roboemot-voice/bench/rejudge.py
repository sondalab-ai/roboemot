"""Judge saved answers again. Usage: rejudge.py S NAME..."""
import sys,json,re,asyncio,collections,httpx; S=sys.argv[1]; sys.path[:0]=["."]
JUDGE=open(S+"/heard/ask.py",encoding="utf8").read().split('JUDGE="""')[1].split('"""')[0]
async def main():
    async with httpx.AsyncClient(timeout=120) as c:
        sem=asyncio.Semaphore(2)
        for name in sys.argv[2:]:
            R=json.load(open(f"{S}/heard/{name}.json",encoding="utf8"))
            async def one(r):
                async with sem:
                    hyp=re.sub(r"\(\?\)","",r["sent"])
                    j=(await c.post("http://127.0.0.1:8899/v1/chat/completions",json={"model":"default","temperature":0,"max_tokens":12,"chat_template_kwargs":{"enable_thinking":False},
                        "messages":[{"role":"user","content":JUDGE.format(ref=r["ref"],hyp=hyp,reply=r["reply"])}]})).json()["choices"][0]["message"]["content"]
                    m=re.search(r"RIGHT|ASKED|WRONG",j.upper()); r["judge"]=m[0] if m else "?"+j[:20]
            await asyncio.gather(*map(one,R))
            json.dump(R,open(f"{S}/heard/{name}.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
            for k in ("misheard","heard right"): print(name,k,dict(collections.Counter(r["judge"] for r in R if r["kind"]==k)))
asyncio.run(main())
