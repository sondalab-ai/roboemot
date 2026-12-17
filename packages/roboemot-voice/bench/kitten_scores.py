"""How sure the recognizer was of each word: the lowest probability of the tokens that make it up."""
import re, torch
TAG=re.compile(r"\[[^\[\]]*\]")
WORD=re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
def wrap(asr):
    real=asr.model.generate
    def generate(*a,**k):
        r=real(*a,**k,output_scores=True); asr.last=r; return r
    asr.model.generate=generate
def listen(asr,samples,rate,language):
    r=asr.transcribe_detailed((samples,rate),language=language)[0]; g=asr.last
    steps=len(g.scores); ids=g.sequences[0,-steps:].tolist()
    tok=asr.processor.tokenizer; probs=[]
    for s,t in zip(g.scores,ids):
        p=torch.softmax(s[0].float(),-1); top=torch.topk(p,20)
        same=tok.decode([t]).strip().lower()  # "Mi", "mi" and " mi" are the same word to a listener
        probs.append(sum(v for v,i in zip(top.values.tolist(),top.indices.tolist()) if tok.decode([i]).strip().lower()==same) if same else p[t].item())
    raw=""; chars=[]
    for n in range(steps):
        text=tok.decode(ids[:n+1],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        chars+= [probs[n]]*(len(text)-len(raw)) if len(text)>len(raw) else []; raw=text
    mask=list(raw)
    for m in TAG.finditer(raw): mask[m.start():m.end()]=" "*(m.end()-m.start())
    masked="".join(mask); words=[]; at=0
    for w in WORD.finditer(r.text):
        k=masked.find(w[0],at)
        if k<0: words.append((w[0],1.0)); continue
        words.append((w[0],min(chars[k:k+len(w[0])] or [1.0]))); at=k+len(w[0])
    return dict(hyp=r.text.strip(),raw=raw,words=words)
