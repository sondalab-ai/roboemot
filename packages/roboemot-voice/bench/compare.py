"""Run a recogniser over the 200 recordings, each clean, with noise and over a phone line. Usage: compare.py MODEL OUT"""
import sys,os,json,time,glob,re,numpy as np,soundfile as sf,torch
B=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,B); model,out=sys.argv[1:3]
import lines
from kittenml import KittenASR
rng=np.random.default_rng(7)
def noisy(x,snr):
    p=np.mean(x**2); n=rng.standard_normal(len(x)).astype(np.float32); return x+n*np.sqrt(p/10**(snr/10))
def phone(x,rate=24000):
    f=np.fft.rfft(x); fr=np.fft.rfftfreq(len(x),1/rate); f[(fr<300)|(fr>3400)]=0; y=np.fft.irfft(f,len(x)).astype(np.float32)
    y=y[::3]; y=np.round(y*128)/128; return noisy(y,20),8000
torch.cuda.reset_peak_memory_stats(); t=time.perf_counter(); asr=KittenASR(model,device="cuda"); load=time.perf_counter()-t
R=[]; spent=0
for f in sorted(glob.glob(B+"/recordings/*.wav")):
    name=os.path.basename(f); language={"It":"Italian","En":"English"}[name[:2]]; i=int(name[2:4]); voice=name[4]
    x,_=sf.read(f,dtype="float32"); ref=(lines.IT if language=="Italian" else lines.EN)[i]
    for cond,(y,rate) in (("clean",(x,24000)),("noise",(noisy(x,5),24000)),("phone",phone(x))):
        t=time.perf_counter(); r=asr.transcribe_detailed((y,rate),language=language)[0]; spent+=time.perf_counter()-t
        R.append(dict(language=language,line=i,voice=voice,cond=cond,ref=ref,hyp=r.text.strip(),
                      emotions=[s["tag"] for s in r.emotions],sounds=[w.get("nv-event") for w in r.word_annotations if w.get("nv-event")]))
json.dump(dict(model=model,load_s=round(load,1),per_utterance_s=round(spent/len(R),3),gpu_peak_gb=round(torch.cuda.max_memory_allocated()/1e9,2),results=R),
          open(f"{B}/{out}.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
print(out,"done",len(R),"in",round(spent),"s")
