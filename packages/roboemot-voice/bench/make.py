"""Both voices say every line; the recognizer hears each clean, with noise and over a phone line. Usage: make.py S"""
import sys,io,json,httpx,numpy as np,soundfile as sf,random
S=sys.argv[1]; sys.path[:0]=[".",S+"/heard"]; port=open(S+"/cut/port").read()
import lines, voice_service.higgs as H
from voice_service.config import Settings; from voice_service.speech import Speech
h=H.Higgs.__new__(H.Higgs); h.transcripts=json.loads((H.RECORDINGS/"voices.json").read_text("utf-8")); h.human={}
rng=np.random.default_rng(7); random.seed(7)
def say(text,language,voice,tone):
    c,t=h.recording(tone,language,voice)
    for _ in range(3):
        r=httpx.post(f"http://127.0.0.1:{port}/v1/audio/speech",json={"model":"higgs","input":h.markup(tone,text,"expressive",0),"voice_ref":c,"reference_text":t,"options":{**H.SAMPLING,"max_tokens":int((len(text)/8+4)*25)}},timeout=120)
        if r.status_code==200: return sf.read(io.BytesIO(r.content),dtype="float32",always_2d=True)[0].mean(1)
def noisy(x,snr):
    p=np.mean(x**2); n=rng.standard_normal(len(x)).astype(np.float32); return x+n*np.sqrt(p/10**(snr/10))
def phone(x,rate=24000):
    f=np.fft.rfft(x); fr=np.fft.rfftfreq(len(x),1/rate); f[(fr<300)|(fr>3400)]=0; y=np.fft.irfft(f,len(x)).astype(np.float32)
    y=y[::3]; y=np.round(y*128)/128  # 8 kHz and coarse, like a bad line
    return noisy(y,20),8000
import kitten_scores as K
sp=Speech.__new__(Speech); from kittenml import KittenASR; asr=KittenASR(Settings().asr_model,device="cuda"); K.wrap(asr)
out=[]
for language,group in (("Italian",lines.IT),("English",lines.EN)):
    for i,text in enumerate(group):
        for voice in H.VOICES:
            tone=random.choice(["calm","calm","joyful","tender","sad","excited"])
            x=say(text,language,voice,tone)
            if x is None: print("failed",text); continue
            sf.write(f"{S}/heard/wav/{language[:2]}{i:02d}{voice[0]}.wav",x,24000)
            for cond,(y,rate) in (("clean",(x,24000)),("noise",(noisy(x,5),24000)),("phone",phone(x))):
                r=K.listen(asr,y,rate,language)
                out.append(dict(language=language,line=i,voice=voice,tone=tone,cond=cond,ref=text,**r))
        print(language,i,flush=True)
json.dump(out,open(S+"/heard/heard2.json","w",encoding="utf8"),ensure_ascii=False,indent=0)
