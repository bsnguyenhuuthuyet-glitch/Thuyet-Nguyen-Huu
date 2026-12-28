import numpy as np
import json,wave,subprocess,os,re,difflib,unicodedata,time
from piper import PiperVoice,SynthesisConfig
from faster_whisper import WhisperModel
d=json.load(open('tao-giong/cau.json'));os.makedirs('w',exist_ok=True)
ks=[k for i,k in enumerate(d) if i%14==0]
m=WhisperModel('large-v3-turbo',compute_type='int8',cpu_threads=4)
D='không một hai ba bốn năm sáu bảy tám chín'.split()
def g(s):
    s=unicodedata.normalize('NFC',s).lower()
    return re.sub(r'[^\w ]','',s).split()
r={}
for ten,f,l in[('vais-cham','vi_VN-vais1000-medium',1.45),('vais-rat-cham','vi_VN-vais1000-medium',1.8),('25h-cham','vi_VN-25hours_single-low',1.3)]:
    v=PiperVoice.load(f+'.onnx');q=[]
    for k in ks:
        x=d[k];p=f'w/{ten}-{k}.wav'
        with wave.open(p,'wb') as h: v.synthesize_wav(x['noi'],h,syn_config=SynthesisConfig(length_scale=l))
        a=np.frombuffer(subprocess.run(['ffmpeg','-loglevel','error','-i',p,'-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
        s=' '.join(z.text for z in m.transcribe(a,language='vi',beam_size=2)[0]).strip()
        q.append([round(difflib.SequenceMatcher(None,g(x['noi']),g(s)).ratio(),2),x['noi'],s,round(len(a)/16000,1)])
    r[ten]=q;print(ten,sum(z[0] for z in q)/len(q),flush=True)
json.dump(r,open('tao-giong/thu.json','w'),ensure_ascii=False,indent=0)
