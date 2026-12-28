import numpy as np
import json,wave,subprocess,os,re,difflib,unicodedata
from piper import PiperVoice,SynthesisConfig
from faster_whisper import WhisperModel
d=json.load(open('tao-giong/cau.json'));qt=set(json.load(open('tao-giong/quan-trong.json')))
os.makedirs('am',exist_ok=True);os.makedirs('w',exist_ok=True)
v=PiperVoice.load('vi_VN-vais1000-medium.onnx')
def noi(k,l):
    with wave.open(f'w/{k}.wav','wb') as f: v.synthesize_wav(d[k]['noi'],f,syn_config=SynthesisConfig(length_scale=l))
def ghi(k): subprocess.run(['ffmpeg','-y','-loglevel','error','-i',f'w/{k}.wav','-af','volume=1.5,alimiter=limit=0.9,adelay=60,apad=pad_dur=0.3','-ac','1','-ar','22050','-b:a','40k',f'am/{k}.mp3'],check=True)
m=WhisperModel('large-v3-turbo',compute_type='int8',cpu_threads=4)
def g(s): return re.sub(r'[^\w ]','',unicodedata.normalize('NFC',s).lower()).split()
def nghe(k):
    a=np.frombuffer(subprocess.run(['ffmpeg','-loglevel','error','-i',f'w/{k}.wav','-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
    s=' '.join(z.text for z in m.transcribe(a,language='vi',beam_size=2)[0]).strip()
    return difflib.SequenceMatcher(None,g(d[k]['noi']),g(s)).ratio(),s
r=[]
# Có chi-tao.json thì chỉ tạo lại các câu trong đó
ct=json.load(open('tao-giong/chi-tao.json')) if os.path.exists('tao-giong/chi-tao.json') else d
for k in ct:
    tot=1.45 if len(d[k]['noi'].split())>5 else 1.75
    noi(k,tot);ghi(k)
    if k in qt or len(ct)<50:
        e,s=nghe(k)
        if e<.75:
            for l in(1.6,1.9):
                noi(k,l);e2,s2=nghe(k)
                if e2>e: e,s=e2,s2;ghi(k)
        r.append([round(e,2),k,d[k]['noi'],s])
json.dump(sorted(r),open('tao-giong/bao-cao.json','w'),ensure_ascii=False,indent=0)
