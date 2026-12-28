import numpy as np
import json,wave,subprocess,os,re,difflib,unicodedata
from piper import PiperVoice,SynthesisConfig
d=json.load(open('tao-giong/cau.json'));os.makedirs('am',exist_ok=True);os.makedirs('w',exist_ok=True)
v=PiperVoice.load('vi_VN-vais1000-medium.onnx')
def tocdo(t):
    n=len(t.split())
    return 1.9 if n<=2 else 1.7 if n<=5 else 1.45
for k,x in d.items():
    with wave.open(f'w/{k}.wav','wb') as f: v.synthesize_wav(x['noi'],f,syn_config=SynthesisConfig(length_scale=tocdo(x['noi']),noise_scale=0.5,noise_w_scale=0.6))
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',f'w/{k}.wav','-af','loudnorm=I=-16:TP=-1.5,apad=pad_dur=0.25','-ac','1','-ar','22050','-b:a','40k',f'am/{k}.mp3'],check=True)
# Nhận dạng ngược lại để phát hiện câu đọc sai
import torch
from transformers import pipeline
torch.set_num_threads(4)
m=pipeline('automatic-speech-recognition',model='vinai/PhoWhisper-small',device='cpu')
def g(s): return re.sub(r'[^\w ]','',unicodedata.normalize('NFC',s).lower()).split()
r=[]
for k,x in d.items():
    a=np.frombuffer(subprocess.run(['ffmpeg','-loglevel','error','-i',f'am/{k}.mp3','-ac','1','-ar','16000','-f','f32le','-'],capture_output=True,check=True).stdout,np.float32)
    s=m({'raw':a.copy(),'sampling_rate':16000})['text'].strip()
    r.append({'k':k,'noi':x['noi'],'nghe':s,'giay':round(len(a)/16000,1),'giong':round(difflib.SequenceMatcher(None,g(x['noi']),g(s)).ratio(),2)})
json.dump(sorted(r,key=lambda a:a['giong']),open('tao-giong/bao-cao.json','w'),ensure_ascii=False,indent=0)
