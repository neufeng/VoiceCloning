import os,sys,time,resource,json
os.environ['HF_HUB_OFFLINE']='1'
from pathlib import Path
import mlx.core as mx,numpy as np,soundfile as sf
from mlx_audio.tts.utils import load_model
name=sys.argv[1]
q=name=='Qwen'
home=Path.cwd()
out=home/'comparison-more'
lines=['谁也没想到，哪吒刚一转身，身后的大门就关上了。','他屏住呼吸，听见门外传来三声轻响。','奇怪，明明没有人，那盏灯怎么又亮了？']
mx.random.seed(57)
t=time.perf_counter()
model=load_model(str(home/('model' if q else 'VoxCPM2-8bit')))
load=time.perf_counter()-t
print(name,load,flush=True)
rows=[]
for v in 'qiaofeng bainiangzi tangbohu rongmomo duanyu ziwei'.split():
 p=home/'voices'/v
 a=str(p/'ref.wav')
 txt=(p/'ref.txt').read_text().strip()
 kw=dict(ref_audio=mx.array(sf.read(a,dtype='float32')[0]),ref_text=txt,temperature=.65,lang_code='chinese',max_tokens=200) if q else dict(ref_audio=a,prompt_audio=a,prompt_text=txt,max_tokens=130)
 clips=[]
 for i,line in enumerate(lines):
  mx.random.seed(57+i)
  t=time.perf_counter()
  chunks=list(model.generate(text=line,**kw))
  x=np.concatenate([np.asarray(c.audio).flatten() for c in chunks])
  dt=time.perf_counter()-t
  rate=chunks[0].sample_rate
  assert np.isfinite(x).all() and abs(x).max()>.001
  clips.append(x*(.92/abs(x).max()))
  rows.append([v,line,dt,len(x)/rate,rate])
  print(rows[-1],flush=True)
  if i<2: clips.append(np.zeros(int(rate*.32)))
 sf.write(out/f'{v}-{name}.wav',np.concatenate(clips),rate)
r=dict(load=load,mlx=mx.get_peak_memory()/2**30,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**30,rows=rows)
print(r['mlx'],r['rss'])
(out/f'{name}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
