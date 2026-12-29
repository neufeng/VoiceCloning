import os
os.environ['HF_HUB_OFFLINE']='1'
import mlx.core as mx, numpy as np, soundfile as sf
from mlx_audio.tts.utils import load_model
mx.random.seed(57)
m=load_model(os.path.abspath("model"))
print("Loaded",flush=True)
line="话说陈塘关外，一夜之间，海水倒流。李靖登上城楼，举目一望，只见万丈波涛之中，竟有一个孩子，正踏浪而来。"
ref=open("ref.txt").read().strip()
for g in m.generate(text=line,lang_code="chinese",ref_audio=mx.array(sf.read("ref.wav",dtype="float32")[0]),ref_text=ref,temperature=0.65,max_tokens=420):
 a=np.asarray(g.audio).flatten()
 assert np.isfinite(a).all()
 print(len(a)/g.sample_rate,flush=True)
 sf.write("demo.wav",a*.92/np.max(np.abs(a)),g.sample_rate)
