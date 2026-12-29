import numpy as np, soundfile as sf, onnxruntime as ort, hashlib,json
from scipy.signal import stft,istft,resample_poly
p=json.load(open("params.json"))[hashlib.md5(open("inst.onnx","rb").read()[-10240000:]).hexdigest()]
print(p,flush=True)
s=ort.InferenceSession('inst.onnx',providers=['CPUExecutionProvider'])
x,sr=sf.read('stereo.wav',dtype='float32')
n=p['mdx_n_fft_scale_set']; f=p['mdx_dim_f_set']; t=2**p['mdx_dim_t_set']
kw=dict(nperseg=n,noverlap=n-1024)
z=stft(x.T,**kw)[2]*(n/2)
a=np.stack((z.real,z.imag),axis=1).reshape(4,*z.shape[1:])[:,:f].copy()
a[:,:3]=0
a=np.pad(a,((0,0),(0,0),(64,t)))
y=np.zeros_like(a);w=np.zeros(a.shape[-1]);win=np.hanning(t)
for i in range(0,z.shape[-1],t//2):
 b=a[None,:,:,i:i+t]
 def run(b): return s.run(None,{s.get_inputs()[0].name:b})[0][0]
 y[:,:,i:i+t]+=(run(b)-run(-b))*0.5*win
 w[i:i+t]+=win
h=slice(64,64+z.shape[-1]);y=y[:,:,h]/w[h]
v=z.copy();v[:,:f]-=(y[::2]+1j*y[1::2])*p['compensate']
v[:,f:]=0
out=istft(v/(n/2),**kw)[1].mean(0)
out=resample_poly(out,80,147)
sf.write('vocals.wav',out*.90/max(abs(out)),24000)
