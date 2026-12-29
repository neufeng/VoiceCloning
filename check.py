import mlx_whisper,sys
for f in sys.argv[1:]:
 r=mlx_whisper.transcribe(f,path_or_hf_repo="./asr",language="zh",word_timestamps=True)
 print(f,r["text"])
 for s in r["segments"]: print(s['start'],s['end'],s['text'])
