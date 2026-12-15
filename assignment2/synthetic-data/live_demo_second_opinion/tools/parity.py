import onnxruntime as ort,numpy as np,glob,json
from PIL import Image
info=json.load(open('models/info.json'))
imgs=sorted(glob.glob('/home/claude/pres/assets/ill/*o.jpg'))[:12]+['/home/claude/pres/assets/healthy_0.png','/home/claude/pres/assets/real0.jpg']
def prep(p):
    a=np.asarray(Image.open(p).convert('RGB').resize((224,224),Image.BILINEAR)).astype(np.float32)/255
    a=(a-[0.485,0.456,0.406])/[0.229,0.224,0.225];return a.transpose(2,0,1)[None].astype(np.float32)
X=np.concatenate([prep(p) for p in imgs]);M=np.tile(np.array([[0.6,1,0,1,1,0]],np.float32),(len(imgs),1))
worst=0
for d in info:
    k=d['key'];a=ort.InferenceSession(f'models/{k}.f32.onnx');b=ort.InferenceSession(f'models/{k}.onnx')
    pa=np.concatenate([a.run(None,{'img':X[i:i+1],'meta':M[i:i+1]})[0] for i in range(len(imgs))])
    pb=np.concatenate([b.run(None,{'img':X[i:i+1],'meta':M[i:i+1]})[0] for i in range(len(imgs))])
    e=np.abs(pa-pb).max();worst=max(worst,e);print(f"{k:38s} maxdiff {e:.4f}  example p={pa[:4].round(2)}")
print('worst',worst)
