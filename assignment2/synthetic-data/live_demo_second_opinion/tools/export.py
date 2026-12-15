import torch,torch.nn as nn,glob,os,re,numpy as np,onnx
from torchvision import models
from onnx import numpy_helper,helper,TensorProto
class M(nn.Module):
    def __init__(s):
        super().__init__();b=models.densenet121(weights=None);b.classifier=nn.Identity();s.backbone=b
        s.meta_net=nn.Sequential(nn.Linear(6,32),nn.BatchNorm1d(32),nn.SiLU(),nn.Dropout(.2),nn.Linear(32,32),nn.SiLU())
        s.head=nn.Sequential(nn.Linear(1056,256),nn.BatchNorm1d(256),nn.SiLU(),nn.Dropout(.3),nn.Linear(256,1))
    def forward(s,x,m): return torch.sigmoid(s.head(torch.cat([s.backbone(x),s.meta_net(m)],1))).squeeze(1)
info=[]
for f in sorted(glob.glob('/mnt/user-data/uploads/*_best.pt')):
    if 'multilabel' in f: continue
    ck=torch.load(f,map_location='cpu',weights_only=False);m=M();m.load_state_dict(ck['model_state']);m.eval()
    key=re.sub(r'^[0-9a-f]{8}-','',os.path.basename(f)).replace('_best.pt','')
    out=f'models/{key}.f32.onnx'
    torch.onnx.export(m,(torch.zeros(1,3,224,224),torch.zeros(1,6)),out,input_names=['img','meta'],output_names=['p'],opset_version=17,do_constant_folding=True,dynamo=False)
    info.append(dict(key=key,label=ck['label'],scope=ck['source_scope'],auc=float(ck['val_auc']),acc_t=float(ck['best_acc_thresh']),bal_t=float(ck['best_bal_thresh'])))
    print(key,os.path.getsize(out)//1e6)
import json;json.dump(info,open('models/info.json','w'),indent=1)
