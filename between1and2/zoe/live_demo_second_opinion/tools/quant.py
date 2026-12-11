import onnx,numpy as np,glob,os
from onnx import numpy_helper,helper
for f in sorted(glob.glob('models/*.f32.onnx')):
    m=onnx.load(f);g=m.graph;new_inits=[];dq=[]
    for init in list(g.initializer):
        W=numpy_helper.to_array(init)
        if W.dtype!=np.float32 or W.ndim<2 or W.size<2048: new_inits.append(init);continue
        C=W.shape[0];flat=W.reshape(C,-1);s=np.abs(flat).max(1)/127.0;s[s==0]=1e-8
        q=np.clip(np.round(flat/s[:,None]),-127,127).astype(np.int8).reshape(W.shape)
        n=init.name
        new_inits+= [numpy_helper.from_array(q,n+'_q'),numpy_helper.from_array(s.astype(np.float32),n+'_s'),numpy_helper.from_array(np.zeros(C,np.int8),n+'_z')]
        dq.append(helper.make_node('DequantizeLinear',[n+'_q',n+'_s',n+'_z'],[n],axis=0,name=n+'_dq'))
    del g.initializer[:];g.initializer.extend(new_inits)
    nodes=list(g.node);del g.node[:];g.node.extend(dq+nodes)
    out=f.replace('.f32.onnx','.onnx');onnx.save(m,out);onnx.checker.check_model(out)
    print(os.path.basename(out),round(os.path.getsize(out)/1e6,2))
