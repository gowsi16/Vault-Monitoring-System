import onnx,cv2,numpy as np
src='models/osnet_x0_25_msmt17.onnx'
m=onnx.load(src)
g=m.graph
for t in [g.input[0],g.output[0]]:
 t.type.tensor_type.shape.dim[0].dim_value=1
i=next(i for i,n in enumerate(g.node) if n.op_type=='GlobalAveragePool' and n.output[0]=='1035')
del g.node[i+1:-3]
g.node.insert(i+1,onnx.helper.make_node('Flatten',['1035'],['1043'],axis=1))
onnx.checker.check_model(m)
onnx.save(m,'models/osnet.onnx')
x=np.random.default_rng(4).normal(size=(16,3,256,128)).astype('f')
def run(path,x):
 net=cv2.dnn.readNet(path)
 net.setInput(x)
 return net.forward()[0]
print(np.max(abs(run(src,x)-run('models/osnet.onnx',x[:1]))))
