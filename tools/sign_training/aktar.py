"""sd -> server/sign_read.onnx (torch ortaminda)"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); adi=sys.argv[1]; sys.argv=["x"]
from egit2 import *
m=ag(len(CLASSES)); m.load_state_dict(torch.load(D+adi+".sd",weights_only=True)); m.eval()
torch.onnx.export(m,torch.rand(2,3,64,64),r"../../server/sign_read.onnx",input_names=["x"],output_names=["z"],dynamic_axes={"x":{0:"n"},"z":{0:"n"}},opset_version=17)
