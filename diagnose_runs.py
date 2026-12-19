import torch,math
from model import RegisterViT
from diffusion import sample
from torchvision.datasets import MNIST
from torchvision.utils import save_image
torch.set_num_threads(6)
torch.set_grad_enabled(False)
ds=MNIST("data",train=False)
X=ds.data[:,None].float()/127.5-1
Y=ds.targets
mu=torch.stack([X[Y==i].mean(0) for i in range(10)])
x=X[:64]; y=Y[:64]
torch.manual_seed(42)
e=torch.randn_like(x)
net=RegisterViT().eval()
def mse(x):return round(x.square().mean().item(),6)
def f(x,t,y=y):return net(x,torch.full((len(x),),float(t)),y)
a=math.cos(math.pi*.375); b=math.sin(math.pi*.375)
rows=[]
print("class var",mse(X-mu[Y]),"global",mse(X-X.mean(0)),"floors",a*a*mse(X-mu[Y]),"stroke",float((x>0).float().mean()))
for m in ['one','two']:
 ck=torch.load('runs/'+m+'/last.pt',map_location='cpu',weights_only=True)
 print(m,ck['epoch'],ck['tb'],ck['weight'],next(iter(ck['opt']['state'].values()))['step'])
 for mode in ['ema','net']:
  net.load_state_dict(ck[mode])
  z=f(e,1)
  r=(z-(b*e if m=='one' else 0))/a
  print(mode,'boundary vs class/global',mse(r-mu[y]),mse(r-X.mean(0)),'label rms',mse((z-f(e,1,(y+1)%10))/a)**.5)

  for t in [.1875,.375,.5625,.75]:
   c=math.cos(math.pi*t/2);s=math.sin(math.pi*t/2)
   u=c*x+s*e
   p=f(u,t)
   clean=(u-s*p)/c
   print(t,'eps,raw,clip,fg,bg,wrong_eps',mse(p-e),mse(clean-x),mse(clean.clamp(-1,1)-x),mse((clean-x)[x>0]),mse((clean-x)[x<=0]),mse(f(u,t,(y+1)%10)-e))

  gen=sample(net,y,.75,5,42,m)[-1]
  labels=torch.arange(10)
  def fixed(digit):
   return sample(net,torch.tensor([digit]),.75,5,42,m)[-1]
  same=torch.cat([fixed(i) for i in range(10)])
  rows.append(same)
  print("fixed label pixel sd",same.std(0).mean().item())
  print('gen white',float((gen>0).float().mean()),'class match',float((torch.cdist(gen.flatten(1),mu.flatten(1)).argmin(1)==y).float().mean()))
from PIL import Image,ImageDraw,ImageFont
img=Image.new("RGB",(940,405),"#122036")
draw=ImageDraw.Draw(img)
font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",19)
for i in range(10):
 draw.text((189+75*i,17),str(i),font=font,fill="white")
for j,name in enumerate(["One Noise   EMA","One Noise   Net","Two Noise   EMA","Two Noise   Net"]):
 draw.text((10,77+j*85),name,font=font,fill="#a0e3dd")
 for i,item in enumerate(rows[j]):
  tile=Image.fromarray(((item[0]+1)*127.5).clamp(0,255).byte().numpy()).resize((70,70),0)
  img.paste(tile,(159+i*75,52+j*85))
img.save("runs/figures/label_test.png")
