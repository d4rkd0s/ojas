import time, sys, mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten
class Block(nn.Module):
    def __init__(s,d,h):
        super().__init__(); s.n1=nn.RMSNorm(d); s.att=nn.MultiHeadAttention(d,h,bias=False); s.n2=nn.RMSNorm(d)
        s.f1=nn.Linear(d,4*d,bias=False); s.f2=nn.Linear(4*d,d,bias=False)
    def __call__(s,x,m):
        y=s.n1(x); x=x+s.att(y,y,y,m); return x+s.f2(nn.gelu(s.f1(s.n2(x))))
class GPT(nn.Module):
    def __init__(s,V,d,L,h):
        super().__init__(); s.emb=nn.Embedding(V,d); s.blocks=[Block(d,h) for _ in range(L)]; s.n=nn.RMSNorm(d); s.out=nn.Linear(d,V,bias=False)
    def __call__(s,x):
        m=nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1]).astype(mx.bfloat16 if DT==mx.bfloat16 else mx.float32)
        h=s.emb(x)
        for b in s.blocks: h=b(h,m)
        return s.out(s.n(h))
V,d,L,h,B,T,DT=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),(mx.bfloat16 if sys.argv[7]=="bf16" else mx.float32)
model=GPT(V,d,L,h); model.set_dtype(DT)
n=sum(v.size for _,v in tree_flatten(model.parameters())); ne=V*d*2
opt=optim.AdamW(1e-3)
def lossf(m,x,y): return nn.losses.cross_entropy(m(x).astype(mx.float32),y).mean()
lg=nn.value_and_grad(model,lossf)
def step(x,y):
    l,g=lg(model,x,y); opt.update(model,g); return l
x=mx.random.randint(0,V,(B,T)); y=mx.random.randint(0,V,(B,T))
for _ in range(1): l=step(x,y); mx.eval(l,model.parameters(),opt.state)
N=3; t=time.time()
for _ in range(N): l=step(x,y); mx.eval(l,model.parameters(),opt.state)
dt=time.time()-t; tps=N*B*T/dt
print(f"params={n/1e6:.1f}M nonemb={(n-ne)/1e6:.1f}M dtype={sys.argv[7]} B={B} T={T} tok/s={tps:.0f} peakGB={mx.get_peak_memory()/1e9:.2f} TFLOPs~{6*n*tps/1e12:.2f}")
