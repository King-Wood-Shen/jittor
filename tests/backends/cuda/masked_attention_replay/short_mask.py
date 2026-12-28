import ctypes,jittor as jt
from pathlib import Path
w=Path(__file__).resolve().parent
import torch
assert issubclass(torch.Tensor,jt.Var)
lib=ctypes.CDLL(str(w/'padded.so'))
fn=lib.run_attention
fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*17
fn.restype=ctypes.c_int
def apply_kernel(q,k,v,mask,y,dy=None):
 batch,m,width=q.shape
 n=k.shape[1]
 assert q.shape==y.shape and k.shape==v.shape and k.shape[0]==batch and k.shape[2]==width==64
 assert tuple(mask.shape)==(batch,m,n) and mask.dtype==torch.uint8
 assert 0<n<=256 and 0<m<=256 and 0<batch<=128
 assert all(t.dtype==torch.bfloat16 for t in (q,k,v,y))
 padded=(n+63)//64*64
 def allocate(size,dtype=torch.bfloat16):return torch.empty(size,dtype=dtype,device='cuda')
 rows=batch*m
 grads=[None]*3
 tail=[None,allocate(rows*padded),allocate(batch*padded*width)]
 if dy is not None:
  assert dy.shape==q.shape and dy.dtype==q.dtype
  grads=[allocate(t.shape) for t in (q,k,v)]
  mp=(m+63)//64*64
  tail=[allocate(rows*n),allocate(batch*max(m*padded,mp*n)),allocate(batch*max(padded,mp)*width)]
 scratch=[allocate(size,torch.float32) for size in (rows*n,rows,rows,rows*max(n,width))]
 tensors=[q,k,v,mask,y,dy,*grads,*scratch,allocate(rows*n),*tail]
 assert len(tensors)==17 and all(t is None or (t.is_cuda and t.is_contiguous()) for t in tensors)
 jt.sync_all(True)
 ptrs=[None if t is None else t.data_ptr() for t in tensors]
 assert len({p for p in ptrs if p})==sum(t is not None for t in tensors)
 code=fn(batch,m,n,width,*ptrs)
 if code:raise RuntimeError(('attention',code))
 return tuple(grads)
class Masked(jt.Function):
 def __init__(self,mask):
  super().__init__()
  self.mask=mask
 def execute(self,q,k,v):
  self.y=torch.empty_like(q)
  self.inputs=q,k,v
  apply_kernel(q,k,v,self.mask,self.y)
  self.y.requires_grad_(any(t.requires_grad for t in self.inputs))
  return self.y
 def grad(self,dy):
  return apply_kernel(*self.inputs,self.mask,self.y,dy.contiguous())


def supported(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False,**kwargs):
 if kwargs or dropout_p or is_causal or enable_gqa or scale not in (None,0.125):return False
 if attn_mask is None or attn_mask.dtype!=torch.bool or not attn_mask.is_cuda:return False
 if not all(t.is_cuda and t.dtype==torch.bfloat16 and t.device==attn_mask.device and len(t.shape)==4 for t in (q,k,v)):return False
 b,h,m,d=q.shape
 if not (0<b*h<=128 and h==14 and d==64 and 0<m<=256):return False
 if not all(tuple(t.shape)==(b,h,m,d) for t in (k,v)):return False
 return tuple(attn_mask.shape) in ((b,1,m,m),(b,h,m,m))


def dispatch(original):
 def attention(query,key,value,attn_mask=None,dropout_p=0.,is_causal=False,scale=None,enable_gqa=False,**kwargs):
  args=(query,key,value,attn_mask,dropout_p,is_causal,scale,enable_gqa)
  if not supported(*args,**kwargs):
   return original(*args,**kwargs)
  b,h,m,d=query.shape
  mask=attn_mask.expand(b,h,m,m).to(dtype=torch.uint8).contiguous().reshape(b*h,m,m)
  xs=[t.contiguous().reshape(b*h,m,d) for t in (query,key,value)]
  return Masked(mask)(*xs).reshape(b,h,m,d)
 return attention
