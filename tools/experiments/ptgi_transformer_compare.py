"""Compare identical PTGI camera paths using independent raw-radiance observations.
Requires NumPy. Inputs are produced by ptgi_transformer_capture.cjs.
Usage: python3 ptgi_transformer_compare.py OUTPUT_DIR PREFIX VARIANT SceneName [SceneName...]
PREFIX is e.g. audit, folders PREFIX-denoised-SceneName and PREFIX-VARIANT-SceneName.
"""
import numpy as np
import sys, json, gzip
from pathlib import Path
P = Path(sys.argv[1])
prefix = sys.argv[2]
variant = sys.argv[3]
L = np.array([.2126,.7152,.0722], np.float32)

def read(name):
 d=P/name; j=json.load(open(d/'meta.json')); rows=j['rows']; r=rows[0]
 return [np.frombuffer(gzip.open(d/f'f{r["i"]}.bin.gz','rb').read(),np.float32).reshape(r['h'],r['w'],-1,4).copy() for r in rows],rows


def targets(frames,rows,idx,indices):
 a=frames[idx]; h,w=a.shape[:2]; pos=a[:,:,2,:].copy(); pos[:,:,3]=1; p=a[:,:,2,:3]; n=a[:,:,3,:3]; normal=n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-8); valid=a[:,:,2,3]>0; s=np.zeros((h,w,3),np.float32); cnt=np.zeros((h,w),np.float32)
 # Match same world surface, within ~one captured sample footprint. Cross-frame only.
 for j in indices:
  b=frames[j]; r=rows[j]; clip=pos@np.array(r['VP'],np.float32).reshape(4,4); iw=1/np.maximum(clip[:,:,3],1e-8); sx=(clip[:,:,0]*iw+1)*.5*r['full'][0]-.5; sy=(1-clip[:,:,1]*iw)*.5*r['full'][1]-.5; ix=np.clip(np.rint(sx/4),0,w-1).astype(int); iy=np.clip(np.rint(sy/4),0,h-1).astype(int)
  q=b[iy,ix,2,:3]; m=b[iy,ix,3,:3]; m=m/(np.linalg.norm(m,axis=-1,keepdims=True)+1e-8); d=q-p; gap=np.abs(np.sum(d*normal,axis=-1)); camdist=np.linalg.norm(p-np.array(r['pos'][:3]),axis=-1); tol=np.maximum(.012,camdist*.0009); dist=np.linalg.norm(d,axis=-1); coverage=(sx>=-1)&(sx<r['full'][0]+1)&(sy>=-1)&(sy<r['full'][1]+1)&(clip[:,:,3]>0)&(b[iy,ix,2,3]>0)&(b[iy,ix,4,3]>=1)&(np.sum(m*normal,axis=-1)>.98)&(gap<tol)&(dist<(0.008*camdist+.02)); raw=b[iy,ix,4,:3]; ok=valid&coverage&np.all(np.isfinite(raw),axis=-1); s+=np.where(ok[...,None],raw,0); cnt+=ok
 return s/np.maximum(cnt[...,None],1),cnt


def matches(a,b,r):
 h,w=a.shape[:2]; pos=a[:,:,2,:].copy();pos[:,:,3]=1;p=a[:,:,2,:3]; n=a[:,:,3,:3]; normal=n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-8);valid=(a[:,:,2,3]>0)&(a[:,:,0,3]>=1)
 clip=pos@np.array(r['VP'],np.float32).reshape(4,4); iw=1/np.maximum(clip[:,:,3],1e-8); sx=(clip[:,:,0]*iw+1)*.5*r['full'][0]-.5; sy=(1-clip[:,:,1]*iw)*.5*r['full'][1]-.5; ix=np.clip(np.rint(sx/4),0,w-1).astype(int); iy=np.clip(np.rint(sy/4),0,h-1).astype(int)
 q=b[iy,ix,2,:3]; nn=b[iy,ix,3,:3];nn/=np.linalg.norm(nn,axis=-1,keepdims=True)+1e-8;d=q-p;gap=np.abs(np.sum(d*normal,axis=-1));camdist=np.linalg.norm(p-np.array(r['pos'][:3]),axis=-1);tol=np.maximum(.012,camdist*.0009);dist=np.linalg.norm(d,axis=-1)
 cov=valid&(sx>=-1)&(sx<r['full'][0]+1)&(sy>=-1)&(sy<r['full'][1]+1)&(clip[:,:,3]>0)&(b[iy,ix,2,3]>0)&(b[iy,ix,0,3]>=1)&(np.sum(nn*normal,axis=-1)>.98)&(gap<tol)&(dist<(0.008*camdist+.02));return iy,ix,cov

def run(scene):
 a,ar=read(prefix+'-denoised-'+scene);b,br=read(prefix+'-'+variant+'-'+scene);assert len(a)==len(b) and all(r['VP']==q['VP'] for r,q in zip(ar,br));N=0;Q=np.zeros((2,4));F=np.zeros((2,4));T=0;A=np.zeros(2);raw_difference=0.;cohort=0;quality_by_frame=[];flicker_by_frame=[]
 for j in range(len(a)):
  cur=a[j]; alt=b[j];equal=np.all(cur[:,:,2:4,:]==alt[:,:,2:4,:],axis=(-1,-2)); valid=equal&(cur[:,:,2,3]>0)&(cur[:,:,0,3]>=1)&(alt[:,:,0,3]>=1)&np.all(np.isfinite(cur[:,:,0,:3]),axis=-1)&np.all(np.isfinite(alt[:,:,0,:3]),axis=-1); A[0]+=np.sum(valid);A[1]+=np.sum(cur[:,:,2,3]>0); raw_difference+=np.sum(np.abs(cur[:,:,4,:3]-alt[:,:,4,:3])[valid]); cohort+=valid.sum()
  if j%3==0:
   y,c=targets(a,ar,j,[k for k in range(len(a)) if 9<=abs(j-k)<=30]);good=valid&(c>=5)&np.all(np.isfinite(y),axis=-1); scale=(.12+y@L)[good]; N+=len(scale);qrow=[]
   for k,src in enumerate((cur,alt)):
    diff=(src[:,:,0,:3][good]-y[good])/scale[:,None]; e=diff@L; Q[k]+=np.array([np.sum(e**2),np.sum(abs(e)),np.sum(e),np.sum(diff*diff)/3]);qrow.append(float(np.sqrt(np.mean(e**2))))
   quality_by_frame.append([j,int(good.sum()),qrow])
  if j:
   iy,ix,mask=matches(cur,a[j-1],ar[j-1]); mask=mask&valid&np.all(a[j-1][iy,ix,2:4,:]==b[j-1][iy,ix,2:4,:],axis=(-1,-2)); base0=(cur[:,:,0,:3]@L)[mask];base1=(a[j-1][iy,ix,0,:3]@L)[mask];scale=.12+.5*(base0+base1);T+=len(scale); frow=[]
   for k,src,prev in ((0,cur,a[j-1]),(1,alt,b[j-1])):
    x=(src[:,:,0,:3]@L)[mask]; y=(prev[iy,ix,0,:3]@L)[mask];e=(x-y)/scale;F[k]+=np.array([np.sum(e*e),np.sum(abs(e)),np.sum(abs(e)>.25),np.sum(abs(e)>.5)]);frow.append(float(np.sqrt(np.mean(e*e))))
   flicker_by_frame.append([j,int(mask.sum()),frow])
 out={'scene':scene,'matched_pixels':int(A[0]),'visible_pixels':int(A[1]),'raw_mean_abs_difference':raw_difference/max(cohort*3,1),'quality_pixels':int(N),'target_rel_luma_rmse':np.sqrt(Q[:,0]/N).tolist(),'target_rel_luma_mae':(Q[:,1]/N).tolist(),'target_rel_bias':(Q[:,2]/N).tolist(),'target_rel_rgb_rmse':np.sqrt(Q[:,3]/N).tolist(),'flicker_pixels':int(T),'flicker_rel_rmse':np.sqrt(F[:,0]/T).tolist(),'flicker_rel_mae':(F[:,1]/T).tolist(),'flicker_25pct_jumps':(F[:,2]/T).tolist(),'flicker_50pct_jumps':(F[:,3]/T).tolist(),'quality_by_frame':quality_by_frame,'flicker_by_frame':flicker_by_frame}
 print(json.dumps({k:v for k,v in out.items() if not k.endswith('by_frame')}),flush=True);json.dump(out,open(P/('evaluation-'+prefix+'-'+variant+'-'+scene+'.json'),'w'),indent=2)
for scene in sys.argv[4:]:run(scene)
