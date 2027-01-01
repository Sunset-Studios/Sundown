"""Compare identical PTGI camera paths using independent raw-radiance observations.
Requires NumPy. Inputs are produced by ptgi_transformer_capture.cjs.
Usage: python3 ptgi_transformer_compare.py OUTPUT_DIR PREFIX VARIANT SceneName [SceneName...]
Add --frozen to compare motion on common receivers with PREFIX-online_frozen-SceneName.
Use --baseline NAME for matched captures of another online revision.
Add --one-pixel to restrict motion matches to a one-pixel reprojection radius.
For LIGHT_STEP=1 use OUTPUT_DIR --light-step CAPTURE_DIR [CAPTURE_DIR...]
For LIGHT_STEP=moving use --moving-light-step with the same arguments.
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


def matches(a,b,r,one_pixel=False):
 h,w=a.shape[:2]; pos=a[:,:,2,:].copy();pos[:,:,3]=1;p=a[:,:,2,:3]; n=a[:,:,3,:3]; normal=n/(np.linalg.norm(n,axis=-1,keepdims=True)+1e-8);valid=(a[:,:,2,3]>0)&(a[:,:,0,3]>=1)
 clip=pos@np.array(r['VP'],np.float32).reshape(4,4); iw=1/np.maximum(clip[:,:,3],1e-8); sx=(clip[:,:,0]*iw+1)*.5*r['full'][0]-.5; sy=(1-clip[:,:,1]*iw)*.5*r['full'][1]-.5; ix=np.clip(np.rint(sx/4),0,w-1).astype(int); iy=np.clip(np.rint(sy/4),0,h-1).astype(int)
 q=b[iy,ix,2,:3]; nn=b[iy,ix,3,:3];nn/=np.linalg.norm(nn,axis=-1,keepdims=True)+1e-8;d=q-p;gap=np.abs(np.sum(d*normal,axis=-1));camdist=np.linalg.norm(p-np.array(r['pos'][:3]),axis=-1);tol=np.maximum(.012,camdist*.0009);dist=np.linalg.norm(d,axis=-1)
 cov=valid&(sx>=-1)&(sx<r['full'][0]+1)&(sy>=-1)&(sy<r['full'][1]+1)&(clip[:,:,3]>0)&(b[iy,ix,2,3]>0)&(b[iy,ix,0,3]>=1)&(np.sum(nn*normal,axis=-1)>.98)&(gap<tol)&(dist<(0.008*camdist+.02))
 if one_pixel:
  cov &= (sx - ix * 4)**2 + (sy - iy * 4)**2 <= 1.0
 return iy,ix,cov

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


def motion_contrast(rows):
    """Mean boundary contrast for receivers moving at least 0.9 pixels per frame."""
    if "moving_edges" not in rows[0]:
        return None
    count = sum(row["moving_edges"] for row in rows[1:])
    return sum(row["moving_contrast"] for row in rows[1:]) / count if count else None


def validate_sampling(rows):
    """Require a fixed primary grid throughout a capture."""
    width, height = rows[0]["full"]
    count = rows[0]["primary_samples"]
    if count not in (width * height, ((width + 1) // 2) * ((height + 1) // 2)):
        raise ValueError("Expected full or quarter rate")
    if any(row["full"] != [width, height] or row["primary_samples"] != count or row["nonfinite"] for row in rows):
        raise ValueError("Inconsistent sampling or nonfinite results")
    return count


def compare_motion(scene, baseline, one_pixel=False):
    original, cameras = read(f"{prefix}-{baseline}-{scene}")
    trained, views = read(f"{prefix}-{variant}-{scene}")
    if len(cameras) != len(views) or len(views) < 2:
        raise ValueError("Expected matching camera sequences")
    for left, right in zip(cameras, views):
        if left["VP"] != right["VP"] or left["full"] != right["full"]:
            raise ValueError("Camera or resolution mismatch")
    counts = [validate_sampling(rows) for rows in (cameras, views)]
    changes = []
    short_history = []
    recovery = []
    for index in range(1, len(views)):
        current, previous = original[index], original[index - 1]
        other, prior = trained[index], trained[index - 1]
        y, x, valid = matches(current, previous, cameras[index - 1], one_pixel)
        valid &= (other[:, :, 0, 3] >= 1) & (prior[y, x, 0, 3] >= 1)
        valid &= np.all(current[:, :, 2:4] == other[:, :, 2:4], axis=(-1, -2))
        valid &= np.all(previous[y, x, 2:4] == prior[y, x, 2:4], axis=(-1, -2))
        now = np.stack([(frame[:, :, 0, :3] @ L)[valid] for frame in (current, other)])
        before = np.stack([(frame[y, x, 0, :3] @ L)[valid] for frame in (previous, prior)])
        scale = 0.12 + 0.5 * (now + before)
        if baseline == "online_frozen":
            scale = scale[0]
        changes.append(np.abs(now - before) / scale)
        age = np.minimum(current[:, :, 0, 3], previous[y, x, 0, 3])
        short_history.append((age[valid] <= 2) & (index > 2))
        first_pair = (previous[y, x, 0, 3] == 1) & (current[:, :, 0, 3] == 2)
        first_pair &= (prior[y, x, 0, 3] == 1) & (other[:, :, 0, 3] == 2)
        recovery.append(first_pair[valid] & (index > 2))
    delta = np.concatenate(changes, axis=1)
    if not delta.shape[1]:
        raise ValueError("No common receivers")
    young = delta[:, np.concatenate(short_history)]
    recovered = delta[:, np.concatenate(recovery)]
    return {
        "scene": scene,
        "primary_samples": counts,
        "moving_contrast": [motion_contrast(rows) for rows in (cameras, views)],
        "first_pair_count": recovered.shape[1],
        "first_pair_rms": np.sqrt(np.mean(recovered**2, axis=1)).tolist() if recovered.size else None,
        "first_pair_p99": np.percentile(recovered, 99, axis=1).tolist() if recovered.size else None,
        "short_history": young.shape[1],
        "short_rms": np.sqrt(np.mean(young**2, axis=1)).tolist() if young.size else None,
        "short_jumps": np.sum(young > 0.5, axis=1).tolist(),
        "modes": [baseline, variant],
        "matched": delta.shape[1],
        "rms": np.sqrt(np.mean(delta**2, axis=1)).tolist(),
        "mae": np.mean(delta, axis=1).tolist(),
        "p99": np.percentile(delta, 99, axis=1).tolist(),
        "jumps_above_50pct": np.sum(delta > 0.5, axis=1).tolist(),
    }


def light_step(name, moving):
    """Count frames until the central GI patch crosses a fixed level three times in a row."""
    frames, rows = read(name)
    if len(rows) != 161 or rows[0]["full"] != [828, 547] or any(
        row["i"] != i for i, row in enumerate(rows)
    ):
        raise ValueError("Expected a valid 161-frame light sweep at 828x547")
    validate_sampling(rows)
    if moving != any(row["pos"] != rows[0]["pos"] for row in rows):
        raise ValueError("Camera motion does not match the selected light sweep")
    luminance = np.array([np.mean(frame[50:90, 85:121, 0, :3] @ L) for frame in frames])
    if not np.isfinite(luminance).all():
        raise ValueError("Non-finite GI in light sweep")
    threshold = 2.55
    result = {"capture": name, "threshold": threshold}
    for label, start, end, direction in (("off", 10, 90, -1), ("on", 90, 161, 1)):
        crossed = (luminance[start:end] - threshold) * direction >= 0
        sustained = np.flatnonzero(crossed[:-2] & crossed[1:-1] & crossed[2:])
        result[label] = int(sustained[0]) + 1 if sustained.size else None
    return result


if prefix in ("--light-step", "--moving-light-step"):
    for name in sys.argv[3:]:
        print(json.dumps(light_step(name, prefix == "--moving-light-step")))
    sys.exit(0)


scenes = sys.argv[4:]
one_pixel = "--one-pixel" in scenes
if one_pixel:
    scenes.remove("--one-pixel")
    if "--baseline" not in scenes and "--frozen" not in scenes:
        raise ValueError("--one-pixel requires a motion comparison")
baseline = None
if "--frozen" in scenes:
    scenes.remove("--frozen")
    baseline = "online_frozen"
elif "--baseline" in scenes:
    index = scenes.index("--baseline")
    baseline = scenes[index + 1]
    del scenes[index:index + 2]

for scene in scenes:
    if baseline:
        print(json.dumps(compare_motion(scene, baseline, one_pixel)))
    else:
        run(scene)
