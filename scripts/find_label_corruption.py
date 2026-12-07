"""Train-only label-risk audit. No training or inference."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from torchvision.transforms import functional as F
ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT/'data/mvtec_ad').resolve()
OUT = ROOT/'data/label_corruption_audit'

def load(p, mask=False):
    p=(ROOT/p).resolve()
    if not p.is_relative_to(DATA): raise ValueError(p)
    with Image.open(p) as im:
        method=Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR
        return im.convert('L' if mask else 'RGB').resize((256,256),method).resize((224,224),method)

def contrast(im,m):
    a=np.asarray(im,dtype=float); b=np.asarray(m)>0
    ring=(np.asarray(m.filter(ImageFilter.MaxFilter(9)))>0)&~b
    return float(np.linalg.norm(a[b].mean(0)-a[ring].mean(0))) if b.any() and ring.any() else 0.

def variants(im,m):
    yield 'flip','applied p=0.5',F.hflip(im),F.hflip(m)
    for angle in (-15,-10,-5,5,10,15):
        yield 'rotation',f'angle={angle}',F.rotate(im,angle),F.rotate(m,angle)
    for s in (.4,.8,1.2):
        yield 'blur',f'kernel=5 sigma={s}',F.gaussian_blur(im,[5,5],[s,s]),m
    for b in (.8,1.2):
        for c in (.8,1.2):
            for s in (.85,1.15):
                yield 'jitter',f'B={b} C={c} S={s} order=BCS',F.adjust_saturation(F.adjust_contrast(F.adjust_brightness(im,b),c),s),m

def main():
    OUT.mkdir(parents=True,exist_ok=True); groups={}
    for cat in ('carpet','bottle','transistor'):
        with (ROOT/'outputs_topic10/splits'/f'{cat}_split_seed42.csv').open(encoding='utf-8-sig') as f:
            rows=[r for r in csv.DictReader(f) if r['split']=='train']
        for r in rows:
            assert r['category']==cat and int(r['label'])==int(r['defect_type']!='good')
            im=load(r['path']); defect=int(r['label'])==1
            m=load(r['mask'],True).point(lambda x:255 if x else 0) if defect else Image.new('L',im.size)
            area=np.count_nonzero(np.asarray(m)); base=contrast(im,m)
            for name,params,aug,tm in variants(im,m):
                retained=float(np.count_nonzero(np.asarray(tm))/area) if area else None
                after=contrast(aug,tm)
                if defect: score=max(0.,1-retained if retained is not None else 0.,1-after/base if base>1e-6 else 0.)
                elif cat=='transistor' and name in ('flip','rotation'): score=float(np.abs(np.asarray(im,dtype=float)-np.asarray(aug,dtype=float)).mean()/255)
                else: continue
                rec=dict(category=cat,augmentation=name,path=r['path'],label=r['label'],defect_type=r['defect_type'],parameters=params,mask_pixels=int(area),retained_mask_fraction=retained,contrast_before=base,contrast_after=after,screening_score=score)
                groups.setdefault((cat,name),[]).append((rec,im,aug,m,tm))
    results=[]
    for (cat,name),items in sorted(groups.items()):
        seen=set()
        for rec,im,aug,m,tm in sorted(items,key=lambda x:-x[0]['screening_score']):
            if rec['path'] in seen: continue
            seen.add(rec['path']); filename=f'{cat}_{name}_{len(seen):02d}.png'
            canvas=Image.new('RGB',(928,274),'white'); d=ImageDraw.Draw(canvas)
            d.text((8,4),f"{cat} | {rec['defect_type']} | {rec['parameters']}",fill='black')
            for i,(x,label) in enumerate(zip((im,aug,m,tm),('Original input','Augmented input','Original mask','Transformed mask'))):
                left=8+i*230; d.text((left,24),label,fill='black'); canvas.paste(x.convert('RGB'),(left,44))
            canvas.save(OUT/filename); results.append(dict(panel=filename,**rec))
            if len(seen)>=12: break
    if not results: raise RuntimeError('No candidates found')
    with (OUT/'candidates.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    print(f'Saved {len(results)} candidates to {OUT}. Manual semantic review required.')
if __name__=='__main__': main()
