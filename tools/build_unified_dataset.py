"""Consolidate local Biomedic inputs without modifying or training on originals."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask

DEFAULT = Path('E:/Kuliah/Dataset/Fix_Data_FP_Biomedic')
SPLITS = ('train','val','test')
# Exact raw ATLAS name mappings, not the consolidated ATLAS training IDs.
ATLAS = {7:(1,(200,150,100)),12:(2,(150,100,50)),13:(8,(0,255,255)),
         14:(10,(0,200,255)),15:(11,(0,100,255)),16:(12,(255,150,50))}
HEP = {29:11,35:11,36:11,6:8,11:10,23:2}
BASE='cholec'; BLOOD='lchemseg'; ATL='atlas'; HEPATO='hepatectomy'; ENDO='endoscapes'
ROBOVID='pKuJ4uH9odI'
cv2.setNumThreads(1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def readcsv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    require(rows, path)
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def readjson(path):
    return json.loads(path.read_bytes())


def writejson(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def make_frame(source,group,old,new,key,image,**attrs):
    return dict(source=source,group=group,original_split=old,split=new,key=key,image=image,**attrs)


def collect(src):
    a=src/'after_instance'
    atlas=src.parent/'ATLAS-120k/Fix_data'
    blood=src/'Fix_Blood'
    tax=readjson(a/'mapping.json')
    require(tax['classes'][7]=='Blood' and tax['classes'][11]=='Hepatic Vein' and tax['classes'][12]=='Liver Ligament',tax)
    groups=readjson(a/'split.json')
    bv={v:s for s,ls in groups.items() for v in ls}
    require(len(bv)==sum(map(len,groups.values())),groups)
    baseline=readcsv(a/'manifest.csv')
    vein={r['video'] for r in baseline if '11' in r['classes'].split()}
    require(vein=={'video12'},vein)
    result=[]
    for r in baseline:
        s,v,k=r['split'],r['video'],r['name']; require(bv[v]==s,r)
        result.append(make_frame(BASE,v,s,'test' if v in vein else s,k,src.parent/'archive'/r['img'],
            label=a/'labels'/s/(k+'.txt'), semantic=a/'masks/semantic'/s/(k+'.png'), instance=a/'masks/instance'/s/(k+'.png')))
    loc=src/'LiverLigament_Atlas'
    for r in readcsv(atlas/'atlas_instance_manifest.csv'):
        s,v,clip,n=(r[k] for k in ('split','video_id','clip','frame_index'))
        im=loc/'images'/s/v/clip/Path(r['image']).name
        label=loc/r['label']
        require(label.is_file(),label)
        result.append(make_frame(ATL,v,s,s,f'{clip}__{Path(r["image"]).stem}',im,mask=atlas/r['source_mask'],
            image_sha=r['image_sha256'],mask_sha=r['source_mask_sha256'],label=label))
    for r in readcsv(blood/'manifest.csv'):
        s,v=r['split'],r['case']; require((v,s) in {('Case01','val'),('Case08','val'),('Case03','test'),('Case09','test'),('Case10','test')},r)
        im=blood/r['image']
        result.append(make_frame(BLOOD,v,s,s,im.stem,im,mask=blood/r['mask'],image_sha=r['image_sha256'],
            mask_sha=r['mask_sha256'],review=r['review_required']=='yes',expected_blood=r['rasterized_mask']=='positive'))
    rf,=src.glob('Laparoscopic*.coco-segmentation')
    en=src/'Fix_Cystic/endoscapes_cystic_duct'
    for source,folder in [(HEPATO,rf),(ENDO,en)]:
        for p in sorted(folder.glob('*/_annotations.coco.json')):
            d=readjson(p); old=p.parent.name
            by=defaultdict(list)
            for an in d['annotations']: by[an['image_id']].append(an)
            require(len(d['images'])==len({i['id'] for i in d['images']}),p)
            require(set(by)<=set(i['id'] for i in d['images']),p)
            require({x.name for x in p.parent.glob('*.jpg')}=={im['file_name'] for im in d['images']},p)
            seen_categories={c['id']:c['name'] for c in d['categories']}
            if source==HEPATO:
                require({k:seen_categories[k] for k in (29,35,36)}=={29:'Right hepatic vein',35:'Segment VIIIvein',36:'Short hepatic vein'},p)
            else:
                require(seen_categories[8]=='Cystic Duct' and seen_categories[10]=='Gallbladder',p)
            for im in d['images']:
                file=p.parent/im['file_name']
                if source==HEPATO:
                    m=re.search(r'_([\w-]{11})_001_1080p_mp4-(\d+)_jpg\.rf\.',file.name)
                    require(m and m[1]==ROBOVID,file)
                    v,k,new=m[1],f'frame_{int(m[2]):06d}','train'
                else:
                    v,k,new=f'v{im["video_id"]:03d}',file.stem,{'train':'train','valid':'val','test':'test'}[old]
                result.append(make_frame(source,v,old,new,k,file,annotations=by[im['id']],size=(im['width'],im['height'])))
    require(len(result)==len({(r['source'],r['group'],r['key']) for r in result}),'duplicate source frames')
    return result,tax,bv


def list_ids(text, path):
    ids=set()
    for line in text.splitlines():
        cls,*xy=line.split(); c=int(cls); pts=np.array(xy,dtype=float)
        require(0<=c<13 and len(pts)>=6 and len(pts)%2==0 and np.isfinite(pts).all() and ((pts>=0)&(pts<=1)).all(),path)
        ids.add(c)
    return ids


def read_img(p):
    with Image.open(p) as im:
        im.load()
        return im.mode,im.size,np.asarray(im).copy()


def exact_mask(p,size):
    mode,wh,a=read_img(p); require(mode=='L' and wh==size and ((a==0)|(a==255)).all(),p)
    return a==255


def atlas_masks(p,size):
    with Image.open(p) as im:
        a=np.asarray(im)
        require(im.size==size and im.mode in ('P','RGB'),p)
        if im.mode=='RGB':
            return {c:mask for c,rgb in ATLAS.values() if (mask:=cv2.inRange(a,rgb,rgb).astype(bool)).any()}
        pal=im.getpalette()
        out={}
        for old,(c,rgb) in ATLAS.items():
            require(tuple(pal[old*3:old*3+3])==rgb,(p,old))
            mask=a==old
            if mask.any(): out[c]=mask
        return out


def decode(an,size):
    w,h=size; seg=an['segmentation']
    if isinstance(seg,list):
        require(seg and all(len(p)>=6 and len(p)%2==0 and np.isfinite(p).all() for p in seg),an['id'])
        seg=coco_mask.merge(coco_mask.frPyObjects(seg,h,w))
    elif isinstance(seg.get('counts'),list):
        seg=coco_mask.frPyObjects(seg,h,w)
    a=coco_mask.decode(seg).astype(bool)
    require(a.shape==(h,w),an['id'])
    return a


def raster_to_polygons(binary,c):
    h,w=binary.shape
    contours,_=cv2.findContours(binary.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lines=[]
    for cont in contours:
        if len(cont)<3 or cv2.contourArea(cont)==0:
            continue
        pts=(cont.reshape(-1,2)+.25)/[w,h]
        lines.append(str(c)+' '+' '.join(f'{v:.8f}' for v in pts.ravel()))
    return lines


def store(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(src,dst)


def make(out, row, resume=False):
    source, group, split, key=(row[k] for k in ('source','group','split','key'))
    p=row['image']; mode,wh,img=read_img(p)
    require(mode=='RGB' and (not row.get('size') or wh==row['size']),p)
    im_hash=sha(p)
    require(not row.get('image_sha') or im_hash==row['image_sha'],p)
    norm=np.asarray(Image.fromarray(img).resize((32,32),Image.Resampling.BILINEAR),dtype=np.uint8)
    gray=cv2.cvtColor(norm,cv2.COLOR_RGB2GRAY)
    px_hash=hashlib.sha256(str(wh).encode()+img.tobytes()).hexdigest()
    im_rel=Path('images')/split/f'{source}__{group}'/(key+p.suffix.lower())
    lab_rel=Path('labels')/im_rel.relative_to('images').with_suffix('.txt')
    sem_rel=''; inst_rel=''; gt=[]; notes=[]
    reused=resume and (out/im_rel).is_file() and (out/lab_rel).is_file()
    if source==BASE:
        text=row['label'].read_text(encoding='utf-8-sig')
        mode,ms,mask=read_img(row['semantic']); require(mode=='L' and ms==wh,row['semantic'])
        mode,ms,ins=read_img(row['instance']); require(mode in ('I;16','I') and ms==wh,row['instance'])
        ids={int(i) for i in np.unique(mask)}-{255}; require(ids<=set(range(13)),row['semantic'])
        sem_rel=(Path('masks/semantic')/im_rel.relative_to('images').with_suffix('.png')).as_posix()
        inst_rel=(Path('masks/instance')/im_rel.relative_to('images').with_suffix('.png')).as_posix()
        for original_name,relative in [('semantic',sem_rel),('instance',inst_rel)]:
            if reused:
                require(sha(row[original_name])==sha(out/relative),relative)
            else:
                store(row[original_name],out/relative)
        exact={}
        scope=set(range(13))
    else:
        exact={}
        if source==BLOOD:
            require(sha(row['mask'])==row['mask_sha'],row['mask'])
            a=exact_mask(row['mask'],wh); require(a.any()==row['expected_blood'],p)
            if a.any(): exact[7]=a
            scope={7}
            if row['review']: notes.append('blood_metadata_disagreement')
        elif source==ATL:
            require(sha(row['mask'])==row['mask_sha'],row['mask'])
            exact=atlas_masks(row['mask'],wh)
            require((12 in list_ids(row['label'].read_text(),row['label']))==(12 in exact),p)
            scope={v for v,c in ATLAS.values()}
            notes.append('atlas_ligament_mapping_provisional')
        else:
            remap=HEP if source==HEPATO else {8:8,10:10}
            scope=set(remap.values())
            if source==HEPATO: notes.append('hepatectomy_out_of_domain')
            for an in row['annotations']:
                if an['category_id'] not in remap: continue
                c=remap[an['category_id']]; a=decode(an,wh)
                if not a.any():
                    require(float(an.get('area',0))<1,(p,an['id'],'unexpected empty annotation'))
                    notes.append(f'subpixel_source_polygon:{an["id"]}')
                    continue
                exact[c]=(exact[c]|a) if c in exact else a
        ids=set(exact)
        lines=[l for c,a in sorted(exact.items()) for l in raster_to_polygons(a,c)]
        text=''.join(l+'\n' for l in lines)
        for c, a in sorted(exact.items()):
            mask_rel=(Path('masks/by_class')/str(c)/im_rel.relative_to('images').with_suffix('.png')).as_posix()
            target=out/mask_rel; target.parent.mkdir(parents=True,exist_ok=True)
            # Lossless 1-bit PNG; load as 8-bit for a pixel-exact check.
            if not reused:
                Image.fromarray(a).save(target,compress_level=1)
            with Image.open(target) as saved:
                require(saved.format=='PNG' and saved.size==wh and np.array_equal(np.asarray(saved),a),target)
            gt.append(f'{c}:{mask_rel}')
    yolo=list_ids(text,row['image'])
    require(yolo<=scope,(p,yolo,scope))
    if not reused:
        store(p,out/im_rel)
    require(im_hash==sha(out/im_rel),p)
    (out/lab_rel).parent.mkdir(parents=True,exist_ok=True)
    if reused:
        require((out/lab_rel).read_text(encoding='ascii')==text.replace('\r\n','\n'),lab_rel)
    else:
        (out/lab_rel).write_text(text,encoding='ascii',newline='\n')
    record=dict(source=source,operation_id=group,source_split=row['original_split'],split=split,frame_key=key,
             image=im_rel.as_posix(),yolo_label=lab_rel.as_posix(),semantic_mask=sem_rel,instance_mask=inst_rel,
             exact_binary_masks=';'.join(gt),annotation_scope=' '.join(map(str,sorted(scope))),
             positive_exact=' '.join(map(str,sorted(ids))),positive_yolo=' '.join(map(str,sorted(yolo))),
             usage='multiclass_yolo' if source==BASE else 'partial_class_only',flags=';'.join(notes),
             original_image=str(p),image_sha256=im_hash,pixel_sha256=px_hash,width=wh[0],height=wh[1])
    return record,gray


def get_camma_refs(refs):
    if refs is None: return {}
    return {'cholec_to_orig':readjson(refs/'cam_overlap.json'),
            'endo_to_orig':{int(r['public_vid_id']):int(r['orig_vid_id']) for r in readcsv(refs/'cam_endos.csv')}}


def audit_ids(rows,refs):
    splits=defaultdict(set); by_hash=defaultdict(set); by_pixels=defaultdict(set); camma=defaultdict(set)
    for r in rows:
        s,g,p=r['source'],r['operation_id'],r['split']
        splits[s,g].add(p); by_hash[r['image_sha256']].add(p); by_pixels[r['pixel_sha256']].add(p)
        if refs and s in (BASE,ENDO):
            orig=refs['cholec_to_orig'].get(str(int(g[5:]))) if s==BASE else refs['endo_to_orig'].get(int(g[1:]))
            if orig is not None: camma[orig].add((s,g,p))
    overlaps={k:sorted(v) for k,v in camma.items() if len(v)>1}
    direct={k:sorted(v) for k,v in [('bytes',[(x,sorted(t)) for x,t in by_hash.items() if len(t)>1]),('pixels',[(x,sorted(t)) for x,t in by_pixels.items() if len(t)>1])]}
    require(all(len(x)==1 for x in splits.values()),'operation shared across split')
    require(all(len({p for _,_,p in v})==1 for v in overlaps.values()),('known CAMMA overlap',overlaps))
    require(not any(direct.values()),('cross-split exact duplicate',direct))
    require({r['split'] for r in rows if r['source']==BASE and r['operation_id']=='video12'}=={'test'},'video12 assignment')
    return dict(source_operation_groups=len(splits), known_camma_overlaps=overlaps, cross_split_exact_duplicate_hashes=direct,
                camma_resolved={s:sum(1 for v in camma.values() for t in v if t[0]==s) for s in (BASE,ENDO)},
                camma_unique_groups={s:len({g for (a,g) in splits if a==s}) for s in (BASE,ENDO)})


def perceptual(rows, thumbs):
    # Screen cross-source and cross-split pairs, then calculate thumbnail MAE on candidates.
    # No identity claim for threshold misses, different edits, or patient aliases.
    hashes=[]
    for a in thumbs:
        smooth=cv2.resize(a,(9,8),interpolation=cv2.INTER_AREA)
        code=np.packbits((smooth[:,:-1]>smooth[:,1:]).ravel(),bitorder='little')
        hashes.append(int.from_bytes(code.tobytes(),'little'))
    banks=defaultdict(list)
    for i,(r,v) in enumerate(zip(rows,hashes)):
        for k in range(8): banks[k,(v>>(8*k))&255].append(i)
    matches=[]; done=set()
    imgs=np.asarray(thumbs,dtype=np.int16)
    for i,(r,v) in enumerate(zip(rows,hashes)):
        groups=set()
        for k in range(8): groups.update(banks[k,(v>>(8*k))&255])
        for j in groups:
            if j>=i or (v^hashes[j]).bit_count()>7: continue
            q=rows[j]
            if r['split']==q['split']: continue
            if r['source']==q['source'] and r['operation_id']==q['operation_id']: continue
            key=tuple(sorted(((r['source'],r['operation_id'],r['split']),(q['source'],q['operation_id'],q['split']))))
            if key in done: continue
            mae=float(np.abs(imgs[i]-imgs[j]).mean())
            if mae<=3.0:
                done.add(key)
                matches.append(dict(image_a=r['image'],image_b=q['image'],split_a=r['split'],split_b=q['split'],
                                    group_a=':'.join(key[0][:2]),group_b=':'.join(key[1][:2]),dhash=(v^hashes[j]).bit_count(),thumb_mae=mae))
    return matches


def verify(root,rows):
    expected_im={r['image'] for r in rows}; expected_lb={r['yolo_label'] for r in rows}
    require(len(expected_im)==len(expected_lb)==len(rows),'path collision')
    for kind, expect in [('images',expected_im),('labels',expected_lb)]:
        actual={p.relative_to(root).as_posix() for p in (root/kind).rglob('*') if p.is_file()}
        require(actual==expect,(kind,len(actual-expect),len(expect-actual)))
    expected_masks={q for r in rows for q in ([r['semantic_mask'],r['instance_mask']]+[s.split(':',1)[1] for s in r['exact_binary_masks'].split(';') if s]) if q}
    actual_masks={p.relative_to(root).as_posix() for p in (root/'masks').rglob('*.png')}
    require(actual_masks==expected_masks,(len(actual_masks-expected_masks),len(expected_masks-actual_masks)))
    for r in rows:
        yolo=list_ids((root/r['yolo_label']).read_text(),r['yolo_label'])
        require(yolo=={int(c) for c in r['positive_yolo'].split()},r['yolo_label'])
    return len(actual_masks)


def reports(out,rows,tax,assets,sha_audit,near):
    counts=defaultdict(Counter); groups=defaultdict(set)
    for r in rows:
        s,source=r['split'],r['source']
        for rep in ['exact','yolo']:
            for c in map(int,r[f'positive_{rep}'].split()):
                for sc in ['ALL',source]:
                    counts[sc,rep,s][c]+=1
                    groups[sc,rep,s,c].add((source,r['operation_id']))
                    if rep=='exact' and 'blood_metadata_disagreement' not in r['flags'] and not (source==ATL and c==12):
                        counts[sc,'exact_excluding_review',s][c]+=1
    all_sources=[BASE,ATL,BLOOD,ENDO,HEPATO,'ALL']
    stats=[]
    for sc in all_sources:
        for c,name in enumerate(tax['classes']):
            stats.append(dict(source=sc,class_id=c,class_name=name,**{f'{s}_{metric}':counts[sc,metric,s][c] for s in SPLITS for metric in ('exact','yolo','exact_excluding_review')},
                              **{f'{s}_operation_groups':len(groups[sc,'exact',s,c]) for s in SPLITS}))
    writecsv(out/'class_frame_counts.csv',stats)
    writecsv(out/'manifest.csv',rows)
    if near: writecsv(out/'cross_split_similarity_review.csv',near)
    ops=defaultdict(Counter)
    for r in rows: ops[r['source'],r['operation_id'],r['split']][r['source_split']]+=1
    writecsv(out/'operations.csv',[dict(source=a,operation_id=b,split=c,frames=sum(d.values()),original_splits=json.dumps(d,sort_keys=True)) for (a,b,c),d in sorted(ops.items())])
    writejson(out/'mapping.json',tax)
    writejson(out/'audit.json',dict(images=len(rows),mask_files=assets,per_split=dict(Counter(r['split'] for r in rows)),
        source_splits={s:dict(Counter(r['split'] for r in rows if r['source']==s)) for s in all_sources[:-1]},
        yolo_multiclass_splits=dict(Counter(r['split'] for r in rows if r['usage']=='multiclass_yolo')),
        **sha_audit,cross_split_perceptual_candidates=len(near),full_13_class_coverage=all(counts['ALL','exact',s][c]>0 for s in SPLITS for c in range(13)),
        absent_exact_positives={s:[tax['classes'][c] for c in range(13) if not counts['ALL','exact',s][c]] for s in SPLITS},
        flags=dict(Counter(r['flags'] for r in rows if r['flags']))))
    return stats


def configure(src,out,target,rows,tax,refs):
    pro=out/'protocols'; pro.mkdir()
    for s in SPLITS:
        chosen=[r['image'] for r in rows if r['split']==s and r['usage']=='multiclass_yolo']
        require(chosen,s)
        (pro/f'{s}_multiclass.txt').write_text(''.join((target/im).as_posix()+'\n' for im in chosen),encoding='utf-8')
    data={'path':target.as_posix(), **{s:f'protocols/{s}_multiclass.txt' for s in SPLITS},'names':tax['classes']}
    # JSON is valid YAML and avoids a dependency when rebuilding.
    writejson(out/'data.yaml',data)
    meta=out/'provenance'; meta.mkdir()
    for name, p in [('blood_excluded_frames.csv',src/'Fix_Blood/excluded_frames.csv'),('blood_source_readme.txt',src/'Fix_Blood/README.txt'),
                    ('endoscapes_local_split.csv',src/'Fix_Cystic/endoscapes_cystic_duct/ringkasan_per_video.csv'),
                    ('atlas_audit.json',src.parent/'ATLAS-120k/Fix_data/atlas_instance_audit.json'),
                    ('cholec_original_split.json',src/'after_instance/split.json'),
                    ('hepatectomy_license.txt',next(src.glob('Laparoscopic*/README.dataset.txt')))]:
        store(p,meta/name)
    if refs:
        for p in ['cam_overlap.json','cam_endos.csv']: store(refs/p,meta/p)
    (out/'README.txt').write_text(README,encoding='utf-8')


README='''Fix_Data_FP_Biomedic / YOLO26n-seg research dataset

All pixel assets use one train/val/test tree under images/ and matching labels/.
manifest.csv gives per-frame provenance, annotation scope, uses, and audit flags.
operations.csv gives the project split and publisher/source split for every case.
class_frame_counts.csv tabulates positive frames, not objects or negatives.
  exact = positive in source semantic/derived exact binary mask
  yolo = at least one YOLO polygon; some small areas may not polygonize
  exact_excluding_review = ignores flagged Blood and provisional ATLAS ligament

Use data.yaml for regular 13-class YOLO: it selects only fully scoped
CholecSeg8k + CholecInstanceSeg frames, not every item under images/. Do NOT
point YOLO at whole split directories as unrelated classes are not labeled
by external sources. Unknown regions are not negatives. For partial datasets
use only their scoped classes (manifest annotation_scope), and prefer exact
source masks to the approximate YOLO polygons. Missing positive per-class
PNG means no source-positive label for that selected class, not multiclass
background. Baseline masks preserve 255=ignore and original instance IDs.
The mixed tree has no all-13-class coverage guarantee. See audit.json.

After-instance video12 is exclusively test, all frames (not just positives).
Retrain from untouched weights; prior weights exposed to video12 are not
valid for this new test. Do not move test frames back into training.
Blood: hospital cases only; val selects thresholds, test is final. Flagged
metadata conflicts are retained for review, not certified ground truth.
ATLAS: class 16 -> project 12 remains provisional; these counts are candidates.
Hepatectomy: all pKuJ4uH9odI frames (source train+valid) in project train;
only selected labels map. This is a different procedure, so report separately.
Endoscapes: use selected duct/gallbladder labels only. Source public video IDs
were compared against local Cholec IDs via CAMMA overlap mapping; mapping
may not cover every ID. Exact and small-thumbnail cross-split checks cannot
establish patient-level identity when upstream identities are unpublished.

Provenance references:
- CAMMA-public/camma_dataset_overlaps and Endoscapes project / PhysioNet.
- ATLAS raw palette: TimJaspers0801/ATLAS/atlas120k_tools/classes.py.
- See provenance/ for source notices and reports. Do not assume licenses
  grant the same redistribution rights to all parts of this combined set.
'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT)
    parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--refs',type=Path)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--resume-stage',action='store_true',help='Reverify existing intermediate files and continue interrupted staging')
    args=parser.parse_args(); src=args.source.resolve(); out=args.stage.resolve()
    if args.verify_only:
        rows=readcsv(out/'manifest.csv'); a=readjson(out/'audit.json')
        require(len(rows)==a['images'] and verify(out,rows)==a['mask_files'],'summary mismatch')
        overlap=audit_ids(rows,get_camma_refs(out/'provenance'))
        require(overlap['source_operation_groups']==a['source_operation_groups'],'source op mismatch')
        data=readjson(out/'data.yaml')
        for s in SPLITS:
            text=(out/data[s]).read_text().splitlines()
            expected={(Path(data['path'])/r['image']).as_posix() for r in rows if r['split']==s and r['usage']=='multiclass_yolo'}
            require(len(text)==len(set(text)) and set(text)==expected,s)
        print('Verified',len(rows),'images / label files,',a['mask_files'],'masks',a['per_split'],flush=True)
        return
    require(out!=src and out.parent==src.parent,'stage must be a different sibling of source')
    require(not out.exists() or (args.resume_stage and all(p.name in {'images','labels','masks'} for p in out.iterdir())), 'unexpected stage contents')
    records,tax,_=collect(src); refs=get_camma_refs(args.refs)
    out.mkdir(exist_ok=args.resume_stage); print('Input',dict(Counter(r['source'] for r in records)),flush=True)
    rows=[]; thumbs=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(r,thumb) in enumerate(pool.map(lambda f:make(out,f,args.resume_stage),records),1):
            rows.append(r); thumbs.append(thumb)
            if i%2000==0: print('Prepared',i,flush=True)
    sha_audit=audit_ids(rows,refs)
    print('Checking cross-split near-duplicates',flush=True)
    near=perceptual(rows,thumbs)
    assets=verify(out,rows)
    configure(src,out,src,rows,tax,args.refs)
    stats=reports(out,rows,tax,assets,sha_audit,near)
    print(json.dumps(readjson(out/'audit.json'),indent=2),flush=True)
    print('Per class:',[(r['class_name'],*[r[f'{s}_exact'] for s in SPLITS]) for r in stats if r['source']=='ALL'],flush=True)
    print('Staged:',out,flush=True)


if __name__=='__main__': main()
