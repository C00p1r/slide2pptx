"""Text-block accuracy of rebuild.text.build_blocks on the hand-labelled real slides.

    python tools/eval_text_blocks.py --real data/real/yolo --dets results/pred_eval/r0.50

A labelled title/text box is found when one block (hull of its OCR lines) has IoU >= 0.5 with it.
Prints recall, precision and F1 of blocks, and how many titles get the title class, for:
OCR grouping without a detector, OCR grouping + detector classes (default), and the older
grouping by detector box. OCR results are cached in <real>/ocr_lines.pkl.
"""
import argparse
import glob,json,os,pickle,sys,cv2,numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image
from rebuild.ocr import Ocr
from rebuild import text as T
CL=["title","text","shape","picture","icon"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--real", default="data/real/yolo")
ap.add_argument("--dets", default="results/pred_eval/r0.50", help="detector JSON folder (detector.predict format)")
ap.add_argument("--conf", type=float, default=0.25)
a = ap.parse_args()
D, P = a.real, a.dets
cache = os.path.join(D, 'ocr_lines.pkl')
files=sorted(glob.glob(f'{D}/images/test/*'))
if os.path.exists(cache): OC=pickle.load(open(cache,'rb'))
else:
    o=Ocr(); OC={os.path.basename(f):o(np.array(Image.open(f).convert('RGB'))) for f in files}; pickle.dump(OC,open(cache,'wb'))
def iou(a,b):
    ax,ay,aw,ah=a;bx,by,bw,bh=b
    ix=max(0,min(ax+aw,bx+bw)-max(ax,bx)); iy=max(0,min(ay+ah,by+bh)-max(ay,by)); i=ix*iy
    return i/(aw*ah+bw*bh-i+1e-9)
def match(pred,gt,thr=0.5):
    used=set();tp=0
    for g in gt:
        best=max(((iou(p,g),i) for i,p in enumerate(pred) if i not in used),default=(0,None))
        if best[0]>=thr: used.add(best[1]); tp+=1
    return tp
def run(variant, imgs=None):
    TP=NP=NG=0; tit=[0,0]
    for f in files:
        name=os.path.basename(f); stem=os.path.splitext(name)[0]
        img=np.array(Image.open(f).convert('RGB')); H,W=img.shape[:2]
        gt=[];gtc=[]
        for l in open(f'{D}/labels/test/{stem}.txt'):
            k,cx,cy,w,h=map(float,l.split())
            if CL[int(k)] in('title','text'): gt.append([(cx-w/2)*W,(cy-h/2)*H,w*W,h*H]); gtc.append(CL[int(k)])
        dets=json.load(open(f'{P}/{stem}.json'))['detections']; dets=[d for d in dets if d['conf']>=a.conf]
        blocks=variant(img,OC[name],dets)
        pb=[b.box for b in blocks]
        TP+=match(pb,gt); NP+=len(pb); NG+=len(gt)
        for g,c in zip(gt,gtc):
            if c=='title':
                tit[1]+=1; m=[b for b in blocks if iou(b.box,g)>=0.5]; tit[0]+=bool(m) and m[0].cls=='title'
    R=TP/NG;Pr=TP/max(NP,1); return dict(R=round(R,3),P=round(Pr,3),F1=round(2*R*Pr/(R+Pr+1e-9),3),blocks=NP,gt=NG,title=f"{tit[0]}/{tit[1]}")
if __name__=='__main__':
    print('OCR grouping, no detector    ', run(lambda im,L,d: T.build_blocks(im,L,[])))
    print('OCR grouping + detector class', run(lambda im,L,d: T.build_blocks(im,L,d)))
    print('grouping by detector box     ', run(lambda im,L,d: T.build_blocks(im,L,d,group_by="det")))
