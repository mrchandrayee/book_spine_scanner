import argparse
from pathlib import Path
import cv2
from book_scanner.geometry import find_spines,rectify
from book_scanner.ocr import recognize_spine
from book_scanner.catalog import BookCatalog

def main():
    ap=argparse.ArgumentParser(description="Scan book spines and recognize titles using OCR")
    ap.add_argument("--source",default="0",help="Video path or webcam index")
    ap.add_argument("--output",default="output")
    ap.add_argument("--ocr-lang",default="eng")
    ap.add_argument("--min-height",type=int,default=90)
    ap.add_argument("--max-width",type=int,default=110)
    ap.add_argument("--min-aspect",type=float,default=1.8)
    ap.add_argument("--ocr-every",type=int,default=8,help="Run OCR every N frames")
    args=ap.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    catalog=BookCatalog(out)
    source=int(args.source) if args.source.isdigit() else args.source
    cap=cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")
    camera=isinstance(source,int)
    writer=None
    frame_index=0
    latest=[]
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            frame_index+=1
            spines=find_spines(frame,args.min_height,args.max_width,args.min_aspect)
            annotated=frame.copy()
            if frame_index % max(1,args.ocr_every)==0:
                latest=[]
                for x,y,w,h,contour in spines:
                    crop=rectify(frame,contour)
                    text=recognize_spine(crop,args.ocr_lang)
                    if text:
                        crop_name=f"book_{len(catalog.entries)+1:03d}.jpg"
                        crop_path=catalog.crop_dir/crop_name
                        cv2.imwrite(str(crop_path),crop)
                        if catalog.add(text,crop_path):
                            latest.append((x,y,w,h,text))
            for x,y,w,h,contour in spines:
                cv2.rectangle(annotated,(x,y),(x+w,y+h),(0,255,255),2)
            for x,y,w,h,text in latest:
                cv2.putText(annotated,text[:38],(x,max(18,y-5)),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,(0,255,0),1,cv2.LINE_AA)
            cv2.rectangle(annotated,(0,0),(annotated.shape[1],32),(0,0,0),-1)
            cv2.putText(annotated,f"BOOK SPINE SCAN  {len(catalog.entries)} books",
                        (8,22),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,255),1,cv2.LINE_AA)
            if not camera and writer is None:
                fps=cap.get(cv2.CAP_PROP_FPS) or 25
                hh,ww=annotated.shape[:2]
                writer=cv2.VideoWriter(str(out/"annotated.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),fps,(ww,hh))
            if writer is not None: writer.write(annotated)
            cv2.imshow("Book Spine Titles Scanner - q to quit",annotated)
            if cv2.waitKey(1)&0xFF==ord("q"): break
    finally:
        cap.release()
        if writer is not None: writer.release()
        cv2.destroyAllWindows()
        csv_path=catalog.save_csv()
        print(f"Scanned {len(catalog.entries)} unique OCR entries")
        print(f"CSV: {csv_path}")
        print(f"Crops: {catalog.crop_dir}")

if __name__=="__main__": main()
