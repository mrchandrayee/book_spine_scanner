import re
import cv2
import numpy as np
import pytesseract

def _clean(text):
    text=re.sub(r"\\s+"," ",text).strip()
    return text

def preprocess_for_ocr(crop):
    if crop is None or crop.size==0:
        return None
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    scale=max(2.0, min(4.0, 900/max(gray.shape[:2])))
    gray=cv2.resize(gray,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
    gray=cv2.bilateralFilter(gray,7,45,45)
    # Keep both original grayscale and adaptive-threshold variants for OCR trials.
    adaptive=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY,31,11)
    return gray,adaptive

def recognize_spine(crop, lang="eng"):
    variants=preprocess_for_ocr(crop)
    if variants is None:
        return ""
    best=""
    configs=["--oem 3 --psm 6","--oem 3 --psm 11","--oem 3 --psm 5"]
    for image in variants:
        for config in configs:
            try:
                text=_clean(pytesseract.image_to_string(image,lang=lang,config=config))
            except pytesseract.TesseractNotFoundError as exc:
                raise RuntimeError("Tesseract engine not found. Install Tesseract and ensure it is on PATH.") from exc
            if len(re.sub(r"[^A-Za-z0-9]","",text))>len(re.sub(r"[^A-Za-z0-9]","",best)):
                best=text
    # Try vertical lettering in both directions if the horizontal OCR was weak.
    if len(best)<4:
        for rotated in (cv2.rotate(crop,cv2.ROTATE_90_CLOCKWISE),
                        cv2.rotate(crop,cv2.ROTATE_90_COUNTERCLOCKWISE)):
            gray,adaptive=preprocess_for_ocr(rotated)
            for image in (gray,adaptive):
                text=_clean(pytesseract.image_to_string(image,lang=lang,config="--oem 3 --psm 6"))
                if len(re.sub(r"[^A-Za-z0-9]","",text))>len(re.sub(r"[^A-Za-z0-9]","",best)):
                    best=text
    return best
