import cv2
import numpy as np

def order_points(points):
    pts=np.asarray(points,dtype="float32")
    s=pts.sum(axis=1); d=np.diff(pts,axis=1).ravel()
    return np.array([pts[np.argmin(s)],pts[np.argmin(d)],pts[np.argmax(s)],pts[np.argmax(d)]],dtype="float32")

def rectify(image, contour):
    rect=cv2.minAreaRect(contour)
    box=cv2.boxPoints(rect)
    src=order_points(box)
    tl,tr,br,bl=src
    width=max(int(np.linalg.norm(br-bl)),int(np.linalg.norm(tr-tl)),1)
    height=max(int(np.linalg.norm(tr-br)),int(np.linalg.norm(tl-bl)),1)
    # Book spines are usually taller than wide; rotate landscape rectifications.
    if width>height:
        width,height=height,width
        dst=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],dtype="float32")
        src=order_points(box)
        # Rotated destination mapping is handled by warping then rotating.
        warped=cv2.warpPerspective(image,cv2.getPerspectiveTransform(src,
            np.array([[0,0],[height-1,0],[height-1,width-1],[0,width-1]],dtype="float32")),(height,width))
        return cv2.rotate(warped,cv2.ROTATE_90_CLOCKWISE)
    dst=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],dtype="float32")
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(src,dst),(width,height))

def find_spines(frame, min_height=90, max_width=110, min_aspect=1.8):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    # Local contrast helps separate adjacent spine edges.
    blur=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,35,120)
    kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(3,9))
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,kernel,iterations=2)
    contours,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for c in contours:
        x,y,w,h=cv2.boundingRect(c)
        if h<min_height or w>max_width or w<8:
            continue
        aspect=h/max(w,1)
        if aspect<min_aspect:
            continue
        area=cv2.contourArea(c)
        if area<min_height*5:
            continue
        candidates.append((x,y,w,h,c))
    # left-to-right ordering for shelf inventory.
    candidates.sort(key=lambda item:item[0])
    return candidates
