from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
from .core import images, read_image, save

class MaskEditor:
    def __init__(self, image: np.ndarray, initial: np.ndarray | None = None, brush: int = 12):
        self.image=image; self.mask=np.zeros(image.shape[:2],np.uint8) if initial is None else initial.copy()
        self.brush=max(1,brush); self.drawing=False; self.erase=False; self.window="Defect Forge Mask Editor"
    def mouse(self,event,x,y,flags,param):
        if event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_RBUTTONDOWN): self.drawing=True; self.erase=event==cv2.EVENT_RBUTTONDOWN
        elif event in (cv2.EVENT_LBUTTONUP,cv2.EVENT_RBUTTONUP): self.drawing=False
        if self.drawing: cv2.circle(self.mask,(x,y),self.brush,0 if self.erase else 255,-1)
    def preview(self):
        out=self.image.copy(); tint=np.zeros_like(out); tint[:,:,2]=255; alpha=(self.mask>0)[...,None]*.45
        out=(out*(1-alpha)+tint*alpha).astype(np.uint8)
        for i,text in enumerate((f"Brush {self.brush}px","L: paint / R: erase","[ ]: brush / c: clear","s/Enter: save / n: skip / q: quit")):
            cv2.putText(out,text,(10,25+i*24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2,cv2.LINE_AA); cv2.putText(out,text,(10,25+i*24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1,cv2.LINE_AA)
        return out
    def run(self) -> str:
        cv2.namedWindow(self.window,cv2.WINDOW_NORMAL); cv2.setMouseCallback(self.window,self.mouse)
        try:
            while True:
                cv2.imshow(self.window,self.preview()); key=cv2.waitKey(20)&0xff
                if key in (ord("s"),13): return "save"
                if key==ord("n"): return "skip"
                if key in (ord("q"),27): return "quit"
                if key==ord("c"): self.mask.fill(0)
                if key==ord("["): self.brush=max(1,self.brush-2)
                if key==ord("]"): self.brush=min(200,self.brush+2)
        finally: cv2.destroyWindow(self.window)

def annotate(input_dir: Path, output_dir: Path, brush: int = 12) -> int:
    output_dir.mkdir(parents=True,exist_ok=True); count=0
    for path in images(input_dir):
        image=read_image(path); target=output_dir/f"{path.stem}.png"; initial=None
        if target.exists():
            initial=cv2.imread(str(target),cv2.IMREAD_GRAYSCALE)
            if initial is not None: initial=cv2.resize(initial,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_NEAREST)
        editor=MaskEditor(image,initial,brush); action=editor.run()
        if action=="quit": break
        if action=="save": save(target,np.where(editor.mask>127,255,0).astype(np.uint8)); count+=1
    return count
