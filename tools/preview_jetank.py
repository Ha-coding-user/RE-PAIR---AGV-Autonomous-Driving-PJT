"""Save fine-tuned model predictions as RGB / mask / overlay panels."""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from models.lraspp import build_lraspp
from tools.finetune_jetank import MEAN,STD,load_checkpoint,EXTS

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--images',default='datasets/JETANK/raw')
    p.add_argument('--checkpoint',default='outputs/lraspp_jetank_finetuned/best.pth')
    p.add_argument('--output',default='outputs/lraspp_jetank_finetuned/previews')
    p.add_argument('--count',type=int,default=30)
    p.add_argument('--height',type=int,default=240)
    p.add_argument('--width',type=int,default=320)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    device=torch.device(args.device)
    model=build_lraspp(num_classes=2,pretrained_backbone=False)
    model.load_state_dict(load_checkpoint(Path(args.checkpoint)),strict=True)
    model.to(device).eval()
    files=sorted(x for x in Path(args.images).rglob('*') if x.is_file() and x.suffix.lower() in EXTS)
    if not files:raise SystemExit('No images found')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    for i,path in enumerate(files[:args.count]):
        frame=cv2.imread(str(path));frame=cv2.resize(frame,(args.width,args.height))
        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB).astype(np.float32)/255
        inp=np.ascontiguousarray(((rgb-MEAN)/STD).transpose(2,0,1)[None],dtype=np.float32)
        with torch.inference_mode():
            logits=model(torch.from_numpy(inp).to(device))['out']
            mask=logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        overlay=frame.copy()
        floor=mask==1
        overlay[floor]=(0.6*overlay[floor]+0.4*np.array([0,255,0])).astype(np.uint8)
        binary=np.repeat((mask*255)[:,:,None],3,axis=2)
        panel=np.concatenate([frame,binary,overlay],axis=1)
        cv2.imwrite(str(out/'{:04d}_panel.jpg'.format(i)),panel)
        print('{}/{} floor={:.1f}%'.format(i+1,min(len(files),args.count),100*floor.mean()))
if __name__=='__main__':main()
