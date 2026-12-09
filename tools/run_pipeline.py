"""One-command perception -> mapping -> random-goal A* demonstration.

Modes:
  scannet: multi-frame RGB-D + known camera pose -> global map + A*
  image/video/csi: camera-only floor segmentation -> local candidate map + A*

IMPORTANT: Never commands motors. Mono camera mode cannot detect raised obstacles,
curbs, drop-offs or geometry beyond the ground-plane hypothesis.
"""
import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.lraspp import build_lraspp
from planning.astar import astar, pixel_to_xy
from planning.monocular_mapping import CameraCalibration, LocalMapConfig, local_from_floor

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def options():
    p = argparse.ArgumentParser(description='Unified ScanNet/CSI perception-to-path pipeline')
    p.add_argument('--source', choices=['scannet','image','video','csi'], required=True)
    p.add_argument('--scene_dir', '--scene-dir', default='datasets/ScanNet/scene0000_00')
    p.add_argument('--image', help='RGB image file for source=image')
    p.add_argument('--video', help='Video file for source=video')
    p.add_argument('--calibration', help='Measured pinhole camera JSON for image/video/csi')
    p.add_argument('--checkpoint', default='outputs/lraspp_mobilenetv3_baseline/best.pth')
    p.add_argument('--output_dir', '--output-dir', default='outputs/evaluation/unified_pipeline')
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--width', type=int, default=320)
    p.add_argument('--height', type=int, default=240)
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--count', type=int, default=10, help='ScanNet frame count')
    p.add_argument('--frame_step', type=int, default=1)
    p.add_argument('--max_frames', type=int, default=10, help='CSI/video count')
    p.add_argument('--sensor_id', type=int, default=0)
    p.add_argument('--capture_width', type=int, default=1640)
    p.add_argument('--capture_height', type=int, default=1232)
    p.add_argument('--capture_fps', type=int, default=30)
    p.add_argument('--max_depth', type=float, default=5.0)
    p.add_argument('--depth_stride', type=int, default=1)
    p.add_argument('--resolution', type=float, default=0.04)
    p.add_argument('--margin', type=float, default=0.5)
    p.add_argument('--inflation_radius', type=float, default=0.18)
    p.add_argument('--plane_threshold', type=float, default=0.06)
    p.add_argument('--up_axis', choices=['x','y','z'], default='z')
    p.add_argument('--min_distance', type=float, default=0.8)
    p.add_argument('--min_component_cells', type=int, default=15)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--x_max', type=float, default=3.0, help='Monocular local map forward extent')
    p.add_argument('--y_half', type=float, default=1.0, help='Monocular half width')
    p.add_argument('--clearance', type=float, default=0.15)
    return p.parse_args()


def get_model(checkpoint, device):
    obj = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    weights = obj.get('model', obj.get('state_dict', obj)) if isinstance(obj, dict) else obj
    net = build_lraspp(num_classes=2, pretrained_backbone=False)
    net.load_state_dict(weights)
    return net.to(device).eval()


def predict(net, rgb, device):
    """RGB uint8 HWC -> floor mask uint8 HW; already resized to 320x240."""
    norm = (rgb.astype(np.float32)/255.0-MEAN)/STD
    tensor = torch.from_numpy(norm.transpose(2,0,1).copy()).unsqueeze(0).to(device)
    with torch.inference_mode():
        return net(tensor)['out'].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def predict_tensor(net, tensor, device):
    with torch.inference_mode():
        return net(tensor.unsqueeze(0).to(device))['out'].argmax(dim=1)[0].cpu().numpy().astype(np.uint8)


def colorize(grid):
    out = np.empty((*grid.shape,3), np.uint8)
    out[grid==0] = (32,184,121)
    out[grid==80] = (245,158,11)
    out[grid==100] = (239,68,68)
    out[grid==255] = (100,105,115)
    return out


def plan(grid, bounds, seed, min_distance, min_component_cells):
    from tools.plan_global_path import pick_random_endpoints
    start, goal, component_cells, distance, satisfied = pick_random_endpoints(
        grid, bounds, seed, min_distance, min_component_cells, 200)
    route = astar(grid, start, goal, float(bounds['resolution']))
    if route is None:
        raise ValueError('No A* path found despite same FREE component')
    return start, goal, route, dict(component_cells=component_cells,
                                    straight_distance_m=distance,
                                    requested_min_distance_m=min_distance,
                                    minimum_distance_met=satisfied)


def save_result(out, grid, rgb_bev, bounds, start, goal, route, extra):
    out.mkdir(parents=True, exist_ok=True)
    np.save(out/'costmap.npy', grid)
    np.save(out/'path_rc.npy', np.asarray(route.path_rc, dtype=np.int32))
    pts = np.asarray([pixel_to_xy(*rc, bounds) for rc in route.path_rc], np.float64)
    np.save(out/'path_xy.npy', pts)
    with (out/'waypoints.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id','row','col','x_m','y_m'])
        for i,(rc,xy) in enumerate(zip(route.path_rc, pts)):
            writer.writerow([i,rc[0],rc[1],round(float(xy[0]),5),round(float(xy[1]),5)])
    Image.fromarray(colorize(grid)).save(out/'costmap.png')
    Image.fromarray(rgb_bev.astype(np.uint8)).save(out/'bev_rgb.png')
    rgb = colorize(grid)
    for (ra,ca),(rb,cb) in zip(route.path_rc[:-1], route.path_rc[1:]):
        cv2.line(rgb,(ca,ra),(cb,rb),(35,65,255),1,cv2.LINE_AA)
    cv2.circle(rgb,(start[1],start[0]),3,(38,70,220),-1)
    cv2.circle(rgb,(goal[1],goal[0]),3,(190,40,210),-1)
    img = cv2.resize(rgb,None,fx=4,fy=4,interpolation=cv2.INTER_NEAREST)
    Image.fromarray(img).save(out/'planned_path.png')
    report = dict(status='planned', path_length_m=float(route.cost_m),
                  path_point_count=len(route.path_rc), start_xy_m=list(pixel_to_xy(*start,bounds)),
                  goal_xy_m=list(pixel_to_xy(*goal,bounds)), start_rc=list(start),goal_rc=list(goal),
                  bounds=bounds, extra=extra,
                  warning='Simulation planning only; never treat the resulting path as collision-certified.')
    (out/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('[PLANNED]',out,'path(m)=',round(route.cost_m,2),'nodes=',len(route.path_rc))


def save_no_path(out, grid, rgb_bev, bounds, error, extra):
    out.mkdir(parents=True,exist_ok=True)
    np.save(out/'costmap.npy',grid)
    Image.fromarray(colorize(grid)).save(out/'costmap.png')
    Image.fromarray(rgb_bev.astype(np.uint8)).save(out/'bev_rgb.png')
    (out/'result.json').write_text(json.dumps(dict(status='no_safe_candidate_path',reason=str(error),
        bounds=bounds,extra=extra), ensure_ascii=False,indent=2),encoding='utf-8')
    print('[NO PATH]',error, 'saved map:',out)


def process_scannet(args, net, device, root):
    from data.scannet_dataset import ScanNetDataset
    from tools.visualize_scannet_bev import register_depth_to_color
    from planning.global_mapping import (MappingConfig, transform_points,
        estimate_global_plane, fuse_global_map)
    dataset = ScanNetDataset(path(args.scene_dir),(args.height,args.width))
    indices = list(range(args.index,len(dataset),args.frame_step))[:args.count]
    if not indices:
        raise ValueError('No ScanNet frames at requested index')
    cfg = MappingConfig(resolution=args.resolution,margin=args.margin,
                        inflation_radius=args.inflation_radius,up_axis=args.up_axis)
    frames=[]; clouds=[]; errors=[]
    for i in indices:
        try:
            item=dataset[i]
            seg=predict_tensor(net,item['image'],device)
            xyz=register_depth_to_color(item,args.max_depth,args.depth_stride).reshape(-1,3)
            valid=np.isfinite(xyz).all(axis=1)&(xyz[:,2]>0)
            if valid.sum()<100:
                raise ValueError('Insufficient aligned RGB-D pixels')
            T=np.asarray(item['T_world_color'],np.float64)
            xyz_world=transform_points(xyz[valid],T)
            ff=(seg.reshape(-1)[valid]==1)
            frame=dict(xyz_world=xyz_world,rgb=item['rgb'].reshape(-1,3)[valid],floor=ff,
                       T_world_color=T,frame_id=item['frame_id'])
            frames.append(frame)
            if ff.sum()>=20:
                clouds.append(xyz_world[ff])
            print('[SCAN]',frame['frame_id'],'rgbd=',int(valid.sum()),'floor=',int(ff.sum()))
        except (ValueError, OSError, np.linalg.LinAlgError) as e:
            errors.append(dict(index=i,error=str(e)))
            print('[SKIP]',i,e)
    if not frames or not clouds:
        raise ValueError('Cannot estimate map: no usable RGB-D/floor observations')
    centers=np.stack([f['T_world_color'][:3,3] for f in frames])
    n,d,plane_stats=estimate_global_plane(np.concatenate(clouds), centers, cfg,
                                          threshold=args.plane_threshold,seed=args.seed)
    fused=fuse_global_map(frames,n,d,cfg)
    grid=fused['grid']; bounds=fused['bounds']
    out=root/'scannet'/dataset.root.name
    extra=dict(source='scannet',frame_ids=[f['frame_id'] for f in frames],
               skipped=errors,plane=plane_stats,basis=fused['basis'],stats=fused['stats'])
    try:
        st,gl,route,sel=plan(grid,bounds,args.seed,args.min_distance,args.min_component_cells)
        extra['selection']=sel
        save_result(out,grid,fused['rgb'],bounds,st,gl,route,extra)
    except (ValueError,RuntimeError) as e:
        save_no_path(out,grid,fused['rgb'],bounds,e,extra)


def read_camera_calibration(args):
    if not args.calibration:
        raise ValueError('--calibration <json> required for image/video/csi. No fake intrinsics allowed')
    obj=json.loads(path(args.calibration).read_text(encoding='utf-8'))
    if obj.get('verified') is not True:
        raise ValueError('calibration JSON must set verified=true after real measurements')
    c=CameraCalibration.from_dict(obj['camera'])
    c.validate()
    if (c.width,c.height)!=(args.width,args.height):
        raise ValueError('Calibration resolution does not match model input size')
    return c


def capture_pipeline(args):
    """Jetson Nano CSI path: 1640x1232 RG10 sensor mode, scaled BGR to model size."""
    return (
        'nvarguscamerasrc sensor-id=%d ! '
        'video/x-raw(memory:NVMM), width=(int)%d, height=(int)%d, '
        'format=(string)NV12, framerate=(fraction)%d/1 ! '
        'nvvidconv ! video/x-raw, width=(int)%d, height=(int)%d, '
        'format=(string)BGRx ! videoconvert ! '
        'video/x-raw, format=(string)BGR ! appsink drop=true max-buffers=1 sync=false'
    ) % (args.sensor_id,args.capture_width,args.capture_height,args.capture_fps,args.width,args.height)


def iter_camera_frames(args):
    if args.source=='image':
        if not args.image:
            raise ValueError('--image file required')
        frame=cv2.imread(str(path(args.image)), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(args.image)
        yield 0,frame
        return
    if args.source=='video':
        if not args.video:
            raise ValueError('--video file required')
        cap=cv2.VideoCapture(str(path(args.video)))
    else:
        cap=cv2.VideoCapture(capture_pipeline(args),cv2.CAP_GSTREAMER)
    if not cap.isOpened():
        raise RuntimeError('Camera/video unavailable. For CSI, stop JetBot camera users and check GStreamer/OpenCV')
    try:
        for i in range(args.max_frames):
            ret,frame=cap.read()
            if not ret or frame is None:
                print('[CAMERA] No frame; stopping')
                break
            yield i,frame
    finally:
        cap.release()


def process_monocular(args, net, device, root):
    calib=read_camera_calibration(args)
    cfg=LocalMapConfig(x_min=0.0,x_max=args.x_max,y_min=-args.y_half,y_max=args.y_half,
                       resolution=args.resolution,clearance_m=args.clearance)
    any_frame=False
    for i,bgr in iter_camera_frames(args):
        any_frame=True
        h,w=bgr.shape[:2]
        if abs(w/h - args.width/args.height)>0.03:
            raise ValueError('Input aspect ratio differs from calibrated dimensions; crop/rectify first')
        bgr=cv2.resize(bgr,(args.width,args.height),interpolation=cv2.INTER_AREA)
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        seg=predict(net,rgb,device)
        local=local_from_floor(rgb,seg,calib,cfg)
        grid=local['grid'];bounds=local['bounds']
        out=root/args.source/('%06d'%i)
        out.mkdir(parents=True,exist_ok=True)
        overlay=rgb.astype(np.float32)
        overlay[seg==1]=overlay[seg==1]*0.6+np.array([32,184,121])*0.4
        Image.fromarray(overlay.astype(np.uint8)).save(out/'floor_overlay.png')
        Image.fromarray(seg).save(out/'floor_mask.png')
        extra=dict(source=args.source,calibration=asdict(calib),map_stats=local['stats'],
                   limitations='Monocular ground-plane floor evidence ONLY; non-floor and blind areas blocked. No obstacle depth or localization. No motor commands.')
        try:
            st,gl,route,sel=plan(grid,bounds,args.seed+i,args.min_distance,args.min_component_cells)
            extra['selection']=sel
            save_result(out,grid,local['rgb'],bounds,st,gl,route,extra)
        except (ValueError,RuntimeError) as e:
            save_no_path(out,grid,local['rgb'],bounds,e,extra)
    if not any_frame:
        raise RuntimeError('No input camera frames received')


def main():
    args=options()
    if args.device=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; use --device cpu')
    if args.count<1 or args.max_frames<1 or args.frame_step<1 or args.index<0:
        raise ValueError('Invalid count/frame_step/index')
    if args.width<16 or args.height<16 or args.resolution<=0:
        raise ValueError('Invalid image/grid size')
    device=torch.device(args.device)
    net=get_model(path(args.checkpoint),device)
    root=path(args.output_dir)
    if args.source=='scannet':
        process_scannet(args,net,device,root)
    else:
        process_monocular(args,net,device,root)
    print('Complete. Motor/drive control was NOT invoked.')


if __name__=='__main__':
    main()
