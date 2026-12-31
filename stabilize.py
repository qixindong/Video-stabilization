"""用法：python stabilize.py input.mp4 --compare"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import cv2 as cv
import numpy as np


def motion(a, b):
    p = cv.goodFeaturesToTrack(a, 400, 0.01, min(20, max(5, a.shape[1] // 64)))
    if p is None or len(p) < 8:
        return None
    q, status, _ = cv.calcOpticalFlowPyrLK(a, b, p, None)
    if q is None or status.sum() < 8:
        return None
    ok = status.ravel() == 1
    H, mask = cv.findHomography(p[ok], q[ok], cv.RANSAC, 5)
    if H is None or mask.sum() < max(8, ok.sum() * .4):
        return None
    h, w = a.shape
    corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    moved = cv.perspectiveTransform(corners, H)
    if not np.isfinite(H).all() or np.max(abs(moved-corners)/[w,h]) > .3:
        return None
    return H


def trajectory(src, window):
    cap = cv.VideoCapture(str(src))
    fps = cap.get(cv.CAP_PROP_FPS)
    paths, starts = [], [0]
    prev = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
            current = np.eye(3)
            if prev is not None:
                H = motion(prev, gray)
                if H is not None:
                    current = H @ paths[-1]
                # 切镜、跟踪失败或矩阵病态时，重新开始一段轨迹
                if H is None or abs(current[2,2]) < 1e-8 or np.linalg.cond(current) > 1e9:
                    starts.append(len(paths))
                    current = np.eye(3)
            paths.append(current / current[2,2])
            prev = gray
    finally:
        cap.release()
    if not paths or not (0 < fps < 1000):
        raise ValueError('无法读取视频或帧率')
    raw = np.array(paths)
    smooth = raw.copy()
    for i, j in zip(starts, starts[1:] + [len(raw)]):
        smooth[i:j] = cv.blur(raw[i:j].reshape(-1, 9), (1, window)).reshape(-1, 3, 3)
    print(f'{len(raw)} 帧，{fps:g} fps，分为 {len(starts)} 段')
    return smooth @ np.linalg.inv(raw), fps, prev.shape


def main():
    parser = argparse.ArgumentParser(description='视频防抖，默认每边裁掉 10%')
    parser.add_argument('input', type=Path)
    parser.add_argument('--window', type=int, default=41, help='平滑窗口，正奇数')
    parser.add_argument('--crop', type=float, default=.1, help='每边裁剪比例')
    parser.add_argument('--compare', action='store_true', help='另存上下对比视频')
    args = parser.parse_args()
    if args.window < 1 or args.window % 2 == 0 or not 0 <= args.crop < .45:
        parser.error('窗口须为正奇数，裁剪比例须在 [0, 0.45) 内')
    src = args.input
    outputs = [src.with_name(src.stem + '_stable.mp4')]
    if args.compare:
        outputs.append(src.with_name(src.stem + '_compare.mp4'))
    if any(f.exists() for f in outputs):
        parser.error('输出文件已存在，请先改名以免覆盖')
    transforms, fps, (h,w) = trajectory(src, args.window)
    x, y = round(w*args.crop), round(h*args.crop)
    W, H = (w-2*x)//2*2, (h-2*y)//2*2
    with tempfile.TemporaryDirectory() as tmp:
        files = [Path(tmp)/f.name for f in outputs]
        cap = cv.VideoCapture(str(src))
        writers = []
        try:
            for i, file in enumerate(files):
                writer = cv.VideoWriter(str(file), cv.VideoWriter_fourcc(*'mp4v'), fps, (W,H*(i+1)))
                if not writer.isOpened():
                    raise RuntimeError('无法创建 MP4')
                writers.append(writer)
            for M in transforms:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('第二次读取时视频提前结束')
                fixed = cv.warpPerspective(frame, M, (w,h))[y:y+H,x:x+W]
                writers[0].write(np.ascontiguousarray(fixed))
                if args.compare:
                    pair = np.vstack([frame[y:y+H,x:x+W], fixed])
                    for i, label in enumerate(['ORIGINAL','STABILIZED']):
                        scale = max(.4, W/1350)
                        pos = (round(W*.03), i*H+round(H*.12))
                        for thickness,color in [(5,(0,0,0)),(1,(80,245,255))]:
                            cv.putText(pair,label,pos,cv.FONT_HERSHEY_DUPLEX,scale,color,thickness,cv.LINE_AA)
                    writers[1].write(pair)
        finally:
            cap.release()
            for writer in writers:
                writer.release()
        for file, out in zip(files, outputs):
            if shutil.which('ffmpeg'):
                subprocess.run(['ffmpeg','-v','error','-n','-i',str(file),'-i',str(src),
                                '-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac',
                                '-movflags','+faststart',str(out)],check=True)
            else:
                print('未找到 FFmpeg，输出无声视频')
                shutil.move(str(file),str(out))
            print(out)


if __name__ == '__main__':
    main()
