import os
import argparse
from glob import glob

import cv2
import numpy as np
import onnxruntime as rt

parser = argparse.ArgumentParser()
parser.add_argument("--video_dir", type=str, default="testvideos")
args = parser.parse_args()

sess = rt.InferenceSession("EgoHOS/model.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

output_dir = "output/ort"
os.makedirs(output_dir, exist_ok=True)

left_color = np.array([0, 0, 255])   # Red
right_color = np.array([255, 0, 0])  # Blue
alpha=0.5

print(f"Processing videos from {args.video_dir}:")
files = glob(os.path.join(args.video_dir, "*.mp4"))
for idx, video_path in enumerate(files):
    print(f"[{idx+1}/{len(files)}] {os.path.basename(video_path)}")
    video = cv2.VideoCapture(video_path)
    num_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    count = 0
    fps = video.get(cv2.CAP_PROP_FPS)
    w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(os.path.join(output_dir, os.path.basename(video_path)), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    while True:
        ret, frame = video.read()
        if not ret:
            break
        print(f"\t[{count+1}/{num_frames}]")
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (480, 360))
        frame = frame.transpose(2, 0, 1)
        mask, freq = sess.run(None, {"image": frame})
        print(f"\t\tFrequency: {freq}")
        frame = frame.transpose(1, 2, 0)
        overlay = frame.copy()
        overlay[mask == 1] = left_color
        overlay[mask == 2] = right_color
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        frame = cv2.resize(frame, (w, h)) # resize to original size
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        count += 1
    video.release()
    writer.release()