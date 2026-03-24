import os
import time
import ctypes
from glob import glob

import gi
import cv2
import pyds
import numpy as np

gi.require_version("Gst", "1.0")
from gi.repository import Gst, GLib

Gst.init(None)

THRESHOLD = 0.001
COUNT =  {
    "left": 0,
    "right": 0,
    "both": 0,
    "total": 0,
    "time": 0
}


def bus_call(bus, message, loop):
    t = message.type
    if t == Gst.MessageType.EOS:
        print("End-of-stream")
        loop.quit()
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        print("Error:", err, debug)
        loop.quit()
    return True


def draw_mask_contours(batch_meta, frame_meta, mask_array, color=(1.0, 0.0, 0.0, 1.0)):
    # 1. Find contours in the binary mask
    contours, _ = cv2.findContours(mask_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        # 2. Simplify the contour to reduce metadata load
        epsilon = 0.001 * cv2.arcLength(contour, True)
        approx_points = cv2.approxPolyDP(contour, epsilon, True)
        points = approx_points.reshape(-1, 2)
        
        num_points = len(points)
        if num_points < 2:
            continue

        # 3. Draw segments across multiple display_meta if necessary
        display_meta = None
        line_idx = 0

        for i in range(num_points):
            # If we haven't started or we've hit the 16-line limit
            if display_meta is None or line_idx >= 16:
                if display_meta:
                    pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)
                display_meta = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
                line_idx = 0

            # Connect current point to next (looping at the end)
            p1 = points[i]
            p2 = points[(i + 1) % num_points]

            lp = display_meta.line_params[line_idx]
            lp.x1, lp.y1 = p1[0], p1[1]
            lp.x2, lp.y2 = p2[0], p2[1]
            lp.line_width = 1
            lp.line_color.set(*color)
            
            line_idx += 1
            display_meta.num_lines = line_idx

        # Add the final/remaining meta for this contour
        if display_meta:
            pyds.nvds_add_display_meta_to_frame(frame_meta, display_meta)


def osd_sink_pad_buffer_probe(pad, info, u_data):
    global COUNT

    buffer = info.get_buffer()
    if not buffer:
        return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer))
    l_frame = batch_meta.frame_meta_list

    while l_frame is not None:
        try:
            frame_meta = pyds.NvDsFrameMeta.cast(l_frame.data)
        except StopIteration:
            break

        mask = None
        freq = None
     
        l_user = frame_meta.frame_user_meta_list
        while l_user is not None:
            try:
                user_meta = pyds.NvDsUserMeta.cast(l_user.data)
            except StopIteration:
                break

            if user_meta.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
                tensor_meta = pyds.NvDsInferTensorMeta.cast(user_meta.user_meta_data)

                for i in range(tensor_meta.num_output_layers):
                    layer = pyds.get_nvds_LayerInfo(tensor_meta, i)
                    name = layer.layerName
                    shape = layer.dims.d[:layer.dims.numDims]
                    # print(name, shape, layer.dataType)

                    if name == "mask":
                        ptr = ctypes.cast(
                            pyds.get_ptr(layer.buffer),
                            ctypes.POINTER(ctypes.c_uint8)
                        )
                        mask = np.ctypeslib.as_array(ptr, shape=shape)
                        # print("MASK", mask.shape, mask.dtype)

                    if name == "freq":
                        ptr = ctypes.cast(
                            pyds.get_ptr(layer.buffer),
                            ctypes.POINTER(ctypes.c_float)
                        )
                        freq = np.ctypeslib.as_array(ptr, shape=shape)
                        # print("FREQ", freq)

            l_user = l_user.next


        if freq is not None:
            COUNT["left"] += int(freq[1] >= THRESHOLD)
            COUNT["right"] += int(freq[2] >= THRESHOLD)
            COUNT["both"] += int(freq[1] >= THRESHOLD and freq[2] >= THRESHOLD)
            COUNT["total"] += 1

        if mask is not None:
            draw_mask_contours(batch_meta, frame_meta, (mask == 1).astype(np.uint8), color=(1.0, 0.0, 0.0, 1.0))
            draw_mask_contours(batch_meta, frame_meta, (mask == 2).astype(np.uint8), color=(0.0, 0.0, 1.0, 1.0))

        l_frame = l_frame.next

    return Gst.PadProbeReturn.OK


def main(path: str):
    name = os.path.basename(path)
    output_dir = "output/nvds"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, name)

    for k in COUNT.keys():
        COUNT[k] = 0
   
    pipeline_str = """
        filesrc location={path} !
        qtdemux ! h264parse ! nvv4l2decoder ! queue ! mux.sink_0
        nvstreammux name=mux batch-size=1 width=480 height=360 enable-padding=0 interpolation-method=1 live-source=0 !
        nvinferserver config-file-path=config_infer.txt !
        nvvideoconvert !
        nvdsosd name=osd !
        nvvideoconvert !
        nvv4l2h264enc bitrate=4000000 !
        h264parse !
        mp4mux !
        filesink location={output_path} sync=0
    """

    pipeline = Gst.parse_launch(pipeline_str.format(path=path, output_path=output_path))

    osd = pipeline.get_by_name("osd")
    srcpad = osd.get_static_pad("sink")
    srcpad.add_probe(Gst.PadProbeType.BUFFER, osd_sink_pad_buffer_probe, 0)

    loop = GLib.MainLoop()

    bus = pipeline.get_bus()
    bus.add_signal_watch()
    bus.connect("message", bus_call, loop)

    pipeline.set_state(Gst.State.PLAYING)

    start_time = time.time()
    try:
        loop.run()
    except Exception as e:
        print(e)
    finally:
        end_time = time.time()
        COUNT["time"] = end_time - start_time

    print("Final count:", COUNT)
    pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    paths = glob("testvideos/*.mp4")
    for path in paths:
        print(f"Processing {path}")
        main(path)
        print("\n\n")