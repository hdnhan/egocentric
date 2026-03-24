import os
import time
import json
import ctypes
from glob import glob

import gi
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


def infer_sink_pad_buffer_probe(pad, info, u_data):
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

        l_frame = l_frame.next

    return Gst.PadProbeReturn.OK


def main(path: str):
    for k in COUNT.keys():
        COUNT[k] = 0
   
    pipeline_str = """
        filesrc location={path} !
        qtdemux ! h264parse ! nvv4l2decoder ! queue ! mux.sink_0
        nvstreammux name=mux batch-size=1 width=480 height=360 enable-padding=0 interpolation-method=1 live-source=0 !
        nvinferserver config-file-path=config_infer.txt !
        fakesink name=fakesink sync=0
    """

    pipeline = Gst.parse_launch(pipeline_str.format(path=path))

    fakesink = pipeline.get_by_name("fakesink")
    sinkpad = fakesink.get_static_pad("sink")
    sinkpad.add_probe(Gst.PadProbeType.BUFFER, infer_sink_pad_buffer_probe, 0)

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
    return COUNT


if __name__ == "__main__":
    paths = glob("testvideos/*.mp4")
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)

    result = {}
    for path in paths:
        name = os.path.basename(path)
        print(f"Processing {path}")
        result[name] = main(path)
        with open(os.path.join(output_dir, "result.json"), "w") as fp:
            json.dump(result, fp, indent=4)
        print("\n\n")