All models and test videos are from https://github.com/owenzlz/EgoHOS

```bash
# Build the docker image
docker build --progress=plain -t deepstream -f Dockerfile .
docker run -it --rm --gpus=all -v $(pwd):/workspace -w /workspace deepstream bash

# Download the test videos
pip install gdown
python3 -m gdown --fuzzy https://drive.google.com/file/d/1pxm-sT9idU3oa1HC6SY4vrGVvJw_ElVO/view?usp=sharing

# Download the pretrained ONNXmodels or you can convert your own model to ONNX using convert.py
python3 -m gdown --fuzzy https://drive.google.com/file/d/1tqipiGNquDDW2KzVrqsKgWrnOMhO8TUm/view?usp=sharing

# Convert ONNX to TensorRT engine
trtexec --onnx=EgoHOS/model.onnx --saveEngine=model_repository/EgoHOS/1/model.plan --fp16 --inputIOFormats=uint8:chw --outputIOFormats=uint8:chw,fp32:chw

# Run the pipeline with visualization
python3 pipeline_viz.py

# Run ONNXRuntime
pip install onnxruntime
python3 test.py

# Run the pipeline without visualization
python3 pipeline.py
```