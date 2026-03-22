FROM nvcr.io/nvidia/deepstream:8.0-triton-multiarch AS build
RUN apt-get update && apt-get install -y git
RUN pip install build
RUN git clone https://github.com/NVIDIA-AI-IOT/deepstream_python_apps.git /deepstream_python_apps
RUN cd /deepstream_python_apps && \
    git submodule update --init && \
    python3 bindings/3rdparty/git-partial-submodule/git-partial-submodule.py restore-sparse
RUN cd /deepstream_python_apps/bindings && python3 -m build

FROM nvcr.io/nvidia/deepstream:8.0-triton-multiarch
COPY --from=build /deepstream_python_apps/bindings/dist/pyds*.whl /
RUN pip install --no-cache-dir /pyds*.whl && rm /pyds*.whl
RUN pip install --no-cache-dir opencv-python-headless "numpy<2.0"
