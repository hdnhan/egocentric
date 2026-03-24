FROM nvcr.io/nvidia/deepstream:8.0-triton-multiarch AS build
RUN apt-get update && apt-get install -y git
RUN pip install build
RUN git clone https://github.com/NVIDIA-AI-IOT/deepstream_python_apps.git /deepstream_python_apps
RUN cd /deepstream_python_apps && \
    git submodule update --init && \
    python3 bindings/3rdparty/git-partial-submodule/git-partial-submodule.py restore-sparse
RUN cd /deepstream_python_apps/bindings && python3 -m build

FROM nvcr.io/nvidia/deepstream:8.0-triton-multiarch
ENV DEBIAN_FRONTEND=noninteractive

# Creating a non-root user
ARG USERNAME=dev
ARG USER_UID=1000
ARG USER_GID=1000

RUN userdel triton-server
RUN groupadd --gid $USER_GID $USERNAME \
    && useradd --uid $USER_UID --gid $USER_GID -m $USERNAME \
    && apt-get update \
    && apt-get install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME \
    && rm -rf /var/lib/apt/lists/*

USER $USERNAME

COPY --from=build --chown=${USER_UID}:${USER_GID} /deepstream_python_apps/bindings/dist/pyds*.whl /tmp
RUN pip install --no-cache-dir /tmp/pyds*.whl && rm /tmp/pyds*.whl
RUN pip install --no-cache-dir opencv-python-headless "numpy<2.0"
