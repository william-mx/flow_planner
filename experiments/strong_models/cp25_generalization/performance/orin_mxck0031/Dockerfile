FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg python3-venv \
    && curl -fsSL https://repo.download.nvidia.com/jetson/jetson-ota-public.asc | gpg --dearmor -o /usr/share/keyrings/jetson.gpg \
    && echo 'deb [signed-by=/usr/share/keyrings/jetson.gpg] https://repo.download.nvidia.com/jetson/common r39.2 main' > /etc/apt/sources.list.d/jetson.list
# Downloaded NVIDIA package is hash-checked before staging. Build mount avoids embedding its archive.
RUN --mount=type=bind,source=packages,target=/packages dpkg -i /packages/libnvinfer10_10.16.2.10-1+cuda13.2_arm64.deb \
    && apt-get update && apt-get install -y --no-install-recommends \
       python3-libnvinfer=10.16.2.10-1+cuda13.2 cuda-cudart-13-2 \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir numpy==2.5.5 pillow==13.0.0 opencv-python-headless==5.1.0.95 cuda-bindings==13.2.0
ENV LD_LIBRARY_PATH=/usr/local/cuda/lib64
ENTRYPOINT ["/opt/venv/bin/python"]
