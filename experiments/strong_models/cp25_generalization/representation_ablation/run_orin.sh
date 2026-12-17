#!/usr/bin/env bash
set -euo pipefail
cd /home/mxck/trajectory-representation-ablation
for dimensions in 60 16 8 4; do
    folder="$PWD/flow_${dimensions}"
    cp benchmark_orin.py "$folder/benchmark_orin.py"
    if [[ ! -e "$folder/camera_frames.npz" ]]; then
        cp /home/mxck/trajectory-benchmark/camera_frames.npz "$folder/"
        cp /home/mxck/trajectory-benchmark/tactics.cache "$folder/"
    fi
    if [[ -f "$folder/flow_20.fp16.main.json" ]]; then continue; fi
    docker run --rm --name vayro-representation-benchmark --runtime=nvidia --network=none \
        --cap-drop=ALL --security-opt=no-new-privileges --ulimit memlock=-1 \
        -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --user "$(id -u):$(id -g)" \
        -v "$folder:/bench" vayro-trajectory-benchmark:20261217 /bench/benchmark_orin.py \
        --steps 20 --precision fp16 > "$folder/benchmark.log" 2>&1
    echo "Finished Flow-${dimensions}"
done
nvpmodel -q > device_power_mode.txt
docker image inspect vayro-trajectory-benchmark:20261217 > container_image.json
