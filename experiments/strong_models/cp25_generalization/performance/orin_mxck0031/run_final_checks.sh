#!/usr/bin/env bash
set -euo pipefail
cd /home/mxck/trajectory-benchmark
run_python() {
    docker run --rm --name vayro-trajectory-benchmark --runtime=nvidia --network=none \
        --cap-drop=ALL --security-opt=no-new-privileges --ulimit memlock=-1 \
        -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --user "$(id -u):$(id -g)" \
        -v "$PWD:/bench" vayro-trajectory-benchmark:20261217 "$@"
}
run_python /bench/check_preprocessing.py > preprocessing_path_check.log 2>&1
run_python /bench/benchmark_orin.py --steps 20 --precision fp16 --iterations 1000 \
    --repeat repeat > flow_20.fp16.repeat.log 2>&1
docker image inspect vayro-trajectory-benchmark:20261217 > container_image.json
echo 'Finished preprocessing check and 1,000-request repeat'
