#!/usr/bin/env bash
set -euo pipefail
cd /home/mxck/trajectory-benchmark
for spec in '20 fp16 1' '20 fp32 1' '1 fp16 1' '2 fp16 1' '5 fp16 1' '10 fp16 1' '20 fp16 6'; do
    read -r steps precision samples <<< "$spec"
    model="flow_${steps}"
    if [[ "$samples" != 1 ]]; then model="${model}_K${samples}"; fi
    if [[ -f "${model}.${precision}.main.json" ]]; then continue; fi
    docker run --rm --name vayro-trajectory-benchmark --runtime=nvidia --network=none \
        --cap-drop=ALL --security-opt=no-new-privileges --ulimit memlock=-1 \
        -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
        -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --user "$(id -u):$(id -g)" \
        -v "$PWD:/bench" vayro-trajectory-benchmark:20261217 /bench/benchmark_orin.py \
        --steps "$steps" --precision "$precision" --samples "$samples" \
        > "${model}.${precision}.main.log" 2>&1
    echo "Finished ${model}.${precision}"
done
docker run --rm --name vayro-trajectory-benchmark --runtime=nvidia --network=none \
    --cap-drop=ALL --security-opt=no-new-privileges --ulimit memlock=-1 \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --user "$(id -u):$(id -g)" \
    -v "$PWD:/bench" vayro-trajectory-benchmark:20261217 /bench/benchmark_paced.py \
    > paced_10hz.log 2>&1
echo 'Finished 10 Hz paced test'
