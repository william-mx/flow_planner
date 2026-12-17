"""Check request latency after real 100 ms gaps with normal dynamic clocks."""
import json
import time
import cv2
import numpy as np
from benchmark_orin import ROOT, Predictor, preprocess, summary

if __name__ == '__main__':
    cv2.setNumThreads(1)
    model = Predictor(ROOT/'flow_20.fp16.engine')
    camera = dict(np.load(ROOT/'camera_frames.npz'))
    transform = camera['transform']@np.array([[1.,0.,0.],[0.,1.,173.],[0.,0.,1.]])
    rng = np.random.default_rng(2027)
    timings, schedule_lateness = [], []
    deadline = time.perf_counter()
    for i in range(330):
        time.sleep(max(0., deadline-time.perf_counter()))
        start = time.perf_counter()
        image = preprocess(camera['raw'][i%64], transform, crop_only=True)
        prediction = model.predict(image, rng.standard_normal((1,8),dtype=np.float32))
        elapsed = (time.perf_counter()-start)*1000
        assert np.isfinite(prediction).all()
        if i >= 30:
            timings.append(elapsed)
            schedule_lateness.append((start-deadline)*1000)
        deadline += .1
    result = summary(timings)
    result.update(deadlines_missed=int(np.count_nonzero(np.asarray(timings)>=100.)),
                  scheduled_deadlines_missed=int(np.count_nonzero(np.asarray(timings)+np.asarray(schedule_lateness)>=100.)),
                  request_rate_hz=10, test_seconds=30, scheduling_lateness=summary(schedule_lateness),
                  protocol='20-step FP16 CUDA graph, crop-only preprocessing (rounding differences checked separately), fresh noise, transfers and CPU output. 30 warmup requests, 300 measured requests at 10 Hz; normal 25W dynamic clocks; no competing ROS/perception workloads. Capture/ROS/controller excluded.')
    np.save(ROOT/'paced_10hz.timings.npy',timings)
    (ROOT/'paced_10hz.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
