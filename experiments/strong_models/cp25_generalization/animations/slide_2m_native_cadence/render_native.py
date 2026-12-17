"""Keep every camera image, in order, at the recording's nominal 15 Hz cadence."""
import json
import subprocess
import sys
from pathlib import Path
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent/'slide_2m'
sys.path.insert(0, str(PARENT))
from render import render_frame, SIZE, PLAN_SECONDS

FPS, CAMERA_FPS = 30, 15


if __name__ == '__main__':
    data = dict(np.load(PARENT/'replay.npz'))
    states = np.load(PARENT/'flow_states.npz')['paths']
    stamps = (data['timestamps_ns']-data['timestamps_ns'][0])/1e9
    native_intervals = np.diff(stamps)
    assert np.all(np.diff(data['frames']) == 1)
    assert np.max(abs(native_intervals-1/15)) < .001

    # First provide a direct comparison: all native RGB images, without overlays or pauses.
    native = imageio_ffmpeg.write_frames(str(ROOT/'original_camera_15fps.mp4'), (640,360), fps=CAMERA_FPS,
        codec='libx264', quality=8, macro_block_size=1,
        output_params=['-preset','fast','-threads','4','-movflags','+faststart'])
    native.send(None)
    for image in data['images']: native.send(image)
    native.close()

    video = ROOT/'camera_and_bev.mp4'
    writer = imageio_ffmpeg.write_frames(str(video), SIZE, fps=FPS, codec='libx264', quality=7, macro_block_size=1,
        output_params=['-preset','fast','-threads','6','-movflags','+faststart'])
    writer.send(None)
    count, phases, source_indices = 0, [], []
    for plan, anchor in enumerate(data['plan_indices']):
        end = int(data['plan_indices'][plan+1]) if plan+1 < len(data['plan_indices']) else len(data['poses'])-1
        distance = float(data['arc_m'][end]-data['arc_m'][anchor])
        begin = count
        timing = [0,.35,.85,1.,1.35,1.5,1.9,2.05,2.4,2.55,2.95,PLAN_SECONDS]
        steps = [0,0,1,1,2,2,5,5,10,10,20,20]
        for seconds in np.arange(round(PLAN_SECONDS*FPS))/FPS:
            step = float(np.interp(seconds, timing, steps))
            image = render_frame(data, states, plan, step, int(anchor))
            writer.send(np.asarray(image))
            source_indices.append(int(anchor))
            count += 1
        drive = count
        # Two output frames per real camera frame. Pose distances never select RGB frames.
        # The next planning pause displays 'end', so this half-open interval has no overlap.
        for current in range(int(anchor), end):
            remaining = distance-float(data['arc_m'][current]-data['arc_m'][anchor])
            image = render_frame(data, states, plan, 20., current, True, remaining)
            for _ in range(2):
                writer.send(np.asarray(image))
                source_indices.append(current)
                count += 1
        phases.append(dict(plan=plan+1, generation_start_frame=begin, drive_start_frame=drive, end_frame=count,
            source_start_index=int(anchor), source_end_index=end, travelled_m=distance,
            recorded_drive_seconds=float(stamps[end]-stamps[anchor]), displayed_drive_seconds=(end-int(anchor))/15))
        print(f'Rendered {plan+1}/{len(data["plan_indices"])}: {count} frames', flush=True)
    image = render_frame(data, states, len(data['plan_indices'])-1, 20., len(data['images'])-1, True, 0.)
    for _ in range(FPS):
        writer.send(np.asarray(image))
        source_indices.append(len(data['images'])-1)
        count += 1
    writer.close()
    np.savez_compressed(ROOT/'camera_timeline.npz', source_indices=source_indices)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for name,crop in [('camera','1280:720:0:0'),('bev','640:720:1304:0')]:
        subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(video),'-vf',f'crop={crop}',
            '-c:v','libx264','-crf','18','-preset','fast','-threads','4','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(ROOT/f'{name}.mp4')],check=True)
    for name,width in [('camera',640),('bev',320),('camera_and_bev',972)]:
        subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(ROOT/f'{name}.mp4'),'-filter_complex',
            f'fps=15,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
            '-loop','0',str(ROOT/f'{name}.gif')],check=True)
    report = dict(fps=FPS, camera_cadence_fps=15, gif_fps=15, video_frames=count, duration_seconds=count/FPS,
        native_frames=len(stamps), native_duration_seconds=float(stamps[-1]),
        native_interval_ms=dict(minimum=float(native_intervals.min()*1e3),median=float(np.median(native_intervals)*1e3),maximum=float(native_intervals.max()*1e3)),
        nominal_drive_seconds=(len(stamps)-1)/15,
        drive_timing_difference_seconds=float((len(stamps)-1)/15-stamps[-1]),
        native_frame_id_gaps=0, phases=phases,
        correction='All real camera frames in order; each is shown twice in a 30 fps container. Native 15 Hz cadence, no pose-based time warping.',
        rgb_interpolation=False, camera_frames_skipped=False, speed_forced_to_1m_per_second=False,
        intentional_generation_pause_seconds=PLAN_SECONDS, replanning_interval_m='1.91–2.07',
        trajectory_overlay='Same idealised, vehicle-aligned, map-corrected illustration as slide_2m; no ground-truth curve.',
        no_new_model_inference_or_training=True)
    (ROOT/'rendering.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
