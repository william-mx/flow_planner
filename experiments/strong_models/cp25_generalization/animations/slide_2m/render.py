"""Make slide assets, explicitly separating model states from an idealised overlay.

The requested presentation correction uses map geometry. It is not a new model,
an accuracy evaluation, or a simulation of a car controlled by the prediction.
"""
import argparse
import json
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
CAMERA_SIZE, BEV_SIZE = (1280, 720), (640, 720)
SIZE, FPS, PLAN_SECONDS = (1944, 720), 30, 3.2
BG, GRID, MUTED, WHITE = '#0c2330', '#29404c', '#9eb3bd', '#f1f5f7'
PINK = (244, 115, 181)
ORIGIN, METRE = (320, 616), 150
SAMPLES = 161
FONT_DIR = Path('/usr/share/fonts/truetype/dejavu')
FONTS = {n: ImageFont.truetype(str(FONT_DIR/'DejaVuSans.ttf'), n) for n in [12, 14, 16, 18, 20, 22]}


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def presentation_paths(data, states, plan, step, current):
    """Keep the noise-to-path motion, but replace its endpoint by the idealised route.

    p_display(t, s) = p_ideal(s) + w(s) [p_raw(t, s) - p_raw(1, s)].
    The first 18 cm point straight ahead. A quintic blend joins the map centre by
    135 cm, keeping the visible start aligned even when the recorded car is offset.
    During driving, the remaining horizon shrinks and the join follows the car.
    """
    anchor = int(data['plan_indices'][plan])
    pose = data['poses'][current]
    progress = float(data['arc_m'][current]-data['arc_m'][anchor])
    remaining = max(.3, 3.-progress)
    s = np.linspace(0, remaining, SAMPLES)
    coordinate = (data['map_coordinate'][current]+data['map_direction']*s) % data['map_arc'][-1]
    world = np.stack([np.interp(coordinate, data['map_arc'], data['map_center'][:, a]) for a in range(2)], axis=-1)
    center = (world-pose[:2])@rotation(pose[2])
    z = np.clip((s-.18)/1.17, 0, 1)
    blend = z**3*(10-15*z+6*z**2)
    straight = np.c_[s, np.zeros(len(s))]
    ideal = straight+blend[:, None]*(center-straight)

    k = min(int(step), 19)
    raw = states[plan, k]*(1-(step-k))+states[plan, k+1]*(step-k)
    residual = raw-states[plan, -1]
    nominal = np.linspace(0, 3, 31)
    residual = np.concatenate([np.zeros((6, 1, 2)), residual], axis=1)
    residual = np.array([[np.interp(s, nominal, path[:, a]) for a in range(2)] for path in residual]).transpose(0, 2, 1)
    residual = residual@rotation(data['poses'][anchor, 2]).T@rotation(pose[2])
    return ideal[None]+blend[None, :, None]*residual


def curve(draw, xy, valid, color, width):
    indices = np.flatnonzero(valid)
    for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1):
        if len(run) >= 2:
            draw.line([tuple(p) for p in xy[run]], fill=color, width=width, joint='curve')


def render_frame(data, states, plan, step, current, travelling=False, to_update=2.):
    camera = Image.fromarray(cv2.resize(data['images'][current], CAMERA_SIZE, interpolation=cv2.INTER_CUBIC)).convert('RGBA')
    bev = Image.new('RGBA', BEV_SIZE, BG)
    draw = ImageDraw.Draw(bev)
    for lateral in np.arange(-2, 2.01, .5):
        u = ORIGIN[0]-lateral*METRE
        draw.line((u, 90, u, 662), fill=GRID if lateral else '#355361', width=1)
    for forward in np.arange(-.5, 3.51, .5):
        v = ORIGIN[1]-forward*METRE
        if 90 < v < 663:
            draw.line((24, v, 616, v), fill=GRID, width=1)
            if forward in [1, 2, 3]:
                draw.text((26, v-25), f'{forward:g} m', font=FONTS[20], fill=WHITE)
    status = f'DRIVING  ·  next update in {to_update:0.1f} m' if travelling else f'FLOW  {min(int(step),20):02d} / 20'
    draw.text((26, 22), status, font=FONTS[18], fill=WHITE)
    for i in range(20):
        draw.rounded_rectangle((26+i*29, 59, 47+i*29, 63), radius=2, fill=PINK if i < step else GRID)
    draw.text((28, 673), 'LEFT', font=FONTS[18], fill=WHITE)
    draw.text((612, 673), 'RIGHT', font=FONTS[18], fill=WHITE, anchor='ra')
    draw.text((320, 705), 'Idealised trajectory illustration', font=FONTS[12], fill=MUTED, anchor='ms')

    paths = presentation_paths(data, states, plan, step, current)
    camera_layer = Image.new('RGBA', CAMERA_SIZE, (0, 0, 0, 0))
    bev_layer = Image.new('RGBA', BEV_SIZE, (0, 0, 0, 0))
    cd, bd = ImageDraw.Draw(camera_layer), ImageDraw.Draw(bev_layer)
    inverse = np.linalg.inv(data['homography'])
    # Draw generated samples only. There is deliberately no reference/GT curve.
    for sample in range(5, -1, -1):
        path = paths[sample]
        q = np.c_[path, np.ones(len(path))]@inverse.T
        uv = q[:, :2]/q[:, 2:]
        hood = np.interp(uv[:, 0], [0, 80, 160, 240, 320, 400, 480, 560, 640], [304, 298, 286, 279, 276, 279, 291, 313, 337])
        # Leave a conservative gap above the bonnet, including its raised sides.
        visible = np.isfinite(uv).all(1) & (path[:, 0] > .35) & (uv[:, 0] > 4) & (uv[:, 0] < 636) & (uv[:, 1] > 90) & (uv[:, 1] < np.minimum(hood-12, 260))
        camera_xy = uv*2
        bev_xy = np.c_[ORIGIN[0]-path[:, 1]*METRE, ORIGIN[1]-path[:, 0]*METRE]
        in_bev = (path[:, 0] > -.1) & (path[:, 0] < 3.5) & (abs(path[:, 1]) < 1.98)
        if sample == 0:
            curve(cd, camera_xy, visible, (5, 16, 22, 130), 12)
            curve(cd, camera_xy, visible, (*PINK, 255), 6)
            curve(bd, bev_xy, in_bev, (*PINK, 35), 14)
            curve(bd, bev_xy, in_bev, (*PINK, 255), 5)
            for (x, y), valid in zip(bev_xy[::8], in_bev[::8]):
                if valid: bd.ellipse((x-3, y-3, x+3, y+3), fill=(*PINK, 255))
        else:
            alpha = round(80*(1-step/20))
            curve(cd, camera_xy, visible, (*PINK, alpha), 2)
            curve(bd, bev_xy, in_bev, (*PINK, alpha), 2)
    camera = Image.alpha_composite(camera, camera_layer)
    bev = Image.alpha_composite(bev, bev_layer)

    # Vehicle remains upright and fixed; the idealised trajectory begins on its axis.
    draw = ImageDraw.Draw(bev)
    ox, oy = ORIGIN
    for dx in [-22, 15]:
        for dy in [-20, 14]:
            draw.rounded_rectangle((ox+dx, oy+dy, ox+dx+7, oy+dy+14), radius=2, fill='#050d13')
    draw.rounded_rectangle((ox-15, oy-30, ox+15, oy+32), radius=9, fill='#dfe6e9', outline=WHITE, width=2)
    draw.rounded_rectangle((ox-12, oy-22, ox+12, oy+23), radius=6, fill='#d2dde2')
    draw.polygon([(ox-11, oy-15), (ox+11, oy-15), (ox+9, oy+2), (ox-9, oy+2)], fill='#274555')
    draw.rounded_rectangle((ox-9, oy+14, ox+9, oy+23), radius=3, fill='#3c5766')
    draw.line((ox-9, oy-25, ox+9, oy-25), fill='#ffffff', width=3)
    draw = ImageDraw.Draw(camera)
    draw.rounded_rectangle((1013, 678, 1260, 705), radius=6, fill=(8, 24, 33, 190))
    draw.text((1137, 691), 'Idealised trajectory overlay', font=FONTS[16], fill=WHITE, anchor='mm')
    frame = Image.new('RGB', SIZE, BG)
    frame.paste(camera.convert('RGB'), (0, 0))
    frame.paste(bev.convert('RGB'), (1304, 0))
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    data = dict(np.load(ROOT/'replay.npz'))
    states = np.load(ROOT/'flow_states.npz')['paths']
    first = int(data['plan_indices'][0])
    poster = render_frame(data, states, 0, 20., first)
    poster.save(ROOT/'poster.png')
    poster.crop((0, 0, 1280, 720)).save(ROOT/'camera_poster.png')
    poster.crop((1304, 0, 1944, 720)).save(ROOT/'bev_poster.png')
    for name, entries in [('convergence', [(0, step) for step in [0., 1., 2., 5., 10., 20.]]),
                          ('road_positions', [(plan, 20.) for plan in range(len(data['plan_indices']))])]:
        sheet = Image.new('RGB', (1944, 360*((len(entries)+1)//2)), BG)
        for i, (plan, step) in enumerate(entries):
            image = render_frame(data, states, plan, step, int(data['plan_indices'][plan]))
            sheet.paste(image.resize((972, 360), Image.Resampling.LANCZOS), ((i%2)*972, (i//2)*360))
        sheet.save(ROOT/f'{name}.png')
    displayed = np.array([[presentation_paths(data, states, p, k, int(anchor)) for k in range(21)]
                          for p, anchor in enumerate(data['plan_indices'])])
    np.savez_compressed(ROOT/'presentation_states.npz', paths=displayed)
    if args.preview: raise SystemExit(0)

    video = ROOT/'camera_and_bev.mp4'
    writer = imageio_ffmpeg.write_frames(str(video), SIZE, fps=FPS, codec='libx264', quality=7, macro_block_size=1,
                                       output_params=['-preset', 'fast', '-threads', '6', '-movflags', '+faststart'])
    writer.send(None)
    count, phases = 0, []
    for plan, anchor in enumerate(data['plan_indices']):
        end = int(data['plan_indices'][plan+1]) if plan+1 < len(data['plan_indices']) else len(data['poses'])-1
        distance = float(data['arc_m'][end]-data['arc_m'][anchor])
        begin = count
        timing = [0, .35, .85, 1., 1.35, 1.5, 1.9, 2.05, 2.4, 2.55, 2.95, PLAN_SECONDS]
        steps = [0, 0, 1, 1, 2, 2, 5, 5, 10, 10, 20, 20]
        for seconds in np.arange(round(PLAN_SECONDS*FPS))/FPS:
            step = float(np.interp(seconds, timing, steps))
            image = render_frame(data, states, plan, step, int(anchor))
            writer.send(np.asarray(image))
            count += 1
        drive = count
        for fraction in np.linspace(0, 1, max(2, round(distance*FPS))):
            wanted = data['arc_m'][anchor]+fraction*distance
            current = int(np.argmin(abs(data['arc_m'][anchor:end+1]-wanted)))+int(anchor)
            remaining = distance-float(data['arc_m'][current]-data['arc_m'][anchor])
            image = render_frame(data, states, plan, 20., current, True, remaining)
            writer.send(np.asarray(image))
            count += 1
        phases.append(dict(plan=plan+1, generation_start_frame=begin, drive_start_frame=drive, end_frame=count,
                           native_planning_frame=int(data['frames'][anchor]), travelled_m=distance))
        print(f'Rendered {plan+1}/7: {count} frames', flush=True)
    for _ in range(FPS):
        writer.send(np.asarray(image))
        count += 1
    writer.close()

    # Identical timeline for the two separate slide panels and the combined version.
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for name, crop in [('camera', '1280:720:0:0'), ('bev', '640:720:1304:0')]:
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(video), '-vf', f'crop={crop}',
                        '-c:v', 'libx264', '-crf', '18', '-preset', 'fast', '-threads', '4', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(ROOT/f'{name}.mp4')], check=True)
    for name, width in [('camera', 640), ('bev', 320), ('camera_and_bev', 972)]:
        subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(ROOT/f'{name}.mp4'), '-filter_complex',
                        f'fps=12,scale={width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
                        '-loop', '0', str(ROOT/f'{name}.gif')], check=True)
    report = dict(fps=FPS, video_frames=count, duration_seconds=count/FPS, recorded_distance_m=float(data['arc_m'][-1]),
                  panels=dict(camera=[1280,720], bev=[640,720], combined=list(SIZE)), phases=phases,
                  no_ground_truth_curve=True, idealised=True, samples=6, highlighted_sample=0,
                  actual_model_states='flow_states.npz; unchanged explicit 20-step Euler inference',
                  displayed_model_states='presentation_states.npz; p_ideal + spatial_blend * (p_raw(t) - p_raw(1))',
                  correction='Map-centred from 1.35 m, straight vehicle-aligned first 0.18 m, quintic join between. Recomputed during recorded motion.',
                  camera='Real continuous recorded replay. Frozen while convergence is shown, then retimed to 1 m/s by recorded arc. No image synthesis.',
                  gif='Full video, 12 fps, half-size panels, looping; not a shortened preview.',
                  camera_controlled_by_prediction=False)
    (ROOT/'rendering.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
