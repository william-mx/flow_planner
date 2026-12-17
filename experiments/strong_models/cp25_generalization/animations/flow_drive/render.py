"""Render actual flow states over paused cameras, then replay each3m drive segment."""
import argparse
import json
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/home/william/backups/ava-audit-20261214/vayro-all-bc-trajectory-v1')
SIZE, FPS = (1600, 900), 30
BG, PANEL, BORDER = '#080f1c', '#101e30', '#253950'
TEXT, MUTED, CYAN, PINK, GREEN = '#ecf3fa', '#96aec5', '#36d7ee', '#f066b0', '#b9df83'
CAMERA = (40, 174, 1040, 585)
BEV = (1110, 174, 450, 585)
ORIGIN, METRE = (1335, 697), 119
PLAN_SECONDS = 3.65
FONT_DIR = Path('/usr/share/fonts/truetype/dejavu')
FONTS = {(size, bold): ImageFont.truetype(str(FONT_DIR/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')), size)
         for size in [11, 12, 14, 15, 16, 17, 18, 19, 20, 22, 24, 34] for bold in [False, True]}


def text(draw, xy, value, size=18, color=TEXT, bold=False, anchor=None):
    draw.text(xy, value, font=FONTS[size, bold], fill=color, anchor=anchor)


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def curve(draw, xy, valid, color, width):
    indices = np.flatnonzero(valid)
    for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1):
        if len(run) >= 2: draw.line([tuple(p) for p in xy[run]], fill=color, width=width, joint='curve')


def dense(path):
    return np.stack([np.interp(np.linspace(0, 29, 240), np.arange(30), path[:, a]) for a in range(2)], axis=-1)


def draw_paths(frame, paths, reference, h, color):
    overlay = Image.new('RGBA', SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for i, path in enumerate([reference]+list(paths[::-1])):
        p = dense(path)
        q = np.c_[p, np.ones(len(p))]@np.linalg.inv(h).T
        uv = q[:, :2]/q[:, 2:]
        visible = np.isfinite(uv).all(1) & (p[:, 0] > .35) & (uv[:, 0] > 4) & (uv[:, 0] < 636) & (uv[:, 1] > 90) & (uv[:, 1] < 330)
        # Conservative static foreground mask for this camera car's visible hood.
        hood_top = np.interp(uv[:, 0], [0, 80, 160, 240, 320, 400, 480, 560, 640], [304, 298, 286, 279, 276, 279, 291, 313, 337])
        visible &= uv[:, 1] < hood_top-3
        camera_xy = uv*CAMERA[2]/640+np.array(CAMERA[:2])
        bev_xy = np.c_[ORIGIN[0]-p[:, 1]*METRE, ORIGIN[1]-p[:, 0]*METRE]
        in_bev = (p[:, 0] > -.12) & (p[:, 0] < 3.95) & (abs(p[:, 1]) < 1.68)
        selected = i == len(paths)
        if i == 0:
            # Dashed reference is an evaluation overlay; never a model input.
            dashed = np.arange(len(p)) % 16 < 9
            curve(draw, camera_xy, visible & dashed, (185, 223, 131, 215), 3)
            curve(draw, bev_xy, in_bev & dashed, (185, 223, 131, 150), 2)
        else:
            alpha = 245 if selected else 85
            if selected:
                curve(draw, camera_xy, visible, (3, 10, 20, 150), 9)
                curve(draw, bev_xy, in_bev, (3, 10, 20, 180), 9)
            curve(draw, camera_xy, visible, (*color, alpha), 5 if selected else 2)
            curve(draw, bev_xy, in_bev, (*color, alpha), 5 if selected else 2)
            if selected:
                dots = np.c_[ORIGIN[0]-path[:, 1]*METRE, ORIGIN[1]-path[:, 0]*METRE]
                for (x, y), point in zip(dots, path):
                    if -.1 < point[0] < 3.9 and abs(point[1]) < 1.65:
                        draw.ellipse((x-2, y-2, x+2, y+2), fill=(*color, 255))
    return Image.alpha_composite(frame.convert('RGBA'), overlay).convert('RGB')


def map_inset(frame, context, poses, current, world_path, color):
    overlay = Image.new('RGBA', SIZE, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    box = (62, 195, 234, 390)
    draw.rounded_rectangle(box, radius=14, fill=(8, 15, 28, 220), outline=(79, 111, 143, 180))
    text(draw, (77, 208), 'RECORDED POSITION', 11, MUTED, True)
    def point(p): return np.c_[148+p[..., 0]*18.4, 307-p[..., 1]*18.4]
    draw.line([tuple(p) for p in point(context)], fill=(108, 132, 156, 170), width=2)
    draw.line([tuple(p) for p in point(poses[:current+1, :2])], fill=(178, 200, 220, 220), width=2)
    draw.line([tuple(p) for p in point(world_path)], fill=(*color, 245), width=3)
    x, y = point(poses[current, :2])[0]
    yaw = poses[current, 2]
    direction = np.array([np.cos(yaw), -np.sin(yaw)])
    side = np.array([-direction[1], direction[0]])
    triangle = [np.array([x, y])+direction*8, np.array([x, y])-direction*5+side*5, np.array([x, y])-direction*5-side*5]
    draw.polygon([tuple(p) for p in triangle], fill=(236, 243, 250, 255))
    return Image.alpha_composite(frame.convert('RGBA'), overlay).convert('RGB')


def render_frame(data, states, context, plan, step, current, travelling, travelled, segment_length, finished=False):
    frame = Image.new('RGB', SIZE, BG)
    draw = ImageDraw.Draw(frame)
    color = tuple(np.rint(np.array([240, 102, 176])*(1-step/20)+np.array([54, 215, 238])*(step/20)).astype(int))
    text(draw, (40, 28), 'FROM NOISE TO A ROAD TRAJECTORY', 34, bold=True)
    text(draw, (42, 78), 'Image-conditioned flow matching  /  30 waypoints  /  3 m horizon', 18, MUTED)
    phase = 'REPLAY COMPLETE' if finished else 'DRIVE THE NEXT 3 m' if travelling else 'GENERATE A TRAJECTORY'
    phase_color = CYAN if travelling or finished else PINK
    draw.rounded_rectangle((1110, 34, 1560, 95), radius=16, fill=PANEL, outline=phase_color, width=2)
    text(draw, (1335, 64), phase, 19, phase_color, True, 'mm')
    text(draw, (40, 124), f'PLAN {plan+1:02d} / {len(data["plan_indices"]):02d}', 16, TEXT, True)
    text(draw, (246, 124), 'FLOW TIME', 12, MUTED, True)
    text(draw, (350, 124), f't = {step/20:0.2f}', 16, color, True)
    for k in range(21):
        x = 515+k*35
        active = k <= step
        draw.ellipse((x-4, 129-4, x+4, 129+4), fill=color if active else BORDER)
    text(draw, (1558, 125), f'EULER STEP {int(step):02d} / 20', 15, MUTED, True, 'ra')
    text(draw, (42, 153), 'REAL CAMERA  /  CP25 TEST RECORDING', 12, MUTED, True)
    text(draw, (1112, 153), 'VEHICLE FRAME  /  x FORWARD, y LEFT', 12, MUTED, True)
    x, y, w, h = CAMERA
    camera = Image.fromarray(cv2.resize(data['images'][current], (w, h), interpolation=cv2.INTER_CUBIC))
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w-1, h-1), radius=18, fill=255)
    frame.paste(camera, (x, y), mask)
    draw.rounded_rectangle((1110, 174, 1560, 759), radius=18, fill=PANEL, outline=BORDER, width=2)
    for lateral in np.arange(-1.5, 1.6, .5):
        u = ORIGIN[0]-lateral*METRE
        draw.line((u, 227, u, 712), fill=BORDER if lateral else '#40566f', width=1)
    for forward in np.arange(0, 4.1, .5):
        v = ORIGIN[1]-forward*METRE
        draw.line((1133, v, 1536, v), fill=BORDER, width=1)
        if forward in [1, 2, 3]: text(draw, (1144, v-19), f'{forward:g} m', 12, MUTED)
    text(draw, (1335, 194), 'FORWARD', 11, MUTED, True, 'ma')
    text(draw, (1160, 726), 'LEFT', 11, MUTED, True)
    text(draw, (1493, 726), 'RIGHT', 11, MUTED, True)
    k = min(int(step), 19)
    fraction = step-k
    paths = states[plan, k]*(1-fraction)+states[plan, k+1]*fraction
    anchor = int(data['plan_indices'][plan])
    pose_anchor, pose_now = data['poses'][anchor], data['poses'][current]
    world = paths@rotation(pose_anchor[2]).T+pose_anchor[:2]
    local = (world-pose_now[:2])@rotation(pose_now[2])
    target_world = data['targets'][plan]@rotation(pose_anchor[2]).T+pose_anchor[:2]
    target_now = (target_world-pose_now[:2])@rotation(pose_now[2])
    frame = draw_paths(frame, local, target_now, data['homography'], color)
    frame = map_inset(frame, context, data['poses'], current, world[0], color)
    draw = ImageDraw.Draw(frame)
    # Ego icon stays fixed while the world and recorded camera move around it.
    ox, oy = ORIGIN
    for dx in [-17, 11]:
        for dy in [-15, 10]: draw.rounded_rectangle((ox+dx, oy+dy, ox+dx+6, oy+dy+13), radius=2, fill='#050a12')
    draw.rounded_rectangle((ox-11, oy-22, ox+11, oy+24), radius=6, fill='#d4e4ef', outline='#ffffff', width=2)
    draw.polygon([(ox-8, oy-10), (ox+8, oy-10), (ox+6, oy+5), (ox-6, oy+5)], fill='#264459')
    draw.line((ox-8, oy-16, ox+8, oy-16), fill=CYAN, width=3)
    label = 'RECORDED MOTION  ·  1 m/s PLAYBACK' if travelling else 'FIXED CAMERA  ·  MODEL WEIGHTS STAY FIXED'
    text(draw, (58, 778), label, 15, MUTED, True)
    message = 'Follow the recorded drive, then generate again.' if travelling else 'Gaussian coefficients → learned velocity → 30 waypoints'
    text(draw, (42, 808), message, 20, TEXT)
    text(draw, (1558, 782), f'{travelled:0.1f} / {segment_length:0.1f} m', 22, CYAN, True, 'ra')
    # Recorded arc progress across all five cycles, rather than a teleported car.
    progress = float(data['arc_m'][current]/data['arc_m'][-1])
    draw.rounded_rectangle((42, 848, 1558, 855), radius=3, fill=BORDER)
    if progress > 0: draw.rounded_rectangle((42, 848, 42+1516*progress, 855), radius=3, fill=CYAN)
    for a in data['plan_indices']:
        u = 42+1516*float(data['arc_m'][a]/data['arc_m'][-1])
        draw.ellipse((u-5, 846, u+5, 857), fill=TEXT)
    text(draw, (42, 872), 'RECORDED DRIVE REPLAY  •  camera motion is not controlled by the prediction', 12, MUTED)
    text(draw, (1558, 872), 'Cyan: sample 0 + five seeds     Dashed green: map reference', 12, MUTED, anchor='ra')
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    data = dict(np.load(ROOT/'replay.npz'))
    states = np.load(ROOT/'flow_states.npz')['paths']
    context = np.load(SOURCE/'inputs/cp25-map.npz')['center']
    first = int(data['plan_indices'][0])
    frame = render_frame(data, states, context, 0, 20., first, False, 0., 3.)
    frame.save(ROOT/'poster.png')
    preview = Image.new('RGB', (1600, 1350), BG)
    for panel, step in enumerate([0., 1., 2., 5., 10., 20.]):
        image = render_frame(data, states, context, 0, step, first, False, 0., 3.)
        preview.paste(image.resize((800, 450), Image.Resampling.LANCZOS), ((panel % 2)*800, (panel//2)*450))
    preview.save(ROOT/'convergence_contact_sheet.png')
    if args.preview: raise SystemExit(0)
    video = ROOT/'flow_drive.mp4'
    writer = imageio_ffmpeg.write_frames(str(video), SIZE, fps=FPS, codec='libx264', quality=7, macro_block_size=1,
                                         output_params=['-preset', 'fast', '-movflags', '+faststart'])
    writer.send(None)
    count = 0
    anchors = data['plan_indices']
    phase_frames = []
    for plan, anchor in enumerate(anchors):
        end = int(anchors[plan+1]) if plan+1 < len(anchors) else len(data['poses'])-1
        distance = float(data['arc_m'][end]-data['arc_m'][anchor])
        # Slow early updates, which carry most of the convergence, with true step labels.
        timing = [0, .45, .95, 1.10, 1.45, 1.60, 2.10, 2.25, 2.60, 2.75, 3.25, PLAN_SECONDS]
        steps = [0, 0, 1, 1, 2, 2, 5, 5, 10, 10, 20, 20]
        begin_count = count
        for seconds in np.arange(round(PLAN_SECONDS*FPS))/FPS:
            step = float(np.interp(seconds, timing, steps))
            image = render_frame(data, states, context, plan, step, int(anchor), False, 0., distance)
            writer.send(np.asarray(image)); count += 1
        generate_end = count
        for fraction in np.linspace(0, 1, max(2, round(distance*FPS))):
            wanted = data['arc_m'][anchor]+fraction*distance
            current = int(np.argmin(abs(data['arc_m'][anchor:end+1]-wanted)))+int(anchor)
            image = render_frame(data, states, context, plan, 20., current, True, float(data['arc_m'][current]-data['arc_m'][anchor]), distance)
            writer.send(np.asarray(image)); count += 1
        phase_frames.append(dict(plan=plan+1, generation_start_frame=begin_count, drive_start_frame=generate_end,
                                 end_frame=count, native_planning_frame=int(data['frames'][anchor]), travelled_m=distance))
        print(f'Rendered plan{plan+1}/{len(anchors)}: {count} video frames', flush=True)
    for _ in range(FPS):
        image = render_frame(data, states, context, len(anchors)-1, 20., len(data['poses'])-1, True, distance, distance, finished=True)
        writer.send(np.asarray(image)); count += 1
    writer.close()
    # Short looping preview; the MP4 retains the full-resolution five-cycle drive.
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(video), '-t', '12', '-filter_complex',
                    'fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
                    '-loop', '0', str(ROOT/'preview.gif')], check=True)
    (ROOT/'rendering.json').write_text(json.dumps(dict(width=SIZE[0], height=SIZE[1], fps=FPS, video_frames=count,
        duration_seconds=count/FPS, recorded_distance_m=float(data['arc_m'][-1]), phases=phase_frames,
        flow_state_interpolation='Linear between stored Euler states; early steps slowed for visibility.',
        camera_replay='Nearest real camera/pose frame by recorded arc distance; no synthesized camera images.',
        samples=6, highlighted_sample=0, camera_controlled_by_prediction=False), indent=2))
    print('Saved', video, 'and looping preview', flush=True)
