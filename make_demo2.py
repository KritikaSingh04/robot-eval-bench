"""More animations for the README.

    demo_moving_target.gif   open-loop vs closed-loop when the target jumps mid-reach
    demo_ur5e.gif            the second arm (UR5e) reaching three targets with closed-loop control

Usage:
    python make_demo2.py
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from second_arm import GAIN, MAX_STEP, ROBOTS, Arm

W, H, FPS = 480, 360, 15
TOLERANCE_MM = 10


def font(size):
    for path in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT, SMALL = font(18), font(15)


def caption(frame, title, line, verdict=None):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 56], fill=(255, 255, 255))
    draw.text((14, 8), title, font=FONT, fill=(20, 24, 29))
    if verdict:
        colour = (10, 143, 34) if verdict == "PASS" else (210, 59, 59)
        draw.rounded_rectangle([12, 32, 62, 52], radius=4, fill=colour)
        draw.text((18, 34), verdict, font=SMALL, fill=(255, 255, 255))
        draw.text((72, 34), line, font=SMALL, fill=(20, 24, 29))
    else:
        draw.text((14, 34), line, font=SMALL, fill=(95, 103, 113))
    return np.asarray(img)


def save_gif(path, frames):
    images = [Image.fromarray(f).quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
              for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / FPS), loop=0)
    print(f"Saved {path}")


class Scene:
    """An arm plus a movable orange target ball, with a camera to film it."""

    def __init__(self, name, lookat, distance, azimuth, elevation=-18):
        spec = mujoco.MjSpec.from_file(ROBOTS[name]["file"])
        ball = spec.worldbody.add_body(name="target", mocap=True)
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.035, 0, 0], rgba=[1, 0.3, 0.05, 1],
                      contype=0, conaffinity=0)
        self.arm = Arm(name)                       # for sizes, limits and the home pose
        self.arm.model = spec.compile()            # the same robot, now with the ball in the scene
        self.arm.model.vis.global_.offwidth, self.arm.model.vis.global_.offheight = W, H
        self.arm.hand = self.arm.model.body(ROBOTS[name]["hand"]).id
        self.renderer = mujoco.Renderer(self.arm.model, height=H, width=W)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation

    def film(self, data):
        self.renderer.update_scene(data, self.cam)
        return self.renderer.render()


def run(scene, data, targets, closed_loop, title, seconds, jump_at=None, hold=1.0):
    """Reach for targets[0]; if jump_at is set, the target switches to targets[1] at that time."""
    arm, m, n = scene.arm, scene.arm.model, scene.arm.n
    command = data.ctrl[:n].copy()
    if not closed_loop:
        command = arm.solve_ik(data, targets[0])
    frames, start, step, target = [], data.time, 0, targets[0]
    while data.time - start < seconds + hold:
        t = data.time - start
        if jump_at is not None and t >= jump_at:
            target = targets[1]
        data.mocap_pos[0] = target
        if closed_loop and step % 10 == 0:
            move = GAIN * (target - data.xpos[arm.hand])
            size = np.linalg.norm(move)
            if size > MAX_STEP:
                move *= MAX_STEP / size
            J = arm.jacobian(data)
            command = command + J.T @ np.linalg.solve(J @ J.T + 0.05**2 * np.eye(3), move)
        data.ctrl[:n] = np.clip(command, arm.ctrl_low, arm.ctrl_high)
        mujoco.mj_step1(m, data)
        data.qfrc_applied[:n] = data.qfrc_bias[:n]
        mujoco.mj_step2(m, data)
        step += 1
        if len(frames) < t * FPS:
            error = np.linalg.norm(target - data.xpos[arm.hand]) * 1000
            if t < seconds:
                note = "target jumped" if jump_at is not None and t >= jump_at else "distance to target"
                frames.append(caption(scene.film(data), title, f"{note}: {error:.0f} mm"))
            else:
                verdict = "PASS" if error <= TOLERANCE_MM else "FAIL"
                frames.append(caption(scene.film(data), title, f"{error:.0f} mm from target", verdict))
    return frames


# ---- 1. open-loop vs closed-loop on a moving target (Franka Panda) ----
panda = Scene("Franka Panda", lookat=[0.3, 0.0, 0.42], distance=2.0, azimuth=135)
first, second = np.array([0.45, 0.25, 0.35]), np.array([0.55, -0.15, 0.45])
left = run(panda, panda.arm.fresh(), [first, second], False, "Open-loop: decides once", 3.4, jump_at=1.2)
right = run(panda, panda.arm.fresh(), [first, second], True, "Closed-loop: keeps correcting", 3.4, jump_at=1.2)
gap = np.full((H, 6, 3), 255, np.uint8)
save_gif("demo_moving_target.gif", [np.hstack([a, gap, b]) for a, b in zip(left, right)])

# ---- 2. the second arm ----
ur5e = Scene("UR5e", lookat=[0.0, 0.25, 0.38], distance=1.7, azimuth=40)
data = ur5e.arm.fresh()
frames = []
rng = np.random.default_rng(3)
for i in range(3):
    target = ur5e.arm.random_target(rng)
    frames += run(ur5e, data, [target], True, f"UR5e (second arm)  ·  reach {i + 1} of 3", 2.4, hold=0.8)
save_gif("demo_ur5e.gif", frames)
