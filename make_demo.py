"""Make the two demo animations for the README.

    demo_reach.gif     the arm reaching four targets in a row
    demo_outside.gif   classical vs learned on a target outside the training area

Usage:
    python make_demo.py
"""
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from policy import LearnedPolicy
from reach import MODEL, TOLERANCE, solve_ik
from run_trials import pick_target

W, H, FPS = 480, 360, 15


def font(size):
    for path in ["/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


FONT, SMALL = font(18), font(15)


def save_gif(path, frames):
    """Save with a colour palette per frame, so the orange target and the PASS/FAIL colours survive."""
    images = [Image.fromarray(f).quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
              for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / FPS), loop=0)


def build():
    """The arm plus a movable, see-through target ball."""
    spec = mujoco.MjSpec.from_file(MODEL)
    ball = spec.worldbody.add_body(name="target", mocap=True)
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.035, 0, 0],
                  rgba=[1, 0.3, 0.05, 1], contype=0, conaffinity=0)
    model = spec.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    return model


def camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.3, 0.0, 0.42]
    cam.distance, cam.azimuth, cam.elevation = 2.0, 135, -18
    return cam


def caption(frame, title, line, colour=(20, 24, 29)):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W, 56], fill=(255, 255, 255))
    draw.text((14, 8), title, font=FONT, fill=(20, 24, 29))
    if line.startswith(("PASS", "FAIL")):
        # a solid badge, so the verdict is readable at a glance
        draw.rounded_rectangle([12, 32, 62, 52], radius=4, fill=colour)
        draw.text((18, 34), line[:4], font=SMALL, fill=(255, 255, 255))
        draw.text((72, 34), line[4:].strip(), font=SMALL, fill=(20, 24, 29))
    else:
        draw.text((14, 34), line, font=SMALL, fill=colour)
    return np.asarray(img)


def reach(model, data, renderer, cam, target, joint_goal, title, seconds=2.4, hold=0.8):
    """Drive to joint_goal with gravity compensation and return captioned frames."""
    data.mocap_pos[0] = target
    data.ctrl[:7] = np.clip(joint_goal, model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1])
    frames, start = [], data.time
    while data.time - start < seconds + hold:
        mujoco.mj_step1(model, data)
        data.qfrc_applied[:7] = data.qfrc_bias[:7]
        mujoco.mj_step2(model, data)
        if len(frames) < (data.time - start) * FPS:
            error = np.linalg.norm(target - data.body("hand").xpos) * 1000
            moving = data.time - start < seconds
            if moving:
                line, colour = f"distance to target: {error:.0f} mm", (95, 103, 113)
            elif error <= TOLERANCE * 1000:
                line, colour = f"PASS   {error:.1f} mm from target", (10, 143, 34)
            else:
                line, colour = f"FAIL   {error:.0f} mm from target", (210, 59, 59)
            renderer.update_scene(data, cam)
            frames.append(caption(renderer.render(), title, line, colour))
    return frames, np.linalg.norm(target - data.body("hand").xpos)


def fresh(model):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    return data


model = build()
renderer = mujoco.Renderer(model, height=H, width=W)
cam = camera()

# ---- 1. four reaches in a row ----
targets = [[0.50, 0.30, 0.30], [0.60, -0.25, 0.50], [0.35, -0.35, 0.20], [0.45, 0.10, 0.65]]
data = fresh(model)
frames = []
for n, t in enumerate(targets, 1):
    t = np.array(t)
    goal = solve_ik(model, data, t)
    f, _ = reach(model, data, renderer, cam, t, goal, f"Reach {n} of {len(targets)}  ·  inverse kinematics")
    frames += f
save_gif("demo_reach.gif", frames)
print("Saved demo_reach.gif")

# ---- 2. classical vs learned on an outside target ----
policy = LearnedPolicy()
chosen, fallback = None, (0.0, None)
for seed in range(60):
    t = pick_target(np.random.default_rng(seed), outside=True)
    d = fresh(model)
    goal, ik_error = solve_ik(model, d, t, return_error=True)
    if ik_error > 0.001:
        continue                                   # skip targets the arm cannot reach
    _, learned_error = reach(model, fresh(model), renderer, cam, t, policy.joint_goal(t), "")
    if 0.04 < learned_error < 0.15:                # a clear but typical miss
        chosen = (t, goal)
        break
    if learned_error > fallback[0]:
        fallback = (learned_error, (t, goal))
if chosen is None:
    chosen = fallback[1]

t, goal = chosen
left, _ = reach(model, fresh(model), renderer, cam, t, goal, "Classical  ·  target outside training area", hold=1.6)
right, _ = reach(model, fresh(model), renderer, cam, t, policy.joint_goal(t), "Learned  ·  same target", hold=1.6)
gap = np.full((H, 6, 3), 255, np.uint8)
both = [np.hstack([a, gap, b]) for a, b in zip(left, right)]
save_gif("demo_outside.gif", both)
print("Saved demo_outside.gif")
