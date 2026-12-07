"""Vision: find the cube from a camera image.

An overhead camera looks down at the table. From its picture we work out
where the cube is and how it is turned, with no access to the simulator's
true values. Then we measure how wrong that estimate is.

Usage:
    python vision.py                 # measure perception error, realistic lighting
    python vision.py --ideal         # fixed lighting, no pixel noise
    python vision.py --calibrate     # fit the correction and save it
    python vision.py --image         # save camera_view.png with the detection drawn on
"""
import argparse
import json
import os

import mujoco
import numpy as np

CAM_POS = np.array([0.5, 0.1, 1.0])     # camera position (m); it looks straight down
CAM_FOVY = 40.0                          # vertical field of view (degrees)
IMG = 480                                # image is IMG x IMG pixels
CUBE_HALF = 0.02
CALIBRATION_FILE = "camera_calibration.json"

# In realistic mode the camera is not mounted exactly where the robot believes it is.
# This is a fixed property of the setup, the same on every trial, like a real installation error.
CAMERA_MOUNT_ERROR = np.array([0.015, -0.010, 0.0])

# The arm swings to this pose so it does not block the camera's view of the table.
LOOK_POSE = np.array([1.5708, 0, 0, -1.5708, 0, 1.5708, -0.7853])


def add_camera(spec):
    spec.worldbody.add_camera(name="overhead", pos=CAM_POS, fovy=CAM_FOVY)


def pixel_to_table(u, v, height):
    """Turn a pixel into a point on a horizontal plane at `height` (pinhole camera model)."""
    focal = (IMG / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)       # focal length in pixels
    scale = (CAM_POS[2] - height) / focal                      # metres per pixel at that height
    x = CAM_POS[0] + (u - IMG / 2) * scale
    y = CAM_POS[1] - (v - IMG / 2) * scale                     # image rows run downward
    return x, y


def detect_cube(image, top_only=True):
    """Find the orange cube. Returns (x, y, yaw) in metres and radians, or None if not seen."""
    r, g, b = [image[:, :, k].astype(int) for k in range(3)]
    # Orange: red is the strongest channel and blue is far weaker. The test on green is loose
    # on purpose: under bright light the cube overexposes and turns yellow in the image.
    mask = (r > 60) & (r >= g) & (r > 2.0 * b)
    rows, cols = np.nonzero(mask)
    if len(rows) < 60:
        return None
    # keep only pixels near the main blob, to ignore stray specks
    cu, cv = np.median(cols), np.median(rows)
    near = (np.abs(cols - cu) < 45) & (np.abs(rows - cv) < 45)
    cols, rows = cols[near], rows[near]
    if top_only:
        # The top face is lit from above and is the brightest part. Keeping only it
        # avoids being pulled sideways by the darker side faces the camera also sees.
        brightness = r[rows, cols]
        bright = brightness > 0.75 * np.percentile(brightness, 95)
        cols, rows = cols[bright], rows[bright]
    if len(rows) < 60:
        return None

    # +0.5: a pixel's index is its top-left corner, but the light it recorded came from its centre
    x, y = pixel_to_table(cols.mean() + 0.5, rows.mean() + 0.5, 2 * CUBE_HALF)   # top face height

    # Angle: try every rotation and keep the one where the blob fits the tightest upright box.
    pts = np.stack([cols - cols.mean(), -(rows - rows.mean())], axis=1)
    best_angle, best_area = 0.0, np.inf
    for angle in np.deg2rad(np.arange(-45, 45, 1.0)):
        c, s = np.cos(angle), np.sin(angle)
        px, py = pts[:, 0] * c + pts[:, 1] * s, -pts[:, 0] * s + pts[:, 1] * c
        area = (np.percentile(px, 99) - np.percentile(px, 1)) * (np.percentile(py, 99) - np.percentile(py, 1))
        if area < best_area:
            best_angle, best_area = angle, area
    return x, y, best_angle


def load_calibration():
    """A small correction fitted from known cube positions (see --calibrate)."""
    if not os.path.exists(CALIBRATION_FILE):
        return None
    with open(CALIBRATION_FILE) as f:
        return np.array(json.load(f)["matrix"])


def apply_calibration(x, y, matrix):
    if matrix is None:
        return x, y
    return tuple(np.array([x, y, 1.0]) @ matrix)


def set_lighting(model, defaults, rng, realistic):
    """Realistic mode: brighter or dimmer lights on every trial, and the camera slightly misplaced."""
    model.cam_pos[model.camera("overhead").id] = CAM_POS + (CAMERA_MOUNT_ERROR if realistic else 0)
    scale = rng.uniform(0.45, 1.5) if realistic else 1.0
    model.light_diffuse[:] = np.clip(defaults["light"] * scale, 0, 1)
    model.vis.headlight.diffuse[:] = np.clip(defaults["headlight"] * scale, 0, 1)
    model.vis.headlight.ambient[:] = np.clip(defaults["ambient"] * scale, 0, 1)
    return scale


def lighting_defaults(model):
    return {"light": model.light_diffuse.copy(), "headlight": model.vis.headlight.diffuse.copy(),
            "ambient": model.vis.headlight.ambient.copy()}


def take_picture(model, data, renderer, rng, realistic):
    renderer.update_scene(data, "overhead")
    image = renderer.render().astype(float)
    if realistic:
        image += rng.normal(0, 6, image.shape)                 # sensor noise
    return np.clip(image, 0, 255).astype(np.uint8)


def angle_difference(a, b):
    """Smallest difference between two cube angles; a cube looks the same every 90 degrees."""
    d = (a - b + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return abs(d)


def main():
    from pick_place import build_scene, CUBE_AREA_LOW, CUBE_AREA_HIGH
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=300)
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--ideal", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--image", action="store_true")
    parser.add_argument("--whole-blob", action="store_true",
                        help="use every orange pixel, side faces included (the naive detector)")
    args = parser.parse_args()

    model = build_scene()
    lights = lighting_defaults(model)
    renderer = mujoco.Renderer(model, height=IMG, width=IMG)
    cube_body = model.body("cube").id
    cube_q = model.jnt_qposadr[model.body_jntadr[cube_body]]
    matrix = None if args.calibrate else load_calibration()
    seed = 900 if args.calibrate else args.seed        # calibration uses its own scenes

    truth, raw, estimate, missed = [], [], [], 0
    for i in range(args.scenes):
        rng = np.random.default_rng(seed * 100000 + i)
        xy = rng.uniform(CUBE_AREA_LOW, CUBE_AREA_HIGH)
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        set_lighting(model, lights, rng, not args.ideal)
        data = mujoco.MjData(model)
        data.qpos[:7] = LOOK_POSE
        data.qpos[cube_q:cube_q + 7] = [xy[0], xy[1], CUBE_HALF, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(model, data)
        image = take_picture(model, data, renderer, rng, not args.ideal)
        found = detect_cube(image, top_only=not args.whole_blob)
        if found is None:
            missed += 1
            continue
        x, y, est_yaw = found
        cx, cy = apply_calibration(x, y, matrix)
        truth.append([xy[0], xy[1], yaw])
        raw.append([x, y])
        estimate.append([cx, cy, est_yaw])

        if args.image and i == 0:
            from PIL import Image, ImageDraw
            picture = Image.fromarray(image)
            draw = ImageDraw.Draw(picture)
            focal = (IMG / 2) / np.tan(np.deg2rad(CAM_FOVY) / 2)
            # draw where the detector saw the cube in the image (before any calibration)
            u = IMG / 2 + (x - CAM_POS[0]) * focal / (CAM_POS[2] - 2 * CUBE_HALF)
            v = IMG / 2 - (y - CAM_POS[1]) * focal / (CAM_POS[2] - 2 * CUBE_HALF)
            draw.ellipse([u - 26, v - 26, u + 26, v + 26], outline=(40, 255, 120), width=2)
            draw.line([u - 34, v, u + 34, v], fill=(40, 255, 120), width=1)
            draw.line([u, v - 34, u, v + 34], fill=(40, 255, 120), width=1)
            picture.save("camera_view.png")
            print("Saved camera_view.png")

    truth, raw, estimate = np.array(truth), np.array(raw), np.array(estimate)

    if args.calibrate:
        # Fit: true position = [x, y, 1] @ matrix. Least squares on scenes with known positions.
        A = np.column_stack([raw, np.ones(len(raw))])
        matrix, *_ = np.linalg.lstsq(A, truth[:, :2], rcond=None)
        with open(CALIBRATION_FILE, "w") as f:
            json.dump({"matrix": matrix.tolist(), "scenes": len(raw)}, f, indent=2)
        before = np.linalg.norm(raw - truth[:, :2], axis=1) * 1000
        after = np.linalg.norm(A @ matrix - truth[:, :2], axis=1) * 1000
        print(f"Calibrated on {len(raw)} scenes. Position error: median {np.median(before):.1f} mm "
              f"-> {np.median(after):.1f} mm. Saved {CALIBRATION_FILE}")
        return

    pos_error = np.linalg.norm(estimate[:, :2] - truth[:, :2], axis=1) * 1000
    bias = (estimate[:, :2] - truth[:, :2]).mean(0) * 1000
    yaw_error = np.rad2deg([angle_difference(e, t) for e, t in zip(estimate[:, 2], truth[:, 2])])
    mode = "ideal" if args.ideal else "realistic"
    print(f"Perception test: {args.scenes} scenes, {mode} lighting, "
          f"calibration: {'on' if matrix is not None else 'off'}")
    print(f"  cube not found:   {missed} of {args.scenes}")
    print(f"  position error:   median {np.median(pos_error):.1f} mm, 95th percentile {np.percentile(pos_error, 95):.1f} mm")
    print(f"  average offset:   x {bias[0]:+.1f} mm, y {bias[1]:+.1f} mm   (a steady offset means a systematic error)")
    print(f"  angle error:      median {np.median(yaw_error):.1f} deg, 95th percentile {np.percentile(yaw_error, 95):.1f} deg")


if __name__ == "__main__":
    main()
