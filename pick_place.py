"""Pick and place: the arm picks up a cube and puts it in a marked zone.

This is real manipulation: the gripper has to close on the cube, friction has
to hold it, and the cube can slip, drop or get knocked away.

Usage:
    python pick_place.py                  # 100 realistic trials
    python pick_place.py --ideal          # perfect camera, motors and cube
    python pick_place.py --align          # turn the gripper to match the cube's angle
    python pick_place.py --align --sweep  # how heavy a cube can it carry?
    python pick_place.py --align --vision # find the cube with the camera instead of being told
    python pick_place.py --gif            # also save pick_place.gif of one attempt
    python pick_place.py --trials 300 --seed 7
"""
import argparse
import csv
import time

import mujoco
import numpy as np

from run_trials import wilson_interval
from vision import (LOOK_POSE, add_camera, apply_calibration, detect_cube, lighting_defaults,
                    load_calibration, set_lighting, take_picture)

MODEL = "mujoco_menagerie/franka_emika_panda/scene.xml"

CUBE_HALF = 0.02                               # a 4 cm cube
PLACE_ZONE = np.array([0.40, -0.40])           # centre of the drop zone (x, y)
PLACE_RADIUS = 0.05                            # the cube must end within 5 cm of it
CUBE_AREA_LOW = np.array([0.35, -0.15])        # where cubes can appear
CUBE_AREA_HIGH = np.array([0.65, 0.35])
GRIP_OFFSET = 0.1034                           # hand body to the point between the fingertips (m)
HOVER = 0.15                                   # how high above the cube the hand approaches

CAMERA_NOISE = 0.006      # camera misjudges the cube position by about 6 mm
ANGLE_NOISE = 5.0         # and its angle by about 5 degrees
MOTOR_VARIATION = 0.15    # each motor up to 15% weaker or stronger
WEIGHT_MODEL_ERROR = 0.10 # robot's idea of its own weight up to 10% off
FRICTION_RANGE = (0.6, 1.2)   # how slippery the cube is (1.0 = nominal)
MASS_RANGE = (0.03, 0.12)     # cube mass in kg


def build_scene():
    """The arm on a floor, a red cube, and a green drop zone."""
    spec = mujoco.MjSpec.from_file(MODEL)
    world = spec.worldbody
    world.add_geom(name="zone", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[PLACE_RADIUS, 0.001, 0],
                   pos=[PLACE_ZONE[0], PLACE_ZONE[1], 0.001], rgba=[0.2, 0.9, 0.4, 1], contype=0, conaffinity=0)
    cube = world.add_body(name="cube", pos=[0.5, 0, CUBE_HALF])
    cube.add_freejoint()
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, mass=0.1,
                  rgba=[1, 0.3, 0.05, 1], friction=[1.0, 0.005, 0.0001],
                  priority=1)     # priority=1: the cube's own friction decides how well it is held
    add_camera(spec)
    model = spec.compile()
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 480)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 480)
    return model


def grip_point(model, data):
    """The point between the fingertips, in world coordinates."""
    hand = model.body("hand").id
    return data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ np.array([0, 0, GRIP_OFFSET])


def solve_ik_down(model, data, target, yaw=None, steps=300, damping=0.05):
    """Joint angles that put the grip point at `target` with the gripper pointing straight down.

    Like the reach IK, but it also corrects the hand's tilt. If `yaw` is given,
    it also turns the hand so the fingers close squarely on the cube's faces.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    hand = model.body("hand").id
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    low, high = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
    for _ in range(steps):
        mujoco.mj_kinematics(model, scratch)
        mujoco.mj_comPos(model, scratch)
        point = grip_point(model, scratch)
        z_axis = scratch.xmat[hand].reshape(3, 3)[:, 2]
        pos_error = target - point
        tilt_error = np.cross(z_axis, np.array([0, 0, -1.0]))     # zero when pointing down
        if yaw is not None:
            # also line the hand's x-axis up with the cube (any of its four faces will do)
            x_axis = scratch.xmat[hand].reshape(3, 3)[:, 0]
            current = np.arctan2(x_axis[1], x_axis[0])
            wanted = yaw + np.round((current - yaw) / (np.pi / 2)) * (np.pi / 2)
            turn = (wanted - current + np.pi) % (2 * np.pi) - np.pi
            tilt_error = tilt_error + np.array([0, 0, turn])
        if np.linalg.norm(pos_error) < 1e-4 and np.linalg.norm(tilt_error) < 1e-3:
            break
        mujoco.mj_jac(model, scratch, jacp, jacr, point, hand)
        J = np.vstack([jacp[:, :7], jacr[:, :7]])
        error = np.concatenate([pos_error, tilt_error])
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), error)
        scratch.qpos[:7] = np.clip(scratch.qpos[:7] + dq, low, high)
    mujoco.mj_kinematics(model, scratch)
    residual = np.linalg.norm(target - grip_point(model, scratch))
    return scratch.qpos[:7].copy(), residual


def run_episode(model, defaults, seed, realistic, align=False, frames=None, renderer=None, camera=None,
                fixed_mass=None, vision=None):
    """One pick-and-place attempt. Returns a dictionary describing what happened."""
    rng = np.random.default_rng(seed)
    cube_xy = rng.uniform(CUBE_AREA_LOW, CUBE_AREA_HIGH)
    cube_yaw = rng.uniform(-np.pi / 4, np.pi / 4)

    # Imperfections for this trial
    camera_error = rng.normal(0, CAMERA_NOISE, 2) if realistic else np.zeros(2)
    angle_error = np.deg2rad(rng.normal(0, ANGLE_NOISE)) if realistic else 0.0
    motor_scale = rng.uniform(1 - MOTOR_VARIATION, 1 + MOTOR_VARIATION, 7) if realistic else np.ones(7)
    weight_belief = rng.uniform(1 - WEIGHT_MODEL_ERROR, 1 + WEIGHT_MODEL_ERROR) if realistic else 1.0
    friction = rng.uniform(*FRICTION_RANGE) if realistic else 1.0
    mass = rng.uniform(*MASS_RANGE) if realistic else 0.1
    if fixed_mass is not None:
        mass = fixed_mass

    model.actuator_gainprm[:7, 0] = defaults["gain"][:7] * motor_scale
    model.actuator_biasprm[:7, 1] = defaults["bias"][:7] * motor_scale
    cube_geom, cube_body = model.geom("cube").id, model.body("cube").id
    model.geom_friction[cube_geom, 0] = friction
    model.body_mass[cube_body] = mass
    model.body_inertia[cube_body] = mass * (2 * CUBE_HALF) ** 2 / 6

    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)        # let MuJoCo recompute what depends on the new mass
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    cube_q = model.jnt_qposadr[model.body_jntadr[cube_body]]
    data.qpos[cube_q:cube_q + 3] = [cube_xy[0], cube_xy[1], CUBE_HALF]
    data.qpos[cube_q + 3:cube_q + 7] = [np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
    not_seen = False
    if vision is not None:
        # Start with the arm swung aside so the camera can see the table, and take a picture.
        data.qpos[:7] = LOOK_POSE
        data.ctrl[:7] = LOOK_POSE
        set_lighting(model, vision["lights"], rng, realistic)
    mujoco.mj_forward(model, data)

    if vision is None:
        seen = cube_xy + camera_error      # where the robot thinks the cube is (assumed noise)
        seen_yaw = cube_yaw + angle_error if align else None
    else:
        image = take_picture(model, data, vision["renderer"], rng, realistic)
        found = detect_cube(image)
        if found is None:
            not_seen, seen, seen_yaw = True, cube_xy, None
        else:
            seen = np.array(apply_calibration(found[0], found[1], vision["calibration"]))
            seen_yaw = found[2] if align else None
        camera_error = seen - cube_xy
    grasp_z = CUBE_HALF + 0.005
    OPEN, CLOSED = 255.0, 0.0
    # (name, where the grip point should go, hand angle, gripper command, seconds)
    plan = [
        ("approach", [seen[0], seen[1], grasp_z + HOVER], seen_yaw, OPEN, 1.6),
        ("descend",  [seen[0], seen[1], grasp_z],         seen_yaw, OPEN, 1.0),
        ("grip",     [seen[0], seen[1], grasp_z],         seen_yaw, CLOSED, 0.6),
        ("lift",     [seen[0], seen[1], grasp_z + HOVER], seen_yaw, CLOSED, 1.0),
        ("carry",    [PLACE_ZONE[0], PLACE_ZONE[1], grasp_z + HOVER], None, CLOSED, 1.8),
        ("lower",    [PLACE_ZONE[0], PLACE_ZONE[1], grasp_z + 0.01],  None, CLOSED, 1.0),
        ("release",  [PLACE_ZONE[0], PLACE_ZONE[1], grasp_z + 0.01],  None, OPEN, 0.5),
        ("retreat",  [PLACE_ZONE[0], PLACE_ZONE[1], grasp_z + HOVER], None, OPEN, 0.8),
    ]

    worst_ik, max_height, moved_before_grip, unstable = 0.0, 0.0, 0.0, False
    low, high = model.actuator_ctrlrange[:7, 0], model.actuator_ctrlrange[:7, 1]
    for name, point, yaw, gripper, seconds in plan:
        if not_seen:
            break
        start_q = data.ctrl[:7].copy()
        goal_q, residual = solve_ik_down(model, data, np.array(point), yaw)
        worst_ik = max(worst_ik, residual)
        data.ctrl[7] = gripper
        start_t = data.time
        while data.time - start_t < seconds:
            s = (data.time - start_t) / seconds
            s = s * s * (3 - 2 * s)                         # ease in and out
            data.ctrl[:7] = np.clip(start_q + s * (goal_q - start_q), low, high)
            mujoco.mj_step1(model, data)
            data.qfrc_applied[:7] = weight_belief * data.qfrc_bias[:7]   # gravity compensation
            mujoco.mj_step2(model, data)
            if data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number or data.time < start_t:
                unstable = True
                break
            cube = data.xpos[cube_body]
            max_height = max(max_height, cube[2] - CUBE_HALF)
            if name in ("approach", "descend"):
                moved_before_grip = max(moved_before_grip, np.linalg.norm(cube[:2] - cube_xy))
            if frames is not None and len(frames) < data.time * 15:
                renderer.update_scene(data, camera)
                frames.append((renderer.render(), name))
        if unstable:
            break

    cube = data.xpos[cube_body].copy()
    place_error = np.linalg.norm(cube[:2] - PLACE_ZONE)
    resting = cube[2] < CUBE_HALF + 0.01
    lifted = max_height > 0.05

    if unstable:
        outcome = "simulation unstable"
    elif not_seen:
        outcome = "cube not seen"
    elif place_error <= PLACE_RADIUS and resting and lifted:
        outcome = "placed"
    elif worst_ik > 0.01:
        outcome = "out of reach"
    elif not lifted and moved_before_grip > 0.01:
        outcome = "knocked the cube"
    elif not lifted:
        outcome = "failed to grip"
    elif not resting:
        outcome = "did not release"
    else:
        outcome = "dropped on the way"

    return {
        "seed": seed, "cube_x": cube_xy[0], "cube_y": cube_xy[1], "cube_yaw_deg": np.rad2deg(cube_yaw),
        "final_x": cube[0], "final_y": cube[1], "place_error_mm": place_error * 1000,
        "max_lift_mm": max_height * 1000, "camera_error_mm": np.linalg.norm(camera_error) * 1000,
        "friction": friction, "cube_mass_kg": mass, "weakest_motor": motor_scale.min(),
        "gripper_aligned": align, "perception": "camera" if vision is not None else "assumed noise",
        "success": outcome == "placed", "outcome": outcome,
    }


def get_defaults(model):
    return {"gain": model.actuator_gainprm[:, 0].copy(), "bias": model.actuator_biasprm[:, 1].copy()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ideal", action="store_true")
    parser.add_argument("--align", action="store_true", help="turn the gripper to match the cube's angle")
    parser.add_argument("--vision", action="store_true", help="find the cube from the camera image")
    parser.add_argument("--no-calibration", action="store_true", help="ignore camera_calibration.json")
    parser.add_argument("--sweep", action="store_true", help="test heavier and heavier cubes")
    parser.add_argument("--gif", action="store_true", help="save pick_place.gif of the first trial")
    args = parser.parse_args()

    model = build_scene()
    defaults = get_defaults(model)
    mode = "ideal" if args.ideal else "realistic"
    vision = None
    if args.vision:
        calibration = None if args.no_calibration else load_calibration()
        vision = {"renderer": mujoco.Renderer(model, height=480, width=480),
                  "lights": lighting_defaults(model), "calibration": calibration}
        print("Perception: camera,", "calibrated" if calibration is not None else "not calibrated")

    if args.gif:
        from PIL import Image
        model.vis.global_.offwidth, model.vis.global_.offheight = 480, 360
        renderer = mujoco.Renderer(model, height=360, width=480)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.4, -0.05, 0.2]
        cam.distance, cam.azimuth, cam.elevation = 1.6, 155, -28
        frames = []
        result = run_episode(model, defaults, args.seed * 100000, not args.ideal, args.align, frames, renderer, cam,
                             vision=vision)
        images = [Image.fromarray(f).quantize(colors=255, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
                  for f, _ in frames]
        images[0].save("pick_place.gif", save_all=True, append_images=images[1:], duration=66, loop=0)
        print(f"Saved pick_place.gif (outcome: {result['outcome']})")

    if args.sweep:
        print(f"Payload sweep: {mode} conditions, gripper aligned: {'yes' if args.align else 'no'}, 40 trials per mass")
        print("  cube mass   success   95% CI")
        sweep_rows = []
        for grams in [25, 50, 75, 100, 125, 150, 175, 200, 250]:
            results = [run_episode(model, defaults, args.seed * 100000 + i, not args.ideal, args.align,
                                   fixed_mass=grams / 1000) for i in range(40)]
            passed = sum(r["success"] for r in results)
            low, high = wilson_interval(passed, 40)
            print(f"  {grams:>5} g     {passed / 40:>6.0%}    {low:.0%} to {high:.0%}")
            sweep_rows.append({"cube_mass_g": grams, "passed": passed, "trials": 40,
                               "success_rate": passed / 40, "ci_low": round(low, 4), "ci_high": round(high, 4)})
        with open("pick_place_payload_sweep.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=sweep_rows[0].keys())
            writer.writeheader()
            writer.writerows(sweep_rows)
        print("Saved pick_place_payload_sweep.csv")
        return

    print(f"Running {args.trials} {mode} pick-and-place trials, gripper aligned: {'yes' if args.align else 'no'} "
          f"(seed {args.seed}) ...")
    start = time.time()
    rows = []
    for i in range(args.trials):
        rows.append(run_episode(model, defaults, args.seed * 100000 + i, not args.ideal, args.align, vision=vision))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1} done")

    tag = ""
    if args.vision:
        tag = "_vision" if vision["calibration"] is not None else "_vision_uncalibrated"
    out = f"pick_place_{mode}{'_aligned' if args.align else ''}{tag}.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (round(float(v), 5) if isinstance(v, (float, np.floating)) else v) for k, v in row.items()})

    passed = sum(r["success"] for r in rows)
    low, high = wilson_interval(passed, len(rows))
    print()
    print(f"Success rate: {passed}/{len(rows)} = {passed / len(rows):.1%}   (95% CI {low:.1%} to {high:.1%})")
    print("Outcomes:")
    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    for name, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {name:<20} {count}")
    seen_error = [r["camera_error_mm"] for r in rows if r["outcome"] != "cube not seen"]
    print(f"Perception error: median {np.median(seen_error):.1f} mm")
    placed = [r["place_error_mm"] for r in rows if r["success"]]
    if placed:
        print(f"Placement error when placed: median {np.median(placed):.1f} mm")
    print(f"Took {time.time() - start:.1f} s. Saved every trial to {out}")


if __name__ == "__main__":
    main()
