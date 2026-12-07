"""Step 3: reach a target point.

The arm is given a point in space. Inverse kinematics works out the joint
angles that put the hand there, the motors drive to those angles, and we
measure how close the hand really got.
"""
import mujoco
import numpy as np
import imageio

MODEL = "mujoco_menagerie/franka_emika_panda/scene.xml"
TARGET = np.array([0.45, 0.25, 0.35])   # metres: forward, left, up
TOLERANCE = 0.01                        # success = within 1 cm


def build_model(target):
    """Load the arm and add a red ball that marks the target."""
    spec = mujoco.MjSpec.from_file(MODEL)
    ball = spec.worldbody.add_body(name="target", pos=target)
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.025, 0, 0],
                  rgba=[1, 0.2, 0.1, 1], contype=0, conaffinity=0)
    return spec.compile()


def solve_ik(model, data, target, steps=200, damping=0.05, return_error=False):
    """Damped least-squares inverse kinematics for the 7 arm joints.

    Works on a scratch copy, so the real simulation is not touched.
    Each step: see how far the hand is from the target, use the Jacobian
    to find the joint change that moves the hand that way, and repeat.
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    hand = model.body("hand").id
    jac = np.zeros((3, model.nv))
    for _ in range(steps):
        mujoco.mj_forward(model, scratch)
        error = target - scratch.xpos[hand]
        if np.linalg.norm(error) < 1e-4:
            break
        mujoco.mj_jacBody(model, scratch, jac, None, hand)
        J = jac[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(3), error)
        scratch.qpos[:7] += dq
        # stay inside the joint limits
        low, high = model.jnt_range[:7, 0], model.jnt_range[:7, 1]
        scratch.qpos[:7] = np.clip(scratch.qpos[:7], low, high)
    if return_error:
        mujoco.mj_forward(model, scratch)
        return scratch.qpos[:7].copy(), float(np.linalg.norm(target - scratch.xpos[hand]))
    return scratch.qpos[:7].copy()


def main():
    model = build_model(TARGET)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)

    joint_goal = solve_ik(model, data, TARGET)
    print("Target point:      ", TARGET, "m")
    print("IK joint angles:   ", np.round(np.rad2deg(joint_goal), 1), "deg")

    data.ctrl[:7] = joint_goal          # tell the motors where to go

    renderer = mujoco.Renderer(model, height=360, width=480)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0.3, 0.1, 0.4]
    camera.distance, camera.azimuth, camera.elevation = 1.9, 140, -20

    frames = []
    while data.time < 3.0:
        mujoco.mj_step(model, data)
        if len(frames) < data.time * 20:            # 20 frames per second
            renderer.update_scene(data, camera)
            frames.append(renderer.render())

    error = np.linalg.norm(TARGET - data.body("hand").xpos)
    print("Hand ended at:     ", np.round(data.body("hand").xpos, 3), "m")
    print(f"Distance from target: {error * 1000:.1f} mm")
    print("RESULT:", "PASS" if error < TOLERANCE else "FAIL", f"(tolerance {TOLERANCE * 1000:.0f} mm)")

    imageio.mimsave("reach.gif", frames, duration=0.05, loop=0)
    print("Saved a replay to reach.gif")


if __name__ == "__main__":
    main()
