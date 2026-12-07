"""Step 2: load a real robot arm (Franka Panda) and command it to a pose."""
import mujoco
import numpy as np

MODEL = "mujoco_menagerie/franka_emika_panda/scene.xml"

model = mujoco.MjModel.from_xml_path(MODEL)
data = mujoco.MjData(model)

print("Joints:", model.njnt, "| Motors:", model.nu)

# Start from the arm's built-in "home" pose.
home = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
mujoco.mj_resetDataKeyframe(model, data, home)
mujoco.mj_forward(model, data)
print("Hand at home:      ", np.round(data.body("hand").xpos, 3), "m")

# Ask the first joint to turn 45 degrees and the fourth to open up a little.
target = data.ctrl.copy()
target[0] = np.deg2rad(45)
target[3] = np.deg2rad(-100)
data.ctrl[:] = target

# Let the physics run for 3 simulated seconds.
while data.time < 3.0:
    mujoco.mj_step(model, data)

print("Hand after the move:", np.round(data.body("hand").xpos, 3), "m")
print("Joint 1 asked for 45.0 deg, reached", round(float(np.rad2deg(data.qpos[0])), 2), "deg")
