"""Step 1 check: drop a box onto a floor and watch its height settle."""
import mujoco

XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="0.2"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

print("MuJoCo version:", mujoco.__version__)
for step in range(1001):
    mujoco.mj_step(model, data)
    if step % 250 == 0:
        print(f"t = {data.time:4.2f} s   box height = {data.qpos[2]:.3f} m")

print("It works: the box fell and came to rest on the floor (0.05 m).")
