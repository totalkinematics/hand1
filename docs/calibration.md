# hand1 calibration guide

Calibration happens in this order: centre the servos, set the tendons, trim each joint so the commanded angle matches the measured one, then check the full range. Do the meter checks in `docs/wiring.md` section 4 first, and read `docs/safety.md`.

You need the hand wired and the firmware flashed (README, Firmware), a protractor or a printed angle gauge, and the Python environment (`uv sync`).

## 1. Connect

Find the Pico's serial port with `ls /dev/cu.usbmodem*` on macOS, or `ls /dev/ttyACM*` on Linux. Then:

```sh
uv run python app/main.py --port /dev/cu.usbmodem1101
```

The app reads the firmware's joint limits (`L`) on connect, and refuses to start if they differ from `cad/parameters.py` (decisions E4). If that happens, regenerate `firmware/config.h` and reflash.

The firmware turns the outputs off 300 ms after the last command (decisions E3). A terminal session typed by hand therefore can't hold a pose. The steps below use this small Python helper, which keeps sending heartbeats while you watch:

```python
import time
from app.client import HandClient, SerialLink
from cad import parameters as P

hc = HandClient(SerialLink("/dev/cu.usbmodem1101"))

def hold(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        hc.heartbeat()
        time.sleep(0.05)

FITTED = [j for j in P.JOINTS if j.name not in P.UNROUTED_JOINTS]
MID = {j.name: (j.lo + j.hi) / 2 for j in FITTED}
```

Run it with `uv run python -i` from the repo root.

**The wrist is not calibrated yet.** The four wrist ropes have no route to their spools (`docs/assembly.md` section 11, decisions M22), so J16 and J17 have no tendons to set. Their servos are centred with the others in section 2, before the spools go on. After that, unplug the J16 and J17 leads from their boards and leave them unplugged. `FITTED` is every other joint, and sections 3 to 5 pose, trim and check only those. With no wrist ropes the hand hangs free on its gimbal: rest the palm on a block while you work.

## 2. Centre the servos (before fitting spools)

The firmware maps the middle of each joint's range to the servo's centre, which is a 1500 µs pulse. Command every joint to its mid-range:

```python
hc.enable(); hc.set_pose(MID); hold(3); hc.stop()
```

Every servo now sits at its centre. The shafts stay put with the power off, so fit each spool (`docs/assembly.md` section 8) without turning the shaft.

The mid-range angles each joint must be set to by hand in section 3:

| Joint | Mid-range |
|---|---|
| MCP abduction (J01, J04, J07, J10) | 0° |
| MCP flex (J02, J05, J08, J11) | 45° |
| PIP flex (J03, J06, J09, J12) | 50° |
| Thumb opposition rotation (J13) | 45° (the servo turns 67.5° through the 1:1.5 gear) |
| Thumb CMC abduction (J14) | 30° |
| Thumb MCP flex (J15) | 40° |
| Forearm roll (J18) | 0° |
| Wrist pitch (J16), wrist yaw (J17) | Not set: no rope route yet. Once routed, 0° (the wrist servos sit at their centre and use 80° either way, which leaves 10° at each end) |

## 3. Set the tendons

Do one tendon pair at a time, with the power off and the servo centred.

1. Set the joint to its mid-range angle from the table, using the angle gauge.
2. Pull both halves of the pair taut by hand. The joint must not move while you do this.
3. Close the second crimp tube against the spool's ferrule seat.
4. Fit the finger's backlash spring on the MCP extensor (`docs/assembly.md` section 9, step 6).

When all pairs are crimped, each joint should hold its mid-range angle with the power off, with less than 2° of play.

## 4. Trim each joint

A trim adds servo degrees at a joint, within ±20° (`CAL_TRIM_LIMIT_DEG`). For each joint:

```python
hc.enable(); hc.set_pose(MID); hold(5)       # measure the joint while it holds
hc.set_trim("index_mcp_flex", -2.0)          # servo degrees
hc.enable(); hc.set_pose(MID); hold(5)       # measure again
```

If the joint measures `e` degrees past its commanded angle, set its trim to `-e` × ratio, with the joint's ratio from the table in section 5. The wrist joints get no trim until their ropes are routed; a wrist servo has 10° of travel spare at each end, so a wrist trim will have to stay within ±10°. Repeat until each joint is within 1° at mid-range. Then save the trims to the Pico's flash and confirm they survive a power cycle:

```python
hc.save_trims()
print(hc.trims())   # after unplugging and reconnecting USB
```

`hc.reset_trims()` clears them, and the firmware ignores a saved record that is out of range or fails its checksum.

## 5. Check the range and the scale

Command each fitted joint to its low and high limit in turn and measure it:

```python
for j in FITTED:
    for a in (j.lo, j.hi):
        hc.enable(); hc.set_pose({**MID, j.name: a}); hold(2)
        input(f"{j.code} {j.name} at {a}: measure, then press Enter")
hc.stop()
```

The firmware turns each servo by the joint angle times the joint's ratio, in servo degrees per joint degree. The ratio is the tendon's moment arm at the joint divided by the spool radius (decisions L3). `tools/loads.py` computes it from the CAD, `cad/parameters.py` holds it as `Joint.ratio`, `firmware/config.h` is generated from that, and `tests/test_loads.py` fails if any ratio differs from the model.

| Joint | Name | Ratio | Servo travel for the full range |
|---|---|---|---|
| J01 | index_mcp_abd | 0.9000 | 27.0° |
| J02 | index_mcp_flex | 0.6803 | 61.2° |
| J03 | index_pip_flex | 0.6230 | 62.3° |
| J04 | middle_mcp_abd | 0.9357 | 18.7° |
| J05 | middle_mcp_flex | 0.7138 | 64.2° |
| J06 | middle_pip_flex | 0.6524 | 65.2° |
| J07 | ring_mcp_abd | 0.9000 | 27.0° |
| J08 | ring_mcp_flex | 0.6817 | 61.4° |
| J09 | ring_pip_flex | 0.6237 | 62.4° |
| J10 | pinky_mcp_abd | 0.7571 | 30.3° |
| J11 | pinky_mcp_flex | 0.5859 | 52.7° |
| J12 | pinky_pip_flex | 0.5352 | 53.5° |
| J13 | thumb_cmc_rot | 1.5000 | 135.0° |
| J14 | thumb_cmc_abd | 0.8340 | 50.0° |
| J15 | thumb_mcp_flex | 0.7569 | 60.6° |
| J16 | wrist_pitch | 1.7750 | 159.8° |
| J17 | wrist_yaw | 3.1970 | 159.8° |
| J18 | forearm_roll | 1.0000 | 180.0° |

J13 is the thumb's 1:1.5 gear and J18 is driven directly. J16 and J17 are listed for when their ropes are routed: nothing in this guide commands them until then. The finger and thumb ratios use the tendon channel's offset at full extension, which is an approximation at large flexion. The wrist yaw ratio is the average over ±25°: between the centre and the ends the joint sits up to 0.5° from the command.

A trim shifts a joint but cannot change how far it travels. If a joint travels more than 5° short of or past a limit at both ends, its real moment arm differs from the model's. Multiply its ratio in `cad/parameters.py` by commanded travel / measured travel, note the measured value beside it (the ratio test will then fail until the model is corrected too), regenerate `firmware/config.h` and reflash. These ratios are computed. None has been measured on a built hand yet.

If a servo hums at a limit without moving, the joint is at a hard stop. Lower the command, or check the tendon routing. Don't leave it there: a stalled MG90S draws about 1 A, a stalled wrist MG996R 1.4 A, and both heat up within seconds.

## 6. Finish

1. Run each gesture in the app (`fist`, `point`, `pinch` and the rest) except `wrist_wave`, the one preset that poses J16 and J17: with their leads unplugged it does nothing. The presets are checked for clashes on the CAD meshes (`tests/test_app.py`). On the real hand, look for any rubbing.
2. Fit the palm cover with its four M2 screws.
3. Write down the trims from `hc.trims()` with the date. If a servo is ever replaced, redo sections 2–4 for that joint only.
