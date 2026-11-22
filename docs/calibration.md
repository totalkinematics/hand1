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

MID = {j.name: (j.lo + j.hi) / 2 for j in P.JOINTS}
```

Run it with `uv run python -i` from the repo root.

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
| Wrist pitch (J16), wrist yaw (J17), forearm roll (J18) | 0° (the wrist servos sit at their centre and use 80° either way, which leaves 10° at each end) |

## 3. Set the tendons

Do one tendon pair at a time, with the power off and the servo centred.

1. Set the joint to its mid-range angle from the table, using the angle gauge.
2. Pull both halves of the pair taut by hand. The joint must not move while you do this.
3. Close the second crimp tube against the spool's ferrule seat.
4. Fit the finger's backlash spring on the MCP extensor (`docs/assembly.md` section 9, step 5).

When all pairs are crimped, each joint should hold its mid-range angle with the power off, with less than 2° of play.

## 4. Trim each joint

A trim adds servo degrees at a joint, within ±20° (`CAL_TRIM_LIMIT_DEG`). For each joint:

```python
hc.enable(); hc.set_pose(MID); hold(5)       # measure the joint while it holds
hc.set_trim("index_mcp_flex", -2.0)          # servo degrees
hc.enable(); hc.set_pose(MID); hold(5)       # measure again
```

If the joint measures `e` degrees past its commanded angle, set its trim to `-e` × ratio. The ratio is 1.5 for J13 and 1.0 for every other joint. Repeat until each joint is within 1° at mid-range. Then save the trims to the Pico's flash and confirm they survive a power cycle:

```python
hc.save_trims()
print(hc.trims())   # after unplugging and reconnecting USB
```

`hc.reset_trims()` clears them, and the firmware ignores a saved record that is out of range or fails its checksum.

## 5. Check the range and the scale

Command each joint to its low and high limit in turn and measure it:

```python
for j in P.JOINTS:
    for a in (j.lo, j.hi):
        hc.enable(); hc.set_pose({**MID, j.name: a}); hold(2)
        input(f"{j.code} {j.name} at {a}: measure, then press Enter")
hc.stop()
```

The firmware assumes one joint degree per servo degree (1.5 for J13). That holds when the tendon's lever arm at the joint equals the spool radius (7 mm, half of `SERVO_SPOOL_PCD`). A trim shifts a joint but cannot change how far it travels. If a joint travels more than 5° short of or past a limit at both ends, record it: its ratio in `cad/parameters.py` needs changing, and the firmware has to be regenerated and reflashed. This scale has not been measured on a built hand yet.

If a servo hums at a limit without moving, the joint is at a hard stop. Lower the command, or check the tendon routing. Don't leave it there: a stalled MG90S draws about 1 A, a stalled wrist MG996R 1.4 A, and both heat up within seconds.

## 6. Finish

1. Run each gesture in the app (`fist`, `point`, `pinch` and the rest). The presets are checked for clashes on the CAD meshes (`tests/test_app.py`). On the real hand, look for any rubbing.
2. Fit the palm cover with its four M2 screws.
3. Write down the trims from `hc.trims()` with the date. If a servo is ever replaced, redo sections 2–4 for that joint only.
