# hand1 calibration guide

Calibration happens in this order: centre the servos and mark the spools, crimp the tendons with each servo holding its centre, trim each joint so the commanded angle matches the measured one, then check the full range. Do the meter checks in `docs/wiring.md` section 4 first, and read `docs/safety.md`.

You need the hand wired and the firmware flashed (README, Firmware), a protractor or a printed angle gauge, and the Python environment (`uv sync`).

## 1. Connect

Find the Pico's serial port with `ls /dev/cu.usbmodem*` on macOS, or `ls /dev/ttyACM*` on Linux. Then:

```sh
uv run python app/main.py --port /dev/cu.usbmodem1101
```

The app reads the firmware's joint limits (`L`) on connect, and refuses to start if they differ from `cad/parameters.py` (decisions E4). If that happens, regenerate `firmware/config.h` and reflash.

The firmware turns the outputs off 300 ms after the last `H`, `S`, `P` or `E` (decisions E3). A terminal session typed by hand therefore can't hold a pose. The steps below use this small Python helper, which keeps sending heartbeats while you watch:

```python
import time
from app.client import HandClient, SerialLink, hold_until_enter
from cad import parameters as P

PORT = "/dev/cu.usbmodem1101"
hc = HandClient(SerialLink(PORT))

def hold(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        hc.heartbeat()
        time.sleep(0.05)

FITTED = [j for j in P.JOINTS if j.name not in P.UNROUTED_JOINTS]
MID = {j.name: (j.lo + j.hi) / 2 for j in FITTED}
```

`hold(seconds)` keeps the hand on for a set time, for a move you only watch. `hold_until_enter(hc, prompt)`, from `app/client.py`, turns the outputs on and keeps them on, with heartbeats from a thread, until you press Enter. Every step where you crimp or measure uses it, so the joint stays held by its servo for as long as you take, and never goes limp under the gauge. If a heartbeat fails it says so at once, and raises the error when you press Enter: measure that joint again. Ctrl-C turns the outputs off at once.

Turning the outputs on (`E`) sends every servo straight to the last pose sent, at full servo speed: the firmware does not know where a limp joint is, so this one move is not slew-limited (decisions E11). Every step below sends its pose first and then turns the outputs on; after any stop the firmware refuses `E` until a new pose has been sent (`ERR send P first`), so that it never drives the hand back into the pose it was stopped in. Keep your hands clear of the hand at that moment. The firmware also reads the servo rail: `E` is refused with `ERR no servo power` while the supply is off, and the outputs go off with reason `rail` if it goes while they are on. Switch the supply on before each step, and turn the outputs on again after it comes back.

Run it with `uv run python -i` from the repo root. Each block below that moves the hand is one `try:` statement: paste it whole, then press Enter on the empty line after it. Nothing in it runs until then, so the outputs never come on while the console waits for the rest of the block, and no pasted line is taken as the answer to a prompt. Close the app first: it holds the serial port, and the helper opens the same one. Close the Python session before you start the app again.

`FITTED` is every joint whose tendons are on. `UNROUTED_JOINTS` in `cad/parameters.py` is empty, so that is all 18. If a joint's tendons are ever taken off, name it there: these steps then leave it alone, and its lead should be unplugged.

## 2. Centre the servos and mark the spools

The firmware maps the middle of each joint's range to the servo's centre, which is a 1500 µs pulse. Every servo was centred on the bench before its spool went on (`docs/assembly.md` section 8, step 2), and every tendon pair still has its second crimp open, so nothing pulls on a spool yet. Command every joint to its mid-range and hold it there:

```python
try:
    hc.set_pose(MID)
    hold_until_enter(hc, "every servo at its centre: mark each spool, then press Enter")
finally:
    hc.stop()
```

While the hand holds, draw a witness mark on each spool through its shell window: one straight line with a fine paint pen across the spool's rim and on to its servo's case. The two halves line up only while the spool sits where its servo centres it. A servo with no power can be turned by hand or by a rope being wound tight, and the mark is how you see in section 3 that a spool has turned. J18 drives the roll hub directly and has no spool to mark.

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

Each pair is crimped with its servo powered and holding its centre, so the spool cannot turn while you pull the rope tight. Do one joint at a time. The code below turns the outputs on once, with every joint already at the mid-range pose of section 2, and keeps them on from the first joint to the last, so nothing moves between joints. Keep your hands clear of the hand while the outputs come on at the start. Turning the outputs off and on again between joints would send every servo back to mid-range at full speed, past any joint that had sagged and past your fingers (review 2026-12-02, M17). Ctrl-C, or the last joint, turns them off:

```python
try:
    hc.set_pose(MID)  # where section 2 left every joint; the first joint's hold turns the outputs on, once
    for j in FITTED:
        if j.name == "forearm_roll":
            continue  # driven directly: no tendons
        hold_until_enter(hc, f"{j.code} {j.name}: crimp it at {MID[j.name]:g} degrees, then press Enter")
finally:
    hc.stop()
```

For the joint the loop names, while it holds:

1. Check the joint's witness mark. If its halves no longer line up, the spool has turned on its shaft or the servo is not holding: press Ctrl-C, which turns the outputs off, find out why, and do not crimp that pair until the mark lines up again.
2. Set the joint to its mid-range angle from the table in section 2, using the angle gauge.
3. Pull both halves of the pair taut by hand. The joint must not move, and the witness mark must stay lined up, while you do this.
4. Confirm the Stage-0 MG90S spool crimper-fit check, the **steel-fixture** 82 N (8.4 kg, 3× MG90S stall) `#1`-crimp wire-slip proof test, and the **bare-PETG** 27.4 N (2.8 kg, 1× stall, 60 s) bearing checks on both flat-printed `servo_spool_cw` and a side-printed hand-end seat (`index_intermediate`, `index_proximal`, or knuckle block) (`docs/assembly.md` section 1, step 11) have passed first. Close the second #1 crimp tube straight down through the widened `43 × 27 mm` shell window using slim-tip smooth-jaw precision pliers — **Knipex 34 22 130** (`0.8 × 1.6 mm` jaw tip, `1.6 mm` closed; or **Knipex 35 22 115**, `1.0 × 1.5 mm` tip) — seated coaxially against the bore-normal bearing wall inside the outward-relieved open-side crimper bay (`z = 6.07 mm` blade bay across `r = 2.20–6.75 mm`, counterbored ISO 4762 M2 screw head at `z = 5.40–7.40 mm` inside the `z = 7.60 mm` stepped C-cap and `>= 0.35 mm` clear of jaws, `z = 5.25 mm` local crimp floor, backed by YZ-mirrored `servo_spool_cw` / `servo_spool_ccw` so the jaw path clears `P+`, `P-`, all 30 overhead PTFE liners, and all 8 shell windows (serving the 15 spools) by `>= 0.30 mm` across the full `±9°` spline step, with positive radial and axial retention and zero slack release), then trim the excess tail flush (~0.3 mm past the crimp so the seated crimp plus trimmed stub clear all 30 overhead PTFE liners by `>= 1.36 mm`, the wrist ropes by `>= 1.04 mm`, and the stepped anchor cap itself clears all liners by `>= 1.14 mm`). The wrist pairs are set the same way with #2 tubes using the Knipex 34 22 130 (`0.8 mm` jaw tip clears the tapered-wall wrist bays down to both `2.00 mm` and `2.20 mm` `#2` tubes across `±7.2°` spline tolerance): the pitch pair through the dorsal shell's last window and the yaw pair through the palmar shell's window, each seated flush against its stacked pair of two No. 0 Type 316 stainless backing washers (McMaster 90107A001, `1.6 × 4.0 × 0.5 mm` each / `1.0 mm` pair) dropped into the spool's perpendicular washer pocket inside the widened open-top crimp bay on the stepped anchor cap (crimp straight down from above with the wire taut, then trim the excess tail 1–2 mm past the crimp).
5. Check that the finger's backlash spring (fitted in `docs/assembly.md` section 9, step 6, before crimping the spool) sits clear inside the palm cavity with ~1–2 mm of preload and is not overstretched.
6. Rock the joint gently by hand. It should hold its mid-range angle with less than 2° of play.

The firmware drives all 18 outputs whenever they are on, so while one joint is crimped every other servo holds its centre too. That moves nothing: a joint already crimped was crimped at that angle, and the spool of one not yet crimped stays on its mark. A servo whose lead is unplugged is simply left out. The wrist pairs, J16 and J17, come last in the loop: until then their crimps are open and their MG996R hold spools that pull on nothing, but keep your fingers off the wrist and the roll hub all the same. If a heartbeat fails, the outputs go off: start the code again with your hands clear.

Each PIP pair, and J15's, also runs through the joint before it (the MCP, the thumb's J14), so the firmware adds a cross term for that joint's angle to the PIP's servo (section 5). The term is zero with that joint at mid-range, which is where the loop holds it, so a pair crimped here is right at every angle of the joint before.

## 4. Trim each joint

A trim adds servo degrees at a joint, within ±20° (`CAL_TRIM_LIMIT_DEG`). One set while the outputs are on is slewed in at 60 servo degrees per second (`TRIM_SLEW_DEG_PER_S`), and only once the joint's pose has arrived, so the horn never jumps and the trim never adds to a move. For each joint:

```python
try:
    hc.set_pose(MID)
    hold_until_enter(hc, "measure the joint, then press Enter")
    hc.set_trim("index_mcp_flex", -2.0)          # servo degrees
    hc.set_pose(MID)
    hold_until_enter(hc, "measure it again, then press Enter")
finally:
    hc.stop()
```

A positive trim raises the joint's angle and a negative one lowers it, on every joint, whichever way its servo turns (decisions E9). Trim with every joint at mid-range, as the code does: there no cross term acts (section 5), so a PIP's trim does not depend on its MCP. If the joint measures `e` degrees past its commanded angle, set its trim to `-e` × ratio, with the joint's ratio from the table in section 5. A wrist servo has 10° of travel spare at each end, so keep a wrist trim within ±10°. Forearm roll: J18 (`forearm_roll`) uses the full 180° of its servo's travel (±90° at 1:1, the whole 500–2500 µs pulse range) and has 0° of spare travel at either end, so any non-zero trim clips one end of its ±90° stroke — seat the roll hub on the centred spline as close to true 0° as possible. Repeat until each joint is within 1° at mid-range. Then save the trims to the Pico's flash and confirm they survive a power cycle — switch servo power off before you unplug USB, and plug USB back in before you switch servo power on (`docs/wiring.md` section 2):

```python
hc.stop()           # the firmware refuses to write flash while the outputs are on
hc.save_trims()
hc.link.close()     # release the port before unplugging USB so Linux keeps the same /dev/ttyACM* name
# switch servo power off, then replug USB: unplug USB, plug USB back in; switch servo power back on and reopen the port:
hc = HandClient(SerialLink(PORT))
print(hc.trims())   # the saved trims, read back after the power cycle
```

The outputs stay off after the Pico restarts, so servo power can be on while you read the trims; if you would rather read them first, reopen the port before you switch servo power back on. `hc.reset_trims()` clears them, and the firmware ignores a saved record that is out of range or fails its checksum. The checksum covers each joint's sign, ratio and cross ratio too, so after a reflash that changed any of them (the bench test's turn, section 5's corrections) the old trims are dropped: redo section 4.

## 5. Check the range and the scale

Switch servo power back on. Command each joint 10° above its mid-range, then to its low and its high limit, and watch or measure it each time. Each limit is reached from a pose halfway to it, so a ratio that is wrong shows at the halfway pose, before the joint is driven into a stop (review 2026-12-02, M17):

```python
try:
    for j in FITTED:
        for a in dict.fromkeys((MID[j.name] + 10, j.lo, j.hi)):  # J04's +10 is its high limit: once
            if a in (j.lo, j.hi):  # halfway first: measure it, and stop here if it is already far off
                hc.set_pose({**MID, j.name: (MID[j.name] + a) / 2})
                hold_until_enter(hc, f"{j.code} {j.name} halfway to {a}: measure, then press Enter")
            hc.set_pose({**MID, j.name: a})
            hold_until_enter(hc, f"{j.code} {j.name} at {a}: measure, then press Enter")
finally:
    hc.stop()
```

The joint is held by its servo while you measure it. Between poses it moves at the firmware's slew limit, 360°/s, except on the loop's first pose, where the outputs come on and the hand goes there at full servo speed. If a joint at its halfway pose is more than a quarter of the way off what was commanded, press Ctrl-C and correct its ratio (below) before you take it to the limit.

**Direction first.** On each joint's first move, from mid-range to 10° above it, the joint must move the way its angle rises:

| Joints | As the angle rises |
|---|---|
| MCP abduction (J01, J04, J07, J10) | The finger swings towards the thumb |
| MCP flex (J02, J05, J08, J11) and PIP flex (J03, J06, J09, J12) | The joint curls, closing the finger |
| Thumb opposition rotation (J13) | The thumb swings round in front of the palm |
| Thumb CMC abduction (J14) | The thumb swings out, away from the fingers |
| Thumb MCP flex (J15) | The joint curls, closing the thumb |
| Wrist pitch (J16) | The hand bends towards its palm |
| Wrist yaw (J17) | The hand tilts towards its thumb side |
| Forearm roll (J18) | The forearm turns counter-clockwise, seen from the fingertips |

The firmware gives every joint a sign, because the spools do not all turn the same way: the two spools of a row mirror each other, and not every pair has the tendon that raises its angle in the same groove (decisions E9). `tools/turns.py` works out from the CAD which way each joint's horn has to turn as the angle rises, `cad/parameters.py` holds it as `Joint.turn`, and the sign in `firmware/config.h` is that turn against the turn the servo model makes for a longer pulse, which the bench test measures (`docs/assembly.md` section 1, step 5). The table below gives both. If a joint moves the other way, stop and leave that joint's tendons loose: no trim or ratio corrects a direction.

- If every joint on one servo model runs backwards, that model turns the other way from `SERVO_PULSE_TURN` in `cad/parameters.py`, or the firmware was not reflashed after the bench test. Redo `docs/assembly.md` section 1, step 5.
- If one joint alone runs backwards, its two tendons are in each other's seats at the spool or at the hand, or its two wrist ropes in each other's grooves. Compare them with the table's fifth column and `docs/assembly.md` section 9, step 5, and swap them. Do not change the joint's sign.

**Then the range.** The firmware turns each servo by the joint angle times the joint's ratio, in servo degrees per joint degree. The ratio is the tendon's moment arm at the joint divided by the spool radius (decisions L3) and is always positive. `tools/loads.py` computes it from the CAD, `cad/parameters.py` holds it as `Joint.ratio`, `firmware/config.h` is generated from that, and `tests/test_loads.py` fails if any ratio differs from the model.

| Joint | Name | Ratio | Servo travel for the full range | Wound on as the angle rises | Horn turn as the angle rises | Sign |
|---|---|---|---|---|---|---|
| J01 | index_mcp_abd | 0.9000 | 27.0° | +, inner seat | clockwise | -1 |
| J02 | index_mcp_flex | 0.6803 | 61.2° | flexor, outer seat | clockwise | -1 |
| J03 | index_pip_flex | 0.6230 | 62.3° | flexor, outer seat | clockwise | -1 |
| J04 | middle_mcp_abd | 0.9357 | 18.7° | +, inner seat | clockwise | -1 |
| J05 | middle_mcp_flex | 0.7138 | 64.2° | flexor, outer seat | counter-clockwise | +1 |
| J06 | middle_pip_flex | 0.6524 | 65.2° | flexor, outer seat | clockwise | -1 |
| J07 | ring_mcp_abd | 0.9000 | 27.0° | +, inner seat | counter-clockwise | +1 |
| J08 | ring_mcp_flex | 0.6817 | 61.4° | flexor, outer seat | counter-clockwise | +1 |
| J09 | ring_pip_flex | 0.6237 | 62.4° | flexor, outer seat | counter-clockwise | +1 |
| J10 | pinky_mcp_abd | 0.7571 | 30.3° | +, inner seat | counter-clockwise | +1 |
| J11 | pinky_mcp_flex | 0.5859 | 52.7° | flexor, outer seat | clockwise | -1 |
| J12 | pinky_pip_flex | 0.5352 | 53.5° | flexor, outer seat | counter-clockwise | +1 |
| J13 | thumb_cmc_rot | 1.5000 | 135.0° | b, outer seat | counter-clockwise | +1 |
| J14 | thumb_cmc_abd | 0.8340 | 50.0° | extensor, inner seat | counter-clockwise | +1 |
| J15 | thumb_mcp_flex | 0.7569 | 60.6° | flexor, outer seat | clockwise | -1 |
| J16 | wrist_pitch | 1.7750 | 159.8° | palmar rope | clockwise | -1 |
| J17 | wrist_yaw | 3.1969 | 159.8° | +X rope | clockwise | -1 |
| J18 | forearm_roll | 1.0000 | 180.0° | direct | counter-clockwise | +1 |

The horn turn is seen from the horn, with the shaft pointing at you. A sign of +1 means a rising angle lengthens the pulse and -1 that it shortens it. The signs are for servos that turn counter-clockwise for a longer pulse. `uv run python tools/turns.py` prints this table from the CAD.

J13 is the thumb's 1:1.5 gear and J18 is driven directly. The finger and thumb ratios use the tendon channel's offset at full extension, which is an approximation at large flexion. The wrist yaw ratio is the average over ±25°: between the centre and the ends the joint sits up to 0.5° from the command.

A trim shifts a joint but cannot change how far it travels. If a joint travels more than 5° short of or past a limit at both ends, its real moment arm differs from the model's. Multiply its ratio in `cad/parameters.py` by commanded travel / measured travel, note the measured value beside it (the ratio test will then fail until the model is corrected too), regenerate `firmware/config.h` and reflash. These ratios are computed. None has been measured on a built hand yet.

**Then the cross term.** Each PIP pair, and J15's, runs through the phalanx before its joint, so the joint before it (the MCP, the thumb's J14) winds the pair on or off as it moves (decisions L5). The firmware adds the joint before's angle from its mid-range, times the joint's cross ratio (`Joint.cross`, from `CROSS_RATIOS` in `cad/parameters.py`), to the joint's servo, so the joint holds its angle while the joint before moves. The PIP's servo therefore turns further than the table's travel, which is for the joint alone. Hold each of these joints at mid-range and take the joint before to its low and its high limit:

```python
try:
    for j in FITTED:
        if j.cross_from in MID:  # the four PIPs and J15
            for a in (P.JOINT_BY_NAME[j.cross_from].lo, P.JOINT_BY_NAME[j.cross_from].hi):
                hc.set_pose({**MID, j.cross_from: a})
                hold_until_enter(hc, f"{j.code} with {j.cross_from} at {a:g}: measure {j.code}, then press Enter")
finally:
    hc.stop()
```

The joint must read its mid-range angle at both, within 2°. If it reads `e` degrees more with the joint before at its high limit than at its low one, set its finger's entry in `CROSS_RATIOS` to cross − `e` × ratio / sweep, with the joint's ratio from the table above and sweep the joint before's range (90° for an MCP, 60° for J14); `e` is negative if the joint opened. The cross ratio is the MCP's own ratio (J14's, negative, for the thumb), because both pairs cross that joint in the same channels, so if the range check changed the MCP's ratio, scale its cross ratio by the same factor first. Note the measured value beside it (the cross ratio test will then fail until the model is corrected too), regenerate `firmware/config.h` and reflash. A trim cannot correct the cross term: it is zero at mid-range, where the trims are set.

**Abduction and the PIP.** Each finger's PIP pair also passes its MCP abduction joint 1.6 mm off the abduction axis, and nothing compensates for that (review 2026-12-02, hand1 minors). With every joint at mid-range, take each finger's abduction to both its limits and measure that finger's PIP each time, in the same Python session (the app would need the serial port it holds):

```python
try:
    for j in FITTED:
        if j.name.endswith("_mcp_abd") and j.name.replace("_mcp_abd", "_pip_flex") in MID:  # the four fingers
            for a in (j.lo, j.hi):
                hc.set_pose({**MID, j.name: a})
                hold_until_enter(hc, f"{j.code} {j.name} at {a:g}: measure that finger's PIP, then press Enter")
finally:
    hc.stop()
```

Write down how far each PIP moves. A change of more than 5° goes to the design's owner with the numbers: it needs a tensioner or a new channel, not a trim.

If a servo hums at a limit without moving, the joint is at a hard stop. Press Ctrl-C at once: the outputs go off and the servo lets go, where Enter would send the next pose and could drive it further. Then lower the command or check the tendon routing. Don't leave it there: a stalled MG90S draws about 1.0 A, a stalled wrist MG996R 2.3 A, and both heat up within seconds.

## 6. Finish

1. Run each gesture in the app (`fist`, `point`, `pinch`, `wrist_wave` and the rest). The presets are checked for clashes on the CAD meshes (`tests/test_app.py`). On the real hand, look for any rubbing.
2. Before closing the palm cover, inspect the externally visible wrist anchor seats after the full-range sweep — both `wrist_ring` pitch lug flat faces and all four wrist spool perpendicular washer pockets/bays (through the dorsal and palmar shell windows) — and check J17 yaw joint play/preload by hand: confirm every visible stacked pair of No. 0 Type 316 stainless backing washers (`2 × 0.5 mm`, McMaster 90107A001) sits flat with zero tilt, PETG indentation, cracking, or anchor creep, and that J17 holds mid-range with less than 2° of play. (The two `wrist_hand_mount` ear counterbores at `(±31.0, 0.0, 26.0)` are permanently covered by solid `palm` and `thumb_base` — removing `palm_cover` does not expose them — and are verified flush with a straightedge before bolting `wrist_hand_mount` to `palm` in `docs/assembly.md` section 7.)
3. Fit the palm cover with its four M2 screws.
4. Write down the trims from `hc.trims()` with the date. If a servo is ever replaced, follow `docs/assembly.md` section 12: its old trim is zeroed first, and only that joint is trimmed again.
