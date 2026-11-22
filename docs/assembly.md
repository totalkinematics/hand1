# hand1 assembly guide

This guide takes the printed parts in `stl/` and the parts in `bom/bom.csv` to an assembled hand, arm and roll base. The wiring is in `docs/wiring.md`, servo zeroing and tendon tension in `docs/calibration.md`, and the safety rules in `docs/safety.md`. Every dimension comes from `cad/parameters.py`, and the design choices are recorded in `docs/decisions.md`.

## 1. Before you print

Servo bodies vary by about ±0.3 mm between batches. Measure two of your MG90S and an MG996R (body, tabs and the four tab holes: 49.5 mm by 10 mm is nominal), compare them with `MG90S` and `MG996R` in `cad/parameters.py` (decisions M2), edit them if they differ, and regenerate:

```sh
uv run python cad/build_all.py
uv run pytest tests/test_cad.py tests/test_clash.py
```

Print one finger joint first (an intermediate and a distal phalanx) and check the fits listed in section 3. If a dowel will not seat or a bearing falls out, change `PIN_BORE` or `BEARING_POCKET_D` and regenerate before printing the rest.

### Check the parts on arrival

The MG90S order has five spares and the MG996R order one, and returns are easy, so test every servo before it goes into the forearm and send back any that fail (decisions D10).

1. Wire the supply, the Pico and PCA9685 board B as in `docs/wiring.md` and do its meter checks.
2. Connect one servo at a time to board B channel 1, the J18 output. J18's range of -90° to +90° drives the servo through its full travel.
3. With the `hc` and `hold` helper from `docs/calibration.md` section 1, sweep it:

```python
hc.enable()
for a in (-90, 0, 90, 0):
    hc.set_joint("forearm_roll", a)
    hold(1.5)
hc.stop()
```

4. A good servo moves smoothly to each position and stops there, holds still without buzzing or jitter, travels close to 180°, and weighs 13–14 g. A unit that keeps turning is a continuous-rotation servo. A unit near 9 g is a plastic-gear SG90 sold as an MG90S. Mark each servo that passes. Test the MG996R the same way.
5. **Tendon wire:** check both ropes, the 0.5 mm and the wrist's 0.8 mm. Under a magnifier, 7x7 rope shows 7 strands, each twisted from 7 wires. If it is 1x7 (seven single wires), return it and use a fallback from the BOM note.
6. **Wrist crimp tubes:** measure a #2 tube. It must thread the 0.8 mm rope, and be no more than 2.2 mm across, to enter the 3.0 × 2.2 mm slots.
6. **Pico:** it must be the bare board, with no header pins, to fit the 1.8 mm rail slot.
7. **Heat-set inserts:** measure the outside diameter: about 4.6 mm for M3 and 3.6 mm for M2.

## 2. Printing

`stl/manifest.csv` lists every file with its quantity: 35 files, 49 prints, including 15 servo spools and the two wrist spools. Print the wrist ring flat with supports: its two pitch sectors stand 14 mm above and 11 mm below the ring.

| Setting | Value |
|---|---|
| Material | PETG, 1.75 mm |
| Nozzle, layer height | 0.4 mm, 0.2 mm (0.12 mm for the thumb gears) |
| Walls | 4 perimeters (1.6 mm, `MIN_WALL`) |
| Infill | 40 % gyroid; 100 % for the thumb pinion and rotor |
| Supports | Only where noted below |

| Part group | Orientation on the bed |
|---|---|
| Phalanges and knuckle blocks | On their side, joint bores vertical, so the bores print round |
| Palm | Palmar face down; support only under the thenar pocket |
| Palm cover, spine | Flat |
| Forearm shells | Split face down, no supports |
| Thumb pinion and rotor | Gear face down; the rotor's yoke arm needs support |
| Wrist ring, base, hand mount | Flat face down |
| Roll base, roll hub | Floor down |
| Servo spools | Horn pocket down |

All parts fit a 220 × 220 × 250 mm bed (checked by `cad/build_all.py`).

## 3. Fits and hardware

| Feature | Size | Fit | Hardware |
|---|---|---|---|
| Bearing pockets in joint tongues and the thumb gear plate | 6.1 mm | Press fit | MF63ZZ, flange outward |
| Cheek bores at MCP, PIP, CMC and thumb MCP | 3.0 mm | Press fit | 3 mm dowel, cut to the joint width |
| Wrist cheek bores | 3.0 mm | Press fit | 3 mm dowel cut to 14 mm |
| DIP cheek bores | 2.0 mm | Press fit | 2 mm dowel, cut to width |
| DIP tongue bores | 2.15 mm | Running fit | |
| Abduction stubs in the palm plates | 3.0 mm | Press fit | 3 mm dowel, cut to 8 mm |
| M3 heat-set holes | 4.2 × 5 mm | Heat-set | M3 insert, 4.6 mm OD × 4 mm |
| M2 heat-set holes | 3.2 × 4 mm | Heat-set | M2 insert, 3.6 mm OD × 3 mm |
| Ferrule seats | 2.0 × 3 mm | Seat | Beadalon #1 crimp tube (0.8 mm hole, 1.3 mm OD) |
| Wrist crimp slots: ring lugs, hand-mount ears, wrist spools | 3.0 × 2.2 mm | Seat | Beadalon #2 crimp tube (1.3 mm hole, 2.0 mm OD), squeezed flat (decisions L4) |
| Wrist liner holes: wrist base, eyelet lugs | 3.2 mm | Seat | 2 × 3 mm PTFE liner |

Cut dowels with a rotary tool and a cut-off disc, then file the ends square. Seat the bearings and dowels with a small arbor press or a vice with soft jaws. Do not hammer them, because PETG cracks along the layer lines.

Press each heat-set insert into place with a soldering iron at about 230 °C and a matching insert tip. Keep the insert square to the face, and stop when its top is flush.

## 4. Fingers (index, middle, ring, pinky)

Work one finger at a time and keep its parts together. The files are `stl/<finger>/`.

1. Press two MF63ZZ into the proximal phalanx tongue (MCP) and two into the intermediate tongue (PIP), one from each side, flanges out.
2. Fit the distal phalanx tongue between the intermediate cheeks and press a 2 mm dowel through the cheeks (DIP). Check that the DIP swings 0–70° freely.
3. Fit the intermediate tongue between the proximal cheeks and press a 3 mm dowel through the cheeks and bearings (PIP). Check 0–100°.
4. Fit the proximal tongue between the knuckle block cheeks and press a 3 mm dowel through (MCP). Check 0–90°.
5. Thread a temporary length of tendon wire through each 1.2 mm channel to clear any stringing.

Each joint should turn under its own weight with no side play. If one binds, ream its bore with a 3 mm or 2 mm drill turned by hand.

## 5. Palm

1. Fit the four M2 inserts in the cover recess and the four M3 inserts in the proximal face (the wrist bolts), plus the two M3 inserts in the thenar pocket roof.
2. Press the eight 3 mm abduction stubs into the dorsal and palmar plates of each finger slot. Each stub stops 3.3 mm short of the slot centre, leaving the 4.2 mm tendon window (decisions M11).
3. Slide each finger's knuckle block into its slot so its pin bores line up with the stubs, and check that it swings through its abduction range: index and ring ±15°, middle ±10°, pinky ±20°.
4. Leave the cover off until the tendons are tensioned.

## 6. Thumb

1. Press two MF63ZZ into each of the two gear plate pockets on the thumb base (top and bottom faces).
2. Fit the pinion and the rotor on their 3 mm axles through the plate bearings, and check that the 16- and 24-tooth gears turn smoothly with a little backlash.
3. Assemble the metacarpal, proximal and distal phalanges as in section 4, with the metacarpal tongue in the rotor's yoke cheeks (CMC).
4. Bolt the thumb base into the palm's thenar pocket with two M3 screws.

## 7. Wrist gimbal

1. Press one MF63ZZ into each of the four ring bosses, flange on the spot face.
2. Fit the ring between the wrist base's pitch cheeks (at ±X), with its sector anchor lugs towards the hand, and press a 14 mm dowel through each eyelet lug and cheek into the ring bearings (J16), using a 3 mm punch, until the dowel's outer end is flush with the cheek's outer face. The eyelet's tendon hole must stay clear.
3. Fit the hand mount's yaw cheeks (at ±Y) over the ring and press in the other two dowels (J17).
4. Bolt the hand mount to the palm's proximal face with four M3 screws.

## 8. Forearm

1. Label each MG90S with its joint code (J01–J15) before mounting it, and the two wrist MG996R J16 and J17.
2. Set every servo to its centre (1500 µs) with the app, as in `docs/calibration.md` section 2, before fitting a spool.
3. Drop each servo through its spine cutout from its face and fix it by its tabs with two M2 self-tapping screws from the servo bag. The slot order from the wrist end is in `cad/forearm.py` (`slots()`); J01 takes the first slot. One slot stays empty as a spare.
4. Trim each single-arm horn to 4.5 mm from its centre, fit it in a spool's horn pocket, and fix the spool to the servo with the horn screw.
5. Wrist servos (decisions L2): drop J16 and J17 through the two large cutouts at the proximal end of the spine from the +Y face, J16 nearer the wrist with its shaft on the +X side and J17 with its shaft on the -X side. Fix each by its tabs with four M3 screws through the spine and four M3 nuts on the -Y face. Fix a round horn in the pocket of each wrist spool with four screws from the servo bag: `wrist_pitch_spool` (26.5 mm across) goes on J16 and `wrist_yaw_spool` (24.8 mm) on J17. Fit each spool on its centred servo with the M3 horn screw.
6. Fit the M3 inserts in both ends of each shell. Close the two shells over the spine, fit the eight M3 bolts through the ears, and tighten them into the nuts in the palmar shell's nut traps.
7. Bolt the wrist base to the distal end of the shells with four M3 screws.

## 9. Tendons

There are 34 tendons: six per finger (abduction, MCP flex and PIP flex, each a pair), six for the thumb (J13 drum, J14 and J15) and four for the wrist (J16 and J17). Each pair comes from one spool, with the two halves wound in opposite directions (decisions M4).

1. Cut each tendon from the 0.5 mm 7 × 7 wire with 150 mm to spare. The four wrist tendons are cut from the 0.8 mm rope (below).
2. Thread a Beadalon #1 crimp tube (0.8 mm hole) onto one end, squeeze it flat with crimping pliers about 3 mm from the end, and seat it in the joint's ferrule seat.
3. Route the wire back through its channel. Where it crosses the wrist or the thumb turret, run it inside a PTFE liner. Cut each liner so it spans the joint with about 10 mm to spare on each side, and fix both ends in their bores with a drop of CA glue.
4. Wind it two turns round its spool groove and seat its second crimp tube in the spool's seat. Leave the second crimp loose until calibration.
5. Fit one light extension spring from the assortment in series with each finger's MCP extensor tendon, at the forearm end. Pick a spring that stretches about 5 mm under a firm pull by hand. It takes up backlash; it does not hold the finger.

The wrist tendons differ (decisions L2, L4, M13):

- **Rope, crimps and liners:** the wrist servos pull 86 N (pitch) and 98 N (yaw) at stall, three times a finger tendon, so the wrist tendons are 0.8 mm rope in 2 × 3 mm liners with #2 crimp tubes. Squeeze each #2 tube flat and seat it with its flat side across the slot's 3.0 mm width.
- **Pull test first:** no seller rates what a crimp tube holds. Before you fit the wrist tendons, crimp one #2 tube on an offcut of the 0.8 mm rope, seat it in a wrist spool's slot, and hang 30 kg (295 N, three times the yaw stall tension) from the rope. If the crimp slips or the slot cracks, do not power the wrist: the crimp or the seat needs changing first (decisions L4).
- **Pitch (J16):** push each tendon through the bore in its sector's anchor lug from the open end, so the crimp seats in the lug, lay the wire in the sector's groove, and take it down through the ring's slot into the liner hole in the wrist base at (7, ±20.9) mm.
- **Yaw (J17):** seat each crimp in the pocket on top of a hand-mount ear, before the palm goes on. Take the wire down through the ear and through the eyelet lug on the pitch cheek below it. Its liner comes up through the base hole at (±34, 0) mm and ends inside the lug.
- Below the wrist base, each yaw liner reaches its hole through the notch in that top corner of the spine. The -Y pitch tendon's liner crosses the spine through a notch as well.

Tension and the final crimps are done with the servos powered, in `docs/calibration.md` section 4.

## 10. Roll base and electronics

1. Fit the two M3 inserts on the MG996R tab posts. Stand the MG996R between the posts with its shaft on the roll axis and fix it with two M3 screws.
2. Fix the round horn to the roll hub with four screws from the servo bag, then fit the hub on the servo spline.
3. Bolt the forearm's proximal end to the hub with four M3 screws through the hub's counterbores.
4. Slide the two PCA9685 boards and the Pico into their rails.
5. Wind the ribbon clock spring and wire everything as in `docs/wiring.md`. Do the meter checks there before the first power-up.
6. Bolt the base to the bench with four M4 screws through its floor.

## 11. Known gaps in the CAD

These are in the spec but not yet in `stl/`:

- **PIP to DIP coupler link (decisions M5).** The firmware and the kinematics assume DIP = 0.7 × PIP, but the printed 4-bar link inside the intermediate phalanx is not modelled yet. Until it is, the DIP turns freely.
- **TPU fingertip pads (spec section 3, item 5).** Not modelled yet. Until then, glue a 1.6 mm piece of TPU or rubber to the palmar face of each distal phalanx.
- **Magnetic encoder pockets (spec section 3, item 5).** `MAGNET_POCKET_D` and `MAGNET_POCKET_DEPTH` are in `cad/parameters.py`, but no part has the pockets yet.
