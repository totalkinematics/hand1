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
7. **Pico:** it must be the bare board, with no header pins, to fit the 1.8 mm rail slot.
8. **Heat-set inserts:** measure the outside diameter: about 4.6 mm for M3 and 3.6 mm for M2.

## 2. Printing

`stl/manifest.csv` lists every file with its quantity and material: 45 files, 59 prints. 54 prints are PETG, including 15 servo spools, the two wrist spools and five coupler links. The five fingertip pads are TPU 95A, which needs a direct-drive extruder: a Bowden printer may not feed it. If you cannot print TPU, cut the pads from 1.6 mm rubber sheet (the option in the BOM's TPU line). Print the wrist ring flat with supports: its two pitch sectors stand 14 mm above and 11 mm below the ring.

| Setting | Value |
|---|---|
| Material | PETG, 1.75 mm; TPU 95A for the fingertip pads |
| Nozzle, layer height | 0.4 mm, 0.2 mm (0.12 mm for the thumb gears) |
| Walls | 4 perimeters (1.6 mm, `MIN_WALL`) |
| Infill | 40 % gyroid; 100 % for the thumb pinion and rotor, the coupler links and the pads |
| Supports | Only where noted below |

| Part group | Orientation on the bed |
|---|---|
| Phalanges and knuckle blocks | On their side, joint bores vertical, so the bores print round. The first phalanx of each finger and the thumb's metacarpal need support under the coupler ear between the cheeks |
| Coupler links | Flat |
| Fingertip pads (TPU) | Outer face down |
| Palm | Palmar face down; support under the thenar pocket and under the arch |
| Palm cover | Flat |
| Spine | On its long -X edge, so the plate, the throat and the row combs on both faces print upright; support under the plate's edge between the ears it stands on. It is 219.5 mm long: lay it along the bed's diagonal if your printer does not reach its full 220 mm |
| Forearm shells | Split face down, no supports. Each is 215.5 mm long: lay it along the bed and print it without a skirt or a brim |
| Thumb base | Proximal face down, so the gear plate's bearing pockets are vertical; support under the gear plate |
| Thumb pinion and rotor | Gear face down; the rotor's yoke arm needs support |
| Wrist ring, base, hand mount | Flat face down |
| Roll base | Floor down |
| Roll hub | Horn pocket down, posts up; support in the horn pocket |
| Servo spools | Horn pocket down |

All parts fit a 220 × 220 × 250 mm bed (checked by `cad/build_all.py`). The two forearm shells leave 2.2 mm of it at each end, and the spine fits only on its edge along the diagonal (decisions M21).

## 3. Fits and hardware

| Feature | Size | Fit | Hardware |
|---|---|---|---|
| Bearing pockets in joint tongues and the thumb gear plate | 6.1 mm | Press fit | MF63ZZ, flange outward |
| Cheek bores at MCP, PIP, CMC and thumb MCP | 3.0 mm | Press fit | 3 mm dowel, cut to the joint width |
| Wrist cheek bores | 3.0 mm | Press fit | 3 mm dowel cut to 14 mm |
| DIP cheek bores | 2.0 mm | Press fit | 2 mm dowel, cut to width |
| DIP tongue bores | 2.15 mm | Running fit | |
| Coupler dowel bores across the distal phalanges | 2.0 mm | Press fit | 2 mm dowel, cut to 12 mm (index), 12 mm (middle), 12 mm (ring), 11 mm (pinky), 14 mm (thumb) |
| Coupler link eyes | 2.15 mm | Running fit | One on the printed journal of the ear, one on the coupler dowel |
| Abduction stubs in the palm plates | 3.0 mm | Press fit | 3 mm dowel, cut to 10 mm |
| M3 heat-set holes | 4.2 × 5 mm | Heat-set | M3 insert, 4.6 mm OD × 4 mm |
| M2 heat-set holes | 3.2 × 4 mm | Heat-set | M2 insert, 3.6 mm OD × 3 mm |
| Ferrule seats | 2.0 × 3 mm | Seat | Beadalon #1 crimp tube (0.8 mm hole, 1.3 mm OD) |
| Wrist crimp slots: ring lugs, hand-mount ears, wrist spools | 3.0 × 2.2 mm | Seat | Beadalon #2 crimp tube (1.3 mm hole, 2.0 mm OD), squeezed flat (decisions L4) |
| Wrist liner holes: wrist base, eyelet lugs | 3.2 mm | Seat | 2 × 3 mm PTFE liner |
| Liner seats: palm comb, palm floor (J13), row combs, thumb rotor | 2.2 × 3 mm | Seat | 1 × 2 mm PTFE liner, pushed in to the shoulder (decisions M16, M20, M21) |
| Fingertip pad recesses | 1.6 mm deep | Glue | TPU pad |
| Magnet pockets in the first two phalanges of each finger and the thumb | 4.1 × 2.1 mm | Left empty | 4 × 2 mm diametric magnet, in a later phase (decisions M15) |

Cut dowels with a rotary tool and a cut-off disc, then file the ends square. Seat the bearings and dowels with a small arbor press or a vice with soft jaws. Do not hammer them, because PETG cracks along the layer lines.

Press each heat-set insert into place with a soldering iron at about 230 °C and a matching insert tip. Keep the insert square to the face, and stop when its top is flush.

### Screws

Every screw length is computed in `cad/fasteners.py` (decisions M18). A screw into an insert is the longest stock length that stops 0.5 mm short of the bottom of the insert's hole. A screw through a nut is the shortest that fills the nut.

| Screw | Count | Where | How its length follows | Thread engaged |
|---|---|---|---|---|
| M2 × 5 | 4 | Palm cover | 2 mm cover + 4 mm insert hole, less 0.5 mm | 3 mm in the insert |
| M3 × 8 | 4 | Hand mount to palm | 4 mm plate + 5 mm insert hole, less 0.5 mm | 4 mm in the insert |
| M3 × 20 | 2 | Thumb base to palm | 16 mm block + 5 mm insert hole, less 0.5 mm | 4 mm in the insert |
| M3 × 10 | 8 | Wrist servos to spine | 2.5 mm tab + 4 mm spine + 2.4 mm nut | 2.4 mm in the nut |
| M3 × 12 | 8 | Shell ears | Two 4 mm ears + 4 mm spine, nut sunk in its trap | 2.4 mm in the nut |
| M3 × 8 | 4 | Wrist base to shells | 4 mm flange + 5 mm insert hole, less 0.5 mm | 4 mm in the insert |
| M3 × 6 | 4 | Roll servo to posts | 2.5 mm tab + 5 mm insert hole, less 0.5 mm | 3.5 mm in the insert |
| M3 × 6 | 4 | Shells to the hub's posts | 2.5 mm wall + 5 mm insert hole, less 0.5 mm | 3.5 mm in the insert |
| M4 × 20 | 4 | Roll base to the bench board | 3 mm floor + 12 mm board + 3.2 mm nut | 3.2 mm in the nut |

Tighten each M3 screw that goes into a heat-set insert to 0.6 N·m, the two thumb-base screws included. The basis: CNC Kitchen measured an M3 heat-set insert in PETG (four perimeters, 100 % infill) starting to turn in the plastic at 3 N·m ("Helicoils vs Threaded Inserts vs Embedded Nuts", cnckitchen.com, read 2026-11-21). The 0.6 N·m is a fifth of that, which is an estimate: these inserts are shorter (4 mm) and sit in 40 % infill, and no torque has been measured on this hand. Without a torque driver, stop when the head seats and the screw turns firm. Tighten the M2 cover screws only until the cover stops moving: no figure was read for an M2 insert.

## 4. Fingers (index, middle, ring, pinky)

Work one finger at a time and keep its parts together. The files are `stl/<finger>/`. The DIP has no tendon: a printed link couples it to the PIP (decisions M5). The proximal phalanx carries a thin ear between its cheeks, with a 2 mm journal on it. The link turns on that journal, crosses the intermediate phalanx in a slot, and ends on a 2 mm dowel across the distal phalanx.

1. Press two MF63ZZ into the proximal phalanx tongue (MCP) and two into the intermediate tongue (PIP), one from each side, flanges out.
2. Hook one eye of the coupler link over the journal on the proximal phalanx's ear, with the link lying against the ear's flat side.
3. Slide the intermediate tongue between the proximal cheeks, over the ear, and feed the link's free end through the slot in the intermediate until it shows between the intermediate's distal cheeks. Press a 3 mm dowel through the cheeks, the bearings and the ear (PIP).
4. Fit the distal tongue between the intermediate cheeks, with the link's free eye in the distal phalanx's slot, and press a 2 mm dowel through the cheeks (DIP).
5. Hold the finger straight. The link's eye then lines up with the cross bore in the distal phalanx. Press the coupler dowel through from the side until it sits 0.5 mm below both faces.
6. Flex the PIP by hand through 0–100°. The fingertip must follow smoothly to about 70° (0.7 × PIP, within 3°) and come back straight.
7. Fit the proximal tongue between the knuckle block cheeks and press a 3 mm dowel through (MCP). Check 0–90°.
8. Glue the fingertip pad into the recess on the distal phalanx's palmar face with a little CA glue.
9. Thread a temporary length of tendon wire through each 1.2 mm channel to clear any stringing.

Each joint should turn under its own weight with no side play. If one binds, ream its bore with a 3 mm or 2 mm drill turned by hand. If the coupler link rubs in its slot, clear the slot of strings with a thin blade: the slot is only 0.3 mm wider than the link on each side.

## 5. Palm

1. Fit the four M2 inserts in the cover recess and the four M3 inserts in the proximal face (the wrist bolts), plus the two M3 inserts in the thenar pocket roof.
2. Slide each finger's knuckle block into its slot so its pin bores line up with the holes in the palm's dorsal and palmar plates. The block goes in before its stubs, because each stub runs from the palm plate into the block.
3. Press the eight 3 mm abduction stubs, each cut to 10 mm, through the dorsal and palmar plates into the blocks, until the outer end of each is 0.7 mm below the palm's face. Each stub then stops 3.3 mm short of the slot centre, leaving the 4.2 mm tendon window (decisions M11).
4. Check that each finger swings through its abduction range: index and ring ±15°, middle ±10°, pinky ±20°.
5. Leave the cover off until the tendons are tensioned.

The rib across the cavity floor just past the wrist tunnel is the liner comb: 24 seats, one column per finger from index (radial) to pinky, and in each column, from the dorsal row down, the PIP extensor, the MCP extensor, the two abduction tendons, the MCP flexor and the PIP flexor (decisions M16). The 8 mm hole in the floor beside it is the thenar port for the thumb's J14 and J15 liners. The low boss on the floor on the comb's radial side holds the two seats of the thumb rotation (J13) liners, and each seat's bore runs on through the floor to the palmar face (decisions M20). The shallow hollow in the palmar face is the arch (decisions M15).

## 6. Thumb

1. Press two MF63ZZ into each of the two gear plate pockets on the thumb base (top and bottom faces).
2. Bolt the thumb base into the palm's thenar pocket with two M3 × 20 screws, tightened to 0.6 N·m (section 3). Do this before the gears go on: the rotor's hub sits in the hex key's path to both screws.
3. Fit the pinion and the rotor on their 3 mm axles through the plate bearings, and check that the 16- and 24-tooth gears turn smoothly with a little backlash.
4. Assemble the metacarpal, proximal and distal phalanges as in section 4, with their coupler link and pad. The link couples the IP to the MCP at 70/80.
5. Fit the metacarpal tongue in the rotor's yoke cheeks and press a 3 mm dowel through (CMC).

## 7. Wrist gimbal

1. Press one MF63ZZ into each of the four ring bosses, flange on the spot face.
2. Fit the ring between the wrist base's pitch cheeks (at ±X), with its sector anchor lugs towards the hand, and press a 14 mm dowel through each eyelet lug and cheek into the ring bearings (J16), using a 3 mm punch, until the dowel's outer end is flush with the cheek's outer face. The eyelet's tendon hole must stay clear.
3. Seat the two yaw tendons' crimps in the pockets on top of the hand mount's ears (section 9), then bolt the hand mount to the palm's proximal face with four M3 × 8 screws. The ring covers these screw heads once it is pinned, so the mount goes on the palm first.
4. Fit the hand mount's yaw cheeks (at ±Y) over the ring and press in the other two dowels (J17).
5. Move the wrist by hand through pitch ±45° and yaw ±25° together. The hand mount passes the wrist base at 0.52 mm and the ring's anchor lug passes the hand mount at 0.74 mm: neither may rub.

## 8. Forearm

1. Label each MG90S with its joint code (J01–J15) before mounting it, and the two wrist MG996R J16 and J17.
2. Set every servo to its centre (1500 µs) with the app, as in `docs/calibration.md` section 2, before fitting a spool.
3. Drop each servo through its spine cutout from its face and fix it by its tabs with two M2 self-tapping screws from the servo bag. The slot order from the wrist end is in `cad/forearm.py` (`slots()`); J01 takes the first slot. One slot stays empty as a spare.
4. Trim each single-arm horn to 4.5 mm from its centre, fit it in a spool's horn pocket, and fix the spool to the servo with the horn screw.
5. Wrist servos (decisions L2): drop J16 and J17 through the two large cutouts at the proximal end of the spine from the +Y face, J16 nearer the wrist with its shaft on the +X side and J17 with its shaft on the -X side. Fix each by its tabs with four M3 × 10 screws through the spine and four M3 nuts on the -Y face. Fix a round horn in the pocket of each wrist spool with four screws from the servo bag: `wrist_pitch_spool` (26.5 mm across) goes on J16 and `wrist_yaw_spool` (24.8 mm) on J17. Fit each spool on its centred servo with the M3 horn screw.
6. Fit the 30 liners of the finger and thumb tendons into the forearm now, while it is open (decisions M21). Both ends of a liner's run in the forearm are inside the shells, so this cannot be done later. Each liner is a 1 × 2 mm PTFE tube that ends in a seat in the row comb above its spool, the 3.2 mm wall across the spine just towards the wrist from each row of spools. A comb has four seats: the two on the middle tower are the inner seats of its two spools, and the one on each outer tower is that spool's outer seat.
   - Cut each liner to the length the build guide's table gives for its joint and seat, which includes the run to the hand and 10 mm of slack.
   - Push one end into its seat until it meets the shoulder, 3 mm in, and fix it with a drop of CA glue.
   - Lay an outer liner outside the spools of the rows nearer the wrist, over the servo bodies that come through from the other face. Lay an inner liner along the middle of the spine: the one for the -X spool through the gates in the combs nearer the wrist, the one for the +X spool over those combs and over the spools.
   - Bring every liner up through the attic, the clear length between the first row and the wrist, and through the throat, the frame on the spine's wrist end. The outer liners take the row nearest the spine. No bend may be tighter than 10.5 mm in radius: a liner must not be pulled round a corner.
   - Label the free end of each liner with its joint and seat.
7. Fit an M3 insert in each of the two bosses at the wrist end of each shell: four in all. The other end of the shells has no inserts: it is held by the roll hub's posts (section 10). Close the two shells over the spine, fit the eight M3 × 12 bolts through the ears, and tighten them into the nuts in the palmar shell's nut traps.
8. Lead the liners' free ends through the wrist base's bore and bolt the wrist base to the distal end of the shells with four M3 × 8 screws. The throat stands inside the bore.

Each shell has a window over every row of spools, and the dorsal shell one more over the two wrist spools (decisions M17). The tendons are wound and their crimps closed through these windows, so the shells stay closed from here on.

## 9. Tendons

There are 34 tendons: six per finger (abduction, MCP flex and PIP flex, each a pair), six for the thumb (J13 drum, J14 and J15) and four for the wrist (J16 and J17). Each pair comes from one spool, with the two halves wound in opposite directions (decisions M4).

1. Cut each tendon from the 0.5 mm 7 × 7 wire with 150 mm to spare. The four wrist tendons are cut from the 0.8 mm rope (below).
2. Thread a Beadalon #1 crimp tube (0.8 mm hole) onto one end, squeeze it flat with crimping pliers about 3 mm from the end, and seat it in the joint's ferrule seat.
3. Route the wire back through its channel and across the palm to its liner. Every finger and thumb tendon runs in one 1 × 2 mm PTFE liner from the hand to its spool, and each liner has a seat at both ends (decisions M16, M21). The forearm ends are already seated (section 8, step 6). Lead the liners' free ends from the throat up through the gimbal's ring and the wrist tunnel into the palm:
   - **Finger liners** end in the palm's liner comb (section 5).
   - **Thumb liners for J14 and J15** go beside the palm's comb, down through the thenar port, loop once beside the turret so the rotor can turn 90°, and end in the seats where the four bores leave the thumb rotor.
   - **Thumb liners for J13** end in the two seats in the boss on the palm's floor, beside the comb. The one nearer the comb stands almost upright and the other leans towards the comb. Each comes up the wrist tunnel with the finger liners and makes one quarter turn into its seat, no tighter than 10.5 mm in radius (a 21 mm circle). They do not use the thenar port.
   - Trim each liner at this end so that it reaches its seat with the wrist straight, plus 10 mm. Push the end into its seat until it meets the shoulder, 3 mm in, and fix it with a drop of CA glue. Move the wrist through its whole range: no liner may pull tight or catch on the ring.
4. Wind the J13 pair on the pinion's drum, under the palm: thread each rope down through its seat's bore from the cavity, so it comes out of the palmar face beside the drum. The rope from the upright seat goes in the drum's groove nearer the wrist and round the drum's ulnar side; the rope from the leaning seat goes in the other groove and over the drum's dorsal side. Each must run straight from the palm to the drum.
5. Push the wire down its liner until it comes out of the liner's seat in the row comb, beside its spool. The wire from an inner seat goes in the spool's groove nearer the servo and round the side of the spool that faces the middle of the forearm. The wire from an outer seat goes in the other groove and round the spool's outer side. Each must run straight from the comb to the spool. Through the shell's window, wind it two turns round its spool groove and seat its second crimp tube in the spool's seat. Leave the second crimp loose until calibration.
6. Fit one backlash spring (Century Spring 5406: 3.18 mm across, 12.7 mm long) in series with each finger's MCP extensor tendon, in the palm cavity, on the straight run between the liner comb and the knuckle block. Cut the tendon there, pass each cut end through one of the spring's end loops and back, and close each rope loop with a #2 crimp tube, which takes two passes of the 0.5 mm rope. The spring stretches about 5 mm under a firm pull by hand. It takes up backlash; it does not hold the finger, and it must never be stretched more than 10.67 mm (decisions M19).

The wrist tendons differ (decisions L2, L4, M13):

- **Rope, crimps and liners:** the wrist servos pull 86 N (pitch) and 98 N (yaw) at stall, three times a finger tendon, so the wrist tendons are 0.8 mm rope in 2 × 3 mm liners with #2 crimp tubes. Squeeze each #2 tube flat and seat it with its flat side across the slot's 3.0 mm width.
- **Pull test first:** no seller rates what a crimp tube holds. Before you fit the wrist tendons, crimp one #2 tube on an offcut of the 0.8 mm rope, seat it in a wrist spool's slot, and hang 30 kg (295 N, three times the yaw stall tension) from the rope. If the crimp slips or the slot cracks, do not power the wrist: the crimp or the seat needs changing first (decisions L4).
- **Pitch (J16):** push each tendon through the bore in its sector's anchor lug from the open end, so the crimp seats in the lug, lay the wire in the sector's groove, and take it down through the ring's slot into the liner hole in the wrist base at (7, ±20.9) mm.
- **Yaw (J17):** seat each crimp in the pocket on top of a hand-mount ear, before the palm goes on. Take the wire down through the ear and through the eyelet lug on the pitch cheek below it. Its liner comes up through the base hole at (±34, 0) mm and ends inside the lug.
- **Where the wrist liners end:** each of the four is a short guide glued into its hole in the wrist base, ending 15 mm below the base's flange. Each yaw liner passes the notch in that top corner of the spine on the way. Below the liner the rope has to reach its spool, and the design has no route for it yet (section 11): leave the four wrist ropes unwound, unplug the J16 and J17 servo leads from their boards, and do not power the wrist.

Tension and the final crimps are done with the servos powered, in `docs/calibration.md` section 4.

## 10. Roll base and electronics

Everything on the roll joint is fastened from above or from outside (decisions M17), in this order:

1. Fit the four M3 inserts on the MG996R tab posts, one under each of the servo's four tab holes. Stand the MG996R between the posts with its shaft on the roll axis and fix it with four M3 × 6 screws.
2. Slide the two PCA9685 boards and the Pico into their rails.
3. Wind the ribbon clock spring and wire everything as in `docs/wiring.md`. Do the meter checks there before the first power-up.
4. Bolt the base to a 12 mm bench board with four M4 × 20 screws and nuts through its floor.
5. Fix the round horn in the roll hub's pocket with four screws from the servo bag, from the hub's top face. Fit four M3 inserts into the hub's posts from outside. With the servo centred, fit the hub on the servo spline and fit the horn's M3 centre screw from above.
6. Lower the forearm over the hub's four posts, with the ribbon through the hub's slot. Fix it with four M3 × 6 screws, one through each shell wall into a post.

## 11. What is still open

The CAD now has the coupler links, the fingertip pads, the magnet pockets, the liner seats and every finger and thumb rope's route from the wrist tunnel to its spool. These points are still open:

- **The four wrist ropes have no route.** Each leaves a short liner in the wrist base and has to reach a wrist spool at the far end of the forearm, on the +Y face, and the CAD has no path for it. Measured on the CAD, with the 30 liners in place: the +Y pitch rope is the only one with a straight run that hits nothing. To the far groove of its spool it passes 0.77 mm over the first +X spool if its liner's 15 mm tail stays square to the base, and 1.07 mm if the tail lies along the rope, 1.27° out of the groove's plane; every other rope keeps 1.0 mm. The -Y pitch rope and both yaw ropes have no straight run at all: each one meets a servo body, a spool or the spine, and would reach its groove 6.7° to 15.9° out of its plane. They start on the wrong side of the spine or in its plane, at its edge. A liner the whole way, like a finger rope's, is not the answer: at stall a wrist rope pulls 86 to 98 N, which would press a 2 × 3 mm PTFE tube with 22.0 to 25.1 MPa, and no maker's figure for what the tube carries was read. These three need the wrist servo bay laid out again or a pulley each. Both were measured (decisions M22) and neither fits yet: sheaves miss by 1.0 to 1.7 mm with the servos as they lie, and by 2.6 mm with both standing. Do not wind or power the wrist until one does: leave the J16 and J17 leads unplugged.
- **The liner's bend radius.** Every bend drawn for a liner is 10.5 mm in radius or more, which is what the rope needs (decisions M20). No maker's figure was read for how tightly a 1 × 2 mm PTFE tube bends. Bend an offcut round a 21 mm former first: if it kinks, stop.
- **The liner as a strut.** A liner held at both ends carries its rope's pull in compression, and that is not in the load model. At an MG90S's stall, 27.4 N, a 1 × 2 mm liner's wall is pressed with 11.6 MPa. No maker's figure for the tube's stiffness or strength was read, so how far a liner shortens under load, and how much joint angle that costs, has to be measured on the built hand.
- **Liners inside the palm.** A finger liner's run from the palm's comb to the wrist tunnel's mouth is not modelled. The comb's corner seats are 9.3 mm from the tunnel's axis and the tunnel is 8 mm in radius, 8 mm away, so those liners bend more tightly there than 10.5 mm. The J14 and J15 liners' loop beside the turret is not modelled either. Check that every rope slides freely in its liner before you wind it.
- **Joint sensors.** The magnet pockets are in the CAD (two per finger and two in the thumb), but no sensor board or mount is designed, and the abduction joints and the coupled last joints have no pocket. The firmware estimates joint angles open loop until then.
- **Backlash springs under load.** The spring is in series with the MCP extensor, so that tendon cannot pull harder than the spring's 8.0 N limit without overstretching it. Extension against a load has not been tried on hardware.
- **The pinky's coupler.** Its slot leaves 0.73 mm of dorsal skin and its link's smallest moment arm is 0.73 mm with the finger straight. Print the pinky first and check that the link moves the tip both ways.
- **Hardware checks before power** (section 1 and the build guide): the 295 N crimp pull test, the #2 crimp tube's width, the rope's strand count, the MG996R's fit and tab holes, both horn fits, and the supply's input switch, trim and fuse.
- **Prices and data not read on a page.** The TPU's shore hardness and price, the springs', the M4 screws' and the CA glue's prices, and the screw kit's list of lengths are marked as estimates or unread in `bom/bom.csv`.
