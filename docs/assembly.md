# hand1 assembly guide

This guide takes the printed parts in `stl/` and the parts in `bom/bom.csv` to an assembled hand, arm and roll base. The wiring is in `docs/wiring.md`, servo zeroing and tendon tension in `docs/calibration.md`, and the safety rules in `docs/safety.md`. Every dimension comes from `cad/parameters.py`, and the design choices are recorded in `docs/decisions.md`.

## 1. Before you print

Servo bodies vary by about ±0.3 mm between batches. Measure two of your MG90S and an MG996R (body, tabs and the four tab holes: 49.5 mm by 10 mm is nominal), compare them with `MG90S` and `MG996R` in `cad/parameters.py` (decisions M2), edit them if they differ, and regenerate:

```sh
uv run python cad/build_all.py
uv run pytest tests/test_cad.py tests/test_clash.py
```

Print one finger joint first (an intermediate and a distal phalanx) plus one spare `servo_spool_cw` and check the fits listed in section 3 (including the MG90S spool crimper-jaw reach and `#1`-crimp pull test in step 11 below). If a dowel will not seat, a bearing falls out, or the crimper jaws bind in the bay, change `PIN_BORE`, `BEARING_POCKET_D`, or `SERVO_SPOOL_BAY_*` and regenerate before printing the rest.

**Reprint notice (upgrading from an earlier print run):** if you already printed parts from an earlier revision of this repo, reprint these 31 updated STLs before assembly — forearm (`forearm_shell_dorsal_hub`, `forearm_shell_dorsal_wrist`, `forearm_shell_palmar_hub`, `forearm_shell_palmar_wrist` with widened `43 × 28 mm` MG90S windows; `forearm_spine`, `servo_spool_cw` (7×), `servo_spool_ccw` (8×, replacing the single legacy `servo_spool`), `wrist_fork_dorsal`, `wrist_fork_palmar`, `wrist_pitch_spool`, `wrist_yaw_bracket_radial`, `wrist_yaw_bracket_ulnar`, `wrist_yaw_spool`), wrist (`wrist_base`, `wrist_hand_mount`, `wrist_ring`), and hand-end `#1`-crimp anchor parts with `0.8 mm` anchor bores/throats (`thumb_pinion`, `thumb_metacarpal`, `thumb_proximal`, `index_proximal`, `index_intermediate`, `knuckle_index`, `middle_proximal`, `middle_intermediate`, `knuckle_middle`, `ring_proximal`, `ring_intermediate`, `knuckle_ring`, `pinky_proximal`, `pinky_intermediate`, `knuckle_pinky`). All other 24 STLs (distal phalanges, couplers, TPU pads, palm, palm cover, thumb base, thumb rotor, roll assembly, and wrist sheaves) are unchanged.

### Check the parts on arrival

The MG90S order has five spares and the MG996R order one, and returns are easy, so test every servo before it goes into the forearm and send back any that fail (decisions D10).

1. Wire the supply, the fuse, the switch, the two lever connectors, the Pico and both PCA9685 boards as in `docs/wiring.md`, loose on the bench, and do its meter checks. Leave out the ribbon clock spring, the forearm supply pair and the junction board, which need the roll base and the forearm (section 10), and lay the supply anywhere on the bench for now.
2. Connect one servo at a time to board B channel 1, the J18 output. J18's ratio is 1, so its command is the servo's own angle from its centre.
3. Close the app if it is running, because it holds the Pico's serial port. Start `uv run python -i` from the repo root and paste the `hc` and `hold` helper from `docs/calibration.md` section 1, once. Then sweep each servo. The pulse goes 1000, 1500, 2000 and back to 1500 µs, a quarter of the pulse range each way, so no servo is driven into an end it may not reach, and a servo that passes is left at its centre:

```python
try:
    up = 45 * P.JOINT_BY_NAME["forearm_roll"].sign  # a quarter turn on the side of the longer pulse
    hc.set_pose(MID)  # after a stop, E needs a new pose first (decisions E11); J18's mid-range is its centre
    hc.enable()
    for a in (-up, 0, up, 0):
        hc.set_joint("forearm_roll", a)
        hold(1.5)
finally:
    hc.stop()
```

4. A good servo moves smoothly to each position and stops there, holds still without buzzing or jitter, and turns about 90° between the two ends of the sweep. A unit that keeps turning is a continuous-rotation servo. An MG90S also weighs 13–14 g: a unit near 9 g is a plastic-gear SG90 sold as an MG90S. Mark each servo that passes. Test the MG996R the same way, without the weight.
   Once for an MG90S and once for an MG996R, after `hc.stop()`, turn the horn gently by hand and write down whether it turns freely or holds. A stop (`docs/safety.md` section 4) turns the pulses off, which releases only a servo that goes limp without them. If a model holds, a stop does not release a jam on it: switch servo power off at the inline switch to release one.
   **Where each model's ends are.** Once for an MG90S and once for an MG996R, with the angle gauge behind the horn, step out from the sweep's ends 100 µs (9°) at a time with the code below. It first takes the horn to the sweep's end, 45° out, which the sweep showed it reaches, so the first step is 9° past it like every other. Each step turns the outputs on where the horn already is, moves it one step at the slew limit, holds 0.6 s and turns the outputs off before it asks, so a servo on its own stop stalls for 0.6 s at most and never while you look (review 2026-12-02, M17). Press Enter if the horn moved; type n and Enter at the first step where it did not. Ctrl-C at any point turns the outputs off.

```python
s = P.JOINT_BY_NAME["forearm_roll"].sign
try:
    for end in (s, -s):  # the longer-pulse side first: 2100 to 2500 µs, then 900 down to 500 µs
        hc.set_pose(MID)  # outputs on at the centre, where the sweep left the horn
        hc.enable()
        hc.set_pose({**MID, "forearm_roll": end * 45})  # out to the sweep's end, which it reached, at the slew limit
        hold(0.6)
        hc.stop()
        good = 45
        for a in range(54, 99, 9):
            hc.set_pose({**MID, "forearm_roll": end * good})  # outputs on where the horn already is
            hc.enable()
            hc.set_pose({**MID, "forearm_roll": end * a})  # then one step out, at the slew limit
            hold(0.6)
            hc.stop()  # off before you answer: a servo on its stop is not left stalled
            if input(f"{end * a:+d} degrees: Enter if the horn moved, n and Enter if not ").strip():
                break  # this end is reached: the servo's end lies between good and a
            good = a
        hc.set_pose({**MID, "forearm_roll": end * good})  # from the last angle it reached
        hc.enable()
        hc.set_pose(MID)  # back to the centre at the slew limit
        hold(1.5)
        hc.stop()
finally:
    hc.stop()
```

   Write down, for each model, the last command that moved the horn at each end and the angle between them. The firmware maps 500–2500 µs to 180° on both models (`SERVO_PULSE_MIN_US`, `SERVO_PULSE_MAX_US` and `SERVO_RANGE_DEG` in `cad/parameters.py`), and no maker's page read for this build gives either model's pulse range (decisions E9). J18 uses the whole 180° and each wrist servo all but 10° at each end. If a model stops short of ±90° or turns more or less than 180° over it, those joints would drive it into its own stop: do not fit that model until the three numbers are set for it. One set serves both models today.
   If your meter reads frequency, put it on a board's PWM pin while a servo holds: it should read 50 Hz. The firmware takes the PCA9685's internal clock as exactly 25 MHz, which NXP gives only as typical, and every pulse scales with it: 52 Hz means every pulse is 4% long, about 7° at the centre. Write it down with the ends.
5. **Which way each servo model turns.** Do this once for an MG90S and once for an MG996R, before any spool is fitted. Look at the horn end-on, with the shaft pointing at you, and watch the two moves of the sweep that lengthen the pulse, 1000 to 1500 to 2000 µs. Write down which way the horn turns: counter-clockwise or clockwise. No maker's or seller's page read for this build says which (decisions E9), so `firmware/config.h` is generated for a horn that turns counter-clockwise on both models: `SERVO_PULSE_TURN` in `cad/parameters.py`. Measure both models first. Then, for a model that turns clockwise, set its entry there to -1, run `uv run python firmware/gen_config.py` and reflash: every joint on that model changes sign and nothing else changes. Every servo of a model must turn the same way, so set aside one that does not.
6. **Tendon wire:** check both ropes, the 0.5 mm and the wrist's 0.8 mm. Under a magnifier, 7x7 rope shows 7 strands, each twisted from 7 wires. If it is 1x7 (seven single wires), return it and use a fallback from the BOM note.
7. **Wrist crimp tubes and backing washers:** measure a #2 tube: it must thread the 0.8 mm rope, be no more than 2.2 mm across (<= 3.0 mm wide when flattened), and be no more than 2.2 mm long so the tube plus a trimmed 0.5 mm wire stub sit completely flush inside the `Ø4.2 × 3.9 mm` hand-mount ear counterbores below the palm (if a stub nears flush on an upper-tolerance washer pair, trim flush or flatten the tube slightly more). Measure the stocked No. 0 Type 316 stainless flat backing washers (McMaster-Carr `90107A001`, stacked 2-deep per seat): ID must pass the 0.8 mm rope and be `<= 1.65 mm` (strictly blocking uncrimped 1.8–2.0 mm and flattened ~2.3–2.8 × 1.5 mm #2 tubes), OD `<= 4.0 mm` to drop into the 4.2 mm pockets, and stacked pair (`2×`) thickness `0.92–1.15 mm` (`0.46 mm` min / `~0.50 mm` nom each) so it spreads the 295 N pull load without coning (metric/DIY fallbacks in `bom/bom.csv`: 3× stacked DIN 125A M1.6 A2 stainless flat washers or 0.8–1.0 mm 304 stainless shim stock drilled 1.3–1.6 mm and trimmed to 4.0 mm OD).
8. **MG90S lead:** measure one from the plug to the servo's case. The top tier of MG90S sits 178 mm above the junction board along the forearm (`docs/wiring.md` section 3.4), so a lead shorter than about 220 mm needs an extension lead, which the BOM does not buy (decisions E10).
9. **Heat-set inserts:** measure the outside diameter: about 4.6 mm for M3 and 3.6 mm for M2.
10. **Horn screws (review 2026-12-01, H1M-6).** The screw that holds each spool and the roll hub on its servo's shaft passes plastic before it reaches the horn: 1.2 mm on an MG90S spool, 7.85 mm on the pitch spool, 9.25 mm on the yaw spool and 5.3 mm on the roll hub. A centre screw from the servo bag is sized for the horn alone, so it reaches that much less far into the shaft and may not hold. Once per model, with the horn off, measure how deep the shaft's thread goes (a wire marked at the shaft's face will do) and the thread and length under the head of the bag's centre screw; an MG90S's must be M2 to pass the spool's 2.4 mm hole. For each part, take a screw from the kit longer than the stock one by at least that part's plastic and at least 1 mm short of the bottom of the thread. If the kit has none that does both, write the numbers down before any spool is printed: they decide whether the counterbores are deepened instead. Count the small screws in each MG996R bag too: the round horn in the roll hub and in each wrist spool is held by four, which the BOM does not buy. If a bag has fewer than four that fit the horn's holes, buy screws that do before you build (review 2026-12-02, M19). Because those four small screws drive up from the round horn's underside into the 1.8 mm PETG pilots (sections 8 and 10), dry-fit each round horn with its four underside screws onto an MG996R spline before assembly and verify that all four screw heads clear the gear-tower boss and top case across a full turn in the nominal 0.5 mm `HORN_GAP` (use flat/countersunk heads or countersink the horn's holes if pan heads protrude into the gap; audit 2026-12-07, NEON-2).
11. **MG90S spool crimper fit and #1 crimp pull test (audit 2026-12-07, OPUS-R6-2, NEON-R7-1, OPUS-R7-1, OPUS-R7-2, OPUS-R8-3).** Use slim-tip smooth-jaw precision pliers — **Knipex 34 22 130** (`0.8 × 1.6 mm` jaw tip, `1.6 mm` closed, `22.7 mm` jaw length; primary for both `#1` MG90S bays and `#2` wrist bays) or **Knipex 35 22 115** (`1.0 × 1.5 mm` jaw tip, `2.0 mm` closed; alternate for MG90S bays only — wrist spools require 34 22 130) — for the tendon crimp tubes, and separate insulated-terminal crimping pliers for the PSU's 16–14 AWG fork terminals. Before printing the full spool set, seat a BOM-kit ISO 4762 M2 socket-head centre screw in a spare printed `servo_spool_cw` (head `k = 2.0 mm` sits counterbored at `z = 5.40–7.40 mm`, inside the `z = 7.60 mm` cap and `>= 0.35 mm` clear of the jaws), thread an offcut of `0.5 mm` rope through the reamed `0.8 mm` chordal bore with an uncrimped Ø1.3 mm Beadalon `#1` tube seated against the bore-normal bearing wall, and confirm your pliers reach cleanly down to the `z = 6.07 mm` blade bay floor around the tube without touching the M2 screw head or PETG bay walls (`>= 0.25 mm` side play). Then run separate **60 s** pull checks on crimped `0.5 mm` offcuts (tail trimmed to ~0.3 mm):
   - **Wire-slip proof test (3× stall on steel):** seat the crimped `#1` tube against a **steel washer or steel plate fixture** (`0.8–1.0 mm` bore) and hang **8.4 kg (82 N, 3× the 27.4 N MG90S stall tension)** for **60 s** (testing against steel avoids crushing bare PETG, where 82 N produces `100–131 MPa > 45 MPa`). Inspect after unloading: the `#1` crimp must not slip (if it slips, double-crimp or switch to copper/stainless micro-swage sleeves before fitting the 15 finger/thumb spools).
   - **Bare-PETG bearing checks (1× stall, flat-printed spool AND side-printed hand-end seat):** thread a fresh crimped offcut through (a) the flat-printed bare PETG `servo_spool_cw` `0.8 mm` bore and (b) one pre-reamed `0.8 mm` ferrule seat on a side-printed `index_intermediate` (from the test joint above, or `index_proximal` / knuckle block), and hang **2.8 kg (27.4 N, 1× MG90S stall; `<= 43.6 MPa < 45 MPa` PETG limit)** for **60 s** on each. Inspect both parts after unloading: neither PETG bearing wall may show cracking or permanent seat indentation (if either indents, reprint hotter / at 100% infill before printing the full set).

## 2. Printing

`stl/manifest.csv` lists every file with its quantity and material: 55 files, 70 prints. 65 prints are PETG, including 15 mirrored servo spools (7 `servo_spool_cw` and 8 `servo_spool_ccw`), the two wrist spools, the four wrist sheaves and five coupler links. The five fingertip pads are TPU 95A, which needs a direct-drive extruder: a Bowden printer may not feed it. If you cannot print TPU, cut the pads from 1.6 mm rubber sheet (the option in the BOM's TPU line). Print the wrist ring flat with supports: its two pitch sectors stand 14 mm above and 11 mm below the ring.

| Setting | Value |
|---|---|
| Material | PETG, 1.75 mm; TPU 95A for the fingertip pads |
| Nozzle, layer height | 0.4 mm, 0.2 mm (0.12 mm for the thumb gears) |
| Walls | 4 perimeters (1.6 mm, `MIN_WALL`) |
| Infill | 40 % gyroid; 100 % for the thumb pinion and rotor, the coupler links and the pads |
| Supports | Only where noted below |

| Part group | Orientation on the bed |
|---|---|
| First phalanges and the thumb's metacarpal | On their side, joint bores vertical, so the bores print round; support under the coupler ear between the cheeks |
| Other phalanges and knuckle blocks | On their side, joint bores vertical, so the bores print round; no supports |
| Coupler links | Flat |
| Fingertip pads (TPU) | Outer face down |
| Palm | Palmar face down; support under the thenar pocket and under the arch |
| Palm cover | Flat |
| Spine | On its long -X edge, so the plate, the throat and the row combs on both faces print upright; support under the plate's edge between the ears it stands on. It is 251 mm long, longer than the bed: turn it 45° on the bed, where it needs a square of 205.2 mm |
| Forearm shells | Each shell is two lengths, 106 to 144 mm long (decisions M22). Split face down, along the bed, with support only under the bars between the windows where they cross the arch's crown: unsupported, they sag towards the spools, which have 0.5 mm of headroom |
| Thumb base | Proximal face down, so the gear plate's bearing pockets are vertical; support under the gear plate |
| Thumb pinion and rotor | Gear face down; the rotor's yoke arm needs support |
| Wrist ring, base, hand mount | Flat face down |
| Roll base | Floor down |
| Roll hub | Skirt and spigot down, posts up; support under the disc between the spigot and the skirt |
| Roll coil floor | Flat |
| Servo spools | Horn pocket down |
| Wrist forks and yaw brackets | Foot down, the face that sits on the spine. The forks need no supports; a yaw bracket needs support under its outer cheek |
| Wrist sheaves | Flat, bearing pocket up |

All parts fit a 220 × 220 × 250 mm bed (checked by `cad/build_all.py`). A forearm shell is 247 mm long, so each is printed in two lengths that meet in a half lap, and the spine fits only on its edge, turned on the bed's diagonal (decisions M22).

## 3. Fits and hardware

| Feature | Size | Fit | Hardware |
|---|---|---|---|
| Bearing pockets in joint tongues, the thumb gear plate and the wrist sheaves | 6.1 mm | Press fit | MF63ZZ, flange outward |
| Cheek bores at MCP, PIP, CMC and thumb MCP | 3.0 mm | Press fit | 3 mm dowel, cut to the joint width. The thumb's CMC is 19 mm across, wider than the 18 mm dowel: press that one in whole, centred, 0.5 mm inside each cheek's outer face |
| Wrist cheek bores | 3.0 mm | Press fit | 3 mm dowel cut to 14 mm |
| Sheave cheek bores | 3.0 mm | Press fit | 3 mm dowel cut to 10.8 mm (forks), 10.1 mm (yaw brackets) |
| DIP cheek bores | 2.0 mm | Press fit | 2 mm dowel, cut to width |
| DIP tongue bores | 2.15 mm | Running fit | |
| Coupler dowel bores across the distal phalanges | 2.0 mm | Press fit | 2 mm dowel, cut to 12 mm (index), 12 mm (middle), 12 mm (ring), 11 mm (pinky), 14 mm (thumb) |
| Coupler link eyes | 2.15 mm | Running fit | One on the printed journal of the ear, one on the coupler dowel |
| Abduction stubs in the palm plates | 3.0 mm | Press fit | 3 mm dowel, cut to 10 mm |
| M3 heat-set holes | 4.2 × 5 mm | Heat-set | M3 insert, 4.6 mm OD × 4 mm |
| M2 heat-set holes | 3.2 × 4 mm | Heat-set | M2 insert, 3.6 mm OD × 3 mm |
| Ferrule seats: fingers, knuckles, thumb J14–J15 | 2.0 × 3 mm pocket, 0.8 mm stepped anchor throat (1.6 mm shoulder) | Seat | Beadalon #1 crimp (0.8 mm hole, 1.3 mm OD), flat (ream 0.8 mm loose before pinning, §4/§6; L4) |
| Thumb pinion (`thumb_pinion`, J13) drum anchors | 0.8 mm chordal bore, 2.2 × 2.0 mm open-bottom pocket | Seat | Beadalon #1 crimp tube squeezed flat in open air below the pinion and pulled home against the pocket wall (ream 0.8 mm loose from groove side before fitting gears, §6; L4) |
| MG90S spools (`servo_spool_cw`, `servo_spool_ccw`, J01–J15) | 0.8 mm chordal bore, open-side crimper bay (`z = 6.07/5.25/7.6 mm`, ISO 4762 M2 head `5.4–7.4 mm`) | Seat | Beadalon #1 crimp tube squeezed flat with Knipex 34 22 130 (`0.8 × 1.6 mm` tip) or 35 22 115 against bore-normal wall (ream 0.8 mm bore by hand; L4) |
| Wrist hand-mount ears (J17 yaw) | 4.2 × 3.9 mm counterbore, 1.5 mm bore (2.1 mm floor) | Seat | 2× No. 0 316 SS backing washers (McMaster 90107A001, 1.6 × 4.0 × 0.5 mm each / 1.0 mm pair) under Beadalon #2 crimp tube (L4) |
| Wrist ring pitch lugs (J16 pitch) | 1.5 mm bore on 5.0 mm flat lug face (1.8 mm tall) | Seat | 2× No. 0 316 SS backing washers (McMaster 90107A001) under Beadalon #2 crimp tube (L4) |
| Wrist spools (`wrist_pitch_spool`, `wrist_yaw_spool`, J16–J17) | 1.5 mm bore, 4.2 mm pocket; pitch 2.25→2.75, 2.20→2.70 mm | Seat | 2× No. 0 316 SS washers (90107A001), #2 crimp; Knipex 34 22 130 (yaw 2.50→2.90, 2.50→2.85 mm; L4) |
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
| M3 × 12 | 2 | Crossover forks to spine | Two 2.8 mm feet + 4 mm spine + 2.4 mm nut | 2.4 mm in the nut |
| M3 × 8 | 4 | Yaw brackets to spine | 4 mm spine + 5 mm insert hole, less 0.5 mm | 4 mm in the insert |
| M3 × 12 | 8 | Shell ears | Two 4 mm ears + 4 mm spine, nut sunk in its trap | 2.4 mm in the nut |
| M3 × 8 | 4 | Wrist base to shells | 4 mm flange + 5 mm insert hole, less 0.5 mm | 4 mm in the insert |
| M3 × 6 | 4 | Roll servo to posts | 2.5 mm tab + 5 mm insert hole, less 0.5 mm | 3.5 mm in the insert |
| M3 × 6 | 4 | Shells to the hub's posts | 2.5 mm wall + 5 mm insert hole, less 0.5 mm | 3.5 mm in the insert |
| M4 × 20 | 4 | Roll base to the bench board | 3 mm floor + 12 mm board + 3.2 mm nut | 3.2 mm in the nut |

In addition to the six `cad/fasteners.py` kit lengths above (`M2 × 5`, `M3 × 6`, `M3 × 8`, `M3 × 10`, `M3 × 12`, `M3 × 20`), the BOM screw kit also supplies the longer horn centre screws (section 1, step 10 / Stage 0 Step 6): **16× M2 × 6/8** (ISO 4762 socket-head, 15× installed + 1× Stage-0 test spool; `1.2 mm` plastic on MG90S spools) and **3× M3 × 10/12/14/16** (`roll_hub` `5.3 mm` plastic; `wrist_pitch_spool` `7.85 mm` plastic and `wrist_yaw_spool` `9.25 mm` plastic need **M3 × 14/16** — order those lengths separately if the assortment omits them). Verify the kit includes all six structural lengths plus `16× M2 × 6/8` and `3× M3 × 10/12/14/16` before ordering, and confirm exact lengths against measured shaft thread depth on arrival (section 1, step 10).

Tighten each M3 screw that goes into a heat-set insert to 0.6 N·m, the two thumb-base screws included. The basis: CNC Kitchen measured an M3 heat-set insert in PETG (four perimeters, 100 % infill) starting to turn in the plastic at 3 N·m ("Helicoils vs Threaded Inserts vs Embedded Nuts", cnckitchen.com, read 2026-11-21). The 0.6 N·m is a fifth of that, which is an estimate: these inserts are shorter (4 mm) and sit in 40 % infill, and no torque has been measured on this hand. Without a torque driver, stop when the head seats and the screw turns firm. Tighten the M2 cover screws only until the cover stops moving: no figure was read for an M2 insert.

## 4. Fingers (index, middle, ring, pinky)

Work one finger at a time and keep its parts together. The files are `stl/<finger>/`. The DIP has no tendon: a printed link couples it to the PIP (decisions M5). The proximal phalanx carries a thin ear between its cheeks, with a 2 mm journal on it. The link turns on that journal, crosses the intermediate phalanx in a slot, and ends on a 2 mm dowel across the distal phalanx.

**Before pressing any bearings or dowels (loose printed parts):** hand-ream all six `0.8 mm` anchor throats behind each finger's `2.0 × 3 mm` ferrule pockets — two in the knuckle block (entered from the proximal `-Z` back face, where the MCP cheeks block distal `+Z` entry), two in the proximal phalanx, and two in the intermediate phalanx (entered from the distal `+Z` ferrule pocket — 24 seats across all four fingers) — with a `0.8 mm` hand micro-drill / pin vise, and verify a spare `0.5 mm` wire passes each throat cleanly. Once the steel dowels are pressed in below, the palmar proximal throats are caged from both ends and cannot be reached with a hand drill.

1. Press two MF63ZZ into the proximal phalanx tongue (MCP) and two into the intermediate tongue (PIP), one from each side, flanges out.
2. Hook one eye of the coupler link over the journal on the proximal phalanx's ear, with the link lying against the ear's flat side.
3. Slide the intermediate tongue between the proximal cheeks, over the ear, and feed the link's free end through the slot in the intermediate until it shows between the intermediate's distal cheeks. Press a 3 mm dowel through the cheeks, the bearings and the ear (PIP).
4. Fit the distal tongue between the intermediate cheeks, with the link's free eye in the distal phalanx's slot, and press a 2 mm dowel through the cheeks (DIP).
5. Hold the finger straight. The link's eye then lines up with the cross bore in the distal phalanx. Press the coupler dowel through from the side until it sits 0.5 mm below both faces.
6. Flex the PIP by hand through 0–100°. The fingertip must follow smoothly to about 70° (0.7 × PIP, within 3°) and come back straight.
7. Fit the proximal tongue between the knuckle block cheeks and press a 3 mm dowel through (MCP). Check 0–90°.
8. Glue the fingertip pad into the recess on the distal phalanx's palmar face with a little CA glue.
9. Thread a temporary length of `0.5 mm` tendon wire through each `1.2 mm` channel and its pre-reamed `0.8 mm` anchor throat to confirm every path is clear of stringing.

Each joint should turn under its own weight with no side play. If one binds, ream its bore with a 3 mm or 2 mm drill turned by hand. If the coupler link rubs in its slot, clear the slot of strings with a thin blade: the slot is only 0.3 mm wider than the link on each side.

## 5. Palm

1. Fit the four M2 inserts in the cover recess and the four M3 inserts in the proximal face (the wrist bolts), plus the two M3 inserts in the thenar pocket roof.
2. Slide each finger's knuckle block into its slot so its pin bores line up with the holes in the palm's dorsal and palmar plates. The block goes in before its stubs, because each stub runs from the palm plate into the block.
3. Press the eight 3 mm abduction stubs, each cut to 10 mm, through the dorsal and palmar plates into the blocks, until the outer end of each is 0.7 mm below the palm's face. Each stub then stops 3.3 mm short of the slot centre, leaving the 4.2 mm tendon window (decisions M11).
4. Check that each finger swings through its abduction range: index and ring ±15°, middle ±10°, pinky ±20°.
5. Leave the cover off until the tendons are tensioned.

The rib across the cavity floor just past the wrist tunnel is the liner comb: 24 seats, one column per finger from index (radial) to pinky, and in each column, from the dorsal row down, the PIP extensor, the MCP extensor, the two abduction tendons, the MCP flexor and the PIP flexor (decisions M16). The 8 mm hole in the floor beside it is the thenar port for the thumb's J14 and J15 liners. The low boss on the floor on the comb's radial side holds the two seats of the thumb rotation (J13) liners, and each seat's bore runs on through the floor to the palmar face (decisions M20). The shallow hollow in the palmar face is the arch (decisions M15).

## 6. Thumb

**Before pressing any bearings or dowels (loose printed parts):** hand-ream all six thumb `0.8 mm` anchor bores with a `0.8 mm` hand micro-drill / pin vise — the two `0.8 mm` chordal bores in loose `thumb_pinion` (J13, entered from the groove side) before fitting the gears, plus all four `0.8 mm` anchor throats behind the `2.0 × 3 mm` ferrule pockets in loose `thumb_metacarpal` (J14, two seats) and `thumb_proximal` (J15, two seats) (entered from the distal `+Z` ferrule pocket) — and verify a spare `0.5 mm` wire passes each bore cleanly (once pinned, the palmar `thumb_metacarpal` throat is caged from both ends; once meshed, `thumb_rotor`'s 24-tooth gear overhangs `thumb_pinion`'s drum by `3.4 mm` with only a `1.0 mm` stack gap, blocking `thumb_pinion` from lifting on its own).

1. Press two MF63ZZ into each of the two gear plate pockets on the thumb base (top and bottom faces).
2. Bolt the thumb base into the palm's thenar pocket with two M3 × 20 screws, tightened to 0.6 N·m (section 3). Do this before the gears go on: the rotor's hub sits in the hex key's path to both screws.
3. Press a 3 × 18 mm dowel, uncut, into each gear's axle bore from the gear's lower face until it stops: the bore is blind, 11 mm deep, so the dowel stands 7 mm proud of the gear's lower face. Then fit each gear with its dowel down through the plate's two bearings. With the gear resting on the upper bearing's flange, the dowel's end sits about 0.2 mm inside the lower bearing's flange face (0.4 mm past the plate's own face, which the flange covers); if it stands proud of that flange, the dowel is not home (Neon re-check 2026-12-02, hand1-hardware-2 R2-3). Check that the 16- and 24-tooth gears turn smoothly with a little backlash. Nothing yet holds a gear down on the plate along its axle (review 2026-12-02, C20): until that is settled, check after every session that both gears still sit on their bearings.
4. Assemble the metacarpal, proximal and distal phalanges as in section 4, with their coupler link and pad. The link couples the IP to the MCP at 70/80.
5. Fit the metacarpal tongue in the rotor's yoke cheeks and press a 3 mm dowel through (CMC).

## 7. Wrist gimbal

1. Press one MF63ZZ into each of the four ring bosses, flange on the spot face.
2. Fit the ring between the wrist base's pitch cheeks (at ±X), with its sector anchor lugs towards the hand, and press a 14 mm dowel through each eyelet lug and cheek into the ring bearings (J16), using a 3 mm punch, until the dowel's outer end is flush with the cheek's outer face. The eyelet's tendon hole must stay clear.
3. Drop a stacked pair of two No. 0 Type 316 stainless backing washers (McMaster 90107A001, 1.6 × 4.0 × 0.5 mm each / 1.0 mm nominal pair, up to 1.15 mm accepted) into each Ø4.2 × 3.9 mm ear counterbore on top of the hand mount and seat the two yaw tendons' #2 crimps on top of the washers (section 9, leaving 2.9 mm nominal / 2.75 mm worst-case headroom so the <= 2.2 mm crimp and trimmed 0.5 mm stub sit completely flush below the palm). **Before** bolting `wrist_hand_mount` to the palm, lay a straightedge across the top face (`z = 26.0 mm`) over both ear counterbores to confirm both stacked washer pairs sit flat and neither crimp nor trimmed wire stub stands proud (if a stub nears flush, trim flush or flatten the crimp slightly more) — once bolted, solid `palm` and `thumb_base` permanently cover both ear counterbores (removing `palm_cover` does not expose them). Then bolt the hand mount to the palm's proximal face with four M3 × 8 screws. The ring covers these screw heads once it is pinned, so the mount goes on the palm first.
4. Fit the hand mount's yaw cheeks (at ±Y) over the ring and press in the other two dowels (J17).
5. Move the wrist by hand through pitch ±45° and yaw ±25° together. The hand mount passes the wrist base at 0.52 mm and the ring's anchor lug passes the hand mount at 1.00 mm (1.02 mm with the stacked backing washer pair and 2.2 mm crimp seated): neither may rub.
6. Know where the yaw ropes rub (review 2026-12-02, C21; decisions M13). With the wrist straight in yaw, each yaw rope bends over the edge of its eyelet lug from about 27° of pitch either way; at full yaw the rope already leans out, and it meets the lug from about 7° of pitch (re-evaluated on the deepened `EAR_Z0 = 20.0 mm` ear; Neon re-check 2026-12-02, hand1-hardware-2 R2-1; audit 2026-12-07, NEON-R5-2). At J16's full ±45° it presses into the PETG under up to 98 N at stall. Until the lug is redesigned, do long holds and stall tests either with yaw inside ±5° and pitch inside ±25°, or with pitch inside ±7°. After every session, look at both eyelet lugs for a groove and at both yaw ropes for broken wires beside the lug. If you find either, replace the rope and keep inside ±7° of pitch from then on.

## 8. Forearm

1. Label each MG90S with its joint code (J01–J15) before mounting it, and the two wrist MG996R J16 and J17.
2. Every servo must sit at its centre (1500 µs) before its spool goes on. One that passed the bench test (section 1) already does: the sweep ends there, and a shaft stays put with the power off, so do not turn one. If a shaft has been turned, plug that servo into the bench rig's J18 output again and centre it with the same helper:

```python
hc.set_pose(MID); hc.enable(); hold(1.5); hc.stop()  # the J18 output at its centre
```

3. Drop each servo through its spine cutout from its face and fix it by its tabs with two M2 self-tapping screws from the servo bag. Drive each once, gently: the spine is printed on its edge, so a tab screw lies in the plane of its layers, close to the cutout's edge, and an overdriven one splits them. The slot order from the wrist end is in `cad/forearm.py` (`slots()`); J01 takes the first slot. One slot stays empty as a spare.
4. Ream the 0.8 mm chordal bores in each MG90S spool by hand with a 0.8 mm hand micro-drill / pin vise if any stringing printed tight. Match each joint to its YZ-mirrored spool so all 30 tendons enter forward tangentially (zero backward hairpins) and every crimper bay clears the `P+`/`P-` wrist ropes, all 30 overhead liners, and all 15 widened `43 × 28 mm` shell windows by `>= 0.30 mm` across the full `±9°` spline step: fit `servo_spool_cw` (7×) on **J01, J04, J05, J08, J09, J12, J13** and `servo_spool_ccw` (8×) on **J02, J03, J06, J07, J10, J11, J14, J15**. Trim each single-arm horn to 4.5 mm from its centre, fit it in the spool's horn pocket (mark the horn-arm side on the spool rim with a paint pen before hiding the horn), and seat each spool on its centred (1500 µs) MG90S spline (looking straight onto the face, wrist at 12 o'clock):
   - **+Y (dorsal) face** (radial +X at 9 o'clock): clock `servo_spool_cw` (J01, J05, J09, J13) with its horn arm at **9 o'clock** (+X; open-side bay exits at **1:30** G0 inner / **4:30** G1 outer), and clock `servo_spool_ccw` (J02, J06, J10, J14) rotated 180° with its horn arm at **3 o'clock** (-X; exits at **4:30** G0 inner / **1:30** G1 outer, facing outward ulnar -X clear of `liner_thumb_cmc_rot a` and `P+`).
   - **-Y (palmar) face** (radial +X at 3 o'clock): clock both `servo_spool_cw` (J04, J08, J12; exits at **7:30** G0 inner / **10:30** G1 outer) and `servo_spool_ccw` (J03, J07, J11, J15; exits at **4:30** G0 inner / **1:30** G1 outer, opposite `P-`) with their horn arms at **3 o'clock** (+X).
   This absorbs the 20/21-tooth spline step (±9°) inside every joint's single-layer pass window (`[-11.5°, +28.0°]`). Fix each spool with the longer ISO 4762 M2 socket-head horn screw from the BOM screw kit per section 1 step 10 (head `k = 2.0 mm` counterbored to `z = 5.40–7.40 mm`, inside the `z = 7.60 mm` cap and clear of the jaws). After winding one extra turn (section 9), verify at mid-range that one groove carries ~1.22 turns and the other ~1.72 turns (staying within 1.03–1.91 turns across the full stroke and 0.97–1.97 turns with ±20° trim — never dropping below ~1 turn or exceeding two single-layer passes); if any spool is off, lift it off the centred spline and re-index to the spline tooth nearest the clock mark.
5. Wrist servos (decisions L2, M22): drop J16 through the large cutout that lies across the spine, from the +Y face, with its shaft on the +X side. Put J17 in from the +Y face too, shaft first, through the long cutout below it: it lies along the forearm with its shaft at the hub end, and its gear tower comes through to the -Y face. Fix each by its tabs with four M3 × 10 screws through the spine and four M3 nuts on the -Y face. Before fitting each wrist spool onto its servo, set a round horn in its pocket and drive four small screws from the servo bag up from the horn's underside into the four blind 1.8 mm PETG pilots (stopping safely below the tapered cap with 4.3–5.7 mm of PETG engagement): `wrist_pitch_spool` (26.5 mm across) goes on J16, on the +Y face, and `wrist_yaw_spool` (24.8 mm across, and the taller of the two) on J17, on the -Y face. Clock both wrist spools on their centred (1500 µs) splines looking straight onto each spool with the wrist at 12 o'clock: on `wrist_pitch_spool` (+Y dorsal face, radial +X at 9 o'clock), put the outer (`P+`) bay at **~12:35** (wrist end, opening toward **8:55** radial) and the diagonal (`P-`) bay at **~6:05** (hub end, opening toward **7:30**); on `wrist_yaw_spool` (-Y palmar face, radial +X at 3 o'clock), put the outer (`Y-`) bay at **~12:20** (wrist end, opening toward **8:50** ulnar) and the diagonal (`Y+`) bay at **~3:10** (radial edge, opening toward **4:25**). The MG996R 25-tooth spline plus four round-horn positions hits any azimuth within ±1.8° (well inside both pass windows). Fit each spool with the longer M3 horn screw from the BOM screw kit per section 1 step 10, and re-index on the spline if post-wind turns fall outside 1.1–1.9 passes across the stroke.
6. Sheaves (decisions M22). The wrist ropes turn on four sheaves, each on a 3 mm dowel pressed through two cheeks, like a finger joint.
   - Press two MF63ZZ into each `wrist_sheave_double`, one from each side, flanges out, and one into each `wrist_sheave_single`.
   - Set a double sheave between the cheeks of each crossover fork and press a 3 mm dowel, cut to 10.8 mm, through the cheeks and the bearings. Set a single sheave in each yaw bracket, its bearing's flange towards the pedestal (the block whose foot sits on the spine) and its plain face towards the outer cheek's 0.65 mm spacer boss, and press a 10.1 mm dowel through the outer cheek until it bottoms in the pedestal cheek's blind bore (flush with the outer cheek's face, keeping full 2.5 mm engagement). Each sheave must spin freely.
   - Press two M3 inserts into the foot of each yaw bracket and screw each bracket to the -Y face first, with two M3 × 8 screws from the +Y face: `wrist_yaw_bracket_radial` near the +X edge, `wrist_yaw_bracket_ulnar` near the -X edge, each with its wall, the bar over the sheave's rim, towards the wrist. Fitting the yaw brackets before the crossover forks keeps both radial bracket screws clear for a hex key.
   - Bolt the two crossover forks to the spine back to back, `wrist_fork_palmar` on the -Y face and `wrist_fork_dorsal` on the +Y face, below the pitch servo on the +X side, with two M3 × 12 screws from the +Y face and two M3 nuts. The round slot through both feet lines up with the slot in the spine.
7. Fit the 30 liners of the finger and thumb tendons into the forearm now, while it is open (decisions M21). Both ends of a liner's run in the forearm are inside the shells, so this cannot be done later. Each liner is a 1 × 2 mm PTFE tube that ends in a seat in the row comb above its spool, the 3.2 mm wall across the spine just towards the wrist from each row of spools. A comb has four seats: the two on the middle tower are the inner seats of its two spools, and the one on each outer tower is that spool's outer seat.
   - Cut each liner to the length the build guide's table gives for its joint and seat, which includes the run to the hand and 10 mm of slack.
   - Push one end into its seat until it meets the shoulder, 3 mm in, and fix it with a drop of CA glue.
   - Lay an outer liner outside the spools of the rows nearer the wrist, over the servo bodies that come through from the other face. Lay an inner liner along the middle of the spine: the one for the -X spool through the gates in the combs nearer the wrist, the one for the +X spool over those combs and over the spools.
   - Bring every liner up through the attic, the clear length between the first row and the wrist, and through the throat, the frame on the spine's wrist end. Each liner has its own place in the throat, which the build guide's table gives: the two rows nearest the spine hold inner and outer liners mixed, and the third row only inner ones. No bend may be tighter than 10.5 mm in radius: a liner must not be pulled round a corner.
   - Label the free end of each liner with its joint and seat.
8. Lead the four wrist ropes down the forearm now, while it is open (decisions M22): the yaw sheaves are under the shell once it is closed. Each rope is already anchored at the hand (section 9), so bring the wrist, with the hand on it, to the forearm's wrist end. Push each rope down through its liner in the wrist base, a 2 × 3 mm guide glued in its hole that ends 15 mm below the flange, and then:
   - **Dorsal pitch rope:** straight down the +Y face, over the spools, to the +X side of the pitch spool, in the groove further from the servo.
   - **Palmar pitch rope:** down the -Y face, under the pitch servo's body, round the sheave in the palmar fork, through the slot in the spine, round the sheave in the dorsal fork, and up to the +X side of the pitch spool from below, in the groove nearer the servo.
   - **Yaw ropes:** each down the -Y face, in the strip between the servo bodies and the shell, past the recut corner of the spine, round the sheave in its bracket, and to the outer side of the yaw spool. The +X rope takes the groove nearer the servo, the -X rope the other.
   - Leave 100 mm spare at each spool. Do not crimp the spool ends yet.
9. Fit an M3 insert in each of the two bosses at the wrist end of each shell: four in all, in the two wrist-end lengths. The other end of the shells has no inserts: it is held by the roll hub's posts (section 10). Each shell is two lengths that meet in a half lap, the wrist-end length's lip outside the hub-end length's. Close the four lengths over the spine, the liners and the wrist ropes, fit the eight M3 × 12 bolts through the ears, two rows on each length, and tighten them into the nuts in the palmar lengths' nut traps.
10. Slide the wrist base down to the shells, taking up the wrist ropes' slack at the spools, lead the liners' free ends through its bore, and bolt it to the distal end of the shells with four M3 × 8 screws. The throat stands inside the bore.

Each shell has a window over every row of spools. The dorsal shell has one more over the pitch spool and the palmar shell one over the yaw spool (decisions M17, M22). The tendons are wound and their crimps closed through these windows, so the shells stay closed from here on.

## 9. Tendons

There are 34 tendons: six per finger (abduction, MCP flex and PIP flex, each a pair), six for the thumb (J13 drum, J14 and J15) and four for the wrist (J16 and J17). Each pair comes from one spool, with the two halves wound in opposite directions (decisions M4).

1. Cut each tendon from the 0.5 mm 7 × 7 wire to the length the build guide's table gives for it: its run in the CAD from its anchor to its spool, two turns on the spool, and with 150 mm to spare. The four wrist tendons are cut from the 0.8 mm rope (below).
2. Thread a Beadalon #1 crimp tube (0.8 mm hole) onto one end, squeeze it flat with slim-tip smooth-jaw precision pliers (Knipex 34 22 130, 0.8 × 1.6 mm tip; or Knipex 35 22 115, 1.0 × 1.5 mm tip) about 3 mm from the end, and seat it in the joint's ferrule seat.
3. Route the wire back through its channel and across the palm to its liner. Every finger and thumb tendon runs in one 1 × 2 mm PTFE liner from the hand to its spool, and each liner has a seat at both ends (decisions M16, M21). The forearm ends are already seated (section 8, step 7). Lead the liners' free ends from the throat up through the gimbal's ring and the wrist tunnel into the palm:
   - **Finger liners** end in the palm's liner comb (section 5).
   - **Thumb liners for J14 and J15** go beside the palm's comb, down through the thenar port, loop once beside the turret so the rotor can turn 90°, and end in the seats where the four bores leave the thumb rotor.
   - **Thumb liners for J13** end in the two seats in the boss on the palm's floor, beside the comb. The one nearer the comb stands almost upright and the other leans towards the comb. Each comes up the wrist tunnel with the finger liners and makes one quarter turn into its seat, no tighter than 10.5 mm in radius (a 21 mm circle). They do not use the thenar port.
   - Trim each liner at this end so that it reaches its seat with the wrist straight, plus 10 mm. Push the end into its seat until it meets the shoulder, 3 mm in, and fix it with a drop of CA glue. Move the wrist through its whole range: no liner may pull tight or catch on the ring.
4. Anchor and wind the J13 pair on the thumb pinion's drum (`thumb_pinion`), under the palm: because `thumb_rotor`'s 24-tooth gear overhangs `thumb_pinion`'s drum flange by 3.4 mm (stopping the pinion alone after 1.0 mm), lift `thumb_rotor` with the thumb off its plate bearings first (or lift both gears off together), then lift `thumb_pinion` clear. Thread each bare 0.5 mm wire from its drum groove along the pre-reamed angled 0.8 mm chordal bore (section 6) out the open-bottom crimp pocket on the pinion's underside, squeeze a Beadalon #1 crimp tube flat onto the end in open air (about 3 mm from the end, trim flush), and pull it home against the pocket's vertical bearing wall. Seat `thumb_pinion`'s dowel back into its plate bearings clocked with its two chordal bore entries facing palmar/radial (`-Y/+X`, away from the palm floor) and its two open-bottom crimp pockets facing dorsal/ulnar (`+Y/-X`, toward the palm floor), then lower `thumb_rotor` with the thumb back into mesh at mid-range (`J13 = 45°`, centered at `+37.8°` from CAD zero / teeth +1–2 with `±87.8°` margin across the `±11.25°` half-tooth step so both grooves stay strictly inside `0.917–2.00` turns — ~1.4 turns at mid-range, `1.14–1.69` turns even with `±20°` trim). Wind each tendon one full extra turn round its groove (about 1.4 turns total at mid-range, at most two side-by-side passes in the 1.2 mm groove) before feeding its free end up through its palm-floor seat into its liner: the rope from the groove nearer the wrist runs round the drum's ulnar side into the upright seat, and the rope from the other groove runs over the drum's dorsal side into the leaning seat. Each must run straight from the palm to the drum.
5. Push the wire down its liner until it comes out of the liner's seat in the row comb, beside its spool. The wire from an inner seat goes in the spool's groove nearer the servo and round the side of the spool that faces the middle of the forearm. The wire from an outer seat goes in the other groove and round the spool's outer side. Which tendon of a pair has the inner seat is fixed, and each joint's direction counts on it (decisions E9): an abduction pair's `+` tendon, the one anchored on the knuckle block's thumb side; a flex pair's extensor, the one in the dorsal channel, for the thumb's J14 and J15 too; and J13's `a`, the rope in the drum's groove nearer the wrist. The other tendon of the pair has the outer seat. Each must run straight from the comb to the spool. Through the shell's window, wind it two turns (one full extra turn past the anchor — at most two side-by-side passes in the 1.2 mm groove, never a third pass) round its spool groove, push its end up through the angled 0.8 mm forward-tangent chordal bore out its bore-normal bearing wall into the outward-relieved open-side crimper bay (`z = 6.07 mm` blade bay across `r = 2.20–6.75 mm`, counterbored ISO 4762 M2 head `z = 5.40–7.40 mm` inside the `z = 7.60 mm` stepped C-cap, `z = 5.25 mm` crimp floor; sized for Knipex 34 22 130 or 35 22 115 slim-tip jaws after passing the section 1 step 11 jaw-fit, steel-fixture 82 N wire-slip, and bare-PETG 27.4 N bearing checks), and thread its second #1 crimp tube onto the wire. Leave the second crimp loose until calibration.
6. Fit one backlash spring (Century Spring 5406: 3.18 mm across, 12.7 mm long) in series with each finger's MCP extensor tendon, in the palm cavity, on the straight run between the liner comb and the knuckle block, before closing the spool crimp in calibration. Cut the tendon there, pass each cut end through one of the spring's end loops and back, and close each rope loop with a #2 crimp tube, which takes two passes of the 0.5 mm rope. Leave enough slack at the spool end so the spring sits mid-span in the palm cavity with ~1–2 mm of preload once pulled taut in calibration. The spring stretches about 5 mm under a firm pull by hand. It takes up backlash; it does not hold the finger, and it must never be stretched more than 10.67 mm (decisions M19).

The wrist tendons differ (decisions L2, L4, M13):

- **Rope, crimps, backing washers and liners:** the wrist servos pull 86 N (pitch) and 98 N (yaw) at stall, three times a finger tendon, so the wrist tendons are 0.8 mm rope in 2 × 3 mm liners with #2 crimp tubes, each seated on two stacked No. 0 Type 316 stainless flat backing washers (McMaster-Carr `90107A001`, 1.6 × 4.0 × 0.5 mm each / 1.0 mm pair, >= 0.92 mm min; decisions L4; spreading 295 N to <= 28.4 MPa on PETG). Cut each rope to the length the build guide gives in its yaw and pitch steps: its run in the CAD from its crimp at the hand to its spool, up to two turns on the spool (one full extra turn past the chordal bore entry in the 1.85 mm groove — about 1.4–1.6 turns at centre, never more than two side-by-side passes), and the 100 mm left spare there (section 8, step 8). Squeeze each #2 tube flat (~2.3 × 1.5 mm, <= 2.2 mm long) flush against its stacked stainless backing washer pair in the ear counterbore, on the ring lug's flat face, or inside the spool's perpendicular washer pocket.
- **Pull test first (spool AND hand-end anchor, 60 s creep hold):** no seller rates what a jewellery crimp tube holds, and printed PETG under high bearing load must be verified on your own print. Before you fit the wrist tendons, crimp a #2 tube flat on an offcut of the 0.8 mm rope with a stacked pair of two No. 0 Type 316 stainless backing washers (McMaster 90107A001, 1.0 mm pair) under it, thread it through a wrist spool's chordal bore into its perpendicular washer pocket (`wrist_yaw_spool`), and hang 30 kg (295 N, three times the yaw stall tension) from the rope for **60 s**. Repeat the same 30 kg (295 N), **60 s** pull test through one ear counterbore of `wrist_hand_mount` with a stacked pair of backing washers seated on the counterbore floor (this checks the 2.1 mm hand-end PETG floor, which carries full unwrapped yaw stall tension with no capstan friction). Inspect both parts after unloading: the crimp must not slip, the PETG must show zero cracking or permanent indentation, and both backing washers must sit flat with zero tilt or creep. If the #2 crimp slips, switch to 0.8 mm copper/stainless oval swage sleeves; if PETG creeps or cracks, reprint at 100% infill / higher nozzle temperature or move to a larger stainless backing plate before powering the wrist (decisions L4).
- **Pitch (J16):** thread two stacked No. 0 Type 316 stainless backing washers (1.6 × 4.0 × 0.5 mm each / 1.0 mm pair) and a #2 crimp tube onto one end of each pitch rope, squeeze the tube flat against the washers, and push the free end through the 1.5 mm bore in its sector's anchor lug from the flat tangent-normal end face so the washer pair seats squarely against the lug face. Lay the wire in the sector's groove, and take it down through the ring's slot into its liner hole in the wrist base, under (7, ±20.9) mm. The hole leans the way the rope runs down the forearm (decisions M22).
- **Yaw (J17):** drop a stacked pair of two No. 0 Type 316 stainless backing washers (1.0 mm nominal pair, up to 1.15 mm accepted) into each Ø4.2 × 3.9 mm ear counterbore on top of `wrist_hand_mount`, thread the yaw rope down through the washers and ear bore, and crimp a #2 tube flat on top of the washers so the crimp and trimmed 0.5 mm stub sit completely flush inside the counterbore (2.9 mm nominal / 2.75 mm worst-case headroom). Check across both ear counterbores with a straightedge before bolting `wrist_hand_mount` to the palm (solid `palm` and `thumb_base` permanently cover both ears — removing `palm_cover` does not expose them). Take the wire down through the eyelet lug on the pitch cheek below it. Its liner comes up through the base hole under (±34, 0) mm, leaning the way the rope does, and ends inside the lug.
- **Down the forearm:** each of the four liners is a short guide glued into its hole in the wrist base, ending 15 mm below the base's flange; a yaw liner's tail lies in the recut corner of the spine. A pitch liner starts flush with the top of the flange and a yaw liner inside its eyelet lug, on the pitch axis; the build guide gives both lengths. From there each rope runs bare, round its sheaves, to its spool: it is led there while the forearm is open (section 8, step 8). With the shells closed, wind each pitch rope one full extra turn round its 1.85 mm groove (up to two side-by-side passes across the stroke, never a third pass) through the dorsal shell's last window, push its straight end along the groove's angled 1.5 mm chordal bore until it emerges into the widened open-top crimp bay on the spool's stepped top cap, drop a stacked pair of two No. 0 Type 316 stainless backing washers (1.0 mm pair) into the bay's perpendicular 4.2 mm washer pocket over the wire, and thread a #2 crimp tube onto it (open to Knipex 34 22 130 slim-tip smooth-jaw pliers straight down from above — tapered inner bay walls 2.25→2.75 / 2.20→2.70 mm on pitch and 2.50→2.90 / 2.50→2.85 mm on yaw clear both 2.00 and 2.20 mm #2 tubes without kinking the 0.8 mm wire; wrist spools require Knipex 34 22 130, not 35 22 115); do the same for each yaw rope through the palmar shell's window, winding one full extra turn round its 1.85 mm groove, threading through its chordal bore, dropping its stacked stainless backing washer pair into the perpendicular pocket, and threading a #2 crimp tube onto it. Leave those crimps loose until calibration.

The final crimps are made with the servos powered, each holding its centre, in `docs/calibration.md` section 3.

## 10. Roll base and electronics

Everything on the roll joint is fastened from above or from outside (decisions M17), in this order:

1. Fit the four M3 inserts on the MG996R tab posts, one under each of the servo's four tab holes. Stand the MG996R between the posts with its shaft on the roll axis and fix it with four M3 × 6 screws.
2. Lay the floor ring on its three ledges, over the servo's tab screws.
3. Feed the forearm supply pair in through the base's cable hole, under the floor ring and up beside the servo, with at least 45 mm of slack inside the base (`docs/wiring.md` section 3.4). Wind the ribbon clock spring onto the ring, its lower lead out through the slot in the wall and its upper lead left free (`docs/wiring.md` sections 3.2 and 3.4).
4. Mark the base's four floor holes on a 12 mm bench board, drill them to clear an M4 screw, and bolt the base down with four M4 × 20 screws and nuts through its floor. This needs a hex key for the M4 screws and a spanner for their nuts. Stick the Pico, both PCA9685 boards and the two lever connectors onto the board beside the base with foam tape and move the bench wiring of section 1 there. Put the supply pair into the lever connectors and the band's lower lead onto the boards (`docs/wiring.md` section 3.3). Do the meter checks there again before the first power-up. Keep the base upright, floor down on a level bench: the roll hub has no bearing of its own, so the forearm's weight and any knock on the hand go into the roll servo's shaft (review 2026-12-01, H1M-5).
5. Before fitting the roll hub onto the servo spline, set the round horn in the hub's pocket and drive four small screws from the servo bag up from the horn's underside into the four 1.8 mm PETG pilots. Fit four M3 inserts into the hub's posts from outside. With the servo centred, feed the band's upper lead up through the hub's slot and the supply pair through its two power holes, fit the hub on the servo spline and fit the longer M3 kit horn centre screw (per section 1 step 10) from above.
6. The junction board is on hold: `docs/wiring.md` section 3.4 says not to build it as drawn until the owner has chosen a change (Neon re-check 2026-12-02, hand1-hardware-1 F2). Once it is built to that change, reach into the forearm's open lower end: solder the band's upper lead and the supply pair to the junction board, plug the 17 servo leads onto it, and press it onto the spine (`docs/wiring.md` section 3.4). Lower the forearm over the hub's four posts and fix it with four M3 × 6 screws, one through each shell wall into a post.

## 11. What is still open

The CAD now has the coupler links, the fingertip pads, the magnet pockets, the liner seats and every rope's route to its spool, the four wrist ropes included (decisions M22). These points are still open:

- **The wrist bay's small gaps.** On nominal servo sizes (decisions M22) the ulnar yaw sheave's rim at full outward axial play is 0.32 mm from the shell, the radial yaw sheave at full inward play is 0.34 mm from the palmar fork, each yaw sheave has a 0.35 mm axial gap to its outer cheek's spacer boss, a yaw bracket 0.37 mm under the pitch servo's body, and the yaw servo 0.35 mm from a fork's foot and 0.39 mm from the dorsal shell. Each meets the 0.3 mm rule by 0.09 mm or less, and clone servos vary by about ±0.3 mm. Measure your MG996R first (section 1), and fit both wrist servos, the forks and the brackets dry before you thread a rope.
- **The wrist sheaves.** They are printed PETG, 12.8 mm at the root, 16 times the rope, where Sava's page calls rope life relatively low. The 5 % lost at each is a crane guide's figure, and the bearings' load factors (1.18 to 2.00) rest on NSK's rating for a bearing bought without one. The dorsal pitch rope leaves its sector 3.7° out of the groove's plane, inside the 5° allowed, and bears on the groove's wall over its first 6 mm. Check each sheave for wear after the first hour.
- **Threading the wrist ropes.** They are led round the sheaves with the forearm open and the hand hanging on them (section 8, step 8): an order that follows from the CAD and has not been tried.
- **The liner's bend radius.** Every bend drawn for a liner is 10.5 mm in radius or more, which is what the rope needs (decisions M20). No maker's figure was read for how tightly a 1 × 2 mm PTFE tube bends. Bend an offcut round a 21 mm former first: if it kinks, stop.
- **The liner as a strut.** A liner held at both ends carries its rope's pull in compression, and that is not in the load model. At an MG90S's stall, 27.4 N, a 1 × 2 mm liner's wall is pressed with 11.6 MPa. The wrist ropes pull three times as hard and run on sheaves, not in liners, for that reason. No maker's figure for the tube's stiffness or strength was read, so how far a liner shortens under load, and how much joint angle that costs, has to be measured on the built hand.
- **Liners inside the palm.** A finger liner's run from the palm's comb to the wrist tunnel's mouth is not modelled. The comb's corner seats are 9.3 mm from the tunnel's axis and the tunnel is 8 mm in radius, 8 mm away, so those liners bend more tightly there than 10.5 mm. The J14 and J15 liners' loop beside the turret is not modelled either. Check that every rope slides freely in its liner before you wind it.
- **Joint sensors.** The magnet pockets are in the CAD (two per finger and two in the thumb), but no sensor board or mount is designed, and the abduction joints and the coupled last joints have no pocket. The firmware estimates joint angles open loop until then.
- **Backlash springs under load.** The spring is in series with the MCP extensor, so that tendon cannot pull harder than the spring's 8.0 N limit without overstretching it. Extension against a load has not been tried on hardware.
- **The pinky's coupler.** Its slot leaves 0.73 mm of dorsal skin and its link's smallest moment arm is 0.73 mm with the finger straight. Print the pinky first and check that the link moves the tip both ways.
- **Hardware checks before power** (section 1 and the build guide): which way each servo model turns for a longer pulse, the 295 N wrist #2 pull test, the steel-fixture 82 N (8.4 kg) finger #1 wire-slip proof test and bare-PETG 27.4 N (2.8 kg) bearing checks (`servo_spool_cw` + side-printed `index_intermediate` / `index_proximal` / knuckle seat), the Knipex 34 22 130 / 35 22 115 jaw-fit check in a spare printed `servo_spool_cw`, the #2 crimp tube's width, the rope's strand count, the MG996R's fit and tab holes, both horn fits, that each wrist sheave spins, and the supply's input switch, trim and fuse.
- **Prices and data not read on a page.** The TPU's shore hardness and price, the springs', the M4 screws' and the CA glue's prices, and the screw kit's list of lengths are marked as estimates or unread in `bom/bom.csv`.


## 12. Service

None of this has been tried on a built hand (review 2026-12-01, H1M-11). Switch servo power off at the inline switch first.

**Replacing a finger or thumb servo.** The window over a row is too narrow to pass a servo or reach its outer tab screw, so the shell length over it comes off.

1. Take off that length: its ear bolts, and its two M3 × 8 screws into the wrist base (a wrist-end length) or its two M3 × 6 screws into the hub's posts (a hub-end length). The wrist-end length laps over the hub-end one, so it comes off first.
2. Tape the spool's two ropes to the spool, so their turns stay in the grooves, take out the horn screw and lift the spool off with the ropes still wound.
3. Undo the servo's two tab screws, unplug its lead at the junction board and draw the servo out towards its own face, past the outer liners of the rows behind it, which lie just over its spool.
4. Bench-test the new servo and leave it at its centre (section 1), fix it as in section 8, step 3, put the spool back with its witness mark lined up, and refit the shell.
5. The Pico still holds the old servo's trim for that joint, up to ±20 servo degrees. In the helper of `docs/calibration.md` section 1, with the outputs off, zero it before anything moves: `hc.set_trim("index_mcp_flex", 0.0)` with that joint's name, then `hc.save_trims()`. Then trim that joint alone as in `docs/calibration.md` section 4 (review 2026-12-02, M17).

**Replacing a snapped finger or thumb rope.** Take the palm cover off (four M2 screws), thread a new rope from its anchor seat down its channel, across the palm and down its liner as in section 9, then wind it and crimp it through the shell window as in `docs/calibration.md` section 3. An MCP extensor also needs its backlash spring refitted (section 9, step 6). No shell comes off.

**Re-tensioning a pair.** There is no adjuster: with the joint held at mid-range as in `docs/calibration.md` section 3, close a new crimp nearer the hand with the pair taut, then cut the old one off.
