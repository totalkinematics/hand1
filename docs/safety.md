# hand1 safety guide

hand1 runs from a mains power supply and moves 18 geared servos that draw up to 21.9 A when every one of them is stalled. Read this guide before the first power-up, and go through the checklist in section 6 before every session.

## 1. Mains and the power supply

- The Mean Well LRS-200-5 has exposed screw terminals for mains voltage. Wire its L, N and earth terminals with the power cord unplugged, fit the terminal cover, and connect the earth terminal to the cord's earth conductor.
- Set the 115/230 V input switch on the supply to your mains voltage before you plug it in for the first time: 115 for 90–132 V AC, 230 for 180–264 V AC. The wrong setting can destroy the supply.
- Never adjust the +V ADJ. trimmer or touch the terminals with the cord plugged in. Set the output to 5.5 V once (`docs/wiring.md`, check 2), then leave it.
- Lay the supply flat on the bench, not on the arm, 30 mm from the roll base on the cable-hole side, with its vents clear. It is 215 × 115 × 30 mm and weighs 0.66 kg.
- The LRS-200-5 cuts its output on overload, between 110% and 140% of its 200 W rating, and on short circuit, and comes back by itself. At 5.5 V that is 40–51 A: it protects the supply, not the wiring.
- A 25 A blade fuse in the +V lead, within 100 mm of the supply's terminal, protects the wiring (`docs/wiring.md` section 3). It carries the 21.9 A of every servo stalled at once and blows only on a sustained overload, slowly: between 25 and about 34 A it may hold for minutes or not open at all. A dead short trips the supply first, which retries: if it clicks off and on, switch off and find the fault, and if it still clicks with the inline switch off, the short is before the switch: unplug the mains cord. It does not protect a servo lead: a shorted servo or a pinched lead in the forearm draws through its own thin lead until that lead burns open. Never fit a larger fuse and never bridge the holder. Use 16 AWG for every servo power run as the BOM specifies.
- An inline switch after the XT60 cuts all servo power (`docs/wiring.md` section 3). Keep it within reach whenever the outputs are on.

## 2. Servo power and stalls

- A stalled MG90S draws about 1 A, assumed until measured, and a stalled MG996R 2.3 A. A full grasp held against an object draws 8.5–10 A (spec section 4.3), and about 1.3 A more with the wrist holding a load (`docs/wiring.md` section 3.1). Hold a grasp for a few seconds at a time, not minutes, and stop if a servo case feels hot.
- The supply now covers all 18 servos stalled at once (21.9 A), so it does not cut out when the hand jams. A jammed hand keeps pulling at full current until you stop it (section 4).
- The 5.5 V servo rail must never reach the Pico's 3.3 V logic. `docs/wiring.md` checks 5 and 6 confirm this, before the first Enable: a resistance reading with everything off, then a voltage reading with power on. Never read resistance on a powered circuit.
- Switch servo power off before you unplug the Pico's USB cable, and plug USB in before you switch servo power on. With USB out and the bus on, the rail sense divider pushes current into GP26 past the RP2040's rating (`docs/wiring.md` section 2). A host that sleeps or reboots, or a cable knocked out, does the same: never leave servo power on unattended, and switch it off if the app loses the hand (Neon re-check 2026-12-02, hand1-hardware-1 F6).
- Switch servo power off and disconnect the XT60 before working on the wiring, the servos or the tendons.

## 3. Moving parts

- Keep your own hands, hair and loose clothing clear of the joints, the thumb gear stage, the wrist gimbal and the roll hub while the outputs are on. The thumb gears, the wrist and the forearm roll can trap a finger. The wrist is driven by two MG996R: its tendons pull with up to 86 N and 98 N at stall, about three times a finger tendon (decisions L2).
- Bolt the roll base to the bench (`docs/assembly.md` section 10). The forearm roll swings the whole arm through ±90°.
- Keep the work area clear of objects the hand could knock over within its reach, which is about 230 mm from the wrist gimbal.
- **Multi-joint self-collision limits (audit 2026-12-07, `HAND1-CAD-BOM-GUIDE-7`, `OPUS-R1-1`, `NEON-6`):** the firmware enforces each joint's limits independently, and neither firmware nor `app/teleop.py` currently enforces pairwise clearance between moving links. Every built-in app preset clears on the real meshes, but independent sliders or teleop can drive rigid parts into each other across four coupled zones (verified on the committed STLs in `tests/test_clash.py`): **(1) full pinky curl into palm** (`pinky_mcp_flex = 90°` touches the palm above `98.3°` PIP (`98.38°` onset; clear `<= 98°` PIP, or `<= 88°` MCP at `100°` PIP)); **(2) adjacent fingers** — converging abduction collides at knuckles/phalanges past `15°` convergence (`b_abd − a_abd`) for index/middle and middle/ring (`15.67°` onset; symmetric `±7°` clear) and `20°` for ring/pinky (`20.67°` onset; symmetric `±10°` clear), while deeply curled fingers (`mcp >= 85°`, `pip = 65°–80°`) can also cross distal tips under the resting fan even at `0°` abduction (and from `2°` diverging abduction at full `(90°, 100°)` curl); **(3) opposed thumb into palm and `knuckle_index`** across `thumb_cmc_rot = 10°–90°` (hits `palm` from `10°` and `knuckle_index` from `40°`; at `thumb_cmc_abd = 0°`, `thumb_mcp_flex <= 56°` clears across all rotation, and `thumb_cmc_abd >= 18°` clears full `80°` flex against palm and knuckle across all `thumb_cmc_rot`, whereas `16°` clears at `90°` only and still hits `palm` at `45°–60°`); and **(4) thumb ↔ finger opposition** (`thumb` vs `index`, and at low abduction + deep flexion `thumb` vs `middle`) — whenever the thumb and index enter their shared palmar workspace, rigid thumb phalanges can penetrate the index phalanges and `0.8 mm` coupler link by up to ~10 mm at **any `thumb_cmc_abd` up to the `60°` maximum** (no single scalar abduction floor prevents thumb ↔ index contact; e.g., `(90°, 16°, 80°)` clears alone yet hits `index_proximal` once `index_mcp_flex = 90°`). Do not assume arbitrary multi-joint poses are clear from independent limits alone: guard host/teleop commands with `cad.kinematics.self_collision_free(q)` (conservative zero-false-negative envelope) or an FCL mesh check.

## 4. Stopping the hand

| Way to stop | What happens | How fast |
|---|---|---|
| STOP button in the app, or `X` | OE goes high, every channel full off. If the app's `X` gets no reply, it sends nothing but `X` until one does, so the firmware's timeout turns the outputs off even if no `X` arrives | One command; 300 ms if the link is down |
| Close the app, or the host crashes, with the USB cable in | No commands arrive, so the firmware times out and turns every output off (decisions E3) | 300 ms |
| Unplug the USB cable | The Pico and both PCA9685 lose logic power, so the pulses stop; then switch servo power off | Immediate |
| Firmware hangs | The hardware watchdog resets the Pico. The outputs come back off and stay off until an `E` | 1 s |
| Inline switch off, or the XT60 unplugged | All servo power removed. The firmware sees the rail go and turns the outputs off, reason `rail`, so nothing restarts when the power returns (decisions E11) | Immediate; outputs off within 30 ms |
| A PCA9685 loses its logic supply for a moment, or stops answering | The firmware reads both boards back every control period and turns every output off, reason `board`, so one board never drives on while the other's servos are limp (decisions E11) | Within 10 ms |

With the outputs off, a servo that goes limp without pulses lets go. A finger or the wrist may settle under gravity. That is intended, because it releases a stalled grasp. A servo that holds its position without pulses keeps pulling: `docs/assembly.md` section 1 checks each model on the bench, and the inline switch releases one that holds (decisions E10).

After any stop, the hand stays off until you press Enable or send `E`. It never re-enables itself, and `E` is refused while the servo supply is off or a board does not answer (decisions E11).

Enable sends every servo straight to the last pose sent, the app's sliders, at full servo speed, because the firmware cannot know where a limp joint is (decisions E11). Keep your hands clear of the fingers, the thumb, the wrist and the roll joint when you press it. On every stop, the STOP button or one the hand reports, the app puts its sliders back at the open pose, so its next Enable opens the hand instead of driving it back into the grasp it was stopped in. A host that sends `E` itself gets the last pose it sent; after any stop the firmware refuses `E` until that host has sent a new pose (`P`), so `E` alone never drives the hand back into the pose it was stopped in (decisions E11). Send the open pose.

## 5. What the firmware enforces

| Rule | Decision | Checked by |
|---|---|---|
| Outputs off at power-up (the 1 kΩ pull-up holds OE high) and on Enable until every channel is written; a board fault stops the hand | E1, E11 | `docs/wiring.md` checks 3–4 and 10, `tests/firmware_host_test.cpp` |
| Every goal clamped to the joint's limits, and the limits match `cad/parameters.py` | E4 | `tests/test_firmware.py` |
| 300 ms command timeout turns every output off | E3 | `tests/firmware_host_test.cpp`, `tests/test_app.py` |
| Joint motion limited to 360°/s | E5 | `tests/firmware_host_test.cpp` |
| Calibration trims limited to ±20° | `docs/calibration.md` | `tests/firmware_host_test.cpp` |
| Plain decimal angles only: no hex, `nan` or `inf` | A1 | `tests/test_app.py` replay |

These checks run on the firmware's logic, compiled for the host computer. They have not been run on a built hand yet. Do the meter checks in `docs/wiring.md` on your own hardware before trusting them.

## 6. Before every session

1. The roll base is bolted down, and the work area is clear.
2. The supply's terminal cover is on, its input switch matches your mains, the 25 A fuse is fitted, and the cord is undamaged.
3. No loose tendon ends, screws or wire offcuts are in the forearm or the roll base.
4. Start the app first, then switch servo power on. Press Enable only after the app shows the hand's status.
5. Try a slow move (one slider) before running a gesture.

## 7. Building safely

- **Soldering iron and heat-set inserts:** the tip runs at about 230 °C. Use a stand, and work with ventilation for the solder fumes.
- **Cutting wire rope and dowels:** wear eye protection. Cut steel wire throws short ends, and a cut-off disc throws sparks and fragments.
- **CA glue:** wear gloves and work with ventilation. Keep it off the joint bores.
- **Crimping:** use crimping pliers, not a hammer, and keep your fingers out of the jaws.
