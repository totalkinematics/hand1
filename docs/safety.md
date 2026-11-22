# hand1 safety guide

hand1 runs from a mains power supply and moves 18 geared servos with up to 16.3 A of peak current. Read this guide before the first power-up, and go through the checklist in section 6 before every session.

## 1. Mains and the power supply

- The Mean Well LRS-100-5 has exposed screw terminals for 100–240 V AC. Wire its L, N and earth terminals with the power cord unplugged, fit the terminal cover, and connect the earth terminal to the cord's earth conductor.
- Never adjust the V.ADJ trimmer or touch the terminals with the cord plugged in. Set the output to 5.5 V once (`docs/wiring.md`, check 2), then leave it.
- Mount the supply on the bench, not on the arm, with its vents clear.
- The LRS-100-5 shuts its output down on overload (above about 105 % of its rating) and on short circuit. That protects the supply. It does not protect thin wiring, so use 16 AWG for every servo power run as the BOM specifies.

## 2. Servo power and stalls

- A stalled MG90S draws about 1 A and a stalled MG996R 1.4 A. A full grasp held against an object draws 8.5–10 A (spec section 4.3), and about 0.4 A more with the wrist holding a load (`docs/wiring.md` section 3.1). Hold a grasp for a few seconds at a time, not minutes, and stop if a servo case feels hot.
- The 5.5 V servo rail must never reach the Pico's 3.3 V logic. `docs/wiring.md` check 7 confirms this.
- Disconnect the XT60 before working on the wiring, the servos or the tendons.

## 3. Moving parts

- Keep your own hands, hair and loose clothing clear of the joints, the thumb gear stage, the wrist gimbal and the roll hub while the outputs are on. The thumb gears, the wrist and the forearm roll can trap a finger. The wrist is driven by two MG996R: its tendons pull with up to 86 N and 98 N at stall, about three times a finger tendon (decisions L2).
- Bolt the roll base to the bench (`docs/assembly.md` section 10). The forearm roll swings the whole arm through ±90°.
- Keep the work area clear of objects the hand could knock over within its reach, which is about 230 mm from the wrist gimbal.

## 4. Stopping the hand

| Way to stop | What happens | How fast |
|---|---|---|
| STOP button in the app, or `X` | OE goes high, every channel full off | One command |
| Close the app, unplug USB, or the host crashes | No commands arrive, so the firmware times out and turns every output off (decisions E3) | 300 ms |
| Firmware hangs | The hardware watchdog resets the Pico. The outputs come back off and stay off until an `E` | 1 s |
| Unplug the XT60, or switch off the supply | All servo power removed | Immediate |

With the outputs off, the servos go limp. A finger or the wrist may settle under gravity. That is intended, because it releases a stalled grasp.

After any stop, the hand stays off until you press Enable or send `E`. It never re-enables itself.

## 5. What the firmware enforces

| Rule | Decision | Checked by |
|---|---|---|
| Outputs off at power-up: the 1 kΩ pull-up holds OE high, and every channel is set full off | E1 | `docs/wiring.md` checks 3–4 (by meter), `tests/firmware_host_test.cpp` |
| Every goal clamped to the joint's limits, and the limits match `cad/parameters.py` | E4 | `tests/test_firmware.py` |
| 300 ms command timeout turns every output off | E3 | `tests/firmware_host_test.cpp`, `tests/test_app.py` |
| Joint motion limited to 360°/s | E5 | `tests/firmware_host_test.cpp` |
| Calibration trims limited to ±20° | `docs/calibration.md` | `tests/firmware_host_test.cpp` |
| Plain decimal angles only: no hex, `nan` or `inf` | A1 | `tests/test_app.py` replay |

These checks run on the firmware's logic, compiled for the host computer. They have not been run on a built hand yet. Do the meter checks in `docs/wiring.md` on your own hardware before trusting them.

## 6. Before every session

1. The roll base is bolted down, and the work area is clear.
2. The supply's terminal cover is on and the cord is undamaged.
3. No loose tendon ends, screws or wire offcuts are in the forearm or the roll base.
4. Start the app first, then connect the XT60. Press Enable only after the app shows the hand's status.
5. Try a slow move (one slider) before running a gesture.

## 7. Building safely

- **Soldering iron and heat-set inserts:** the tip runs at about 230 °C. Use a stand, and work with ventilation for the solder fumes.
- **Cutting wire rope and dowels:** wear eye protection. Cut steel wire throws short ends, and a cut-off disc throws sparks and fragments.
- **CA glue:** wear gloves and work with ventilation. Keep it off the joint bores.
- **Crimping:** use crimping pliers, not a hammer, and keep your fingers out of the jaws.
