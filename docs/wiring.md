# hand1 wiring guide

This guide covers the power, logic and servo wiring, the meter checks to do before the first power-up, and the serial command protocol. The pin map and the safety rules are fixed in `docs/decisions.md` (E1–E7). The firmware reads them from `firmware/config.h`, which is generated from `cad/parameters.py`.

Read `docs/safety.md` before you connect mains power.

## 1. Parts on the bench

| Part | Where it sits | Notes |
|---|---|---|
| Mean Well LRS-200-5 | Flat on the bench, 30 mm from the roll base on the cable-hole side | Output trimmed to 5.5 V, and the 115/230 V input switch set to your mains (decisions E6) |
| Inline blade fuse holder | In the supply's +V lead, within 100 mm of the terminal | 25 A blade fuse (decisions E6) |
| Raspberry Pi Pico | Rails in the roll base, at x = 29 mm | Powered from USB |
| PCA9685 board A, 0x40 | Rails in the roll base, at y = +13 mm | J01–J16 |
| PCA9685 board B, 0x41 | Rails in the roll base, at y = -13 mm | J17, J18 and 14 spare channels |
| Ribbon clock spring | Through the roll hub slot | 68 conductors, 1.25 turns (decisions E7) |

## 2. Pin map

### Pico to both PCA9685 boards

Both boards sit on the same I2C bus. Connect the logic header of board A to the Pico, then chain board B from board A's second logic header.

| Pico pin | Signal | PCA9685 pin | Notes |
|---|---|---|---|
| GP4 (pin 6) | I2C0 SDA | SDA | 400 kHz |
| GP5 (pin 7) | I2C0 SCL | SCL | |
| GP6 (pin 9) | OE, active low | OE (both boards) | 1 kΩ pull-up from OE to 3V3 (decisions E1) |
| 3V3 OUT (pin 36) | Logic supply | VCC | Logic only, never servo power |
| GND (pin 38) | Logic ground | GND | Joins the star ground through the boards |

Board B needs a different address. Bridge its **A0** solder jumper with a small blob of solder, which makes it 0x41. Leave board A's jumpers open (0x40).

Solder the 1 kΩ pull-up between the OE line and 3V3 once, near the Pico, not on each board.

### Servo rail sense (decisions E11)

| Pico pin | Signal | Connects to | Notes |
|---|---|---|---|
| GP26 (pin 31) | ADC0, servo rail sense | The middle of two 10 kΩ resistors | Top resistor from the servo bus +V, bottom one to GND: half the bus, 2.75 V at 5.5 V |

Solder the two resistors near the Pico. Fit them on the bench rig too: `E` is refused while GP26 reads the rail below 4.5 V.

### Servo channels

| Joint | Name | Board | Channel |
|---|---|---|---|
| J01–J03 | index abduction, MCP flex, PIP flex | A | 0–2 |
| J04–J06 | middle | A | 3–5 |
| J07–J09 | ring | A | 6–8 |
| J10–J12 | pinky | A | 9–11 |
| J13 | thumb opposition rotation (1:1.5 gear) | A | 12 |
| J14 | thumb CMC abduction | A | 13 |
| J15 | thumb MCP/IP flex | A | 14 |
| J16 | wrist pitch (MG996R) | A | 15 |
| J17 | wrist yaw (MG996R) | B | 0 |
| J18 | forearm roll (MG996R) | B | 1 |

Each servo plug fits the 3-pin header with the signal wire (orange or yellow) towards the board's PWM row, red in the middle and brown or black on the ground row. Label every servo lead with its joint code before it goes into the forearm.

## 3. Power wiring

| From | To | Wire | Notes |
|---|---|---|---|
| LRS-200-5 +V | Inline fuse holder with the 25 A blade fuse | The holder's 12 AWG lead | Within 100 mm of the terminal, so the fuse protects the whole run |
| Fuse holder | XT60 socket on the PSU lead | 16 AWG red | |
| LRS-200-5 -V | XT60 socket, and the star ground point | 16 AWG black | The -V terminal is the star point |
| XT60 plug on the base lead | Board A terminal block V+ and GND | 16 AWG | |
| Board A terminal block | Board B terminal block | 16 AWG | Short run, inside the base |
| Board A V+ and GND rows | Ribbon clock spring | Paralleled ribbon conductors | Servo power for the 17 forearm servos |

The LRS-200-5 has three +V and three -V screw terminals. Each set is one node inside the supply, so use one of each. Remove 5 mm of insulation from each 16 AWG end, tin it, and clamp it in the terminal block. Every ground in the system meets at one point, the PSU -V terminal: the servo bus ground, both PCA9685 grounds and, through the logic header, the Pico ground (spec section 4.3). Do not add a second ground path from the forearm back to the base.

### Ribbon clock spring (decisions E7)

Cut the 1 m, 40-conductor ribbon into two 50 cm lengths. Peel 6 conductors off one edge of each, which leaves two 34-conductor bands, and stack them into one 68-conductor band. Assign the conductors like this:

| Conductors | Use |
|---|---|
| 1–17 | Servo signals J01–J17, in joint order |
| 18–43 | 5.5 V servo supply, paralleled (26 conductors) |
| 44–68 | Servo ground, paralleled (25 conductors) |

At the 16.3 A peak stall (section 3.1), each supply conductor carries about 0.63 A, and only for under 500 ms. With all 17 forearm servos stalled, 17.8 A, it is about 0.68 A. Wind the band 1.25 turns at 34 mm radius in the roll base, with about 115 mm of lead at each end. At the forearm end, a small strip of perfboard joins the band to the servo leads.

### 3.1 Supply current (decisions E6, L2)

The supply must cover every servo stalled at once with at least 10% to spare (decisions E6). `tools/loads.py` computes the figures below from `cad/parameters.py`, and `tests/test_loads.py` fails if the supply no longer covers them.

| Servo at the 5.5 V bus | Stall | Running, no load | Idle | Source |
|---|---|---|---|---|
| MG90S (15, J01–J15) | about 1.0 A | not stated | not stated | spec section 2.1 |
| MG996R (3, J16–J18) | 1.4 A | 0.17 A | 0.01 A | TowerPro MG996R page, read 2026-11-21. The page gives no voltage for these currents |

| Case | Current | Against |
|---|---|---|
| Every servo stalled at once | 19.2 A: 15 MG90S at 1.0 A and 3 MG996R at 1.4 A | 36.4 A supply limit |
| Peak stall, under 500 ms | 16.3 A: the spec's 15.5 A plus 0.4 A for each wrist servo | 36.4 A supply limit |
| Continuous grasp, low end | 8.9 A: the spec's 8.5 A plus 0.2 A for each wrist servo held at half its stall current | 36.4 A supply limit |

The LRS-200-5 is rated 40 A at 5 V, which is 200 W. Trimmed to 5.5 V, the 200 W rating allows 36.4 A, which is 89% more than every servo stalled at once. The LRS-100-5 it replaces allowed 16.4 A, so all 18 servos stalled would have tripped it.

The supply's own overload protection acts between 110% and 140% of its rated power, which is 40–51 A at 5.5 V. That is more than the 16 AWG leads and the PCA9685 terminal blocks should carry, so a 25 A blade fuse sits in the +V lead. It holds the 19.2 A of every servo stalled at once and blows well before the supply would cut out. The ratings of the 16 AWG wire and of the terminal blocks have not been read from their makers.

Each MG996R plugs into a PCA9685 header like any other servo: 1.4 A is within a 0.1 inch header pin's rating.

## 4. Meter checks before the first power-up

Do these with the meter on DC volts and resistance, and with no servos connected.

| # | Setup | Measure | Expect | If not |
|---|---|---|---|---|
| 1 | Everything off, fuse fitted | Resistance, PSU +V to -V through the base lead | Above 1 kΩ | Find the short before going on |
| 2 | Input switch set to your mains, PSU on, nothing connected | PSU +V to -V | 5.50 V ± 0.05 V | Turn the +V ADJ. trimmer on the PSU |
| 3 | Pico on USB, **GP6 lead disconnected**, both boards on the logic header | OE line to GND | At least 2.6 V (about 2.75 V expected) | The boards' own pull-downs are winning. Check the 1 kΩ pull-up. Above 2.31 V the PCA9685 reads OE as high, so the outputs stay off |
| 4 | GP6 reconnected, firmware running, before any `E` | OE line to GND | Above 2.6 V | Firmware not running, or GP6 on the wrong pin |
| 5 | After `E` from the app | OE line to GND | Below 0.3 V | GP6 not driving the line |
| 6 | After `X`, or 300 ms of silence | OE line to GND | Above 2.6 V | Do not connect servos until this passes |
| 7 | PSU on, logic header connected | Pico 3V3 to PSU +V | No connection | The 5.5 V servo rail must never reach the 3.3 V logic |

Check 3 is the one decision E1 depends on. With 10 kΩ, the OE line only reaches about 1.1 V, the PCA9685 reads that as low, and the servos would be live at boot.

After all seven pass, connect one servo on J18 (board B channel 1) and run the app against the hand (`docs/calibration.md`) before connecting the rest.

## 5. Serial protocol (decisions E2)

USB CDC at 115200 baud. One command per line, ending in `\n` or `\r`. One reply line per command. A joint is `J01`–`J18`, `1`–`18` or its name from the table above (for example `index_mcp_flex`). Angles are plain decimal degrees in joint space.

| Command | Meaning | Reply |
|---|---|---|
| `E` | Enable outputs (OE low). Needed after boot, `X`, a timeout or a rail stop. From off, every servo goes at full speed to the last pose sent (E11) | `OK E`, or `ERR board A not answering` (or B), or `ERR no servo power: rail 4.40 V, needs 4.50 V` |
| `X` | Stop: OE high, every channel full off | `OK X` |
| `H` | Heartbeat | `OK H` |
| `S <joint> <deg>` | Set one joint goal | `OK S J02 45.00` (adds `clamped` if outside the limits) |
| `P <18 values>` | Set every joint goal, in J01–J18 order. All or nothing | `OK P clamped=<n>` |
| `Q` | Query | `Q <enabled> <stop reason> <ms since last command> <18 targets> \| <18 estimates>` |
| `L` | List limits | `L J01 index_mcp_abd -15.00 15.00 0.00; ...` |
| `C <joint> <trim>` | Set a calibration trim, ±20 servo degrees. A positive trim raises the joint's angle | `OK C J02 1.50` |
| `C ?` / `C R` / `C S` | List trims / reset them / save them to flash | |
| `V` | Firmware name and version | `V hand1 0.1.0` |

Any error starts with `ERR`. The rules the firmware enforces:

- **Limits (E4):** every goal is clamped to the joint's range from spec section 4.2.
- **Timeout (E3):** with no accepted command for 300 ms while enabled, the outputs go off and stay off until the next `E`. Send `H` every 50–100 ms when nothing else is sent. The app does this for you.
- **Slew (E5):** targets move towards goals at 360°/s at most.
- **Watchdog (E3):** a hung firmware loop resets the Pico after 1 s, and the outputs come back off.
- **Rail (E11):** with the servo bus below 4.5 V for three control periods while enabled, the outputs go off, stop reason `rail`. Its return does not re-enable the hand.

Because of the timeout, a hand-typed terminal session only keeps the servos on for 300 ms after each command. Use the app, or `app/client.py` from Python, which sends the heartbeat.
