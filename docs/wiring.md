# hand1 wiring guide

This guide covers the power, logic and servo wiring, the meter checks to do before the first power-up, and the serial command protocol. The pin map and the safety rules are fixed in `docs/decisions.md` (E1–E11). The firmware reads them from `firmware/config.h`, which is generated from `cad/parameters.py`.

Read `docs/safety.md` before you connect mains power.

## 1. Parts on the bench

Only the roll servo, J18, is in the roll base. The Pico, both PCA9685 boards and the servo bus sit on the bench board the base is bolted to, beside it (decisions E10). Only the 17 forearm servo signals cross the roll joint on the ribbon clock spring; their power crosses on a separate 16 AWG pair.

| Part | Where it sits | Notes |
|---|---|---|
| Mean Well LRS-200-5 | Flat on the bench, 30 mm from the roll base on the cable-hole side | Output trimmed to 5.5 V, and the 115/230 V input switch set to your mains (decisions E6) |
| Inline blade fuse holder | In the supply's +V lead, within 100 mm of the terminal | 25 A blade fuse (decisions E6) |
| Inline XT60 switch | After the XT60, within reach of the bench | Cuts all servo power (decisions E10). Buy one rated 30 A DC or more: one rated only for AC, or not rated, can weld shut breaking a stalled hand's current |
| Two lever connectors | On the bench board, beside the roll base | The servo bus: one for +V, one for ground, which is the star point (decisions E10) |
| Raspberry Pi Pico | On the bench board, on foam tape | Powered from USB |
| PCA9685 board A, 0x40 | On the bench board, on foam tape | Signals for J01–J16, no servo power |
| PCA9685 board B, 0x41 | On the bench board, on foam tape | J17's signal on channel 0, J18's plug on channel 1 |
| Ribbon clock spring | Coiled under the roll hub, in the base | 17 signals on two 9-conductor layers, 1.25 turns (decisions E7, E10) |
| Forearm supply pair | From the bus into the base's cable hole, up through the hub | 16 AWG red and black, hanging free inside the hub's skirt |
| Junction board | In the forearm, on the spine's +Y face just above the hub | Stripboard with the 17 forearm servos' headers |

## 2. Pin map

### Pico to both PCA9685 boards

Both boards sit on the same I2C bus. Connect the logic header of board A to the Pico, then chain board B from board A's second logic header.

| Pico pin | Signal | PCA9685 pin | Notes |
|---|---|---|---|
| GP4 (pin 6) | I2C0 SDA | SDA | 400 kHz |
| GP5 (pin 7) | I2C0 SCL | SCL | |
| GP6 (pin 9) | OE, active low | OE (both boards) | 1 kΩ pull-up from OE to 3V3 (decisions E1) |
| 3V3 OUT (pin 36) | Logic supply | VCC | Logic only, never servo power |
| GND (pin 38) | Logic ground | GND | Boards A, B; Pico pin 28 also to star |

Board B needs a different address. Bridge its **A0** solder jumper with a small blob of solder, which makes it 0x41. Leave board A's jumpers open (0x40).

Solder the 1 kΩ pull-up between the OE line and 3V3 once, near the Pico, not on each board.

Run one more hookup wire from Pico GND (pin 28) straight to the ground lever connector, the star point. It is the Pico's own ground. Without it the Pico's only ground runs through the logic jumpers and board B's copper, which also carries J18's current to board B's terminal block, and one loose jumper would leave the Pico and board A without a ground.

### Servo rail sense (decisions E11)

| Pico pin | Signal | Connects to | Notes |
|---|---|---|---|
| GP26 (pin 31) | ADC0, servo rail sense | The middle of two 10 kΩ resistors | Top resistor at the +V lever connector, bottom one across GP26 and AGND (pin 33): half the bus, 2.75 V at 5.5 V |

Solder the top resistor to a stub of hookup wire no longer than 30 mm, clamp the stub in the +V lever connector, and sleeve the resistor and both its joints in heat-shrink. Run hookup wire from the resistor's other end to GP26. That long wire is then behind 10 kΩ: pinched to ground anywhere, it passes about 0.55 mA, where a wire straight from the bus would be behind only the 25 A fuse. Solder the bottom resistor straight across the Pico's GP26 (pin 31) and AGND (pin 33) pads, so the divider's ground is the ADC's own. Fit both on the bench rig too: `E` is refused while GP26 reads the rail below 4.5 V.

Switch servo power off before you unplug the Pico's USB cable, and plug the USB cable in before you switch it on. With USB out the RP2040 has no 3.3 V supply, and its data sheet (table 643) allows no pin more than 0.5 V above that supply; with the bus on, the divider pushes about 0.5 mA into GP26's protection diode. Unplugging USB to stop the hand is still right in an emergency: switch servo power off straight after.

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

In the built hand only J18's plug goes onto a board header, board B channel 1. The other 17 servos plug onto the junction board in the forearm (section 3.4), and the ribbon's lower lead brings their signals to the boards' PWM pins (section 3.3). On the bench rig of `docs/assembly.md` section 1, any servo plugs straight onto a board header. Every servo plug goes on with the signal wire (orange or yellow) on the PWM or signal pin, red in the middle and brown or black on ground. Label every servo lead with its joint code before it goes into the forearm.

## 3. Power wiring

| From | To | Wire | Notes |
|---|---|---|---|
| LRS-200-5 +V | Inline fuse holder with the 25 A blade fuse | The holder's 12 AWG lead (yellow 12–10 AWG #6 fork at PSU) | Within 100 mm of the terminal, so the fuse protects the whole run |
| Fuse holder | XT60 socket on the supply lead | 16 AWG red (inline soldered lap splice to the holder's 12 AWG output lead, sleeved in heat-shrink) | |
| LRS-200-5 -V | XT60 socket | 16 AWG black (blue 16–14 AWG #6 fork at PSU) | |
| XT60 plug | Inline XT60 switch | The switch's own XT60 | The switch breaks +V |
| Switch | +V lever connector | 16 AWG red | Ground runs straight from the XT60 to the ground lever connector, 16 AWG black |
| Lever connectors | Board B terminal block V+ and GND | 16 AWG | Powers J18's header only |
| Lever connectors | Junction board in the forearm | 16 AWG red and black, the forearm supply pair | Powers J01–J17 (section 3.4) |
| +V lever connector | Rail sense divider's top resistor | A hookup stub, 30 mm at most | Section 2: the long wire to GP26 starts behind the resistor |
| Ground lever connector | Pico GND (pin 28) | Hookup wire | Section 2: the Pico's own ground |

Board A's terminal block stays empty: none of its headers powers a servo, so no servo current runs through either board's copper but J18's.

The LRS-200-5 has three +V and three -V screw terminals. Each set is one node inside the supply, so use one of each. Crimp a gauge-matched insulated #6 fork terminal onto every lead that goes under a supply screw and do not tin it (snip any pre-tinned tips first and strip fresh copper): solder under a screw clamp creeps and the joint loosens — use red 22–16 AWG forks on the three 18 AWG AC mains pigtails (L, N, earth), a blue 16–14 AWG fork on the 16 AWG -V lead, and a yellow 12–10 AWG fork on the fuse holder's 12 AWG +V lead. Join the fuse holder's 12 AWG output lead to the 16 AWG red run with an inline soldered lap splice sleeved in heat-shrink. Slide heat-shrink tubing onto every lead before soldering the XT60's solder cups, then shrink it cleanly over both +V and -V cups so no bare live brass is exposed. The ratings of the supply's terminals and of the lever connectors have not been read from their makers. Every ground in the system meets at one point, the ground lever connector: the supply's -V, the forearm supply pair, board B's terminal block and the Pico's own ground wire, which also returns the rail sense divider through AGND (spec section 4.3). The logic header's ground still joins both boards to the Pico. Do not add a second ground path from the forearm back to the bench.

### 3.1 Supply current (decisions E6, L2)

The supply must cover every servo stalled at once with at least 10% to spare (decisions E6). `tools/loads.py` computes the figures below from `cad/parameters.py`, and `tests/test_loads.py` fails if the supply no longer covers them.

| Servo at the 5.5 V bus | Stall | Running, no load | Idle | Source |
|---|---|---|---|---|
| MG90S (15, J01–J15) | about 1.0 A | not stated | not stated | Assumed: no sheet for the bought clones was read, and clone sheets give 0.70–0.90 A at 6 V. Measure on the bench |
| MG996R (3, J16–J18) | 2.3 A | 0.17 A | 0.01 A | Stall: the TowerPro MG996R data sheet's 2.5 A at 6 V, scaled to 5.5 V. Running and idle: TowerPro's MG996R page, read 2026-11-21, which gives 1.4 A stall and no voltage for any of its currents |

| Case | Current | Against |
|---|---|---|
| Every servo stalled at once | 21.9 A: 15 MG90S at 1.0 A and 3 MG996R at 2.3 A | 36.4 A supply limit |
| Peak stall, under 500 ms | 18.1 A: the spec's 15.5 A plus 1.3 A for each wrist servo | 36.4 A supply limit |
| Continuous grasp, low end | 9.8 A: the spec's 8.5 A plus 0.65 A for each wrist servo held at half its stall current | 36.4 A supply limit |

The LRS-200-5 is rated 40 A at 5 V, which is 200 W. Trimmed to 5.5 V, the 200 W rating allows 36.4 A, which is 66% more than every servo stalled at once. The LRS-100-5 it replaces allowed 16.4 A, so all 18 servos stalled would have tripped it.

The supply's own overload protection acts between 110% and 140% of its rated power, which is 40–51 A at 5.5 V. That is more than the 16 AWG leads and the lever connectors should carry, so a 25 A blade fuse sits in the +V lead. It holds the 21.9 A of every servo stalled at once. Above 40 A the supply's own protection acts first, within milliseconds, and comes back by itself, so on a dead short the supply cuts out and retries and the fuse may never blow. The fuse acts only on a sustained overload, and slowly: an ATC blade fuse carries 110% of its rating (27.5 A) for 100 hours and may take up to 10 minutes at 135% (34 A), so between 25 and about 34 A it may hold for minutes or not open at all while the 16 AWG runs warm (Neon re-check 2026-12-02, hand1-hardware-1 F5): if the supply clicks off and on, or a wire or connector feels warm, switch off at the inline switch and find the fault, and if it still clicks with the inline switch off, the short is before the switch: unplug the mains cord (review 2026-12-02, M17). It protects the 16 AWG runs, the lever connectors and the forearm pair, not a servo lead or a junction strip: a shorted servo draws through its own thin lead, which can burn open before the fuse blows. No per-servo fuse is fitted. The ratings of the 16 AWG wire and of the lever connectors have not been read from their makers.

Each MG996R plugs onto a 3-pin header like any other servo, J16 and J17 on the junction board and J18 on board B: 2.3 A is within a 0.1 inch header pin's rating.

### 3.2 Ribbon clock spring (decisions E7, E10)

Cut a 65 cm length off the 1 m, 40-conductor ribbon. Mark conductor 1's edge, then peel two 9-conductor bands off that edge and lay one on the other, face to face, conductor 1 over conductor 10. Only signals cross the roll joint on it, a few milliamps each:

| Conductors | Use |
|---|---|
| 1–9 | Layer 1: servo signals J01–J09, in joint order |
| 10–18 | Layer 2: servo signals J10–J17, in joint order, and one spare |

Wind the band 1.25 turns on the floor ring under the roll hub, between the hub's skirt and the base's wall, which is about 290 mm of band, with about 100 mm of lower lead and about 210 mm of upper lead: the upper lead climbs about 33 mm from the coil through the hub's slot and then runs about 150 mm to the ulnar board (section 3.4). The upper lead leaves the coil through the skirt's opening and goes up through the hub's slot, where conductors 14–17 peel off to the radial junction board and the other 13 go on to the ulnar one (section 3.4). The lower lead leaves through the slot in the base's wall at the coil's height.

### 3.3 The lower lead on the bench (decisions E10)

Cut nine female-to-female jumpers in half. Solder one half to each of conductors 1–17, sleeve each joint in heat-shrink, and label it with its joint code. Push J01–J16 onto the PWM pins of board A channels 0–15, and J17 onto the PWM pin of board B channel 0. Cut the spare conductor short. J18's own plug goes onto board B channel 1.

### 3.4 The forearm supply pair and the junction boards (decisions E10, E12)

The forearm supply pair is 16 AWG, red and black, from the lever connectors into the roll base through its cable hole, under the floor ring, up inside the hub's skirt beside the roll servo and through the hub's two power holes. It hangs from the hub and turns with it: leave at least 45 mm of slack inside the base, set with the forearm at roll 0°. The pair cannot cross the hub: the roll servo's body blocks the -X side, so it runs round the +X side of the hub's spigot and the servo's +X tab post. Measured that way in plan, over J18's ±90° its path from the base's cable hole to the hub's power holes grows by up to 31 mm from roll 0° (at +90°) and shrinks by up to 32 mm (at -90°), so 45 mm covers the pull with 14 mm to spare for the wires' bend, and at -90° about 77 mm of loop lies loose in the base (Neon re-check 2026-12-02, hand1-hardware-2 R2-2: a straight line through the servo had said 7.5 mm). Nothing in the base holds that loop (review 2026-12-02, M17): before the forearm goes on, turn the hub by hand from -90° to +90° and watch that the pair stays clear of the horn and the ribbon band at every angle. If it does not, dress it against the base wall with a cable tie through the cable hole. Twist the red and black wires together, about one turn every 25 mm, from the lever connectors to the hub: up to 19.6 A of forearm servo current goes out on one and back on the other, and twisting shrinks the loop it makes beside the ribbon's signals.

The 17 signals in the ribbon have no ground wire of their own. Their reference is the forearm pair's black wire, so the servos see each pulse lower by that wire's voltage drop: about 0.1 V at the 9.8 A of a held grasp and 0.2 V with everything stalled, from about 10 mΩ of wire and joints, against a 3.3 V pulse. Once the hand is calibrated, take the dorsal shell's wrist-end length off and then its hub-end length (the wrist-end length laps over the other, so it comes off first: `docs/assembly.md` section 12; the junction boards are under the hub-end length and their copper sides are taped down), hold a grasp from the app and read DC volts from board B's GND pin to the ground pin of J10's header, back-probing its plug's dark wire. Expect under 0.2 V. Above 0.5 V, a joint in the pair or at the lever connector is bad: find it before using the hand. Then refit the shell. A DC meter shows only the steady drop, not the short spikes as the servos switch: passing says the wiring and its joints are sound, not that no pulse is ever upset (Neon re-check 2026-12-02, hand1-hardware-1 F3).

#### The junction boards (decisions E12)

The forearm servos plug onto two pieces of stripboard on the spine's +Y face just above the hub, strips along the forearm (`JUNCTION_BOARDS` in `cad/parameters.py`; `junction_ulnar` and `junction_radial` in `cad/forearm.py` and `step/hand1.step`). The ulnar board is 3 strips wide and 14 holes long, centred 18.3 mm to the -X side of the spine's centre line, and carries J01–J13; it stops below the nuts of the ulnar yaw bracket's screws. The radial board is 3 strips wide and 5 holes long, centred 12.5 mm to the +X side, under the dorsal fork, and carries J14–J17. Each board's hub end is 7 mm above the shells' hub end. Off the spine each is the board with everything on it: about 1 mm of foam tape, 2 mm of 16 AWG core and solder, the 1.6 mm board, a header's 2.5 mm base and a servo plug's 14 mm housing, 21.1 mm in all (`JUNCTION_STACK`), where the CAD keeps it clear of every forearm part at roll -90°, 0° and +90°. Each lead comes straight down onto its plug and bends over it under the dorsal shell, which curves down towards the board's outboard edge: above the top of a plug's outboard wire the shell is 5.8 mm away straight up and 4.5 mm at the nearest on the ulnar board, and 8.0 mm at the nearest on the radial one (`tests/test_leads.py`). Those stack sizes are typical, not read from a maker: before you cut a board, push a servo plug onto one header soldered in a scrap of stripboard and measure from the copper side to the top of the plug. The CAD takes 18.1 mm. Over 19 mm leaves an ulnar lead's outboard wire less than 3.6 mm to bend in: stop and tell the CAD's owner.

Both boards are laid out the same way, the strips counted from the board's outboard edge (-X on the ulnar board, +X on the radial one), the same order as a servo plug's wires:

| Strip | Ulnar board | Radial board |
|---|---|---|
| 1, outboard | Signals J01–J13, rows 1–13. Cut the track between every pair of holes | Signals J14–J17, rows 1–4. Cut the track between every pair of holes |
| 2, middle | Servo +V | Servo +V |
| 3, inboard | Servo ground | Servo ground |

Row 1 is the wrist end. The hub-end row, 14 on the ulnar board and 5 on the radial one, has no header: the supply wires come in under it. Both power strips run the board's whole length, so neither board needs a link across its strips.

1. Cut both boards, and cut the signal strip's track between every pair of holes. Solder a 3-pin straight header across the three strips in each of rows 1–13 of the ulnar board and rows 1–4 of the radial board, the short pins through the board. On the copper side, trim every pin to 1 mm above the copper with flush cutters: the copper side has only the 2 mm of the stack.
2. The rest is soldered when the forearm goes on (`docs/assembly.md` section 10.6), through its open lower end, with the boards loose on the wires. Cut each supply wire 100 mm along it from the hub's top and slide a 20 mm piece of the 1/4 in heat-shrink onto it. Lay it along its route to the ulnar board (`step/hand1.step`) and mark the insulation 4 mm before the board's hub-end row. Strip from the mark to the end, so that the bare core, not the insulation, takes the wire's turn up under the board, lay the bared core flat along the ulnar board's power strip on the copper side, from the hub-end row to row 1, red on strip 2 and black on strip 3, solder it to the strip at every hole and cut off any core past row 1. The bared 16 AWG core carries J01–J13's current, which a stripboard track alone cannot.
3. Splice the radial board's supply on: on each supply wire, about 16 mm along it from the hub's top, where it passes about 5 mm to the +X side of the spine's centre line and 11–13 mm off its +Y face, strip a 6 mm window out of the insulation. Cut two 40 mm pieces of 16 AWG silicone wire, red and black, strip 6 mm at one end and 15 mm at the other. Lay each short bared end along its window, pointing back towards the hub so the branch leaves the joint alongside the supply wire, solder it, slide the heat-shrink over the joint and shrink it. Lay each branch's long bared end along the radial board's strip 2 (red) or 3 (black) and solder it at every hole. The splices sit between the two boards and the hub (`cad/leads.json`, `splices`).
4. On both boards, look along the gap between the +V and ground strips under a magnifier and remove any stray strand or solder bridge. With no servo plugged, read resistance from strip 2 to strip 3 on each board: above 1 kΩ.
5. As the band's upper lead comes out of the hub's slot, peel conductors 14–17 off it: about 32 mm of them go to the radial board's outboard edge, and the other 13 go about 150 mm on to the ulnar board's outboard edge at row 1. Bring each conductor round the board's outboard edge onto the copper side and solder it to the trimmed signal pin of its joint.
6. Press the boards onto the spine with foam tape in their places above, copper side down, and plug each servo's lead onto its header, signal wire on the outboard strip.

**Lead routes.** Each lead, both supply wires, both branches and the band are drawn: `cad/leads.json`, made by `tools/lead_routes.py` and checked by `tests/test_leads.py`, and they are in `step/hand1.step` as tubes. Each route keeps its cable's half-thickness off every fixed part and its half-width plus 0.3 mm off every spool, sheave and moving rope, so a lead that turns on edge still clears; no free cross-section it passes is more than 35% cable; and it misses the screw heads and nuts on the spine. A lead leaves its servo's case at the end nearest the output shaft, low on the case: the routes start 3 mm above the case's bottom on an MG90S (AZ-Delivery's data sheet) and 4 mm on an MG996R. The leads of J01, J02, J05, J06, J09, J10, J13, J14 and J16 leave their servos on the -Y side and cross to the boards through the 16th MG90S slot (tier 3, -X column, -Y face), which is left empty as their window. Follow the drawn routes (open `step/hand1.step`), tie leads that share a run together with a cable tie about every 40 mm, and cut each tie's tail flush. Never tie a lead to a tendon liner, round a spool or near a sheave.

**Lead lengths.** The table gives each joint's route plus 15 mm for dressing the lead and its plug's housing, rounded up to 5 mm, and what a lead of each length the sellers give needs. Sellers give an MG90S lead as 250 mm (most) or 175 mm (AZ-Delivery); the MG996R's as 300 mm. Measure yours (`docs/assembly.md` section 1) and redo the sum if it is neither. *Extend* means a piece of extension lead spliced in, *shorten* that more than 40 mm would be left over, so a piece is cut out rather than a loop stowed in the forearm. If your servo's lead leaves its case at the other end, add the case's length (22.8 mm for an MG90S, 40.7 mm for an MG996R) to that joint's figure.

| Joint | Needs (mm) | 175 mm lead | 250 mm lead |
|---|---|---|---|
| J01 | 275 | extend | extend |
| J02 | 260 | extend | extend |
| J03 | 210 | extend | shorten |
| J04 | 220 | extend | as is |
| J05 | 240 | extend | as is |
| J06 | 245 | extend | as is |
| J07 | 185 | extend | shorten |
| J08 | 185 | extend | shorten |
| J09 | 190 | extend | shorten |
| J10 | 220 | extend | as is |
| J11 | 165 | as is | shorten |
| J12 | 170 | as is | shorten |
| J13 | 220 | extend | as is |
| J14 | 185 | extend | shorten |
| J15 | 145 | as is | shorten |
| J16 | 215 | shorten (300 mm MG996R lead) | shorten (300 mm MG996R lead) |
| J17 | 50 | shorten (300 mm MG996R lead) | shorten (300 mm MG996R lead) |

To extend a lead, cut the plug off it and cut the male plug off a 300 mm extension lead, then cut the extension so that lead plus extension is the joint's figure plus 30 mm for the joints. To shorten one, cut it 60 mm from its plug and cut the excess off the servo's side. Either way, slide a 12 mm sleeve of the 3/32 in or 1/8 in heat-shrink onto each wire, strip 5 mm, and make the three joints 15 mm apart along the lead, so the splice stays as flat as the lead: twist each pair, solder, slide its sleeve over and shrink it. Keep each wire to its own colour (signal to signal) and check from plug to case with the meter's continuity beep before the lead goes in.

## 4. Meter checks before the first power-up

Do these with the meter on DC volts and resistance, and with no servos connected.

| # | Setup | Measure | Expect | If not |
|---|---|---|---|---|
| 1 | Everything off: mains cord unplugged, XT60 unplugged, fuse fitted, switch on | Resistance, across the +V and ground lever connectors | Above 1 kΩ (Board B's bulk capacitor charges and climbs past 1 kΩ) | Find the short before going on |
| 2 | Input switch set to your mains, terminal cover fitted, XT60 unplugged; plug mains cord in to measure, then unplug mains cord and wait 60 s before moving on | DC volts at the supply lead's unmated XT60 socket, red contact to black (cover stays closed) | 5.50 V ± 0.05 V | Unplug mains cord, wait 60 s, adjust +V ADJ., refit terminal cover, and plug in again to re-measure; never adjust +V ADJ. with the cord plugged in (`docs/safety.md` section 1) |
| 3 | Mains cord still unplugged, Pico on USB, **GP6 lead disconnected**, both boards on the logic header | OE line to GND | At least 2.6 V (about 2.75 V expected) | The boards' own pull-downs are winning. Check the 1 kΩ pull-up. Above 2.31 V the PCA9685 reads OE as high, so the outputs stay off |
| 4 | GP6 reconnected, firmware running, before any `E` | OE line to GND | Above 2.6 V | Firmware not running, or GP6 on the wrong pin |
| 5 | Everything off: mains cord unplugged, XT60 unplugged, USB out, switch on, logic header connected | Resistance, Pico 3V3 to the +V lever connector | At least 9 kΩ: with the supply unplugged, the divider's top resistor is in every path between them | A wire or solder bridge joins the servo bus to the 3.3 V logic. Find it before any power goes on again |
| 6 | Pico on USB first, then switch off, XT60 and mains cord back in, PSU on and switch on (never the servo bus before the USB) | DC volts, GP26 to GND, then Pico 3V3 to GND | GP26 about 2.75 V; 3V3 3.2–3.4 V. Never above 3.4 V on either | Check the two 10 kΩ resistors: the top one at the +V lever connector, the bottom one across GP26 and AGND. 3V3 above 3.4 V: switch off at once, the servo rail reaches the logic |
| 7 | After `E` from the app (servo power on since check 6) | OE line to GND | Below 0.3 V | GP6 not driving the line |
| 8 | After `X`, or 300 ms of silence | OE line to GND | Above 2.6 V | Do not connect servos until this passes |
| 9 | PSU on, switch off | +V lever connector to GND | 0 V | The switch is not in the +V run, or is bridged |
| 10 | Switch off and PSU off, then USB out, then board B's whole logic header unplugged (never one wire of it with the bus live: its I2C pins would back-power the chip). USB in, PSU on, switch on | Press Enable in the app | `ERR board B not answering`, and check 7's OE reading stays above 2.6 V. Then, pass or not: switch off and PSU off, then USB out, before the header goes back on | The firmware does not refuse a board that is not there (decisions E11): do not connect servos. This proves the refusal only; the read-back of a board that reset under power is tested in `tests/firmware_host_test.cpp` (Neon re-check 2026-12-02, hand1-code-1 R1-1) |

Check 3 is the one decision E1 depends on. With 10 kΩ, the OE line only reaches about 1.1 V, the PCA9685 reads that as low, and the servos would be live at boot.

After all ten pass, connect one servo on J18 (board B channel 1) and run the app against the hand (`docs/calibration.md`) before connecting the rest.

## 5. Serial protocol (decisions E2)

USB CDC at 115200 baud. The host must assert DTR: while DTR is low or USB is suspended, the firmware discards received bytes, stops queueing new replies, and clears its own `ReplyTx` buffer and any partial command line. Bytes already handed to the RP2040 TinyUSB CDC TX FIFO (up to ~320 bytes: the 256-byte FIFO plus one 64-byte packet) can still survive a disconnect, so the next session's first line(s) may be a stale reply from the previous session or a `\0\r\n` recovery terminator; after opening the port, wait about 100 ms and discard buffered input, or send `V <seq>` and resynchronise, before issuing the first command (`app/client.py` does both). One command per line, ending in `\n` or `\r`; empty lines are ignored silently with no reply. Normally one reply line per command, queued in a non-blocking 4096-byte reply buffer (`ReplyTx`) so USB backpressure never stalls the control loop or watchdog: if the queue fills, whole oldest reply lines are dropped first; if the host stops reading for 60 ms (no TX byte accepted), all queued replies are dropped; and if a dropped reply was already cut off mid-line, a NUL+CR/LF (`\0\r\n`) recovery terminator is sent once TX space reopens so the partial line is unambiguously poisoned and terminated (arriving either as a NUL-poisoned truncated line rejected by reply validation, or as an empty line if the partial bytes were already flushed). Skip empty recovery lines, treat a missing or truncated reply as lost or invalid, and resynchronise with a `V <seq>` tag before the next command so a late in-flight reply cannot answer it (`app/client.py` does all three). A line longer than 256 characters is dropped with `ERR line too long`, and one holding a NUL byte with `ERR bad byte in line`. The firmware reads at most one line per pass of its loop, so the control tick and the watchdog keep running however fast the host sends. A joint is `J01`–`J18`, `1`–`18` or its name from the table above (for example `index_mcp_flex`). Angles are plain decimal degrees in joint space.

| Command | Meaning | Reply |
|---|---|---|
| `E` | Enable outputs (OE low). Needed after boot, `X`, a timeout, a rail stop or a board stop. From off, both PCA9685 are set up again and read back and every channel is written before OE goes low; every servo then goes at full speed to the last pose sent (E11) | `OK E`, or `ERR board A not answering` (or B), or `ERR no servo power: rail 4.40 V, needs 4.50 V`, or, after a stop with no `P` since, `ERR send P first: after a stop E needs a new pose` |
| `X` | Stop: OE high, every channel full off | `OK X` |
| `H` | Heartbeat | `OK H` |
| `S <joint> <deg>` | Set one joint goal | `OK S J02 45.00` (adds `clamped` if outside the limits) |
| `P <18 values>` | Set every joint goal, in J01–J18 order. All or nothing | `OK P clamped=<n>` |
| `Q` | Query | `Q <enabled> <stop reason> <ms since the last H, S, P or E> <18 targets> \| <18 estimates>` |
| `L` | List limits | `L J01 index_mcp_abd -15.00 15.00 0.00; ...` |
| `C <joint> <trim>` | Set a calibration trim, ±20 servo degrees. A positive trim raises the joint's angle. While the outputs are on, the pulse moves to it at 60 servo degrees per second (`TRIM_SLEW_DEG_PER_S`), once the joint's pose has arrived | `OK C J02 1.50` |
| `C ?` / `C R` / `C S` | List trims / reset them / save them to flash. `C S` is refused while the outputs are on, because writing flash stops the Pico for tens of milliseconds | `C S` while on: `ERR stop first: C S writes flash` |
| `V` | Firmware name and version; optional 1–64 character ASCII alphanumeric sync tag `V <seq>` echoes `<seq>` verbatim for link resynchronisation (read-only) | `V hand1 0.1.0` (or `V hand1 0.1.0 <seq>`) |

Any error starts with `ERR`. The rules the firmware enforces:

- **Limits (E4):** every goal is clamped to the joint's range from spec section 4.2.
- **Timeout (E3):** with no accepted `H`, `S`, `P` or `E` for 300 ms while enabled, the outputs go off and stay off until the next `E`. `Q`, `L`, `V`, `C` and `X` do not count, so a program that only polls `Q` cannot keep the hand on. Send `H` every 50–100 ms when nothing else is sent. The app does this for you.
- **Slew (E5):** targets move towards goals at 360°/s at most.
- **Watchdog (E3):** a hung firmware loop resets the Pico after 1 s, and the outputs come back off.
- **Rail (E11):** with the servo bus below 4.5 V for three control periods while enabled, the outputs go off, stop reason `rail`. Its return does not re-enable the hand.
- **Boards (E11):** while enabled, both PCA9685 are read back every control period (`MODE1`, `MODE2` and `PRE_SCALE`). A write a board does not acknowledge, or a board that reads back asleep, with the wrong output mode or at the wrong clock (what a dip in its supply leaves), turns the outputs off, stop reason `board`. An `E` sent while enabled reads the boards and the rail back and stops the hand if either fails.

Because of the timeout, a hand-typed terminal session only keeps the servos on for 300 ms after each `H`, `S`, `P` or `E`. Use the app, or `app/client.py` from Python, which sends the heartbeat.
