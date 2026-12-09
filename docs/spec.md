# Build Specification: Standalone Dexterous 18-DOF Robot Hand (hand1)

## 1. Information Provenance
- **Mahdi Designs 18-Motor Hand**: Transcript from author captions (`en-GB`), description, chapters, and website ([mdesigns.space](https://mdesigns.space/projects/m1-humanoid-arm)).
- **Made by Horizon Bionic Hand**: Transcript from auto-captions (`en-orig`), description, and YouTube technical notes.
- **MateoTechLab F.L.E.X. Hand**: Audio transcript via Whisper (`ggml-tiny.bin`), linked 60s summary ([youtu.be/lxHHnGytmB8](https://youtu.be/lxHHnGytmB8)), description, and ProjectBoard.
- **Foundation Robotics Hand**: Audio transcript via Whisper (`ggml-tiny.bin`), description, and prior internal hand-comparison notes.

---

## 2. Review of Prior Public Designs

### 2.1 Mahdi Designs 18-Motor Hand
- **Source**: [Video](https://www.youtube.com/watch?v=Sk0x-xMNQks) by Mahdi Designs.
- **Fingers & DOF**: 5 fingers; 18 actuated DOF: 12 finger DOF (3/finger: MCP ab/adduct [03:32], MCP flex [03:37], coupled PIP/DIP [03:37]); 3 thumb DOF (rot, ab/adduct, flex [08:02-08:46]); 2 wrist DOF (pitch, yaw [07:51]); 1 forearm roll [09:12].
- **Actuators**: 17 micro servos in forearm/palm (~1 A each [09:47, 11:47], model UNKNOWN, voltage UNKNOWN, torque UNKNOWN); 1 standard servo at forearm base for roll [09:30].
- **Transmission & Return**: Tendon-driven; steel wire rope with crimp sleeves [04:29-04:43]; neutral-axis routing via split pivot pins [07:19-07:41]; PTFE guide tubes [04:49]; thumb base driven by spur gears [08:40]; return mechanism UNKNOWN.
- **Thumb & Opposition**: 3 DOF; base rotation via spur gears [08:40]; neutral-axis tendon channels [08:02, 08:58].
- **Sensors**: UNKNOWN (internal servo pots only; no external joint/tactile sensors).
- **Controller & Drivers**: Arduino Pro Micro [12:26] controlling dedicated PWM driver board [12:14].
- **Power**: Flat ribbon cable clock spring (~10 A continuous) [10:49-11:05]; supply voltage UNKNOWN.
- **Print Material**: 3D printed polymer (FDM, polymer UNKNOWN; SLA resin/CNC metal suggested [05:23]).
- **Bearings, Springs, Line**: Steel wire rope [04:29]; crimp sleeves [04:35]; PTFE tubes [04:49]; split pins [07:36]; bearings UNKNOWN; springs UNKNOWN.
- **Control Method**: Python GUI with per-motor sliders, pose sequencer, webcam AI tracking [12:46-13:13].
- **Cost / Size / Mass / Grip Force**: ~$300 USD BOM [00:21, 13:36]; human scale [01:14]; mass UNKNOWN; grip force UNKNOWN.
- **Weaknesses Admitted**: Uncut wiring crammed in forearm [12:26]; webcam tracking needs calibration [13:08]; forearm roll limited to ±90° [10:15]; tight space prevented 4 motors/finger [03:26]; Dyneema knots slipped [04:13].
- **Licensing & Files**: NOT published (proprietary waitlist; provisional patent filed on ribbon joint [00:37, 11:24]). Inspiration only; builder makes original geometry.

### 2.2 Made by Horizon Bionic Hand
- **Source**: [Video](https://www.youtube.com/watch?v=aHFo-7ZK1Bk) by Made by Horizon.
- **Fingers & DOF**: 5 fingers; 7 actuated DOF: 4 fingers with 1 DOF each (coupled 3-phalanx flex) [07:08]; thumb with 3 DOF (cross, pinch, flex) [07:15].
- **Actuators**: 7 standard/mini servos in forearm cage [09:43, 12:17]; model UNKNOWN; voltage 6.0 V [19:10]; torque UNKNOWN.
- **Transmission & Return**: Antagonistic spool drive; 2-part spools with flexor/extensor lines [11:08-11:25]; 3D-printed screw clamps [22:43]; rubber bands replicate collateral ligaments and volar plates [04:00, 06:01].
- **Thumb & Opposition**: 3 DOF (dedicated servos for cross, pinch, flex) [07:15].
- **Sensors**: UNKNOWN (none on hand or joints).
- **Controller & Drivers**: Raspberry Pi RP2040 [18:55]; direct GPIO PWM [19:27]; soldered perfboard [23:23].
- **Power**: External bench PSU at 6.0 V [19:15]; RP2040 on USB 5 V; common ground tied to stop jitter [22:14-22:24]; current UNKNOWN.
- **Print Material**: PLA on hobby FDM printer; CAD in Fusion 360 [Description, 02:24].
- **Bearings, Springs, Line**: Waxed fishing line [17:35]; rubber ligaments [04:00]; tension springs [17:02]; clamp screws [22:43]; bearings UNKNOWN.
- **Control Method**: Python script with MediaPipe tracking via webcam over serial to RP2040 C++ [20:27-20:58].
- **Cost / Size / Mass / Grip Force**: Cost UNKNOWN; human scale [02:34]; mass UNKNOWN; grip force UNKNOWN (demos: towel [27:58], orange [28:15], cup [28:47], mouse [29:05], can [29:27], pen [29:50]).
- **Weaknesses Admitted**: Waxed line knots slipped [17:33]; floating ground caused servo runaway [20:00, 22:12]; 1 line/finger curled DIP first instead of MCP knuckle, failing on large/slippery objects [28:30-28:55]; admits 4 more servos needed for knuckles [29:41]; bare PLA lacks grip friction [28:53]; 2D webcam lacks depth for thumb tracking [24:26]; forearm cage "big and chunky" [09:56].
- **Licensing & Files**: NOT published (no repo linked). Inspiration only; builder makes original geometry.

### 2.3 MateoTechLab F.L.E.X. Hand
- **Source**: [Video](https://www.youtube.com/watch?v=NimROnJeQDY) by MateoTechLab.
- **Fingers & DOF**: 5 fingers; 5 actuated DOF (1 servo/finger) [Transcript 02:40, 60s summary 00:34].
- **Actuators**: 5 hobby servos in forearm/wrist casing [Transcript 02:40]; model UNKNOWN; voltage UNKNOWN; torque UNKNOWN.
- **Transmission & Return**: Dual-string antagonistic tendons (1 flexor, 1 extensor) [Transcript 03:30]; compliant TPU living hinges [Transcript 03:20].
- **Thumb & Opposition**: 1 DOF flex/ext; lateral opposition UNKNOWN / fixed angle.
- **Sensors**: UNKNOWN (none on hand; 5 dorsal flexible LEDs for visual feedback) [Transcript 04:30].
- **Controller & Drivers**: Arduino Uno driving 5 PWM channels [Transcript 03:45].
- **Power**: UNKNOWN (standard Arduino / USB / battery).
- **Print Material**: Dual-material; rigid polymer (PLA/PETG in Cura) + flexible TPU for compliant hinges [Transcript 03:15-03:20]. Modeled in Blender [Transcript 03:05].
- **Bearings, Springs, Line**: Strings (type UNKNOWN); TPU living hinges instead of pins/bearings [Transcript 03:20]; magnets in Pico mount [Description].
- **Control Method**: Python OpenCV/MediaPipe fingertip-to-joint distance mapped to 0°–180° [Transcript 02:10-02:35]; Wi-Fi camera on Pico avatar for remote teleoperation [Transcript 04:00, 60s summary 00:10].
- **Cost / Size / Mass / Grip Force**: Cost UNKNOWN; human scale [Transcript 01:20]; mass UNKNOWN; grip force UNKNOWN.
- **Weaknesses Admitted**: 1 servo/finger is heavily underactuated (no ab/adduction or individual joint control) [Transcript 02:40]; prior version binary on/off [Transcript 02:00]; no tactile feedback; requires camera line of sight.
- **Licensing & Files**: NOT published (custom Blender model; no repo released). Inspiration only; builder makes original geometry.

### 2.4 Foundation Robotics Humanoid Hand
- **Source**: [Video](https://www.youtube.com/watch?v=Nhr7ZnFZYkA) and prior internal hand-comparison notes.
- **Fingers & DOF**: 5 fingers; total DOF NOT PUBLISHED (external reports cite 24 motors; demo hand DOF UNKNOWN) [Report, Transcript 00:00-05:30].
- **Actuators**: Forearm electric motors [Report, Transcript 00:20]; model, voltage, and torque NOT PUBLISHED (Phantom is 48V/72V; hand bus unpublished) [Report].
- **Transmission & Return**: Antagonistic tendon pairs (flexion/extension tendons hold position) [Transcript 03:25]; lateral motion supported [Report].
- **Thumb & Opposition**: Multi-axis articulated thumb; caught-ball demo [Transcript 04:35]; DOF count NOT PUBLISHED.
- **Sensors**: TMR joint angle sensors (<1° precision) tested with magnets across phalanges [Transcript 01:25-01:45]; demonstrated catching hand runs OPEN LOOP using motor encoders and state estimation without finger sensors [Transcript 01:50, 04:00-04:25]. Tactile sensing NOT PUBLISHED.
- **Controller & Drivers**: Proprietary embedded controllers; kinematics via tendon routing Jacobian matrix [Transcript 02:10-02:45].
- **Power**: Voltage and bus NOT PUBLISHED.
- **Print Material**: Metal / precision CNC machined and composites; alloys NOT PUBLISHED [Report].
- **Bearings, Springs, Line**: High-strength tendons and bearing pivots; part numbers NOT PUBLISHED.
- **Control Method**: Motion capture teleoperation; mathematical state estimator via forward kinematics and tendon routing Jacobian; open-loop control [Transcript 02:10, 04:05].
- **Cost / Size / Mass / Grip Force**: Cost NOT PUBLISHED (proprietary Phantom prototype); human scale; mass NOT PUBLISHED; grip force NOT PUBLISHED (baseball catch is dynamic capture demo, not rated force) [Report].
- **Weaknesses Admitted**: State estimator runs open-loop and "isn't perfect" with visual tracking lag/discrepancies [Transcript 03:40-03:55]; catching requires precise external timing [Transcript 05:05]; finger sensor integration incomplete/damage-sensitive [Transcript 01:45].
- **Licensing & Files**: Proprietary; NO files, CAD, code, or datasheets published [Report]. Inspiration only; builder makes original geometry.

---

## 3. Comparison and Synthesis

| Subsystem | Design 1 (Mahdi) | Design 2 (Horizon) | Design 3 (F.L.E.X.) | Design 4 (Foundation) | Combined hand1 Choice |
|---|---|---|---|---|---|
| **Fingers & DOF** | 12 DOF (3/finger) | 4 DOF (1/finger) | 5 DOF (1/finger) | UNKNOWN (est. 15-20) | **12 DOF** (3/finger: ab/adduct, flex MCP, coupled PIP/DIP) |
| **Thumb DOF** | 3 DOF (gear rot, ab/adduct, flex) | 3 DOF (cross, pinch, flex) | 1 DOF (flexion) | Multi-axis (count UNKNOWN) | **3 DOF** (base gear rot, ab/adduct, flex) |
| **Wrist & Arm** | 3 DOF (pitch, yaw, roll) | 0 DOF (fixed base) | 0 DOF (fixed base) | Forearm tendon drive | **3 DOF** (wrist pitch, yaw, forearm roll) |
| **Transmission** | Neutral-axis + crimped steel | Antagonistic spools + wax line | Dual-string + TPU hinges | Antagonistic tendons + Jacobian | **Neutral-axis antagonistic steel tendons + PTFE tubes** |
| **Actuators** | 17 micro + 1 standard servo | 7 standard/mini servos | 5 hobby servos | Forearm motors (spec UNKNOWN) | **15x MG90S micro + 3x MG996R standard servo** (wrist pitch, wrist yaw and forearm roll; docs/decisions.md L2) |
| **Sensing** | Open-loop servo pots | Open-loop servo pots | Open-loop servo pots | TMR magnets (tested) / open-loop | **Open-loop Jacobian estimator + TMR/Hall sensor pockets** |
| **Controller** | Arduino Pro Micro + PWM board | Raspberry Pi RP2040 | Arduino Uno | Proprietary DSP/FPGA | **RP2040 Pico + 2x PCA9685 I2C PWM drivers** |
| **Power System** | Split-finger ribbon clock spring | 6 V bench PSU + common ground | Standard USB/battery | 48/72 V bus (hand UNKNOWN) | **LRS-200-5 trimmed to 5.5 V + signal-only ribbon clock spring + star ground** (decisions E6, E10) |
| **Cost** | ~$300 USD | UNKNOWN | UNKNOWN | UNKNOWN (industrial) | **$548.47 USD total BOM** (real prices checked 2026-11-18, 2026-11-21 and 2026-12-01; ceiling $600, docs/decisions.md D9) |
| **Licensing** | Proprietary / Patent pending | Proprietary / Unreleased | Proprietary / Unreleased | Proprietary | **100% Original Geometry (All prior designs inspiration only)** |

### Subsystem Choices, Reasons, and Costs
1. **Finger Kinematics (12 DOF)**: MCP ab/adduction, MCP flexion, coupled PIP/DIP flexion (4x3). Eliminates Horizon's DIP-first curling failure while fitting in forearm without crowding. Cost: $0 (in servo/chassis cost).
2. **Thumb Mechanism (3 DOF)**: CMC opposition rotation via printed spur gear pair (1:1.5), plus tendon-driven CMC ab/adduction and MCP/IP coupled flexion. Eliminates thenar eminence tendon crowding and provides rigid holding torque. Cost: $0 (integrated PETG gear).
3. **Transmission**: Dual-tendon antagonistic spool drive with 0.5 mm 7x7 stainless steel wire rope in 2 mm OD / 1 mm ID PTFE guide tubes, crimped ferrules, passing through neutral axis via split-pin pivots. Eliminates knot slippage and friction; prevents wrist motion cross-coupling. Cost: $26.00.
4. **Actuators (18 Total)**: 15x TowerPro MG90S metal-gear micro servos (fingers and thumb) + 3x MG996R metal-gear standard servos (wrist pitch, wrist yaw and forearm roll). The wrist moved from MG90S to MG996R because an MG90S could not hold the hand with 200 g at the fingertips (docs/decisions.md L2). Stocked globally, metal gears resist stripping, compact 13.4 g footprint for the MG90S, 11 kg·cm from an MG996R at 6 V. Cost: $68.00 in the original estimate of 17 + 1.
5. **Sensing & Estimation**: Open-loop forward kinematics and tendon Jacobian state estimator (Foundation Robotics) in firmware; 4x2 mm knuckle pockets for modular AS5600 / TMR magnetic encoders; co-printed 95A TPU high-friction fingertip pads. Robust baseline with zero-cost upgrade path. Cost: $0 electrical ($15.00 allocated for 0.5 kg TPU spool).
6. **Electronics & Drivers**: Raspberry Pi Pico (RP2040, 133 MHz dual-core, 2 MB Flash) over I2C to 2x PCA9685 16-channel 12-bit PWM drivers. High compute for kinematics, 32 hardware PWM channels, isolated servo power. Cost: $11.00.
7. **Power Supply & Cabling**: as built, a Mean Well LRS-200-5 trimmed to 5.5 V (36.4 A), since the LRS-100-6 the spec named (6.0 V, 16.6 A) does not exist (decisions E6); a signal-only ribbon cable clock spring with a separate 16 AWG power pair across the roll joint (E10); strict star-ground topology. Every servo stalled at once draws 21.9 A, so the supply covers stall transients with room to spare. Cost: $30.00 in the original estimate; the BOM has the real price.

---

## 4. Combined Design Specifications

### 4.1 System Targets
- **Degrees of Freedom**: 18 independently actuated DOF (12 fingers + 3 thumb + 2 wrist + 1 forearm roll).
- **Scale**: 1:1 human hand (190 mm wrist-to-fingertip, 85 mm palm breadth).
- **Manufacturing**: 100% printable on 220x220x250 mm hobby FDM printer (0.4 mm nozzle, PETG chassis, 95A TPU pads).
- **Parts Budget**: Ceiling **$600 USD**, raised from $300–$400 on 2026-11-18 because supply prices rose (docs/decisions.md D9). The confirmed real-price total is **$548.47 USD** (`bom/bom.csv`, totalled by `bom/total.py`). The $226.00 USD table in section 6 is the original estimate.

### 4.2 Joint and Actuator Map
- **J01–J03 (Index)**: MCP Ab/Adduct (MG90S, -15°..+15°), MCP Flex (MG90S, 0°..90°), PIP/DIP Flex (MG90S, 0°..100° PIP / 70° DIP).
- **J04–J06 (Middle)**: MCP Ab/Adduct (MG90S, -10°..+10°), MCP Flex (MG90S, 0°..90°), PIP/DIP Flex (MG90S, 0°..100° PIP / 70° DIP).
- **J07–J09 (Ring)**: MCP Ab/Adduct (MG90S, -15°..+15°), MCP Flex (MG90S, 0°..90°), PIP/DIP Flex (MG90S, 0°..100° PIP / 70° DIP).
- **J10–J12 (Pinky)**: MCP Ab/Adduct (MG90S, -20°..+20°), MCP Flex (MG90S, 0°..90°), PIP/DIP Flex (MG90S, 0°..100° PIP / 70° DIP).
- **J13–J15 (Thumb)**: CMC Opposition Rot (MG90S, 1:1.5 gear, 0°..90°), CMC Ab/Adduct (MG90S, 0°..60°), MCP/IP Flex (MG90S, 0°..80° MCP / 70° IP).
- **J16–J17 (Wrist)**: Pitch Flex/Ext (MG996R, 1.775 servo° per joint°, -45°..+45°), Yaw Deviation (MG996R, 3.197 servo° per joint°, -25°..+25°). Each MG996R drives its own spool in the forearm; the ratios are the tendon's moment arm over the spool radius (docs/decisions.md L2, L3; section 4.5).
- **J18 (Forearm)**: Roll Pronation/Supination (MG996R, direct drive + ribbon clock spring, -90°..+90°).

**Coupled multi-joint workspace (audit 2026-12-07, `HAND1-CAD-BOM-GUIDE-7`, `OPUS-R1-1`, `NEON-6`, `OPUS-R2-1`, `NEON-R2-4`):** Every joint is collision-free across its own full range and every built-in app preset clears on the real STLs and passes `cad.kinematics.self_collision_free(q)`, but independent per-joint limits (with no pairwise guard yet in firmware or `app/teleop.py`) admit four coupled self-collision zones verified by seeded 18-DOF sweeps in `tests/test_clash.py`: (1) full pinky curl (`pinky_mcp_flex = 90°` touches the palm above `98.3°` PIP (`98.38°` onset; clear `<= 98°` PIP or `<= 88°` MCP at `100°` PIP)), (2) adjacent fingers (abduction convergence `b_abd − a_abd` past `15°` for index/middle and middle/ring (`±7°` symmetric) or `20°` for ring/pinky (`±10°` symmetric), plus deeply curled distal tip crossover under the resting fan at `mcp >= 85°, pip = 65°–80°` or diverging abduction), (3) opposed thumb flexion from `thumb_cmc_rot = 9°` (`9.82°` exact FCL onset at `abd = 0°, mcp = 80°`) to `90°` into `palm` and `knuckle_index` (from `40°` upward; at `thumb_cmc_abd = 0°`, `thumb_mcp_flex <= 56°` clears; `thumb_cmc_abd >= 18°` clears full `80°` flex across all `thumb_cmc_rot`, whereas `16°` clears at `90°` only), and (4) thumb ↔ finger opposition (`thumb` vs `index`, plus `thumb` vs `middle` at low abduction and deep flexion), which can collide up to ~10 mm deep at any `thumb_cmc_abd` up to the `60°` maximum whenever thumb and index share their palmar workspace. Host software or teleoperation must guard multi-joint commands using `cad.kinematics.self_collision_free(q)` (pure-numpy 3D GJK on precomputed outer convex polytopes strictly containing every locked STL: mathematically zero false negatives against FCL, all 9 built-in presets accepted, ~6–8% false-positive rate / >92% clear-pose acceptance) or an FCL mesh check (see `docs/safety.md` section 3).

### 4.3 Power Budget
- **Rails**: Logic: 5.0 V DC (USB/buck, 0.2 A max); Servo Bus: 6.0 V DC regulated (Mean Well LRS-100-6).
- **Current**: Quiescent: 0.35 A (2.1 W); Nominal (6–8 active servos): 3.5–5.0 A (21–30 W); Max continuous grasp (5-finger grip): 8.5–10.0 A (51–60 W); Peak dynamic stall: 15.5 A (<500 ms, 93 W).
- **PSU Rating**: Mean Well LRS-100-6 delivers 6.0 V @ 16.6 A (99.6 W continuous, >105% trip protection).
- **Grounding**: 16 AWG silicone DC bus; star ground connecting PSU DC COM, PCA9685 ground planes, and RP2040 GND.
- **As built** (docs/decisions.md E6, L2): the figures above are the original budget for 17 MG90S and one MG996R on an LRS-100-6, which Mean Well does not make. The bus is 5.5 V from an LRS-200-5 (36.4 A at 5.5 V), and with MG996R on the wrist every servo stalled at once draws 21.9 A. Section 4.5 has the computed currents.

### 4.4 Key Dimensions & Named CAD Parameters
Centralized parameter file (`cad/parameters.py`):
```python
PALM_LENGTH, PALM_WIDTH, PALM_THICKNESS = 98.0, 84.0, 28.0  # Palm dimensions (mm)
WRIST_GIMBAL_OD, WRIST_TUNNEL_DIAMETER = 48.0, 16.0         # Wrist gimbal & aperture (mm)
FOREARM_LENGTH, FOREARM_DIAMETER = 175.0, 76.0              # Forearm envelope (mm)

INDEX_LENGTHS = [42.0, 24.0, 18.0]   # Phalanx lengths: Proximal, Intermediate, Distal
MIDDLE_LENGTHS = [46.0, 28.0, 20.0]
RING_LENGTHS = [41.0, 24.0, 18.0]
PINKY_LENGTHS = [32.0, 18.0, 15.0]
THUMB_LENGTHS = [36.0, 30.0, 22.0]  # Metacarpal, Proximal, Distal

TENDON_WIRE_DIAMETER = 0.5           # 7x7 stainless steel wire rope (mm)
PTFE_TUBE_OD, PTFE_TUBE_ID = 2.0, 1.0 # PTFE liner OD / ID (mm)
NEUTRAL_AXIS_GAP, PIVOT_PIN_DIAMETER = 4.2, 2.0 # Split-pin gap and pin dia (mm)
PIVOT_BEARING_OD, PIVOT_BEARING_ID, PIVOT_BEARING_W = 6.0, 3.0, 2.5 # MF63ZZ (mm)
SERVO_SPOOL_PCD, SERVO_SPOOL_GROOVE_W = 14.0, 1.2 # Spool PCD and groove (mm)
THUMB_GEAR_MODULE, THUMB_PINION_TEETH, THUMB_DRIVEN_TEETH = 0.8, 16, 24 # 1:1.5 gear
```

<!-- loads:begin (generated by tools/loads.py --write-spec, do not edit) -->

### 4.5 Loads

Computed by `tools/loads.py` from `cad/parameters.py` and the STL meshes (docs/decisions.md L1). `tests/test_loads.py` checks that this section matches the model and fails if any safety factor is below 1.0.

- **Servo and tendon:** MG90S stall torque 1.96 kg·cm at the 5.5 V bus, interpolated from TowerPro's datasheet (1.8 kg·cm at 4.8 V, 2.2 kg·cm at 6.6 V). On the 7.0 mm spool radius that is 27.4 N of tendon tension.
- **Continuous duty:** 50% of stall. The spec's 8.5 A continuous grasp baseline (section 4.3, pre-L2 17 MG90S) is 0.50 A each, against about 1.0 A at an MG90S's stall (section 2.1); with L2's two wrist MG996R, continuous grasp is 9.8 A below.

| Chain | Moment arm, MCP / PIP (mm) | Lever to tip, MCP / PIP (mm) | Fingertip force, stall (N) | Fingertip force, continuous (N) |
|---|---|---|---|---|
| index | 4.76 / 4.36 | 84.0 / 54.6 | 1.55 | 0.78 |
| middle | 5.00 / 4.57 | 94.0 / 62.0 | 1.46 | 0.73 |
| ring | 4.77 / 4.37 | 83.0 / 54.6 | 1.58 | 0.79 |
| pinky | 4.10 / 3.75 | 65.0 / 43.5 | 1.73 | 0.86 |
| thumb (CMC / MCP) | 5.84 / 5.30 | 88.0 / 71.2 | 1.82 | 0.91 |

- **Cross term** (decisions L5): each PIP's tendon pair, and the thumb's J15 pair, runs through the phalanx before its joint in channels at that phalanx's offset, so the flex joint before it (the MCP, the thumb's J14) winds the pair on or off by that arm. The firmware adds cross × (that joint's angle − its mid-range) to the servo, in servo degrees per degree: J03 +0.6803 from J02, J06 +0.7138 from J05, J09 +0.6817 from J08, J12 +0.5859 from J11, J15 -0.8340 from J14. Negative at J15: J14 rises on its extensor. Over both joints' ranges the servo travels up to 129.5° (J06) of its 180°.

- **Pinch** (thumb tip against index tip): 1.55 N at stall, 0.78 N continuous.
- **Whole-hand payload, rough:** 185 g at stall, 93 g continuous (friction grasp, friction coefficient 0.5 assumed, not measured).

- **Wrist servos:** wrist_pitch MG996R, wrist_yaw MG996R (decisions L2). MG996R stall torque 10.3 kg·cm at 5.5 V, interpolated from TowerPro's datasheet. Each wrist tendon's delivered torque uses its smallest moment arm over the joint range, less 5% of the rope's pull at each idler sheave the rope turns on (wrist_pitch 2, wrist_yaw 1; decisions M22).

| Wrist axis | Hand-side mass (g) | CoM lever (mm) | Fingertip lever (mm) | Torque needed with 200 g at the fingertips (N·m) | Spool radius (mm) | Tendon arm, travel / smallest (mm) | Tendon tension at stall (N) | Delivered, stall / continuous (N·m) | Safety factor, stall / continuous | Servo degrees per joint degree | Servo travel for the full range (°) | Margin at each end (°) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wrist_pitch | 289 | 87.1 | 216.0 | 0.671 | 11.75 | 20.9 / 20.9 | 86 | 1.623 / 0.812 | 2.42 / 1.21 | 1.775 | 159.8 | 10.1 |
| wrist_yaw | 279 | 90.8 | 216.3 | 0.673 | 10.30 | 32.9 / 30.3 | 98 | 2.834 / 1.417 | 4.21 / 2.11 | 3.197 | 159.8 | 10.1 |

- **Tendon rope** (decisions L4): a tendon's rated breaking strength must be at least 3 times its tension at servo stall. Ratings are Loos & Co's minimum breaking strength for 7x7 302/304 stainless cable, taken at the table row not thicker than the rope.

| Tendons | Servo | Rope (mm) | Rated breaking strength (N) | Tension at stall (N) | Safety factor |
|---|---|---|---|---|---|
| fingers and thumb, J01–J15 | MG90S | 0.5 | 156 | 27.4 | 5.68 |
| wrist_pitch | MG996R | 0.8 | 578 | 86.2 | 6.71 |
| wrist_yaw | MG996R | 0.8 | 578 | 98.4 | 5.88 |

- **Supply current:** peak stall 18.1 A (spec section 4.3's 15.5 A with the two wrist MG90S at 1.0 A swapped for MG996R at 2.3 A) and 9.8 A in a continuous grasp. Every servo stalled at once draws 21.9 A (15 MG90S at 1.0 A, 3 MG996R at 2.3 A). The LRS-200-5 delivers 36.4 A (200 W at 5.5 V, rated 40 A), which is 66% more than every servo stalled at once, against the 10% required (decisions E6). A 25 A fuse in the +V lead protects the wiring.

<!-- loads:end -->

---

## 5. Repository Layout for the Builder Agent
```
hand1/
├── README.md
├── docs/ (spec.md, assembly.md, wiring.md, calibration.md, safety.md)
├── cad/ (parameters.py, fingers.py, palm.py, thumb.py, wrist.py, forearm.py, build_all.py)
├── stl/ (index/, middle/, ring/, pinky/, thumb/, palm/, wrist/, forearm/)
├── bom/ (items.csv: Part, Qty, Category, Supplier, Link, Unit Price, Total)
├── firmware/ (CMakeLists.txt, config.h, src/main.cpp, src/pca9685.cpp, src/kinematics.cpp, src/calibration.hpp)
└── app/ (pyproject.toml, main.py, teleop.py, visualizer.py, presets/)
```

---

## 6. Bill of Materials (BOM) Estimate

| Part Description | Qty | Supplier / Stock Ref | Unit (USD) | Total (USD) |
|---|---|---|---|---|
| TowerPro MG90S Metal Gear Micro Servo | 17 | AliExpress / Amazon | $3.50 | $59.50 |
| TowerPro MG996R Metal Gear Standard Servo | 1 | AliExpress / Amazon | $8.50 | $8.50 |
| Raspberry Pi Pico (RP2040 Microcontroller) | 1 | Official Stockist | $4.00 | $4.00 |
| PCA9685 16-Channel 12-Bit PWM Driver Board | 2 | Generic / Amazon | $3.50 | $7.00 |
| Mean Well LRS-100-6 Switching PSU (6V 16.6A, 100W) | 1 | Mouser / DigiKey | $22.00 | $22.00 |
| 7x7 Stainless Steel Wire Rope (0.5 mm, 100 m spool) | 1 | AliExpress / McMaster | $12.00 | $12.00 |
| PTFE Guide Tubing (2 mm OD x 1 mm ID, 5 m) | 1 | Amazon / 3D Spares | $8.00 | $8.00 |
| Copper / Aluminum Crimp Ferrules (100 pk) | 1 | Hardware / Amazon | $6.00 | $6.00 |
| MF63ZZ Flanged Ball Bearings (3x6x2.5 mm, 50 pk) | 1 | Amazon / AliExpress | $16.00 | $16.00 |
| Hardened Steel Dowel Pins (2x10 mm & 3x14 mm, 50 pk) | 1 | McMaster / Amazon | $10.00 | $10.00 |
| M2 & M3 Screws & Brass Heat-Set Inserts Kit | 1 | Amazon / AliExpress | $16.00 | $16.00 |
| Stainless Steel Spring Assortment | 1 | Hardware / Amazon | $8.00 | $8.00 |
| PETG Filament (1.75 mm, 1 kg spool) | 1 | Polymaker / Overture | $18.00 | $18.00 |
| 95A TPU Filament (1.75 mm, 0.5 kg spool) | 1 | Polymaker / Overture | $15.00 | $15.00 |
| 16 AWG Silicone Wire, XT60, Ribbon Cable | 1 | Electronics Dist. | $16.00 | $16.00 |
| **Total Hardware Budget** | | | | **$226.00 USD** |

This table is the original estimate. The confirmed BOM, with stocked parts at prices checked on 2026-11-18, 2026-11-21 and 2026-12-01, is `bom/bom.csv`: **$548.47 USD**, within the $600 ceiling (docs/decisions.md D9). It uses an LRS-200-5 trimmed to 5.5 V, because Mean Well makes no LRS-100-6 and the supply must cover every servo stalled at once (E6). Sourcing follows docs/decisions.md D10: bare 0.5 mm 7x7 stainless rope (not nylon-coated bead wire), Beadalon #1 crimp tubes (0.8 mm hole, 1.3 mm OD), heat-set inserts sized for the 4.2 mm (M3) and 3.2 mm (M2) CAD holes, a bare Pico, 20 MG90S for spares, a second MG996R 2-pack for the wrist (L2), 0.8 mm rope with #2 crimp tubes, stocked No. 0 Type 316 stainless flat backing washers (McMaster-Carr 90107A001, 1.6 × 4.0 × 0.5 mm each, stacked 2-deep per seat) and 2 x 3 mm liners for the four wrist tendons (L4), and a bench test of every servo on arrival.

---

## 7. Automated Acceptance Checks (No Hardware Required)

1. **CAD Parameterized Generation & Export**: `python cad/build_all.py` runs headless via CadQuery; exports watertight STLs without Boolean kernel errors to `stl/`.
2. **Watertight Mesh Verification**: Automated script loads every generated `.stl`; asserts `mesh.is_watertight == True`, zero non-manifold edges, bounding box matches `cad/parameters.py`.
3. **BOM Verification & Budget Enforcement**: Automated parser verifies `bom/items.csv` has valid URLs, non-empty quantities, and `sum(Total) <= 600.00 USD` (raised from 400.00 on 2026-11-18, docs/decisions.md D9). Confirmed total: $548.47 USD.
4. **Firmware Compilation**: Headless GCC ARM toolchain compiles firmware (`cmake -B build firmware/ && cmake --build build`), generating `firmware.uf2` without errors.
5. **Simulated Kinematics & Collision Checks**: PyBullet / URDF simulation sweeps all 18 joints through min/max range of motion; asserts zero internal self-collisions between phalanges and guide tubes.
6. **Host App & Teleoperation Pipeline**: Test script runs `app/main.py --test-mode` against PyBullet simulation; asserts MediaPipe landmarks map to 18-DOF servo angles without NaN exceptions or comm drops.
