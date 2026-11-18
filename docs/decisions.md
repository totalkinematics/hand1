# Design decisions

This file records the choices made where `docs/spec.md` marks something UNKNOWN, leaves an option open, or conflicts with the build task. Each entry gives the choice and the reason for it.

All geometry, code and drawings in this repository are original. None of the four reference designs published files, so nothing was copied from them.

## Repository and tooling

| # | Topic | Spec says | Choice | Why |
|---|---|---|---|---|
| D1 | Python packaging | `app/pyproject.toml` | One `pyproject.toml` and `uv.lock` at the repo root, shared by `cad/`, `app/`, `bom/` and `tests/` | The build task asks for uv with a single project. One lockfile keeps CAD, app and tests on the same versions. |
| D2 | Python version | not stated | CPython 3.12 (`>=3.12,<3.13`) | CadQuery (OCP), python-fcl and VTK all ship arm64 macOS wheels for 3.12. |
| D3 | BOM file | `bom/items.csv` | `bom/bom.csv`, totalled by `bom/total.py` | The build task names `bom/bom.csv`. The columns cover both lists: Part, Qty, Category, Supplier, Link, Unit Price. Line totals are computed by the script, not stored, so they cannot drift from the unit prices. |
| D4 | Firmware build | CMake + pico-sdk, `firmware/CMakeLists.txt` | arduino-cli with the Earle Philhower `rp2040:rp2040` core, board `rpipico`. The sketch folder is `firmware/` (`firmware.ino`, `config.h`, `src/`). | The build task allows PlatformIO or arduino-cli. This Mac has no cmake or arm-none-eabi-gcc, but arduino-cli is installed and its RP2040 core fetches its own GCC and produces a `.uf2`. The spec's file names (`config.h`, `src/pca9685.cpp`, `src/kinematics.cpp`, `src/calibration.hpp`) are kept. |
| D5 | Collision simulation | PyBullet + URDF | trimesh `CollisionManager` (FCL backend) on the exported meshes, posed by the same forward kinematics the app uses | PyBullet has no CPython 3.12 arm64 wheel, so it cannot be locked here. FCL gives exact mesh-mesh contact on the real STL geometry, which is stricter than URDF primitive shapes. |
| D6 | Hand tracking | MediaPipe webcam landmarks | Landmark-to-joint retargeting (`app/teleop.py`) runs on any 21-point MediaPipe-format array. MediaPipe and the webcam are optional extras, not dependencies. The test uses synthetic landmark sets. | MediaPipe needs a camera and is not needed to prove the mapping. Keeping it optional means the checks run headless. |
| D7 | Budget gate | "$300–$400", actual $226 | The test asserts BOM total <= $400.00, the spec's ceiling | Spec section 7.3 states `sum(Total) <= 400.00`. |
| D8 | Project name | `tkhand` | `hand1` everywhere: README title, docs, pyproject project name, app window title, firmware identifier strings. The GitHub repo is `github.com/totalkinematics/hand1`. The local folder stays `/Users/tarushvkosgi/.t3/projects/tkhand`, so spec section 5 keeps that path. A test fails if `tkhand` appears anywhere except that folder path. | The owner renamed the project after the spec was written. |

## Mechanical

| # | Topic | Spec says | Choice | Why |
|---|---|---|---|---|
| M1 | Hand frame | not stated | Right hand. Origin on the wrist gimbal centre. +Z distal (towards the fingertips), +X radial (towards the thumb), +Y dorsal (back of the hand). Fingers flex towards -Y. | A single frame shared by CAD, kinematics, app and collision tests. |
| M2 | Servo dimensions | models given, sizes not | TowerPro MG90S: 22.8 x 12.2 x 28.5 mm body, 32.5 mm across the tabs. MG996R: 40.7 x 19.7 x 42.9 mm body, 54.0 mm across the tabs. Pockets get 0.3 mm clearance per side. | Nominal datasheet values. Clone servos vary by about ±0.3 mm, so measure your servos and edit `cad/parameters.py` before printing. |
| M3 | Servo placement | "forearm/palm" | All 17 MG90S sit in the forearm on a central spine plate: 5 tiers, 2 layers per side, 20 slots, 3 spare. The MG996R sits in a separate forearm base below the 175 mm forearm envelope and turns the whole forearm. | A 76 mm forearm cannot fit a radial ring of MG90S. A spine plate fits 4 per tier and keeps every tendon run straight to the wrist tunnel. |
| M4 | Return mechanism | UNKNOWN (Mahdi) | Antagonistic pair on every tendon joint: one spool carries flexor and extensor wound in opposite directions. Each finger also gets one light extension spring as backlash take-up. | Antagonistic pairs hold position both ways without spring preload fighting the servo. |
| M5 | Coupled PIP/DIP | "coupled" | A printed 4-bar link inside the intermediate phalanx drives the DIP from the PIP at a 0.7 ratio (100° PIP gives 70° DIP) | Matches the spec's 100°/70° ranges with no extra tendon. |
| M6 | Neutral finger splay | not stated | MCP abduction zero is a resting fan (index +11°, middle 0°, ring -11°, pinky -27°), and knuckles are staggered along Z | With fingers parallel at zero, adducting one finger by the spec range drives it into its neighbour. The fan keeps every finger clear of its neighbours at neutral across its full range. The values are tuned by the clash test. |
| M7 | Bearings | MF63ZZ listed, use UNKNOWN | MF63ZZ flanged bearings at the MCP flex, PIP and wrist gimbal pivots. Plain 2 mm pins in printed bores at the DIP and in the coupler links. | Bearings where load and cycle count are highest. Pins where space is tight. |
| M8 | Print orientation and fits | not stated | Pins 2.0 mm in 2.15 mm bores, bearing pockets +0.1 mm press fit, 0.3 mm sliding clearance, 1.0 mm axial gap between knuckles, M2/M3 brass heat-set inserts | Typical 0.4 mm nozzle PETG tolerances. All fit values live in `cad/parameters.py`. |
| M9 | Hand length | 190 mm wrist-to-fingertip, 98 mm palm, 94 mm middle finger | Measured from the palm's proximal face (the wrist crease), not the gimbal centre. The MCP axis sits 2 mm inside the palm's distal edge, so palm face to middle tip is 98 - 2 + 94 = 190 mm. The gimbal centre is 26 mm proximal of the crease, inside the wrist. A test checks the 190 mm. | The spec's palm and phalanx lengths only add up to 190 mm with the knuckle at the palm edge, which is where a human MCP head sits. |
| M10 | Finger joint layout | split-pin pivots, bearings at MCP and PIP | The child phalanx ends in a rounded tongue. The parent carries two 2.5 mm cheeks with a 1.0 mm axial gap each side, which holds the 0.6 mm MF63ZZ flange. The cheek webs run 45° dorsal-proximal from the axle, and the parent body stops short of the child's swept radius. That makes the joint collision-free over 0–100° flexion by construction. Tendons run in 1.2 mm bores at x = ±1.6 mm, and each anchor ends in a crimp-ferrule seat. | The geometry rules out clashes before any test runs. The clash test then confirms it on the meshes. |

## Electrical and firmware

| # | Topic | Spec says | Choice | Why |
|---|---|---|---|---|
| E1 | PWM driver addresses | 2x PCA9685 | Board A at 0x40 (J01–J16), board B at 0x41 (J17, J18, 14 spare). I2C0 on GP4 (SDA) and GP5 (SCL) at 400 kHz. PCA9685 OE on GP6, active low, pulled high by a 10 kΩ resistor so outputs are disabled at boot. | Fixed map shared by firmware, app and wiring guide. A hardware OE line gives an e-stop path that does not depend on I2C. |
| E2 | Command protocol | "serial" | Line-based ASCII over USB CDC at 115200 baud. Commands: `S <j> <deg>`, `P <18 deg values>`, `H` heartbeat, `X` stop, `E` enable, `Q` query, `L` list limits, `C` calibration. | Easy to drive by hand from a terminal and from the app. Specified in `docs/wiring.md`. |
| E3 | Command timeout | not stated | 300 ms with no valid command or heartbeat: every channel goes full-off and OE goes high. The motors stay off until an explicit `E`. The RP2040 hardware watchdog (1 s) resets a hung loop. | Fail-safe: a dropped USB cable or a crashed app releases the hand instead of holding a stall. |
| E4 | Joint limits | section 4.2 | Enforced twice. Firmware clamps every target to the joint's limits in `config.h`. The app clamps too. A test checks that `config.h` matches `cad/parameters.py`. | The firmware clamp protects the hardware against any host. The test keeps the copies in sync. |
| E5 | Motion rate | not stated | Each joint is slew-limited to 360°/s in firmware | Protects tendons and gears from step commands. MG90S no-load speed is about 600°/s at 6 V. |
