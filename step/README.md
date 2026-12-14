# hand1 STEP files

These are the exact solids of every printed part, for any CAD or CAM tool: Fusion 360, SolidWorks, Onshape, FreeCAD. They are not converted from the STLs. `cad/build_all.py` writes them from the same CadQuery source in the same run as `stl/`, so the two always agree.

| File | What it holds |
|---|---|
| `hand1.step` | The whole hand and forearm at the home pose. Every printed part is placed by `cad/kinematics.py`. Each moving body is one component (`forearm_body`, `ring_body`, `hand_body`, `index_proximal_body` and so on), so you can add a joint at each one. The servos, the two forearm junction boards, the ribbon clock spring and the bench supply are nominal boxes, the same ones the clash check uses. The routed servo leads, supply wires and ribbon band are tubes named `cable <name>` (`cad/leads.json`, decisions E12) |
| `<group>/<part>.step` | One printed part. The folders match `stl/` |
| `manifest.csv` | Each part file with its print quantity, material, size and volume |

All files are in millimetres, in the hand frame of `cad/parameters.py`. Z runs along the forearm towards the fingers, and Y points out of the back of the hand.

## Open them in Fusion 360

1. Upload with **File > Open > Open from my computer**, or drag the file into a project in the Data Panel.
2. `hand1.step` arrives as an assembly with one component per moving body. Fusion opens a part file as a single body.
3. For CAM, open a part file directly. Its faces are real B-rep surfaces and need no mesh conversion.

## Change a part

Change it in `cad/`, not in your CAD tool. Every size is in `cad/parameters.py`. Then run `uv run python cad/build_all.py` and commit `stl/` and `step/` together. `tests/test_cad.py` fails if either folder is out of date.
