"""Bottom-up model: build_mjcf with no MASS_CALIBRATION, no 300 W buck, UBECs 18 g at the rear of the torso,
and stage 2 reduced to the measured sole (no head mass/lever fit, no trunk CoM shift). Then the head body
(jaw_soft) gets the budget's mass and CoM (Driver 2 = FE-URT-1 12.5 g, speaker + amp 10 g)."""
import sys, json, re, importlib
S = '/private/tmp/claude-501/s/137930389786/scratchpad/bu'
sys.path.insert(0, S + '/cad')
import build_mjcf as b, measured_model as mm, numpy as np, mujoco
from pathlib import Path
b.MASS_CALIBRATION = None
b.BODY_ELEC.pop('elec_buck_300w')
def box(c, size): return tuple(np.array(c) - np.array(size) / 2), tuple(size)
lo, sz = box((-51.0, -6.0, 25.5), (10.0, 50.0, 17.0)); b.BODY_ELEC['elec_ubec_l'] = (18.0, lo, sz, 'budget: rear bay, 18 g')
lo, sz = box((-45.5, -5.0, 12.0), (17.0, 50.0, 10.0)); b.BODY_ELEC['elec_ubec_r'] = (18.0, lo, sz, 'budget: rear bay, 18 g')

def sole_only(xml: Path) -> dict:
    text = xml.read_text(); m = mujoco.MjModel.from_xml_path(str(xml)); d = mujoco.MjData(m)
    rep = {'file': xml.name}; mm._pose(m, d)
    for side in ('left', 'right'):
        T, span = mm.sole_mesh(m, d, side)
        mm._write_stl(xml.parent / 'assets' / mm.SOLE_MESH.format(side=side), T)
        old = f'<mesh name="cad_foot_{side}_hull" file="cad/cad_foot_{side}_sole.stl" />'
        assert old in text, old
        text = text.replace(old, f'<mesh name="cad_foot_{side}_hull" file="{mm.SOLE_MESH.format(side=side)}" />')
    text = text.replace('<mujoco model="microduck">', '<!-- BOTTOM-UP MASS MODEL (scratch, 2026-12-21): measured sole only; no calibration, no head fit, no CoM shift -->\n<mujoco model="microduck">', 1)
    xml.write_text(text); return rep
mm.apply = sole_only
sys.argv = ['build_mjcf.py', S + '/../../../../../..' if False else '~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/cad_inputs/asm_v3',
            '--no-battery', '--head-dir', '~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/cad_inputs/head',
            '--robot-dir', S + '/robot', '--report', S + '/build_report.json']
rc = b.main()
print('BUILD_RC', rc)
