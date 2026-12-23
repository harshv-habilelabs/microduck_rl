import json, mujoco, numpy as np, collections, sys, glob
sys.path.insert(0,'/private/tmp/claude-501/s/137930389786/scratchpad/bu/cad')
import measured_model as mm
B=json.load(open('~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/mass_budget/budget_ubec_rear.json'))
g=collections.defaultdict(float); c=collections.defaultdict(lambda: np.zeros(3))
for it in B['items']: g[it['body']]+=it['g']; c[it['body']]+=it['g']*np.array(it['pos_trunk_zero_mm'])
for f in sorted(glob.glob('/private/tmp/claude-501/s/137930389786/scratchpad/bu/robot/robot_*_nobatt.xml')):
    m=mujoco.MjModel.from_xml_path(f); d=mujoco.MjData(m); d.qpos[:]=0; d.qpos[3]=1; mujoco.mj_forward(m,d)
    t=m.body('trunk_base').id; R=d.xmat[t].reshape(3,3); p=d.xpos[t]; text=open(f).read()
    for b in ('neck_pitch','jaw_soft'):
        i=m.body(b).id; w=p+R@(c[b]/g[b]/1000); ipos=d.xmat[i].reshape(3,3).T@(w-d.xpos[i]); k=g[b]/1000/m.body_mass[i]
        text=mm._set_inertial(text,b,ipos,g[b]/1000,k)
    open(f,'w').write(text)
    m2=mujoco.MjModel.from_xml_path(f); print(f.split('/')[-1], round(m2.body_mass[1:].sum()*1000,1))
