import json, mujoco, numpy as np, collections, sys
S='/private/tmp/claude-501/s/137930389786/scratchpad/bu'
B=json.load(open('~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/mass_budget/budget_ubec_rear.json'))
m=mujoco.MjModel.from_xml_path(sys.argv[1] if len(sys.argv)>1 else S+'/robot/robot_walk_backlash_nobatt.xml'); d=mujoco.MjData(m)
d.qpos[:]=0; d.qpos[3]=1; mujoco.mj_forward(m,d)
t=m.body('trunk_base').id; R=d.xmat[t].reshape(3,3); p=d.xpos[t]
g=collections.defaultdict(float); c=collections.defaultdict(lambda: np.zeros(3))
for it in B['items']: g[it['body']]+=it['g']; c[it['body']]+=it['g']*np.array(it['pos_trunk_zero_mm'])
tot_m=0; tot_c=np.zeros(3)
for b in g:
    i=m.body(b).id; cm=R.T@(d.xipos[i]-p)*1000; mg=m.body_mass[i]*1000
    cb=c[b]/g[b] if g[b] else cm
    print(f'{b:16s} model {mg:7.1f} g budget {g[b]:7.1f}   CoM model {np.round(cm,1)} budget {np.round(cb,1)}')
mt=m.body_mass[1:].sum(); com=(m.body_mass[1:,None]*d.xipos[1:]).sum(0)/mt
print('total model',round(mt*1000,1),'budget',B['result']['total_g'])
