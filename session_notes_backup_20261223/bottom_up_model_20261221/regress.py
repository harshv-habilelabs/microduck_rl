"""robot_regression procedures on any model / pose / joint-zero offset.
  regress.py <tag> <scene.xml> <pose: friend|G> [--off joint=deg ...] [--necks -15,0,15] [--no-roll]
Offsets are MIRRORED: left joint +deg, right joint -deg (the pose's own sign convention), added to the physical pose."""
import sys, os, json, math, argparse, time
import numpy as np, mujoco
W='~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/md_cloud_wt'
sys.path.insert(0, W+'/scripts')
import robot_regression as rr
from mjlab_microduck.robot import microduck_constants as mc
ap=argparse.ArgumentParser(); ap.add_argument('tag'); ap.add_argument('scene'); ap.add_argument('pose')
ap.add_argument('--off', nargs='*', default=[]); ap.add_argument('--necks', default='-15,0,15'); ap.add_argument('--no-roll', action='store_true')
a=ap.parse_args()
G_DEG={'left_hip_pitch':52.60,'left_knee':84.68,'left_ankle':35.31,'right_hip_pitch':-54.71,'right_knee':-85.75,'right_ankle':-35.30}
pose=dict(mc.STAND_POSE_RAD)
if a.pose=='G': pose.update({k: math.radians(v) for k,v in G_DEG.items()})
offs={}
for o in a.off:
    j,v=o.split('='); offs[f'left_{j}']=math.radians(float(v)); offs[f'right_{j}']=-math.radians(float(v))
for k,v in offs.items(): pose[k]+=v

def flat_spawn(m, q):
    """trunk pitch at which the soles' lowest points are level fore-aft, and the trunk height that puts them on the floor"""
    d=mujoco.MjData(m); soles=[m.geom(f'{s}_foot_collision').id for s in ('left','right')]
    def verts(th):
        d.qpos[:]=0; d.qpos[3:7]=[math.cos(th/2),0,math.sin(th/2),0]
        for n,v in q.items(): d.qpos[m.jnt_qposadr[m.joint(n).id]]=v
        mujoco.mj_forward(m,d); out=[]
        for g in soles:
            mid=m.geom_dataid[g]; V=m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]]
            out.append((d.geom_xmat[g].reshape(3,3)@V.T).T+d.geom_xpos[g])
        return out
    best=None
    for th in np.radians(np.arange(-25,25,0.05)):
        L=verts(th)[0]; z=L[:,2]; low=L[z<z.min()+0.0015]
        span=np.ptp(low[:,0])                  # fore-aft length of the left sole's contact patch
        if best is None or span>best[0]+1e-9: best=(span,th)
    th=best[1]; zmin=min(v[:,2].min() for v in verts(th))
    return th, -zmin

class Sim(rr.StandSim):
    def __init__(self, scene):
        super().__init__(scene)
        self.pose=np.array([pose[n] for n in self.names])
        self.th, self.z = flat_spawn(self.m, {n: pose[n] for n in self.names})
        if a.pose=='friend' and not offs: self.th, self.z = mc.NOBATT_HOME_BASE_PITCH, mc.NOBATT_HOME_TRUNK_Z - 0.0005  # exactly the gate's spawn
        self.reset()
    def reset(self):
        if not hasattr(self,'th'): return super().reset()
        m,d=self.m,self.d; mujoco.mj_resetData(m,d)
        d.qpos[:3]=[0,0,self.z+0.0005]; d.qpos[3:7]=[math.cos(self.th/2),0,math.sin(self.th/2),0]
        d.qpos[self.qadr]=self.pose; mujoco.mj_forward(m,d)
        self.spawn_gap_mm=1000*self.lowest_sole_z()
        self.bam.reset(d.qpos); self.bam.q_target[:]=self.pose
        for c,_ in self.bam.parts:
            if hasattr(c,'last_ts'): c.last_ts=0.0
        self.delay=rr.ip.BamCommandDelay(rr.DELAY_STEPS, rr.DELAY_STEPS, seed=0); self.delay.reset(self.pose)
        self.q_cmd=self.pose.copy(); self.watch,self._fast=None,0
t0=time.time()
sim=Sim(a.scene)
necks=tuple(float(x) for x in a.necks.split(','))
res=dict(tag=a.tag, scene=a.scene.split('/')[-3:], pose=a.pose, offsets_deg={k: round(math.degrees(v),2) for k,v in offs.items()},
         spawn_pitch_deg=round(math.degrees(sim.th),2), spawn_trunk_z_mm=round(sim.z*1000,1))
res['tips']=rr.tip_windows(sim, necks)          # the gate's order: tips, still, roll
st=rr.still_pose(sim); res['still']={k: round(v,2) for k,v in st.items()}
if not a.no_roll: res['roll_per_hip_roll']=rr.roll_per_hip_roll(sim)
res['secs']=round(time.time()-t0)
print('RES '+json.dumps(res)); open(f'/private/tmp/claude-501/s/137930389786/scratchpad/bu/{a.tag}.json','w').write(json.dumps(res,indent=1))
