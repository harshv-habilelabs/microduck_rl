import sys, math, json, numpy as np, mujoco
W='~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/md_cloud_wt'
sys.path.insert(0, W+'/scripts'); import robot_regression as rr
def run(label, F=2.0, secs=10.0, cone=None, impratio=None, noslip=None, mu=None, ramp=False):
    sim=rr.StandSim(); m,d=sim.m,sim.d
    if cone is not None: m.opt.cone=cone
    if impratio is not None: m.opt.impratio=impratio
    if noslip is not None: m.opt.noslip_iterations=noslip
    if mu is not None:
        for n in ('left_foot_collision','right_foot_collision','floor'): m.geom_friction[m.geom(n).id][0]=mu
    sim.reset(); sim.hold(2.0)
    t=m.body('trunk_base').id; feet=[m.body(b).id for b in ('ankle_left','ankle_right')]
    p0=d.xpos[t].copy(); f0=[d.xpos[i].copy() for i in feet]
    def yaw(): R=d.xmat[t].reshape(3,3); return math.degrees(math.atan2(R[1,0],R[0,0]))
    y0=yaw(); slip_at=None; hist=[]
    n=round(secs*50)
    for k in range(n):
        f=F*(k+1)/n if ramp else F
        d.xfrc_applied[t,:]=0; d.xfrc_applied[t,1]=f          # sideways (+y), at the trunk CoM
        sim.tick(sim.q_cmd)
        fd=np.mean([np.linalg.norm((d.xpos[i]-f0[j])[:2]) for j,i in enumerate(feet)])*1000
        hist.append((f,fd))
        if ramp and slip_at is None and fd>2.0: slip_at=round(f,2)
        if abs(sim.pitch_roll()[1])>45: break
    d.xfrc_applied[t,:]=0
    p,r=sim.pitch_roll()
    out=dict(label=label,F=F,ramp=ramp,trunk_xy_mm=round(float(np.linalg.norm((d.xpos[t]-p0)[:2])*1000),1),
             feet_slide_mm=round(hist[-1][1],1),yaw_deg=round(yaw()-y0,1),roll_deg=round(r,1),
             slip_at_N=slip_at, mg_N=round(float(m.body_subtreemass[1]*9.81),2))
    print('RES',json.dumps(out),flush=True)
for args in [dict(label='as is (pyramidal, impratio 1, mu 1.0)'),
             dict(label='mu 0.6 (DR low end)',mu=0.6),
             dict(label='elliptic cone, impratio 10',cone=1,impratio=10),
             dict(label='noslip 10',noslip=10),
             dict(label='ramp 0->6 N over 30 s, as is',F=6.0,secs=30.0,ramp=True),
             dict(label='ramp 0->6 N, elliptic impratio 10',F=6.0,secs=30.0,ramp=True,cone=1,impratio=10)]:
    run(**args)
