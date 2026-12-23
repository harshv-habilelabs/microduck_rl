import sys, math, json, numpy as np, mujoco
W='~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/md_cloud_wt'
sys.path.insert(0, W+'/scripts'); import robot_regression as rr
SQ={0:(0,0,0),1:(1.798,3.813,2.015),2:(3.414,7.248,3.834),3:(4.894,10.402,5.507),4:(6.268,13.335,7.067),5:(7.556,16.09,8.534),6:(8.771,18.698,9.926),7:(9.926,21.18,11.254),8:(11.028,23.555,12.527)}
def sq(mm):
    lo=int(math.floor(mm)); f=mm-lo; return (1-f)*np.array(SQ[lo])+f*np.array(SQ[min(8,lo+1)])
def fit(ph,x):
    A=np.c_[np.sin(ph),np.cos(ph),np.ones_like(ph)]; c,*_=np.linalg.lstsq(A,x,rcond=None); return math.hypot(c[0],c[1]), math.atan2(c[1],c[0])
CONE=None
def run(kind, f, secs=5.0, air=False, amp=None):
    sim=rr.StandSim(); m,d=sim.m,sim.d
    if CONE: m.opt.cone=1; m.opt.impratio=10
    sim.reset(); sim.hold(1.5)
    base=sim.q_cmd.copy(); J=sim.j
    def q_at(ph):
        q=base.copy()
        if kind=='squat':
            dd=np.radians(sq(4-2*math.cos(ph)))
            for k,n in enumerate(('hip_pitch','knee','ankle')): q[J('left_'+n)]+=dd[k]; q[J('right_'+n)]-=dd[k]
        elif kind=='sway_lr':
            a=math.radians(amp or 3.0); q[J('left_hip_roll')]+=a*math.sin(ph); q[J('right_hip_roll')]+=a*math.sin(ph)
        elif kind=='sway_fb':
            a=math.radians(2.5); q[J('left_ankle')]+=a*math.sin(ph); q[J('right_ankle')]-=a*math.sin(ph)
        elif kind.startswith('joint:'):
            q[J(kind[6:])]+=math.radians(amp)*math.sin(ph)
        return q
    # glide to start (1.2 s) like the probe
    q0=q_at(0.0); s0=sim.q_cmd.copy()
    for k in range(60): sim.tick(s0+(q0-s0)*(0.5-0.5*math.cos(math.pi*(k+1)/60)))
    pin=None
    if air:
        fj=m.jnt_qposadr[0]; pin=d.qpos[fj:fj+7].copy(); pin[2]+=0.05
    js={'squat':['left_hip_pitch','left_knee','left_ankle'],'sway_lr':['left_hip_roll','right_hip_roll'],'sway_fb':['left_ankle']}.get(kind,[kind[6:]] if kind.startswith('joint:') else [])
    C={n:[] for n in js}; Q={n:[] for n in js}; P=[]; R=[]; G=[]
    n=int(secs*50)
    for k in range(n):
        ph=2*math.pi*f*k/50; q=q_at(ph)
        if pin is not None: d.qpos[:7]=pin; d.qvel[:6]=0
        sim.tick(q)
        if pin is not None: d.qpos[:7]=pin; d.qvel[:6]=0
        for nn in js: C[nn].append(q[J(nn)]); Q[nn].append(d.qpos[sim.qadr[J(nn)]])
        p,r=sim.pitch_roll(); P.append(p); R.append(r)
    ph=2*math.pi*f*np.arange(n)/50; out=dict(kind=kind,f=f,air=air,amp=amp)
    for nn in js:
        c=np.degrees(C[nn]); qq=np.degrees(Q[nn]); ac,pc=fit(ph,c); aq,pq=fit(ph,qq)
        lag=math.degrees((pc-pq+math.pi)%(2*math.pi)-math.pi)
        out[nn]=dict(cmd=round(ac,2),meas=round(aq,2),gain=round(aq/ac,3),lag_ms=round(lag/360/f*1000,1),rms=round(float(np.sqrt(np.mean((c-qq)**2))),2))
    out['pitch_amp']=round(fit(ph,np.array(P))[0],2); out['roll_amp']=round(fit(ph,np.array(R))[0],2); out['fell']=bool(max(abs(np.array(P)).max(),abs(np.array(R)).max())>45)
    return out
if __name__=='__main__':
    which=sys.argv[1]
    if which=='table':
        for kind,fs in (('squat',(0.5,1.0,2.0)),('sway_lr',(0.5,1.0)),('sway_fb',(0.5,1.0))):
            for f in fs: print('RES',json.dumps(run(kind,f)),flush=True)
    elif which=='air':
        for j in ('left_hip_roll','left_hip_pitch','left_knee','left_ankle'):
            for a in (2.0,6.0): print('RES',json.dumps(run('joint:'+j,1.12,secs=4.0,air=True,amp=a)),flush=True)
    elif which=='rock':
        for f in (0.4,0.6,0.8,1.0,1.12,1.25,1.4,1.6,1.8,2.0,2.5,3.0):
            print('RES',json.dumps(run('sway_lr',f,secs=6.0)),flush=True)
    elif which=='free':
        # free rocking: tilt by a short sideways push, then watch roll
        sim=rr.StandSim(); m,d=sim.m,sim.d; sim.reset(); sim.hold(1.5); t=m.body('trunk_base').id
        for F in (1.0,2.0,3.0):
            sim.reset(); sim.hold(1.5); R=[]
            for k in range(250):
                d.xfrc_applied[t,1]=F if k<5 else 0.0; sim.tick(sim.q_cmd); R.append(sim.pitch_roll()[1])
            R=np.array(R); r=R[10:]-R[-50:].mean()
            zc=[i for i in range(1,len(r)) if (r[i-1]<0)!=(r[i]<0)]
            print('RES',json.dumps(dict(push_N=F,push_s=0.1,roll_peak=round(float(np.abs(r).max()),2),zero_crossings_s=[round((z+10)*0.02,2) for z in zc[:8]])),flush=True)
