import sys, json, math, numpy as np
sys.path.insert(0,'/private/tmp/claude-501/s/137930389786/scratchpad/waddle'); import simsine as ss
import robot_regression as rr
orig_tick=rr.StandSim.tick
LIFT=[]
def tick(self,q):
    orig_tick(self,q); m,d=self.m,self.d; fl=m.geom('floor').id; c=[0,0]
    for cc in d.contact[:d.ncon]:
        for s,g in enumerate(self.soles):
            if {cc.geom1,cc.geom2}=={g,fl}: c[s]=1
    LIFT.append(c)
rr.StandSim.tick=tick
mode=sys.argv[1]
fs=(0.6,0.8,1.0,1.12,1.25,1.5,2.0) if mode!='fb' else (0.5,0.6,0.7,0.8,0.9,1.0,1.12,1.25,1.5,2.0)
for amp in ((6.0,8.0,10.0) if mode=='lr' else (2.5,)):
    for f in fs:
        LIFT.clear(); r=ss.run('sway_lr' if mode=='lr' else 'sway_fb',f,secs=6.0,amp=amp)
        L=np.array(LIFT[-300:]); r['left_off']=round(float(1-L[:,0].mean()),2); r['right_off']=round(float(1-L[:,1].mean()),2)
        print('RES',json.dumps(dict(amp=amp,f=f,T=round(1/f,2),roll=r['roll_amp'],pitch=r['pitch_amp'],fell=r['fell'],left_off=r['left_off'],right_off=r['right_off'])),flush=True)
