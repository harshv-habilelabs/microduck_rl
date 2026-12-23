import csv, math, re, sys, json, numpy as np
W='~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/microduck_rl/'
LEGS=['left_hip_yaw','left_hip_roll','left_hip_pitch','left_knee','left_ankle','neck_pitch','right_hip_yaw','right_hip_roll','right_hip_pitch','right_knee','right_ankle']
def fit(ph, x):
    A=np.c_[np.sin(ph),np.cos(ph),np.ones_like(ph)]; c,*_=np.linalg.lstsq(A,x,rcond=None)
    return math.hypot(c[0],c[1]), math.atan2(c[1],c[0])
def track(t, ph, f, cmd, q):
    ac,pc=fit(ph,cmd); aq,pq=fit(ph,q)
    lag=math.degrees((pc-pq+math.pi)%(2*math.pi)-math.pi)
    return dict(cmd_amp=round(ac,2), meas_amp=round(aq,2), gain=round(aq/ac,3) if ac>1e-6 else None,
                lag_deg=round(lag,1), lag_ms=round(lag/360/f*1000,1), rms_err=round(float(np.sqrt(np.mean((cmd-q)**2))),2))
out=[]
# ---------- Dec 20 characterisation chirps (air) and squats (table)
def load_char(stamp):
    r=csv.reader(open(W+f'robot_logs/char_{stamp}_full.csv')); h=next(r); I={k:i for i,k in enumerate(h)}
    return I,[x for x in r]
for stamp in ('20261220_144029','20261220_151135'):
    I,rows=load_char(stamp)
    labs=[x[I['label']] for x in rows]
    for lab in dict.fromkeys(labs):
        m=re.search(r'(\S+) chirp ([\d.]+)deg ([\d.]+)-([\d.]+)Hz$',lab); sq=re.match(r'squat (\w+) ([\d.]+)s',lab)
        if not (m or sq): continue
        R=[x for x in rows if x[I['label']]==lab]
        t=np.array([float(x[I['t_read']]) for x in R]); t=t-t[0]+0.02
        gb=np.array([[float(x[I[f'g_body_{a}']] or 'nan') for a in 'xyz'] for x in R])
        gy=np.degrees(np.array([[float(x[I[f'gyr_{a}']] or 'nan') for a in 'xyz'] for x in R]))
        pitch=np.degrees(np.arctan2(gb[:,0],-gb[:,2])); roll=np.degrees(np.arctan2(gb[:,1],-gb[:,2]))
        if m:
            j,amp,f0,f1=m.group(1),float(m.group(2)),float(m.group(3)),float(m.group(4)); secs=15.0 if f1==5 else 10.0
            k=math.log(f1/f0)/secs; ph=2*math.pi*f0*(np.exp(k*t)-1)/k; finst=f0*np.exp(k*t)
            where='air (held by the trunk)'
            windows=[(lo,hi) for lo,hi in ((0.5,0.75),(0.75,1.0),(1.0,1.25),(1.25,1.6),(1.6,2.5),(2.5,5.0))]
            js=[j]
        else:
            period=float(sq.group(2)); f=1/period; ph=2*math.pi*f*t-math.pi/2; finst=np.full_like(t,f); where='table (soles flat)'
            windows=[(f-1e-6,f+1e-6)]; js=['left_hip_pitch','left_knee','left_ankle','right_hip_pitch','right_knee','right_ankle']; amp=None
        for lo,hi in windows:
            w=(finst>=lo)&(finst<=hi)
            if w.sum()<10: continue
            fm=float(np.exp(np.mean(np.log(finst[w]))))
            rec=dict(src=f'char_{stamp}', seg=lab, where=where, band_hz=[round(lo,2),round(hi,2)], period_s=round(1/fm,2), n=int(w.sum()),
                     marked=bool(0.8<=1/hi-1e-9 and 1/lo<=1.0+1e-9) if m else bool(0.8<=1/fm<=1.0))
            rec['joints']={jj:track(t[w],ph[w],fm,np.array([float(x[I['cmd_'+jj]]) for x in R])[w],np.array([float(x[I['q_'+jj]]) for x in R])[w]) for jj in js if 'cmd_'+jj in I}
            rec['imu']=dict(pitch_pp=round(float(np.ptp(pitch[w])),2),roll_pp=round(float(np.ptp(roll[w])),2),
                            gyro_rms_dps=[round(float(np.sqrt(np.nanmean(gy[w,a]**2))),1) for a in range(3)])
            out.append(rec)
# ---------- balance probe sines (table)
import glob, os
for fn in sorted(glob.glob(W+'deploy/balance_probe_*.csv')):
    r=csv.reader(open(fn)); h=next(r); I={k:i for i,k in enumerate(h)}; rows=list(r)
    for step in dict.fromkeys(x[I['step']] for x in rows):
        m=re.search(r'([\d.]+)Hz',step); test=[x[I['test']] for x in rows if x[I['step']]==step][0]
        if not m or step.startswith('to_'): continue
        f=float(m.group(1)); R=[x for x in rows if x[I['step']]==step]
        t=np.array([float(x[I['t']]) for x in R]); t=t-t[0]; ph=2*math.pi*f*np.arange(len(R))/50
        kind='squat 2-6 mm' if ('squat' in step or test in('sine','kpcmp')) else ('sway_lr hip rolls ±3°' if 'sway_lr' in step else 'sway_fb ankles ±2.5°')
        js={'squat 2-6 mm':['left_hip_pitch','left_knee','left_ankle','right_hip_pitch','right_knee','right_ankle'],
            'sway_lr hip rolls ±3°':['left_hip_roll','right_hip_roll'],'sway_fb ankles ±2.5°':['left_ankle','right_ankle']}[kind]
        rec=dict(src=os.path.basename(fn), seg=f'{test} {step}', kind=kind, where='table (standing)', period_s=round(1/f,2), n=len(R),
                 marked=bool(0.8<=1/f<=1.0), dur_s=round(len(R)/50,1))
        rec['joints']={j:track(t,ph,f,np.degrees([float(x[I['cmd_'+j]]) for x in R]),np.degrees([float(x[I['q_'+j]]) for x in R])) for j in js}
        P=np.array([float(x[I['pitch']]) for x in R]); Rr=np.array([float(x[I['roll']]) for x in R])
        G=np.degrees(np.array([[float(x[I[a]]) for a in ('gx','gy','gz')] for x in R]))
        rec['imu']=dict(pitch_pp=round(float(np.ptp(P)),2),roll_pp=round(float(np.ptp(Rr)),2),
                        pitch_amp=round(fit(ph,P)[0],2),roll_amp=round(fit(ph,Rr)[0],2),
                        gyro_rms_dps=[round(float(np.sqrt(np.mean(G[:,a]**2))),1) for a in range(3)])
        out.append(rec)
json.dump(out,open(sys.argv[1],'w'),indent=1)
print(len(out),'records')
