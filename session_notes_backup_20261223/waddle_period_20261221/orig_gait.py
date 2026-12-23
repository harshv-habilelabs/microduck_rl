import sys, os, math, json, numpy as np
O=sys.argv[1]; ONNX=sys.argv[2]; os.chdir(O)
sys.path.insert(0, O+'/src'); sys.path.insert(0, O+'/scripts')
import mujoco, infer_policy as ip
assert 'duck_sim_original' in ip.__file__
def run(vx, vy=0.0, wz=0.0, secs=14.0):
    bm=ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0)
    m,d,bc,_=ip.load_mujoco_with_bam(ip.MICRODUCK_XML, bm, 0.005, 0.1, ip.BAM_VIN_MIN, per_joint_motors=ip.BAM_PER_JOINT_MOTORS)
    import mjlab_microduck; assert 'duck_sim_original' in mjlab_microduck.__file__
    p=ip.PolicyInference(m,d,bam_ctrl=bc,walking_onnx_path=ONNX,use_projected_gravity=True,new_cmd_obs=True)
    p.set_vel_cmd(vx,vy,wz)
    fj=m.joint('trunk_base_freejoint').id; a=m.jnt_qposadr[fj]
    d.qpos[a:a+3]=[0,0,0.125]; d.qpos[a+3:a+7]=[1,0,0,0]
    for i,qi in enumerate(p.joint_qpos_indices): d.qpos[qi]=p.default_pose[i]
    bc.reset(d.qpos); p.bam_delay=ip.BamCommandDelay(ip.BAM_DELAY_MIN_LAG, ip.BAM_DELAY_MAX_LAG); p.bam_delay.reset(p.default_pose)
    p.set_position_targets(p.default_pose); mujoco.mj_forward(m,d)
    floor=m.geom('floor').id; feet=[m.geom(n).id for n in ('left_foot_collision','right_foot_collision')]
    tb=m.body('trunk_base').id; L=[]
    for k in range(int(secs*50)):
        act=p.infer(); p.apply_action(act)
        for _ in range(4):
            p.bam_delay.apply(bc); bc.update(); mujoco.mj_step(m,d)
        c=[0,0]
        for cc in d.contact[:d.ncon]:
            for s,g in enumerate(feet):
                if (cc.geom1==g and cc.geom2==floor) or (cc.geom2==g and cc.geom1==floor): c[s]=1
        R=d.xmat[tb].reshape(3,3); roll=math.degrees(math.atan2(R[2,1],R[2,2])); pitch=math.degrees(math.asin(-R[2,0]))
        L.append((k*0.02,c[0],c[1],roll,pitch,d.xpos[tb][0],d.xpos[tb][1],d.xpos[tb][2]))
    L=np.array(L); W=L[L[:,0]>=3.0]
    td=[W[i,0] for i in range(1,len(W)) if W[i,1]==1 and W[i-1,1]==0]   # left touchdowns
    per=np.diff(td)
    r=W[:,3]-W[:,3].mean(); F=np.fft.rfftfreq(len(r),0.02); P=np.abs(np.fft.rfft(r)); fr=F[1:][np.argmax(P[1:])]
    up=bool(L[-1,7]>0.08)
    return dict(cmd=[vx,vy,wz], upright=up, left_touchdowns=len(td), gait_period_median_s=round(float(np.median(per)),3) if len(per) else None,
                gait_period_iqr=[round(float(x),3) for x in np.percentile(per,[25,75])] if len(per) else None,
                roll_peak_hz=round(float(fr),3), roll_period_s=round(1/fr,3) if fr>0 else None, roll_pp_deg=round(float(np.ptp(r)),2),
                double_support_frac=round(float(np.mean((W[:,1]==1)&(W[:,2]==1))),2), lateral_sway_pp_mm=round(float(np.ptp(W[:,6]-np.polyval(np.polyfit(W[:,0],W[:,6],1),W[:,0])))*1000,1),
                speed_mps=round(float((W[-1,5]-W[0,5])/(W[-1,0]-W[0,0])),3))
for vx in (0.2,0.3,0.4):
    print('RES',json.dumps(run(vx)),flush=True)
