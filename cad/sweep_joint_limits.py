"""Joint limits from the CAD: sweep each joint until real parts collide.

Each joint is turned, from the standing pose (HOME), in 0.5-2 deg steps. At each
angle, points sampled on every part that moves are tested for depth inside every
part that does not (solid voxel grid + distance transform of the real STL solids,
not the convex hulls MuJoCo collides). A joint stops when more than AREA mm2 of
surface is deeper than DEEP (0.5) mm inside another part. Bolted horn interfaces (within
R_HORN of the joint axis on the two bodies the joint connects) are excluded.

    python -I cad/sweep_joint_limits.py <asm_dir> <battery_dir> cad         src/mjlab_microduck/robot/microduck/robot_walk.xml <joint,joint,...> cad/joint_limits_sweep.json [<designer_head_dir>]

With the optional last argument the head is the designer's head (build_mjcf
--head designer); without it, the stand-in in cad/head/stl. Pass the XML built
from the same head. Designer-head SCS0009s are swept as the watertight vendor
solid at their fitted pose (their drawn meshes are open), and closed meshes
whose shells only touch (Bae Plate, Head Cover) get depth maps too.

Slow (tens of minutes per joint pair). Output feeds JOINT_LIMIT_SOURCE (legs) and
HEAD_LIMIT_SOURCE (neck_pitch, head_pitch, head_yaw, head_roll) in build_mjcf.py.
The neck and head parts are the neck servo (user CAD) and cad/head/stl.
"""
import sys, json, numpy as np, mujoco, trimesh
from pathlib import Path
from scipy import ndimage
sys.path.insert(0, sys.argv[3]); import build_mjcf as bm
ASM, BAT, XML = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[4]
PIT=0.5; DEEP=0.5; AREA=2.0; R_HORN=12.0; DENS=4.0   # mm, mm, mm2, mm, pts/mm2
# DEEP 0.5 (was 1.0 until 2026-12-09, with an unpadded distance transform, below):
# a printed wall is 1.5-2.5 mm thick, so no point can be more than ~1 mm inside it,
# and at 1.0 two crossing walls were invisible (Hip_Left through Body_Base_Plate at
# 28.5 deg of hip roll: 0 mm2 at DEEP 1.0, 55 mm2 at 0.5). 0.5 is one voxel: a
# point within ~0.25 mm of a surface never counts, so near-contacts (the hip-yaw
# bracket runs 0.16 mm under the base plate) do not either.
HEAD_DIR=sys.argv[7] if len(sys.argv)>7 else None
bm.use_head('designer' if HEAD_DIR else 'standin', HEAD_DIR)
m=mujoco.MjModel.from_xml_path(XML); d=mujoco.MjData(m)
get,_=bm.load_parts(ASM,BAT)
owner={}
for n in bm.TRUNK['printed']+bm.TRUNK['servos']+[bm.TRUNK['battery']]: owner[n]='trunk_base'
owner[bm.NECK_SERVO]=bm.NECK_BODY
for n,v in bm.head_design()['parts'].items():
    if v['kind']=='horn' or v['kind'] not in bm.LUMP_G: owner[n]=v['body']   # bought parts (lumped masses): no shape of record
for side,Sd in (('left','Left'),('right','Right')):
    for lb,rb,j,pr,sv in bm.LEG:
        for p in pr+sv: owner[p%Sd]= lb if side=='left' else rb
rng=np.random.default_rng(0); parts=[]
for name,body in owner.items():
    T=get(name)                                   # trunk frame mm, CAD pose
    if bm.head_design()['parts'].get(name,{}).get('kind')=='scs0009' and bm.mass_tris(name) is not None:
        T=bm.mass_tris(name)                      # designer head: vendor solid at the fitted pose
    if name in ('Shell_Motor_Cover_Left','Shell_Motor_Cover_Right'): T=bm.consistent_winding(T)
    tm=trimesh.Trimesh(vertices=T.reshape(-1,3),faces=np.arange(len(T)*3).reshape(-1,3)); tm.merge_vertices()
    a=tm.area_faces; n=int(a.sum()*DENS)+1; idx=rng.choice(len(a),n,p=a/a.sum())
    r1=np.sqrt(rng.random(n)); r2=rng.random(n); Tr=tm.triangles[idx]
    P=(1-r1)[:,None]*Tr[:,0]+(r1*(1-r2))[:,None]*Tr[:,1]+(r1*r2)[:,None]*Tr[:,2]
    grid=None
    _,ec=np.unique(tm.edges_sorted,axis=0,return_counts=True)
    closed=bool((ec>=2).all())                    # no open edge: shells may only touch (non-manifold)
    if (tm.is_watertight and tm.is_winding_consistent) or (HEAD_DIR and closed):
        # Pad with empty voxels before the distance transform: the voxel grid is cropped
        # to the part's bbox, and scipy's EDT does not treat outside the array as empty,
        # so unpadded, a 2 mm plate read up to 7.5 mm deep at its faces (Hip_MotorPlate,
        # Body_Base_Plate) and 0.2 mm near-contacts showed as collisions (2026-12-09).
        vg=tm.voxelized(PIT).fill(); D=ndimage.distance_transform_edt(np.pad(vg.matrix,1))[1:-1,1:-1,1:-1].astype(np.float32)*PIT
        grid=(vg,D)
    parts.append(dict(name=name,body=m.body(body).id,P=P,area_pt=a.sum()/n,grid=grid)); print('  part',name,len(P),'pts', 'depth map' if grid else 'surface only', flush=True)
print(len(parts),'parts;', sum(p['grid'] is not None for p in parts),'with depth maps (watertight)', flush=True)
def fk(q):
    d.qpos[:]=0; d.qpos[3]=1
    for k,v in q.items(): d.qpos[m.jnt_qposadr[m.joint(k).id]]=v
    mujoco.mj_kinematics(m,d); return d.xpos.copy()*1000, d.xmat.reshape(-1,3,3).copy()
X0,R0=fk({})
HP=0.3467   # HOME hip pitch (microduck_constants.HOME_HIP_PITCH)
HN=0.3491  # HOME neck_pitch / head_pitch (microduck_constants.HOME_FRAME)
HOME={'left_hip_pitch':HP,'right_hip_pitch':-HP,'left_ankle':-HP,'right_ankle':HP,'neck_pitch':HN,'head_pitch':HN}
def anc(b):
    o=[]
    while b>0: o.append(b); b=m.body_parentid[b]
    return o
def to_world(P,b,X,R):   # CAD-pose trunk-frame points of body b -> world at pose (X,R)
    return ((P-X0[b])@R0[b])@R[b].T+X[b]
def from_world(W,b,X,R):
    return ((W-X[b])@R[b])@R0[b].T+X0[b]
def pen(A,B,X,R,excl):
    if B['grid'] is None: return 0.0
    W=to_world(A['P'],A['body'],X,R); L=from_world(W,B['body'],X,R)
    vg,D=B['grid']; lo,hi=vg.bounds
    s=np.all((L>lo)&(L<hi),axis=1)
    if not s.any(): return 0.0
    idx=vg.points_to_indices(L[s]); ok=np.all((idx>=0)&(idx<np.array(D.shape)),axis=1)
    dep=np.zeros(len(idx),np.float32); dep[ok]=D[tuple(idx[ok].T)]
    deep=dep>DEEP
    if excl is not None and deep.any():
        c,ax=excl; r=W[s][deep]-c; r=r-np.outer(r@ax,ax); keep=np.linalg.norm(r,axis=1)>R_HORN
        return keep.sum()*A['area_pt']
    return deep.sum()*A['area_pt']
def collide(jn,q):
    X,R=fk({**HOME,jn:q}); j=m.joint(jn).id; jb=m.jnt_bodyid[j]
    mujoco.mj_kinematics(m,d); excl=(d.xanchor[j]*1000, d.xaxis[j].copy())
    mov=[p for p in parts if jb in anc(p['body'])]; sta=[p for p in parts if jb not in anc(p['body'])]
    out=[]
    for a in mov:
        for b in sta:
            adj=(a['body']==jb and b['body']==m.body_parentid[jb])
            ar=pen(a,b,X,R,excl if adj else None)+pen(b,a,X,R,excl if adj else None)
            if ar>0: out.append((a['name'],b['name'],round(float(ar),1)))
    return sorted(out,key=lambda x:-x[2])
res={}
for jn in sys.argv[5].split(','):
    base={**HOME}.get(jn,0.0); b0=collide(jn,base); lim={}
    for sg in (1,-1):
        hit=None; prev=0
        for deg in np.arange(2,182,2.0):
            c=collide(jn,base+sg*np.radians(deg))
            if sum(x[2] for x in c if (x[0],x[1]) not in {(y[0],y[1]) for y in b0})>=AREA or sum(x[2] for x in c)>=sum(x[2] for x in b0)+AREA:
                for dd in np.arange(deg-1.5,deg+0.01,0.5):   # refine
                    c2=collide(jn,base+sg*np.radians(dd))
                    if sum(x[2] for x in c2)>=sum(x[2] for x in b0)+AREA: hit=(float(dd),c2); break
                break
        lim[sg]=None if hit is None else dict(deg_from_home=hit[0], q=float(base+sg*np.radians(hit[0])), parts=hit[1][:3])
    res[jn]=dict(home=base, at_home=b0, plus=lim[1], minus=lim[-1])
    print(f"\n{jn} HOME {base:+.4f}  penetration at HOME: {b0}")
    for k,v in (('+',lim[1]),('-',lim[-1])):
        print(f"  {k}: " + ('free 180 deg' if v is None else f"collides {v['deg_from_home']:.1f} deg from HOME, q={v['q']:+.3f} rad: {v['parts']}"), flush=True)
json.dump(res,open(sys.argv[6],'w'),indent=1)
