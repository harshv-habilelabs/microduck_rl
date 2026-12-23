# Waddle period and contact-cone check, 2026-12-21 (measured numbers only)

## 1. Contact model (pyramidal impratio 1 vs elliptic impratio 10)
- MuJoCo Warp: elliptic cone supported (runs, opt.cone=1). noslip: NotImplementedError (mujoco_warp/_src/io.py:123).
- Speed, CPU (Mac), stand env 256 envs: 1.10-1.14 s/step pyramidal vs 6.79-6.84 elliptic (6.0x).
  Zero-action rollout 64 envs x 1000 steps: 275 s vs 1889 s (6.9x). No GPU measurement.
- Zero-action stand, stage 1, 64 envs, 1000 steps, seed 0: pyramidal mean 838.6, 12 fell, 68 falls all episodes;
  elliptic 825.9, 12 fell, 45 falls.
- robot_regression (CPU deploy sim): identical except tip neck_0 back 8.0 -> 7.5, width neck_0 16.5 -> 16.0,
  still pitch -2.67 -> -3.18 (robot -3.39), still roll -1.20 -> -1.30, roll per hip roll 0.61 -> 0.62.
- Earlier: 2 N side push 10 s: pyramidal feet slide 132 mm and fall; elliptic 3.7 mm (contact_push.py).

## 2. Periodic segments (segs.json has every one)
See segs.py / segs.json. Period 0.8-1.0 s segments: chirps' 1.0-1.25 Hz part (air, Dec 20) and the 1 Hz
balance-probe sines (table; file names carry no date, servo_retarget.md dates the kpcmp fit 2026-12-19).

## 3. Comparisons
- Original stock walk (441tzs6d_3750) in the original's own CPU sim (orig_gait.py): no stepping at vx <= 0.2;
  vx 0.3: cycle 0.48 s (IQR 0.48-0.50), trunk roll peak 2.09 Hz, 8.7 deg p-p; vx 0.4: 0.50 s, 2.0 Hz, 9.0 deg.
- Our deploy sim, hip-roll sines (sim_rock.txt, rock2_lr.txt): roll response flat 0.4-3 Hz, no foot lift up to
  +-10 deg; side push gives no oscillation (sim_free.txt). Front/back ankle +-2.5 deg (rock2_fb.txt): pitch
  2.8 (0.5 Hz) -> 3.37 (0.8 Hz), falls at 0.9 Hz and above.
- Servo model vs robot at 1 Hz: sim_table.txt / sim_air.txt vs segs.json.
