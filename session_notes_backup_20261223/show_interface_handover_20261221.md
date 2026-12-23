# Show interface + coordinator: hand-over (2026-12-21)

Code: the show-interface session's own folder (showface/), with README.md and PROTOCOL.md. It is not in microduck_rl and not pushed anywhere.
Status: runs on the Mac. Local YuNet face detection, pinhole angles and distance, show screen at :8090,
coordinator sends cmd by UDP :5010 and reads state on :5011, kinematic stand-in robot (sim_bridge.py).

Numbers the robot side should know:
- Radxa IMX219: EFL 2.95 mm, 1.12 um pixels: f = 2634 px at full resolution, 514 px at 640x480 (full-FOV scaled). HFOV 63.8 deg, VFOV 50.2 deg.
  The 1920x1080 mode is a 1:1 crop, so f = 2634 px there. A scale photo would confirm this.
- Bearing is smoothed in the body frame using the head angle AT FRAME CAPTURE. The robot's state.head_yaw/pitch
  must be the measured neck angles, sent at >= 10 Hz. If it lags a lot, add t_capture to the camera stream.
- Closed loop on the demo scene: median pointing error 3.0 deg, 90th percentile 4.8 deg. Head slew 2 rad/s, turn <= 0.5 rad/s, walk locked by default.

Open, waiting on the user: what the "ozoo" voice/assistant service is; the colleague's vision API (name, endpoint, docs);
what the robot camera stream on the Radxa will be (MJPEG URL? RTSP?). Not tested: a real webcam through the browser
(macOS camera permission), and the real robot or MuJoCo.
