"""Real-time face tracking with the head: the robot turns (yaw 13) and tilts (pitch 14) its head to keep
your face in the middle of the camera picture.  Stop with Ctrl-C / pkill -f face_track.py (head re-centres).

Usage:  face_track.py            track faces (moves the head)
        face_track.py --dry      only detect + print, no movement
        face_track.py --probe    check whether the camera turns with the head (moves yaw +-10 deg once)

Camera: Pi Camera v2 on /dev/video0 (rkisp), mounted sideways -> frames turned 90 deg clockwise.
Only the Y (grey) plane of NV12 is used. Detection: OpenCV Haar frontal face on a 240x320 grey image.
Directions from head_pose.json stab signs: + deg = robot's LEFT (yaw) / nose UP (pitch)."""
import sys, time, json, signal, subprocess, threading
import numpy as np, cv2
sys.path.insert(0, '/home/radxa/robot_scripts')
from scs0009 import SCS0009

W, H, FPS = 640, 480, 30                   # sensor frame (before rotation)
DET_W = 240                                # detection image width after rotation (height 320)
YAW_LIM, PITCH_LIM = 45.0, 15.0            # deg around the straight head pose
KX, KY = 18.0, 10.0                        # deg per second per unit of normalised error (P gain)
DEAD = 0.06                                # no correction inside +-6 % of the picture centre
LOST_HOLD, RETURN_DPS = 1.5, 15.0          # hold this long after losing the face, then glide home
HD = 1024 / 300                            # SCS0009 units per degree

hp = json.load(open('/home/radxa/robot_scripts/head_pose.json'))
centre = json.load(open('/home/radxa/robot_scripts/head_pose_centered.json'))['pose']
REF = {i: int(centre[str(i)]) for i in (12, 13, 14)}
SG = {int(k): v for k, v in hp['stab']['sign'].items()}
DRY, PROBE = '--dry' in sys.argv, '--probe' in sys.argv

def cmd(sid, deg):                          # deg (+ left / + nose up) -> servo units
    p = REF[sid] + SG[sid] * deg * HD
    return round(max(190, min(595, p)) if sid == 14 else p)

class Camera:
    """GStreamer raw NV12 -> keep only the newest grey frame (no lag build-up)."""
    def __init__(self):
        self.p = subprocess.Popen(["gst-launch-1.0", "-q", "v4l2src", "device=/dev/video0", "!",
                                   "video/x-raw,format=NV12,width=%d,height=%d,framerate=%d/1" % (W, H, FPS), "!",
                                   "fdsink", "fd=1", "sync=false"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.frame, self.n, self.lock, self.ok = None, 0, threading.Lock(), True
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self):
        size, f = W * H * 3 // 2, self.p.stdout
        while self.ok:
            buf = bytearray()
            while len(buf) < size:
                chunk = f.read(size - len(buf))
                if not chunk: self.ok = False; return
                buf += chunk
            y = np.frombuffer(bytes(buf[:W * H]), np.uint8).reshape(H, W)
            with self.lock: self.frame, self.n = y, self.n + 1
    def get(self, last_n=-1, timeout=2.0):
        t = time.monotonic() + timeout
        while time.monotonic() < t:
            with self.lock:
                if self.frame is not None and self.n != last_n:
                    return np.ascontiguousarray(np.rot90(self.frame, -1)), self.n   # 90 deg clockwise
            time.sleep(0.005)
        raise RuntimeError("no camera frames")
    def close(self):
        self.ok = False; self.p.terminate()

run = True
def stop(*_):
    global run; run = False
signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)

det = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
cam = Camera()
img, n = cam.get(timeout=8)                 # first frame (ISP start-up)
for _ in range(10): img, n = cam.get(n)     # let auto-exposure settle
dh = round(img.shape[0] * DET_W / img.shape[1])
print(f"camera OK: upright frame {img.shape[1]}x{img.shape[0]}, detecting at {DET_W}x{dh}", flush=True)

with SCS0009('/dev/ttyS5') as h:
    if PROBE:
        def grab():
            g, _ = cam.get(); return cv2.resize(g, (DET_W, dh)).astype(np.float32)
        for i in (12, 13, 14): h.torque(i, True); h.move(i, REF[i], speed=150)
        time.sleep(1.0); a = grab()
        h.move(13, cmd(13, +10), speed=150); time.sleep(1.2); b = grab()
        h.move(13, REF[13], speed=150); time.sleep(1.0)
        (dx, dy), resp = cv2.phaseCorrelate(a, b)
        print(f"yaw +10 deg (robot's left) -> picture shifted dx {dx:+.1f} px, dy {dy:+.1f} px "
              f"(of {DET_W}), confidence {resp:.2f}", flush=True)
        print("camera turns WITH the head" if abs(dx) > 8 else "camera does NOT turn with the head (fixed on body)")
        cam.close(); sys.exit()

    yaw = pitch = 0.0
    if not DRY:
        for i in (12, 13, 14): h.torque(i, True); h.move(i, REF[i], speed=150)
        time.sleep(0.8)
    t_prev = t_seen = time.monotonic(); frames = found = 0; t_report = t_prev
    while run:
        try:
            g, n = cam.get(n)
        except RuntimeError:
            if not run: break                  # Ctrl-C also stops GStreamer: just finish
            raise
        small = cv2.equalizeHist(cv2.resize(g, (DET_W, dh), interpolation=cv2.INTER_AREA))  # fixes back-light
        faces = det.detectMultiScale(small, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
        now = time.monotonic(); dt = min(0.2, now - t_prev); t_prev = now; frames += 1
        if len(faces):
            x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])            # biggest face
            ex = (x + fw / 2) / DET_W * 2 - 1                                 # -1 left .. +1 right of picture
            ey = (y + fh / 2) / dh * 2 - 1                                    # -1 top .. +1 bottom
            found += 1; t_seen = now
            if abs(ex) > DEAD: yaw -= KX * ex * dt * 3                        # face right -> turn to robot's right
            if abs(ey) > DEAD: pitch -= KY * ey * dt * 3                      # face high -> nose up
        elif now - t_seen > LOST_HOLD:                                        # lost: glide back to centre
            step = RETURN_DPS * dt
            yaw -= max(-step, min(step, yaw)); pitch -= max(-step, min(step, pitch))
        yaw = max(-YAW_LIM, min(YAW_LIM, yaw)); pitch = max(-PITCH_LIM, min(PITCH_LIM, pitch))
        if not DRY:
            try:
                h.move(13, cmd(13, yaw), speed=500); h.move(14, cmd(14, pitch), speed=300)
            except Exception:                   # a stop signal can interrupt a serial write
                if not run: break
                raise
        if now - t_report >= 1.0:
            s = f"face at x {ex:+.2f} y {ey:+.2f} size {fw}px" if len(faces) else "no face"
            print(f"{frames / (now - t_report):4.1f} fps | {s} | head yaw {yaw:+5.1f} pitch {pitch:+5.1f}", flush=True)
            frames = 0; t_report = now
    if not DRY:
        for i in (12, 13, 14): h.move(i, REF[i], speed=150)
        time.sleep(0.8)
    cam.close()
    print("stopped, head back at centre", flush=True)
