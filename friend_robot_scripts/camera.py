"""Robot camera (Pi Camera v2 / IMX219 on /dev/video0), always returned upright.
The camera is mounted sideways, so every frame is rotated 90 deg clockwise.

Command line:  python3 camera.py [out.png]      (default ~/camera/photo_<time>.png)
From code:     from camera import capture, save_png
               img = capture()                   # upright RGB numpy array, 1080 wide x 1920 tall
"""
import os, sys, subprocess, struct, tempfile, time, zlib
import numpy as np

DEV = "/dev/video0"
W, H = 1920, 1080          # sensor frame size (before rotation)
ROTATE_CW = 1              # quarter turns clockwise to make the picture upright


def capture(skip=30):
    """Take one photo and return it upright as an RGB uint8 array (height, width, 3).
    skip = frames thrown away first so auto exposure can settle."""
    fd, raw = tempfile.mkstemp(suffix=".nv12"); os.close(fd)
    try:
        subprocess.run(["v4l2-ctl", "-d", DEV,
                        "--set-fmt-video=width=%d,height=%d,pixelformat=NV12" % (W, H),
                        "--stream-mmap=3", "--stream-skip=%d" % skip, "--stream-count=1",
                        "--stream-to=" + raw], check=True, capture_output=True)
        d = np.fromfile(raw, np.uint8)
    finally:
        os.remove(raw)
    if d.size != W * H * 3 // 2:
        raise RuntimeError("camera returned %d bytes, expected %d" % (d.size, W * H * 3 // 2))
    return np.ascontiguousarray(np.rot90(nv12_to_rgb(d), -ROTATE_CW))


def nv12_to_rgb(d):
    Y = (d[:W * H].reshape(H, W).astype(np.float32) - 16) * 1.164
    uv = d[W * H:].reshape(H // 2, W // 2, 2).astype(np.float32).repeat(2, 0).repeat(2, 1)
    U, V = uv[..., 0] - 128, uv[..., 1] - 128
    rgb = np.stack([Y + 1.596 * V, Y - 0.392 * U - 0.813 * V, Y + 2.017 * U], -1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def save_png(img, path):
    """Write an RGB array as PNG (no PIL/OpenCV needed)."""
    h, w = img.shape[:2]
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))
    chunk = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 3)) + chunk(b"IEND", b""))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/camera/photo_%s.png" % time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    t = time.time()
    img = capture()
    save_png(img, out)
    print("saved %s (%dx%d upright) in %.1f s" % (out, img.shape[1], img.shape[0], time.time() - t))
