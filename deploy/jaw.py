"""Jaw from a WAV's loudness, inside the harness (the robot speaks while it stands or walks; one program on the buses).

The jaw is the SCS0009 ID 11 on the head bus (/dev/ttyS5): 202 steps = closed, 170 = open (the colleague's talk.py).
It is not a policy joint: it never enters the observation.

Envelope (as talk.py does it): RMS in 20 ms windows; a quiet gate; level scaled to the clip's loud end (95th
percentile); fast open, slower close; then mapped to steps. Audio plays in a separate process (aplay / paplay /
ffplay); the jaw is timed from the moment the player starts plus the speaker latency (0.06 s wired, ~0.3 s Bluetooth).
Only numpy + the stdlib `wave` module.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import wave

import numpy as np

JAW_ID = 11
JAW_CLOSED, JAW_OPEN = 202, 170
WIN_S = 0.02
LATENCY_WIRED_S, LATENCY_BT_S = 0.06, 0.30
PLAYERS = (("aplay", ["aplay", "-q"]), ("paplay", ["paplay"]),
           ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]))


def read_wav(path):
    """(mono float samples in -1..1, sample rate). 8/16/32-bit PCM."""
    with wave.open(path, "rb") as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    if sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: {8 * sw}-bit samples not supported (use 16-bit PCM)")
    if ch > 1:
        x = x[: len(x) // ch * ch].reshape(-1, ch).mean(axis=1)
    return x, sr


def envelope(x, sr, win_s=WIN_S, gate=0.02, attack=0.7, release=0.25):
    """Jaw opening 0..1 per window. gate: RMS (full scale = 1) below which the jaw stays shut, also relative to the
    clip (10 % of its loud end). attack/release: smoothing per window when opening / closing."""
    n = max(1, int(round(win_s * sr)))
    k = len(x) // n
    if k == 0:
        return np.zeros(0)
    rms = np.sqrt(np.mean(x[: k * n].reshape(k, n) ** 2, axis=1))
    loud = float(np.percentile(rms, 95)) if k else 0.0
    g = max(gate, 0.1 * loud)
    if loud <= g:
        return np.zeros(k)
    lvl = np.clip((rms - g) / (loud - g), 0.0, 1.0)
    out = np.zeros(k)
    y = 0.0
    for i, v in enumerate(lvl):
        y += (attack if v > y else release) * (v - y)
        out[i] = y
    return out


def opening_to_steps(o):
    return int(round(JAW_CLOSED + float(np.clip(o, 0.0, 1.0)) * (JAW_OPEN - JAW_CLOSED)))


def find_player():
    for name, cmd in PLAYERS:
        if shutil.which(name):
            return cmd
    return None


class Talker:
    """One clip: start() launches the player; goal(now) = jaw steps for that moment (None once finished)."""

    def __init__(self, path, latency_s=LATENCY_WIRED_S, player=None, play=True):
        self.path = path
        x, sr = read_wav(path)
        self.env = envelope(x, sr)
        self.duration_s = len(self.env) * WIN_S
        self.latency_s = latency_s
        self.player = player if player is not None else (find_player() if play else None)
        self.play = play
        self.proc = None
        self.t0 = None
        self.done = False

    def start(self, now):
        if self.play:
            if self.player is None:
                raise RuntimeError("no audio player found (aplay, paplay or ffplay): install alsa-utils")
            self.proc = subprocess.Popen([*self.player, os.path.abspath(self.path)], stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.t0 = now + self.latency_s

    def goal(self, now):
        if self.t0 is None or self.done:
            return None
        i = int((now - self.t0) / WIN_S)
        if i < 0:
            return JAW_CLOSED
        if i >= len(self.env):
            self.done = True
            return JAW_CLOSED
        return opening_to_steps(self.env[i])

    def stop(self):
        self.done = True
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
