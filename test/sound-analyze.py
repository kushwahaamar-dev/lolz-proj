"""python3 test/sound-analyze.py in.wav out.png [title]
Spectrogram (log frequency), level over time and the numbers that matter for one rendered run."""
import sys, subprocess, re
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

path, png = sys.argv[1], sys.argv[2]
title = sys.argv[3] if len(sys.argv) > 3 else path
sr, x = wavfile.read(path)
x = x.astype(np.float64)
mono = x.mean(axis=1)

f, t, S = signal.spectrogram(mono, sr, nperseg=4096, noverlap=3584, window="hann")
db = 10 * np.log10(S + 1e-14)
fig, ax = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
m = (f >= 20) & (f <= 12000)
ax[0].pcolormesh(t, f[m], db[m], vmin=-120, vmax=-45, cmap="magma", shading="auto")
ax[0].set_yscale("log"); ax[0].set_ylim(20, 12000); ax[0].set_ylabel("Hz")
for hz in (150, 400):
    ax[0].axhline(hz, color="cyan", lw=0.5, ls="--")
ax[0].set_title(title + "  (cyan lines: 150 and 400 Hz, the band a phone speaker keeps)")
w = int(0.02 * sr)
env = np.sqrt(np.convolve(mono ** 2, np.ones(w) / w, mode="same"))
ax[1].plot(np.arange(len(mono)) / sr, 20 * np.log10(env + 1e-7), lw=0.8)
ax[1].set_ylim(-100, 0); ax[1].set_ylabel("dBFS, 20 ms rms"); ax[1].set_xlabel("seconds"); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(png, dpi=80)

def lufs(a):
    r = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    last = r[r.rfind("Summary:"):]
    g = lambda k: float(re.search(k + r":\s+(-?[\d.]+)", last).group(1))
    return g("I"), g("LRA"), g("Peak")
I, LRA, tp = lufs(x)
print(f"integrated {I} LUFS, range {LRA} LU, true peak {tp} dBTP, sample peak {20*np.log10(np.abs(x).max()):.1f} dBFS")

import json, os
ev = json.load(open(path.replace(".wav", ".json"))) if os.path.exists(path.replace(".wav", ".json")) else []
at = lambda k: next((e["at"] for e in ev if e["what"] == k), None)
sos = signal.butter(4, [180, 9000], "bandpass", fs=sr, output="sos")   # a small speaker: nothing below about 180 Hz
phone = np.stack([signal.sosfilt(sos, x[:, c]) for c in range(2)], 1).mean(axis=1)
def rms(a, t0, t1):
    seg = a[int(t0 * sr):int(t1 * sr)]
    return 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9)
def band(a, t0, t1, lo, hi):
    seg = a[int(t0 * sr):int(t1 * sr)]
    s = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1 / sr)
    return s[(fr >= lo) & (fr < hi)].sum() / s.sum()
b, tc, pu, rl, la, he = at("blue"), at("touch"), at("purple"), at("release"), at("landed"), at("healed")
spans = {}
if b and tc: spans["calling and joining"] = (b + 0.8, tc - 0.05)
if tc and pu: spans["hollow (touch to purple)"] = (tc + 0.03, pu)
if pu and rl: spans["held"] = (pu + 0.8, rl - 0.1)
if rl: spans["release, first 0.5 s"] = (rl, rl + 0.5)
if rl: spans["tail, 1.5 to 3 s after"] = (rl + 1.5, rl + 3)
print(f"{'phase':32s} {'full dB rms':>12s} {'phone dB rms':>13s} {'share 150-400 Hz':>17s} {'share under 150':>16s}")
for k, (t0, t1) in spans.items():
    print(f"{k:32s} {rms(mono, t0, t1):12.1f} {rms(phone, t0, t1):13.1f} {band(mono, t0, t1, 150, 400):17.2f} {band(mono, t0, t1, 0, 150):16.2f}")
