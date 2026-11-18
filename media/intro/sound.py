# CC0. Synthesized soundtrack for the Ojas brag clip: singing bowls + drone in D, 60 BPM grid.
import wave
import numpy as np

SR, DUR = 48000, 29.5
n = int(SR * DUR)
t = np.arange(n) / SR
rng = np.random.default_rng(7)
L = np.zeros(n); R = np.zeros(n)

def bowl(at, f0, gain, decay=9.0, mallet=0.012, pan=0.0):
    """Struck singing bowl: inharmonic partials, each a slowly beating detuned pair."""
    ratios = [1.0, 2.76, 5.40, 8.93, 13.34]
    amps = [1.0, 0.55, 0.28, 0.14, 0.06]
    decs = [decay, decay * .7, decay * .45, decay * .28, decay * .18]
    i0 = int(at * SR); tt = t[i0:] - at
    env_a = 1 - np.exp(-tt / mallet)
    sig = np.zeros_like(tt)
    for r, a, d in zip(ratios, amps, decs):
        f = f0 * r; beat = 0.35 + 0.15 * r
        sig += a * env_a * np.exp(-tt / d) * (np.sin(2 * np.pi * (f - beat / 2) * tt) + np.sin(2 * np.pi * (f + beat / 2) * tt + 1.3)) / 2
    sig *= gain
    L[i0:] += sig * (1 - pan) ; R[i0:] += sig * (1 + pan)

def drone(gain):
    sw = np.clip(t / 3.5, 0, 1) ** 2 * np.clip((DUR - t) / 2.5, 0, 1)
    lfo = 0.75 + 0.25 * np.sin(2 * np.pi * t / 8)
    d = (np.sin(2 * np.pi * 73.42 * t) + .6 * np.sin(2 * np.pi * 110.0 * t + .7) + .35 * np.sin(2 * np.pi * 146.83 * t + 1.9)
         + .12 * np.sin(2 * np.pi * 220.0 * t + .3))
    L[:] += gain * sw * lfo * d; R[:] += gain * sw * (1.5 - lfo) * np.roll(d, 37)

def breath(a, b, gain):
    i0, i1 = int(a * SR), int(b * SR); m = i1 - i0
    noise = rng.standard_normal(m)
    spec = np.fft.rfft(noise); fr = np.fft.rfftfreq(m, 1 / SR)
    spec *= np.exp(-((fr - 900) / 700) ** 2); x = np.fft.irfft(spec, m)
    env = np.sin(np.linspace(0, np.pi, m)) ** 2
    x = x / np.abs(x).max() * env * gain
    L[i0:i1] += x; R[i0:i1] += x[::-1] * .8 + x * .2

D3, A3, D4, A4, D5 = 146.83, 220.0, 293.66, 440.0, 587.33
drone(0.035)
breath(0.0, 0.9, 0.05)
bowl(0.5, D3, 0.30, decay=11)                 # logo
for at in (4.0, 8.0, 14.0, 20.0):            # scene cuts: small high bowls
    bowl(at, D5, 0.045, decay=3.5, mallet=.004, pan=(-.3 if at % 12 else .3))
bowl(10.5, A4, 0.06, decay=4, mallet=.006, pan=.2)    # confident answer
bowl(16.5, A3 * 1.0, 0.05, decay=5, mallet=.02, pan=-.2)  # unsure: softer, lower
bowl(17.0, D4 * 1.0, 0.03, decay=5, mallet=.02, pan=.2)
bowl(24.5, D3, 0.20, decay=9)                # call to action
bowl(26.5, D5, 0.03, decay=3, mallet=.004)

# room reverb: decaying filtered noise IR
ir_n = int(2.8 * SR); it = np.arange(ir_n) / SR
irL = rng.standard_normal(ir_n) * np.exp(-it / 0.75); irR = rng.standard_normal(ir_n) * np.exp(-it / 0.75)
for ir in (irL, irR):
    s = np.fft.rfft(ir); f = np.fft.rfftfreq(ir_n, 1 / SR); s *= 1 / (1 + (f / 4000) ** 2); ir[:] = np.fft.irfft(s, ir_n)
    ir /= np.sqrt((ir ** 2).sum())
def conv(x, h):
    m = len(x) + len(h); N = 1 << (m - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(h, N), N)[:len(x)]
wetL, wetR = conv(L, irL), conv(R, irR)
outL, outR = .78 * L + .32 * wetL, .78 * R + .32 * wetR
fade = np.clip((DUR - t) / 1.2, 0, 1); outL *= fade; outR *= fade
peak = max(np.abs(outL).max(), np.abs(outR).max()); g = 10 ** (-1.5 / 20) / peak
pcm = (np.stack([outL, outR], 1) * g * 32767).astype('<i2')
with wave.open('work/sound.wav', 'wb') as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
print('rms dBFS', 20 * np.log10(np.sqrt((pcm.astype(float) / 32767) ** 2).mean() ** .5 + 1e-9))
