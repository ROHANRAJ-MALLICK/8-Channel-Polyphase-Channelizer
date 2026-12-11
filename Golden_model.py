"""
channelizer_ref.py - 8-channel polyphase channelizer: golden model, fixed-point
study and stimulus generator (Phase-1 deliverable M2).

  python3 channelizer_ref.py all --out vectors     # everything
  python3 channelizer_ref.py gen|study|selfcheck|complexity

Spec: x = real int16, one frame per 8 samples (newest sample x[8m+7]),
 v_r = sat16(RHE(sum_j h[8j+r]*x[8(m-j)+7-r] / 2^15))      (FIR, exact accumulate)
 Y_k = sat16(RHE(FFT8(v)[k] / 8))                          (double-precision FFT)
Output order: for each frame, k = 0..7, each bin = (re, im).  x[n<0] = 0.
"""
import argparse, math, os, tempfile
from fractions import Fraction
import numpy as np

M, TAPS = 8, 4
L = M * TAPS
FIR_SHIFT = 15
S16_MIN, S16_MAX = -32768, 32767
SEED = 2026

# ------------------------------------------------------------------ numerics
def sat16(a):
    return np.clip(a, S16_MIN, S16_MAX)

def rshift_rhe(a, s):
    """Exact round-half-to-even of a / 2**s for an integer array (any sign)."""
    a = np.asarray(a, dtype=np.int64)
    q = a >> s                                   # floor
    r = a - (q << s)                             # remainder in [0, 2**s)
    half = 1 << (s - 1)
    return q + ((r > half) | ((r == half) & ((q & 1) == 1))).astype(np.int64)

def to_int16(x):
    """float -> int16 : round-half-even (np.rint) + saturation."""
    return sat16(np.rint(np.asarray(x, dtype=np.float64))).astype(np.int64)

# ------------------------------------------------------- prototype filters
def proto_lowpass(gain=4.0):
    """32-tap Hamming-windowed sinc, cutoff = half a channel width, Q1.15."""
    t = np.arange(L) - (L - 1) / 2.0
    fc = 1.0 / (2 * M)
    h = 2 * fc * np.sinc(2 * fc * t) * np.hamming(L)
    h = gain * h / h.sum()
    return np.clip(np.rint(h * 32768), S16_MIN, S16_MAX).astype(np.int64)

def proto_random(rng):                           # arbitrary, asymmetric, full range
    return rng.integers(S16_MIN, S16_MAX + 1, L).astype(np.int64)

def proto_extreme():                             # worst-case magnitudes (incl. -32768)
    return np.where(np.arange(L) % 3 == 0, S16_MIN, S16_MAX).astype(np.int64)

# ------------------------------------------------------------ golden model
def windows(x):
    """w[m, n] = x[8m+7-n] with zero history; returns (nf, 32) int64."""
    x = np.asarray(x, np.int64)
    nf = len(x) // M
    pad = np.concatenate([np.zeros(L, np.int64), x[:nf * M]])
    newest = L + M * np.arange(nf) + (M - 1)
    return pad[newest[:, None] - np.arange(L)[None, :]]

def polyphase_fir(x, h):
    """Exact integer FIR per branch -> (v[nf,8] int16-range, acc[nf,8] exact)."""
    w = windows(x)
    acc = (w * np.asarray(h, np.int64)[None, :]).reshape(-1, TAPS, M).sum(axis=1)
    return sat16(rshift_rhe(acc, FIR_SHIFT)), acc

def fft_ref(v):
    """Ideal stage: double-precision FFT, /8, round-half-even, saturate."""
    Y = np.fft.fft(v.astype(np.float64), axis=1) / M
    return to_int16(Y.real), to_int16(Y.imag)

def model(x, h):
    v, _ = polyphase_fir(x, h)
    re, im = fft_ref(v)
    return v, re, im                             # each (nf, 8)

def direct_form_float(x, h):
    """Un-quantised direct-form definition Y_k[m] = sum_n h[n] W^{kn} x[8m+7-n]."""
    W = np.exp(-2j * np.pi * np.outer(np.arange(M), np.arange(L)) / M)
    return (windows(x) * np.asarray(h)[None, :]) @ W.T / (2.0 ** FIR_SHIFT * M)

# ----------------------------------------------------- hardware FFT (bit-true)
def twiddle_const(T):
    return int(round(2 ** T / math.sqrt(2.0)))

def fft8_hw(v, T=14, F=0):
    """Bit-true integer model of the proposed real-input radix-2 DIF 8-pt FFT.
    Exact adders; only error sources: constant 1/sqrt2 ~ C/2^T and the product
    rounding to F fractional bits; final /8 round-half-even + saturate."""
    v = np.asarray(v, np.int64)
    C, sh = twiddle_const(T), T - F
    a, d = v[:, :4] + v[:, 4:], v[:, :4] - v[:, 4:]
    ep, em = d[:, 1] + d[:, 3], d[:, 1] - d[:, 3]                 # 18-bit pre-adds
    rnd = (1 << (sh - 1)) if sh > 0 else 0
    m1, m2 = (C * ep + rnd) >> sh, (C * em + rnd) >> sh           # c*(d1+d3), c*(d1-d3)
    u0, u1, u2, u3 = (a[:, 0] + a[:, 2]) << F, (a[:, 1] + a[:, 3]) << F, \
                     (a[:, 0] - a[:, 2]) << F, (a[:, 1] - a[:, 3]) << F
    d0, d2 = d[:, 0] << F, d[:, 2] << F
    Yr, Yi = np.zeros((len(v), M), np.int64), np.zeros((len(v), M), np.int64)
    Yr[:, 0], Yr[:, 4] = u0 + u1, u0 - u1                         # even bins
    Yr[:, 2], Yi[:, 2], Yr[:, 6], Yi[:, 6] = u2, -u3, u2, u3
    Yr[:, 1], Yi[:, 1] = d0 + m2, -d2 - m1                        # odd bins
    Yr[:, 3], Yi[:, 3] = d0 - m2, d2 - m1
    Yr[:, 5], Yi[:, 5] = d0 - m2, m1 - d2
    Yr[:, 7], Yi[:, 7] = d0 + m2, d2 + m1
    s = 3 + F
    return sat16(rshift_rhe(Yr, s)), sat16(rshift_rhe(Yi, s))

def error_bound(T, F=0):
    """Analytical worst case. Each output component contains exactly one product
    m = c*(d1 +/- d3), |d1 +/- d3| <= 2*65535. eps = pre-rounding error in output
    LSB; final integer deviation <= floor(eps + 1)  (|rnd(a)-rnd(b)| <= |a-b|+1)."""
    C = twiddle_const(T)
    delta = abs(C / 2.0 ** T - 1 / math.sqrt(2.0))
    eps = (131070 * delta + 2.0 ** (-F - 1)) / M
    return C, delta, eps, math.floor(eps + 1)

def random_frames(n, rng):
    """Uniform, extreme-valued and adversarial (|d1+-d3| = 131070) branch vectors."""
    u = rng.integers(S16_MIN, S16_MAX + 1, (n, M))
    e = rng.choice([S16_MIN, S16_MAX], (n, M))
    a = e.copy()                                   # d1 = d3 = +-65535, random d0, d2
    a[:, 1], a[:, 5], a[:, 3], a[:, 7] = S16_MAX, S16_MIN, S16_MAX, S16_MIN
    a[:, [0, 2, 4, 6]] = rng.integers(S16_MIN, S16_MAX + 1, (n, 4))
    b = a.copy()
    b[:, 3], b[:, 7] = S16_MIN, S16_MAX            # d1 = -d3 -> |d1-d3| = 131070
    return np.vstack([u, e, a, b])

def study(n=200000, Ts=range(6, 17), F=0):
    rng = np.random.default_rng(SEED)
    v = random_frames(n, rng)
    rr, ri = fft_ref(v)
    print(f"{'T':>2} {'C':>6} {'delta':>10} {'eps(LSB)':>9} {'guar.':>5} {'meas.max':>8}")
    for T in Ts:
        C, delta, eps, g = error_bound(T, F)
        hr, hi = fft8_hw(v, T, F)
        meas = max(np.abs(hr - rr).max(), np.abs(hi - ri).max())
        print(f"{T:>2} {C:>6} {delta:>10.3e} {eps:>9.3f} {g:>5} {meas:>8}")
    # width check of every intermediate for the selected design
    print("19-bit check: max |Y_int| =", int(np.abs(np.fft.fft(v, axis=1).real).max()))

# ------------------------------------------------------- stimulus generators
def gen_single_tone(k, n, amp=20000, phase=0.3):
    """Pure sine exactly at the centre of channel k: f = k/8 cycles/sample."""
    return to_int16(amp * np.cos(2 * np.pi * k * np.arange(n) / M + phase))

def gen_multi_tone(n, freqs=(0.125, 0.25, 0.3125, 0.4375), amp=6000):
    t = np.arange(n)
    return to_int16(sum(amp * np.sin(2 * np.pi * f * t + 0.7 * i) for i, f in enumerate(freqs)))

def gen_noisy(n, rng, noise_amp=1500):
    x = gen_multi_tone(n).astype(float) + rng.uniform(-noise_amp, noise_amp, n)
    return to_int16(x)

def gen_stress(n, rng):
    """Full-scale random samples (exercise saturation / worst-case widths)."""
    return rng.integers(S16_MIN, S16_MAX + 1, n).astype(np.int64)

# ---------------------------------------------------------------- hex file I/O
def write_samples(path, x):
    with open(path, "w") as f:
        f.writelines(f"{int(s) & 0xFFFF:04x}\n" for s in x)

def write_expected(path, re, im):
    with open(path, "w") as f:
        for m in range(re.shape[0]):
            for k in range(M):
                f.write(f"{int(re[m, k]) & 0xFFFF:04x}{int(im[m, k]) & 0xFFFF:04x}\n")

def read_samples(path):
    """Read int16 samples from a .hex file (4 hex digits per line, '//' comments ok)."""
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.split("//")[0].strip()
            if ln:
                s = int(ln, 16) & 0xFFFF
                out.append(s - 65536 if s & 0x8000 else s)
    return np.array(out, dtype=np.int64)

def read_expected(path):
    r, i = [], []
    for ln in open(path):
        ln = ln.strip()
        if ln:
            w = int(ln, 16)
            a, b = (w >> 16) & 0xFFFF, w & 0xFFFF
            r.append(a - 65536 if a & 0x8000 else a); i.append(b - 65536 if b & 0x8000 else b)
    return np.array(r).reshape(-1, M), np.array(i).reshape(-1, M)

def dump(folder, x, h):
    os.makedirs(folder, exist_ok=True)
    v, re, im = model(x, h)
    write_samples(os.path.join(folder, "stimulus.hex"), x)
    write_samples(os.path.join(folder, "coeffs.hex"), h)
    write_expected(os.path.join(folder, "expected-output.hex"), re, im)
    return v, re, im

def generate(out, frames=128):
    rng = np.random.default_rng(SEED)
    n, h = frames * M, proto_lowpass()
    tests = [(f"v1_single_tone_k{k}", gen_single_tone(k, n), h) for k in range(M)]
    tests += [("v2_multi_tone", gen_multi_tone(n), h), ("v3_multi_tone_noise", gen_noisy(n, rng), h),
              ("s1_fullscale_random_h", gen_stress(n, rng), proto_random(rng)),
              ("s2_extreme_h_x", np.where(np.arange(n) % 2 == 0, S16_MIN, S16_MAX).astype(np.int64), proto_extreme())]
    for name, x, hh in tests:
        v, re, im = dump(os.path.join(out, name), x, hh)
        if name.startswith("v1"):                        # V1 criterion: energy in bins k and 8-k
            k = int(name[-1])
            mag = np.hypot(re[3:], im[3:]).mean(axis=0)          # skip first 3 frames
            rest = np.delete(mag, [k, (M - k) % M]).max()
            assert min(mag[k], mag[(M - k) % M]) > 5 * rest, name
        print(f"{name:26s} frames={len(re):4d} max|v|={np.abs(v).max():6d} max|Y|={max(np.abs(re).max(), np.abs(im).max()):6d}")
    x = np.concatenate([t[1] for t in tests[:10]])        # combined regression stream (same h)
    dump(out, x, h)
    print(f"combined stimulus.hex / expected-output.hex written to {out}/ ({len(x)//M} frames)")

# ------------------------------------------------------------- self checks
def selfcheck():
    rng = np.random.default_rng(1)
    a = rng.integers(-2 ** 33, 2 ** 33, 20000); a[:50] = (np.arange(50) * 2 + 1) << 14   # incl. ties
    ref = [round(Fraction(int(i), 2 ** 15)) for i in a]
    assert np.array_equal(rshift_rhe(a, 15), np.array(ref)), "RHE mismatch"
    x, h = rng.integers(-8000, 8000, 4096), proto_lowpass()      # polyphase == direct form
    v, _ = polyphase_fir(x, h)
    err = np.abs(np.fft.fft(v.astype(float), axis=1) / M - direct_form_float(x, h)).max()
    assert err <= 0.5 + 1e-9, err
    v = random_frames(5000, rng)                                 # hw FFT algebra, infinite T
    hr, hi = fft8_hw(v, T=40, F=0)
    rr, ri = fft_ref(v)
    assert np.abs(hr - rr).max() <= 1 and np.abs(hi - ri).max() <= 1
    tmp = os.path.join(tempfile.gettempdir(), "_chan_t.hex")        # hex round trip
    xs = gen_noisy(1024, rng); write_samples(tmp, xs)
    assert np.array_equal(read_samples(tmp), xs)
    print(f"selfcheck PASS (polyphase vs direct form max diff {err:.3f} LSB)")

def complexity():
    gm, ga = M * L * 2, M * 2 * (L - 1)                          # generic real x complex taps
    tm = ta = 0
    for k in range(M):                                           # trivial-aware direct form
        re_t = sum((k * n) % 8 not in (2, 6) for n in range(L))  # taps touching the real acc.
        im_t = sum((k * n) % 8 not in (0, 4) for n in range(L))  # taps touching the imag acc.
        tm += L; ta += max(re_t - 1, 0) + max(im_t - 1, 0)
    fir_m, fir_a = M * TAPS, M * (TAPS - 1)                      # 8 branches x (4 mult, 3 add)
    gen = (fir_m + 4, fir_a + 48 + 4)      # 12 radix-2 butterflies (48 add) + 2 W8^{1,3} products
    opt = (fir_m + 2, fir_a + 20)          # real-input DIF: 8 + 6 (even) + 6 (odd) adds, 2 const mult
    print(f"A1 direct, generic      : {gm} mult {ga} add")
    print(f"A2 direct, trivial-aware: {tm} mult {ta} add")
    print(f"B1 polyphase+generic FFT: {gen[0]} mult {gen[1]} add")
    print(f"B2 polyphase+real FFT   : {opt[0]} mult {opt[1]} add")
    print(f"ratios A1/B2 {gm/opt[0]:.1f}x mult {ga/opt[1]:.1f}x add | A2/B2 {tm/opt[0]:.1f}x mult {ta/opt[1]:.1f}x add")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="all", choices=["all", "gen", "study", "selfcheck", "complexity"])
    ap.add_argument("--out", default="vectors")
    ap.add_argument("--frames", type=int, default=128)
    a = ap.parse_args()
    if a.cmd in ("all", "selfcheck"): selfcheck()
    if a.cmd in ("all", "complexity"): complexity()
    if a.cmd in ("all", "study"): study()
    if a.cmd in ("all", "gen"): generate(a.out, a.frames)