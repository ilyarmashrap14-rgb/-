#!/usr/bin/env python3
"""realmadrid: kw_render үстінен «кәсіби» субтитр (караоке, жиекті, БАС ӘРІП) + кино SFX (whoosh / impact / boom / braam).
Қолдану (жоба папкасында): python3 -W ignore pro.py 1 [--test t1 t2 ...]
"""
import os, sys, wave
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.environ['E'])
import kw_render as K
R = K.R
SR = R.SR

# ---------------- субтитр ----------------
SUB_SIZE, SUB_MAXW, STROKE = 74, 860, 7
YEL = (255, 214, 0)
WT = {}            # карточка басы -> сөздердің шығыс уақыттары

_mk = R.make_cards
def make_cards(toks, brk, t, total, keys):
    cards = _mk(toks, brk, t, total, keys)
    i = 0
    for c in cards:
        n = len(c[2]); WT[c[0]] = list(t[i:i + n]); i += n
    return cards
R.make_cards = make_cards

def up(w): return w.upper()

_sc = {}
def sub_img(words, active):
    key = (words, active)
    if key in _sc: return _sc[key]
    size = SUB_SIZE
    while True:
        f = R.font('Black', size); sp = f.getlength(' ')
        ws = [up(w) for w, _ in words]; wid = [f.getlength(w) for w in ws]
        tw = sum(wid) + sp * (len(ws) - 1)
        if tw <= SUB_MAXW or size <= 50: break
        size -= 2
    pad = 40
    im = Image.new('RGBA', (int(tw + pad * 2), int(size * 1.25 + pad * 2)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im); x = pad
    for k, (w, ww) in enumerate(zip(ws, wid)):
        col = YEL if k == active else (255, 255, 255)
        d.text((x, pad), w, font=f, fill=col + (255,), stroke_width=STROKE, stroke_fill=(0, 0, 0, 255))
        x += ww + sp
    a = im.getchannel('A')
    sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); sh.putalpha(a.filter(ImageFilter.GaussianBlur(9)).point(lambda v: int(v * 0.7)))
    base = Image.new('RGBA', im.size, (0, 0, 0, 0)); base.alpha_composite(sh, (0, 6))
    out = Image.alpha_composite(base, im)
    arr = np.asarray(out).astype(np.float32)
    _sc[key] = (arr[..., :3], arr[..., 3:] / 255)
    return _sc[key]

def compose(v, t, cards, cfg, hook):
    fr = v.copy(); sy = cfg['sub_y']
    if t < R.HOOK_T: R.blend(fr, *hook, cfg.get('hook_x', R.W / 2), cfg['hook_y'])
    c = next((c for c in cards if c[0] <= t < c[1]), None)
    if c:
        words = tuple(c[2]); ts = WT.get(c[0], [c[0]] * len(words))
        act = max([k for k, x in enumerate(ts) if x <= t + 0.03] or [0])
        rgb, a = sub_img(words, act)
        k = min(1.0, (t - c[0]) / 0.14)          # кіру: 0,14 с ішінде төменнен жоғары + мөлдірліктен
        e = 1 - (1 - k) ** 3
        R.blend(fr, rgb, a * e, R.W / 2, sy + 26 * (1 - e))
    return fr
K._orig_compose = compose

# ---------------- кино SFX ----------------
rs = np.random.RandomState(7)
def _lp(x, fc):                       # бір полюсті төмен жиілік сүзгі (fc — скаляр не массив)
    fc = np.broadcast_to(np.asarray(fc, np.float64), x.shape)
    al = 1 - np.exp(-2 * np.pi * fc / SR); y = np.empty_like(x); s = 0.0
    for i in range(len(x)): s += al[i] * (x[i] - s); y[i] = s
    return y
def _verb(x, sec=1.4, mix=0.35):
    n = int(SR * sec); ir = rs.randn(n) * np.exp(-np.arange(n) / SR * 5.0); ir[:int(SR * .012)] = 0
    m = len(x) + n; N = 1 << (m - 1).bit_length()
    w = np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:m]
    w = w / (np.abs(w).max() + 1e-9) * np.abs(x).max()
    out = np.zeros(m); out[:len(x)] += x; out += mix * w; return out
def whoosh(dur=0.42, peak=0.62):
    n = int(SR * dur); t = np.arange(n) / SR
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.6 * np.where(t / dur < 0.62, t / dur / 0.62, 1.0)
    fc = 300 + 3200 * np.sin(np.pi * np.clip(t / dur * 0.85, 0, 1))
    x = _lp(rs.randn(n), fc) - _lp(rs.randn(n), fc * 0.25) * 0.3
    return x * env, peak
def impact(dur=1.1, peak=0.9, f0=70):
    n = int(SR * dur); t = np.arange(n) / SR
    ph = 2 * np.pi * np.cumsum(f0 * np.exp(-t * 2.2) + 32) / SR
    sub = np.sin(ph) * np.exp(-t * 3.2)
    hit = _lp(rs.randn(n), 2500) * np.exp(-t * 28) * 0.9
    x = sub + hit; x[:int(SR * .002)] *= np.linspace(0, 1, int(SR * .002))
    return _verb(x, 1.2, 0.25), peak
def braam(dur=2.6, peak=0.75):
    n = int(SR * dur); t = np.arange(n) / SR
    x = sum(((2 * ((f * t) % 1) - 1)) for f in (43.65, 43.9, 87.3, 65.4, 65.1))
    x = _lp(x, 180 + 900 * np.exp(-t * 2.5))
    env = np.minimum(1, t / 0.05) * np.exp(-t * 1.1)
    return _verb(x * env, 1.8, 0.3), peak
def tick(peak=0.35):
    n = int(SR * 0.25); t = np.arange(n) / SR
    x = np.sin(2 * np.pi * 1320 * t) * np.exp(-t * 30) + 0.5 * np.sin(2 * np.pi * 1980 * t) * np.exp(-t * 45)
    return _verb(x, 0.9, 0.4), peak

# түрі -> [(дыбыс, уақыт ығысуы)]; impact алдынан қысқа whoosh «кіріп» келеді
KINDS = {
    'whoosh': [(lambda: whoosh(), -0.22)],
    'impact': [(lambda: whoosh(0.36, 0.45), -0.30), (lambda: impact(0.9, 0.75, 65), 0.0)],
    'boom':   [(lambda: whoosh(0.5, 0.55), -0.42), (lambda: impact(1.4, 1.0, 75), 0.0)],
    'hit':    [(lambda: whoosh(0.3, 0.4), -0.2), (lambda: tick(), 0.0), (lambda: impact(0.7, 0.45, 90), 0.0)],
}
_cache = {}
def snd(name, i):
    k = (name, i)
    if k not in _cache:
        x, pk = KINDS[name][i][0](); _cache[k] = x / (np.abs(x).max() + 1e-9) * pk * 32767 * 0.5
    return _cache[k]

def build_audio(n, pcs, total, path):
    K._orig_audio(n, pcs, total, path)
    wf = wave.open(path); a = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).reshape(-1, 2).astype(np.float32); wf.close()
    def add(x, t0, pan=0.0):
        o = int(t0 * SR); s = max(0, -o); o = max(0, o); x = x[s:s + max(0, len(a) - o)]
        a[o:o + len(x), 0] += x * (1 - pan); a[o:o + len(x), 1] += x * (1 + pan)
    x, pk = braam(); add(x / np.abs(x).max() * pk * 32767 * 0.5, 0.0)          # хук басы
    for j, (t0, _, _, kind) in enumerate(K.SCHED):
        for i, (_, off) in enumerate(KINDS.get(kind, KINDS['whoosh'])):
            add(snd(kind, i), t0 + off, pan=(0.25 if j % 2 else -0.25) if i == 0 else 0.0)
    pk = np.abs(a).max()
    if pk > 32000: a *= 32000 / pk
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(np.clip(a, -32768, 32767).astype(np.int16).tobytes())
R.build_audio = build_audio

if __name__ == '__main__':
    R.main()
