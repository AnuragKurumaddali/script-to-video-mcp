"""Sound: reads the voice recordings, works out the lips from them, and makes the music and sound effects with numpy."""
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 44100
rng = np.random.default_rng(7)
T = lambda d: np.arange(int(d*SR))/SR
hz = lambda m: 440*2**((m - 69)/12)


def noise(d, lo, hi):
    """band of noise between lo and hi Hz"""
    n = int(d*SR); F = np.fft.rfft(rng.normal(size=n)); f = np.fft.rfftfreq(n, 1/SR); F *= np.exp(-np.maximum(lo - f, 0)/lo*4)*np.exp(-np.maximum(f - hi, 0)/hi*4); x = np.fft.irfft(F, n); return x/(np.abs(x).max() + 1e-9)


def env(d, a, r): t = T(d); return np.minimum(t/a, 1)*np.exp(-np.maximum(t - a, 0)/r)
def slide(d, f): return np.sin(2*np.pi*np.cumsum(np.interp(T(d), np.linspace(0, d, len(f)), f))/SR)


# ------------------------------------------------------------------ instruments
def bell(m, d=1.6, v=1.): t = T(d); f = hz(m); return v*sum(a*np.sin(2*np.pi*f*r*t)*np.exp(-t*k) for r, a, k in ((1, .6, 3), (2.0, .25, 5), (3.01, .14, 7), (5.4, .06, 11)))*np.minimum(t/.002, 1)
def marimba(m, v=1.): t = T(.6); f = hz(m); return v*(.8*np.sin(2*np.pi*f*t)*np.exp(-t*8) + .25*np.sin(2*np.pi*f*3.9*t)*np.exp(-t*24) + .06*np.sin(2*np.pi*f*9.2*t)*np.exp(-t*50))*np.minimum(t/.003, 1)
def uke(m, d=.9, v=1.): t = T(d); f = hz(m); return v*sum(np.sin(2*np.pi*f*k*t*(1 + 1e-4*k*k) + k)*np.sin(k*.9)/k**1.25*np.exp(-t*(3.2 + 1.5*k)) for k in range(1, 9))*np.minimum(t/.002, 1)
def bass(m, d=.5, v=1.): t = T(d); f = hz(m); return v*(np.sin(2*np.pi*f*t) + .3*np.sin(4*np.pi*f*t))*np.exp(-t*4.5)*np.minimum(t/.006, 1)
def pad(ms, d, v=1.): t = T(d); return v*sum(np.sin(2*np.pi*hz(m)*q*t + m)*a for m in ms for q, a in ((1, .5), (1.003, .5), (2, .12)))/len(ms)*np.minimum(1, np.minimum(t/.5, (d - t)/.5))


# ------------------------------------------------------------------ sound effects
def fx(name):
    if name == "step": return noise(.09, 90, 420)*env(.09, .003, .018)*.8 + slide(.09, [120, 70])*env(.09, .003, .02)*.5
    if name == "paw": return noise(.05, 500, 1800)*env(.05, .002, .010)*.45
    if name == "boing": t = T(.55); return np.sin(2*np.pi*np.cumsum(190 + 260*t/.55 + 70*np.sin(2*np.pi*(17 - 10*t)*t))/SR)*np.exp(-t*4.5)*.8
    if name == "plop": return slide(.16, [260, 380, 1000])*env(.16, .004, .045) + .15*noise(.16, 600, 3000)*env(.16, .002, .02)
    if name == "pop": return slide(.09, [400, 1300])*env(.09, .002, .025)*.8
    if name == "bubble": return slide(.20, [300, 520, 1250])*env(.2, .01, .06)*.7
    if name == "click": return (noise(.03, 2500, 8000)*env(.03, .001, .004) + slide(.03, [2600, 2100])*env(.03, .001, .008))*.8
    if name == "bell": return bell(91, 1.8, .55) + bell(98, 1.8, .3)
    if name == "ding": return np.pad(bell(88, 2., .7), (0, int(.12*SR))) + np.pad(bell(93, 2., .8), (int(.12*SR), 0))
    if name == "clink": return bell(100, .5, .35) + bell(107, .5, .2)
    if name == "twinkle": o = np.zeros(int(1.6*SR)); [o.__iadd__(np.pad(bell(m, .9, .28), (int(i*.07*SR), len(o)))[:len(o)]) for i, m in enumerate((84, 88, 91, 96, 100, 103))]; return o
    if name == "whoosh": t = T(.5); return noise(.5, 300, 2200)*np.sin(np.pi*t/.5)**2*.6
    if name == "cloth": t = T(.6); return noise(.6, 500, 3800)*np.sin(np.pi*np.minimum(t/.6, 1))**1.5*(.7 + .3*np.sin(t*70))*.42
    if name == "thump": return slide(.22, [130, 55])*env(.22, .004, .06)*.8 + noise(.22, 80, 500)*env(.22, .004, .04)*.35
    if name == "puff": return noise(.45, 900, 5200)*env(.45, .012, .10)*.55
    if name == "rain": d = 7.; r = noise(d, 900, 6500)*.16; k = rng.integers(0, len(r) - 900, 500); [r.__setitem__(slice(i, i+600), r[i:i+600] + slide(600/SR, [1800 + 1500*rng.random(), 900])*np.exp(-np.arange(600)/90)*.10*rng.random()) for i in k]; t = T(d); return r*np.minimum(1, np.minimum(t/.5, (d-t)/2.))
    if name == "door": t = T(.9); f = 210 + 90*np.sin(t*9) + 40*np.sin(t*23); return np.sign(np.sin(2*np.pi*np.cumsum(f)/SR))*(np.sin(2*np.pi*np.cumsum(f)/SR) > .82)*np.sin(np.pi*t/.9)*.16 + np.pad(fx("thump")*.5, (0, len(t)))[:len(t)]
    if name == "slurp": t = T(.55); return noise(.55, 700, 2600)*np.sin(np.pi*t/.55)*(.5 + .5*np.sin(2*np.pi*(18 + 20*t)*t))*.5
    if name == "lick": return slide(.14, [420, 760, 500])*env(.14, .02, .04)*.30 + noise(.14, 900, 3000)*env(.14, .015, .03)*.35
    if name == "sniff": return noise(.11, 1500, 5000)*np.sin(np.pi*T(.11)/.11)*.35
    if name == "whine": t = T(.5); return np.sin(2*np.pi*np.cumsum(620 + 260*np.sin(np.pi*t/.5) + 14*np.sin(t*40))/SR)*np.sin(np.pi*t/.5)*.28
    if name == "woof": t = T(.22); f = 330 - 700*t; p = 2*np.pi*np.cumsum(f)/SR; return (sum(np.sin(k*p)/k for k in range(1, 9))*.4 + noise(.22, 400, 1800)*.25)*np.minimum(t/.012, 1)*np.exp(-t*13)
    if name == "squeak": return slide(.16, [900, 1500, 1100])*np.sin(np.pi*T(.16)/.16)*.3
    if name == "zip": return slide(.4, [350, 1900])*env(.4, .02, .16)*.35 + noise(.4, 800, 4000)*env(.4, .03, .12)*.35
    if name == "oops": return np.concatenate([marimba(67)[:int(.17*SR)], marimba(62)])*.8
    if name == "tick": return slide(.03, [2100, 1700])*env(.03, .001, .006)*.5
    if name == "sigh": t = T(.8); return noise(.8, 450, 1700)*np.sin(np.pi*t/.8)**2*.22
    if name == "bubbling": o = np.zeros(int(4.2*SR)); [o.__iadd__(np.pad(slide(.07, [240 + 200*rng.random(), 620])*env(.07, .01, .02)*.25, (int(x*SR), len(o)))[:len(o)]) for x in rng.uniform(0, 4., 38)]; return o
    if name == "crickets": t = T(4.2); return np.sin(2*np.pi*4300*t)*(np.sin(2*np.pi*31*t) > 0)*(np.mod(t, .95) < .42)*np.sin(np.pi*t/4.2)*.07
    if name == "birds":
        o = np.zeros(int(5*SR))
        for x in (.2, .9, 1.15, 2.4, 3.3, 3.5, 3.75):
            f = 2500 + 900*rng.random(); c = slide(.12, [f, f*1.35, f*.95])*np.sin(np.pi*T(.12)/.12)
            for j in range(rng.integers(1, 4)): i = int((x + j*.15)*SR); o[i:i+len(c)] += c*.20
        return o
    raise KeyError(name)


# ------------------------------------------------------------------ music
CHORDS = {"C": (48, 60, 64, 67), "G": (43, 59, 62, 67), "Am": (45, 60, 64, 69), "F": (41, 60, 65, 69), "Dm": (50, 62, 65, 69), "Em": (52, 59, 64, 67), "E": (52, 59, 64, 68)}
SONG = {  # beats per minute, chords (one bar each), tune: (scale note or None) per half beat
 "lullaby": (76, "C Am F G C Em F G", [76, None, 79, None, 84, None, 79, None, 76, None, 72, None, 76, None, None, None, 77, None, 81, None, 84, None, 81, None, 79, None, 74, None, 79, None, None, None]),
 "sad": (60, "Am F C G Am Dm E Am", [69, None, 72, None, 76, None, 72, None, 69, None, 65, None, 69, None, None, None, 67, None, 72, None, 76, None, 74, None, 71, None, 67, None, 69, None, None, None]),
 "hopeful": (80, "C G Am F C G F C", [None, None, 76, None, 79, None, None, None, 74, None, None, None, 79, None, None, None, None, None, 76, None, 81, None, 79, None, 77, None, None, None, 72, None, None, None]),
 "inspiring": (92, "F G Am C F G C C", [72, None, 77, None, 81, None, 79, None, 74, None, 79, None, 83, None, None, None, 76, None, 81, None, 84, None, 83, None, 79, None, None, None, 84, None, None, None]),
 "tense": (66, "Am Am F F Dm Dm E E", [57, None, None, None, None, None, 60, None, 57, None, None, None, None, None, None, None, 57, None, None, None, None, None, 62, None, 56, None, None, None, None, None, None, None]),
 "warm": (88, "F G Em Am F G C C", [81, None, 84, 81, 79, None, 77, None, 79, None, 83, 79, 76, None, None, None, 81, None, 84, 86, 88, None, 84, None, 84, None, 79, None, 84, None, None, None]),
 "playful": (112, "C F G C Am F G G", [72, None, 76, 79, None, 76, 72, None, 77, None, 81, None, 79, None, None, None, 74, None, 79, 83, None, 79, 74, None, 76, None, 72, None, 72, None, None, None]),
 "happy": (126, "C G Am F C G F C", [79, 79, 76, None, 79, None, 84, None, 83, None, 79, 74, 79, None, None, None, 81, 81, 76, None, 81, None, 84, None, 81, None, 77, 81, 79, None, None, None])}


def keys(note, d, v):
    """a soft piano: each harmonic fades faster than the one below"""
    t = T(d); f = 440*2**((note - 69)/12); return sum(np.sin(2*np.pi*f*k*(1 + .0004*k*k)*t)*np.exp(-t*(1.3 + .9*k))/k**1.5 for k in range(1, 7))*np.minimum(t/.006, 1)*np.minimum((d - t)/.05, 1)*v


def music(mood, dur):
    """-> stereo (2, n)"""
    bpm, ch, tune = SONG[mood]; b = 60/bpm; ch = ch.split(); n = int((dur + 1.5)*SR); L, R = np.zeros(n), np.zeros(n)
    def put(x, t, pan=0., v=1.):
        i = int(t*SR)
        if i < n: x = x[:n-i]*v; L[i:i+len(x)] += x*(1 - pan)*.7; R[i:i+len(x)] += x*(1 + pan)*.7
    t, k = 0., 0
    while t < dur + .01:
        c = CHORDS[ch[(k//8) % len(ch)]]; q = k % 8; m = tune[k % len(tune)]
        if mood in ("hopeful", "inspiring", "tense"):      # felt piano over strings
            if q == 0: put(pad(c[1:], min(b*4 + .4, 6), .17), t); put(bass(c[0], 1.6, .20), t)
            if mood != "tense" and (q % 2 == 0 or mood == "inspiring"): put(keys(c[1 + (q*2 % 3)], 1.5, .10), t, -.25)
            if m: put(keys(m, 2.4, .20), t, .12)
        elif mood in ("lullaby", "warm", "sad"):
            put(bell(c[1 + (q*2 % 3)], 1.4, .16), t, .35*(-1)**q)
            if q == 0: put(pad([x for x in c[1:]], min(b*4 + .4, 6), .16), t); put(bass(c[0] - 0, 1.2, .20), t)
            if mood == "warm" and q % 2 == 0: put(uke(c[1 + (q//2) % 3], 1.1, .20), t, -.3)
            if m: put(bell(m, 1.8, .26), t, .1)
        else:
            if q in (0, 4): put(bass(c[0] + (7 if q == 4 and mood == "happy" else 0), .45, .34), t)
            if q in (2, 6) or (mood == "happy" and q in (3, 7)): [put(uke(x, .6, .15), t + j*.012, -.35) for j, x in enumerate(c[1:])]
            if m: put(marimba(m, .34), t, .25)
            put(noise(.05, 5000, 11000)*env(.05, .002, .012)*(.10 if q % 2 else .05), t, .5)
            if mood == "happy" and q in (2, 6): put(noise(.08, 1200, 5000)*env(.08, .001, .022)*.13, t, -.1)
        t += b/2; k += 1
    e = np.interp(np.arange(n)/SR, [0, .08, max(.1, dur - .15), dur + .9, dur + 1.5], [0, 1, 1, 0, 0]); return np.stack([L, R])*e


def room(x, wet):
    """a little echo so everything sits in the same room"""
    t = T(.55); ir = np.stack([rng.normal(size=len(t)), rng.normal(size=len(t))])*np.exp(-t*11); ir /= np.sqrt((ir**2).sum(1, keepdims=True)); n = x.shape[1] + len(t); m = 2**int(np.ceil(np.log2(n))); y = np.fft.irfft(np.fft.rfft(x, m)*np.fft.rfft(ir, m), m)[:, :x.shape[1]]; return x + wet*y


def mix(tl, storyboard):
    """the whole soundtrack, stereo (2, n), exactly as long as the pictures. tl: the timeline from stage.plan()"""
    n = round(tl["frames"]*SR/24); vo, se, mu = np.zeros((3, 2, n)); cache = {}
    def add(bus, x, t, v=1., pan=0.):
        i = int(round(t*SR)); x = np.atleast_2d(x)
        if i < 0: x = x[:, -i:]; i = 0
        x = x[:, :max(0, n - i)]; bus[:, i:i+x.shape[1]] += x*v*np.array([[1 - max(pan, 0)], [1 + min(pan, 0)]])
    start = None; shots = tl["shots"]
    for j, s in enumerate(shots):
        t0 = s["start"]/24
        for line in s["lines"]:
            if line["clip"] is not None: add(vo, line["clip"], t0 + line["at"])
        for t, name, v, pan in s["sounds"]:
            if name not in cache: cache[name] = fx(name)
            add(se, cache[name][:int(max(0, s["frames"]/24 - t + .5)*SR)], t0 + t, v*.38, pan)
        if start is None: start = t0
        if j + 1 == len(shots) or shots[j+1]["music"] != s["music"]:
            if s["music"] != "none": add(mu, music(s["music"], (s["start"] + s["frames"])/24 - start), start)
            start = None
    k = 2205; e = np.sqrt(np.convolve(np.abs(vo).sum(0)[::147]**2, np.ones(k//147*6)/(k//147*6), "same")); duck = 1 - .62*np.clip(np.interp(np.arange(n), np.arange(len(e))*147, e)/.10, 0, 1)      # music steps back while someone talks
    out = room(vo, .035)*1.25 + room(se, .16)*.85 + room(mu, .25)*.42*duck*storyboard.music_volume; out = np.tanh(out*1.35)*.93; f = min(int(.6*SR), n); out[:, -f:] *= np.linspace(1, 0, f); return out


def save(path, x):
    with wave.open(str(path), "wb") as w: w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x.T, -1, 1)*32767).astype("<i2").tobytes())


# ------------------------------------------------------------------ the voice
FORMATS = {".wav": "wav", ".mp3": "mp3", ".m4a": "mov", ".aac": "aac", ".ogg": "ogg", ".opus": "ogg", ".flac": "flac"}
LONGEST = 900                                            # seconds of one recording


class VoiceError(ValueError):
    """something about a recording that the person can put right"""


def load(path):
    """a local recording as mono at 44,100 Hz with an even loudness"""
    p = Path(path).expanduser(); fmt = FORMATS.get(p.suffix.lower())
    if not p.is_absolute(): raise VoiceError(f"give the full path of the voice file, not {path!r}")
    if not fmt: raise VoiceError(f"{p.name}: the voice must be one of {', '.join(FORMATS)}")
    if not p.is_file(): raise VoiceError(f"there is no voice file at {p}")
    # the format is forced and only local files may be opened, so a disguised playlist cannot make ffmpeg fetch anything
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe", "-f", fmt, "-t", str(LONGEST + 1), "-i", f"file:{p}", "-vn", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
    x = np.frombuffer(r.stdout, "<f4").astype(float)
    if r.returncode or len(x) < SR//10: raise VoiceError(f"{p.name} could not be read as {p.suffix[1:]} audio")
    if len(x) > LONGEST*SR: raise VoiceError(f"{p.name} is longer than {LONGEST//60} minutes")
    x = np.nan_to_num(x); v = loudness(x); loud = v[v > .1*v.max()]
    if v.max() < 1e-4: raise VoiceError(f"{p.name} is silent")
    return x*.115/np.sqrt(np.mean(loud**2))


def loudness(x):
    """volume every 10 ms"""
    h = SR//100; return np.sqrt(np.maximum(np.convolve(x*x, np.ones(2*h)/(2*h), "same")[::h], 0))


def trim(x):
    """drops the silence around a line and softens the cut"""
    v = loudness(x); on = np.flatnonzero(v > .06*np.percentile(v, 95))
    if len(on): x = x[int(max(0, on[0]/100 - .04)*SR):int((on[-1]/100 + .10)*SR)]
    x = x.copy(); f = min(int(.012*SR), len(x)//2); r = np.linspace(0, 1, f); x[:f] *= r; x[len(x)-f:] *= r[::-1]; return x


def weight(text):
    """how long a line takes to say, roughly: letters, plus a breath at each stop"""
    return len(re.sub(r"[\W_]", "", text)) + 4*len(re.findall(r"[.!?,;:\u0964]", text)) + 3


def split(x, texts):
    """cuts one recording into its lines: picks, among the real pauses, those that best fit the length of each text"""
    v = loudness(x); quiet = v < .10*np.percentile(v, 95); on = np.flatnonzero(~quiet); a, b = on[0], on[-1] + 1
    if len(texts) == 1: return [(a/100, b/100)]
    d = np.diff(np.concatenate([[0], quiet[a:b].astype(int), [0]])); s, e = np.flatnonzero(d == 1) + a, np.flatnonzero(d == -1) + a; ok = e - s >= 12; s, e = s[ok], e[ok]; n = len(texts)
    if len(s) < n - 1: raise VoiceError(f"the recording has {len(s)} clear pauses but {n - 1} are needed between {n} lines. Give start and end for every line, or one file per line")
    w = np.array([weight(t) for t in texts], float); talk = np.cumsum(np.concatenate([[0], ~quiet])).astype(float); w *= (talk[b] - talk[a])/w.sum()         # expected 1/100 s of speech
    left = np.concatenate([[a], e]); right = np.concatenate([s, [b]]); m = len(s); gap = (e - s)/100; best = np.full((n, m + 1), np.inf); back = np.zeros((n, m + 1), int)
    cost = lambda i, p, q: (talk[right[q]] - talk[left[p]] - w[i])**2/(w[i]*30) - (2.5*min(gap[q], 1.2) if q < m else 0)       # line i from after pause p-1 to before pause q
    for q in range(m + 1): best[0, q] = cost(0, 0, q)
    for i in range(1, n):
        for q in range(i, m + 1):
            c = [best[i-1, p-1] + cost(i, p, q) for p in range(i, q + 1)]; k = int(np.argmin(c)); best[i, q], back[i, q] = c[k], k + i
    out = []; q = m
    for i in range(n - 1, -1, -1): p = back[i, q] if i else 0; out.append((left[p]/100, right[q]/100)); q = p - 1
    return out[::-1]


def lips(x):
    """mouth every 10 ms from the sound alone, so it works in every language: (open 0..1, wide -1..1).
    Loud opens the mouth; bright sounds (ee, s) pull it wide, dark ones (oo, o) make it round; hiss keeps it nearly shut"""
    h = SR//100; n = len(x)//h + 1; pad = np.pad(x, (h, 3*h)); v = loudness(x); v = np.pad(v, (0, max(0, n - len(v))))[:n]/max(np.percentile(v, 92), 1e-6)
    F = np.abs(np.fft.rfft(np.stack([pad[i*h:i*h + 2*h] for i in range(n)])*np.hanning(2*h), axis=1))**2; f = np.fft.rfftfreq(2*h, 1/SR); E = lambda a, b: F[:, (f >= a) & (f < b)].sum(1) + 1e-12
    voiced = E(80, 1200)/(E(80, 1200) + E(3500, 12000)*4); bright = np.log(E(1500, 3400)/E(250, 1000)); talk = v > .15; mid, sp = (np.median(bright[talk]), bright[talk].std() + .3) if talk.any() else (0, 1)
    o = np.clip(v*1.05 - .10, 0, 1)**.75*np.clip(voiced*1.3 - .15, .12, 1); w = np.clip((bright - mid)/sp*.6, -1, 1)*np.clip(v*4, 0, 1); k = np.array([.12, .22, .32, .22, .12]); return np.stack([np.convolve(o, k, "same"), np.convolve(w, np.ones(7)/7, "same")], 1)


def pretend(text, seconds):
    """a talking mouth for a line that has no recording yet"""
    t = np.arange(0, seconds, .01); r = np.random.default_rng(len(text)); k = max(2, int(seconds*4.5)); env = np.interp(t*k/seconds, np.arange(k + 1), r.uniform(.45, 1., k + 1)); o = env*np.abs(np.sin(np.pi*t*k/seconds))**.8*.75
    return np.stack([o, np.interp(t*k/seconds, np.arange(k + 1), r.uniform(-.7, .7, k + 1))], 1)
