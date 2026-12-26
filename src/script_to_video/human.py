"""Heads with real human anatomy for the realistic look: the public domain (CC0) MakeHuman head and its shapes, mixed into a new
face for every character and moved by the same points. Units as in face.py: head radii, y = 0 at the eyes, z = 0 the middle."""
import pathlib
from functools import lru_cache

import numpy as np

from .engine import A, Mesh, ball, f32, mix, nz, rgb, smooth

UNIT, FRONT = 1.22, .54                                   # decimetres in a head radius; where the middle of the eyeball sits
RACES = dict(caucasian=.50, asian=.25, african=.25)


@lru_cache(None)
def data():
    return dict(np.load(pathlib.Path(__file__).parent/"data/people.npz"))


@lru_cache(None)
def names():
    return {str(n): i for i, n in enumerate(data()["names"])}


def shape(name):
    """how far every point moves for a named shape"""
    d, i = data(), names()[name]
    out = np.zeros_like(d["v"])
    s = slice(d["at"][i], d["at"][i+1])
    out[d["idx"][s]] = d["val"][s]
    return out


@lru_cache(None)
def expression(name):
    """a movement of the face, both sides together where it has two"""
    p = "expression/units/caucasian/"
    return shape(p + name) if p + name in names() else shape(p + name.replace("*", "left")) + shape(p + name.replace("*", "right"))


@lru_cache(None)
def smoothing(part):
    """Catmull-Clark subdivision of a part, once: -> (function for any values at the points, triangles)"""
    F = data()["f_" + part].astype(int)
    ids, f = np.unique(F, return_inverse=True)
    f = f.reshape(F.shape)
    n, m = len(ids), len(f)
    e = np.sort(np.stack([f, np.roll(f, -1, 1)], -1).reshape(-1, 2), 1)
    E, back, count = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    back = back.ravel()
    face = np.repeat(np.arange(m), 4)
    rim = count == 1
    val = np.bincount(E.ravel(), minlength=n)
    edge = np.zeros(n, bool)
    edge[E[rim]] = True

    def total(i, x, size):
        return np.stack([np.bincount(i, x[:, k], size) for k in range(x.shape[1])], 1)

    def apply(x):
        x = x[ids]
        c = x[f].mean(1)
        mid = x[E].mean(1)
        ep = np.where(rim[:, None], mid, (mid + total(back, c[face], len(E))/count[:, None])/2)
        R = (total(E[:, 0], mid, n) + total(E[:, 1], mid, n))/val[:, None]
        Q = total(f.ravel(), np.repeat(c, 4, 0), n)/np.bincount(f.ravel(), minlength=n)[:, None]
        inner = (Q + 2*R + (val[:, None] - 3)*x)/val[:, None]
        B = (total(E[rim, 0], mid[rim], n) + total(E[rim, 1], mid[rim], n))/2
        return np.concatenate([np.where(edge[:, None], .5*x + .5*B, inner), c, ep]).astype(f32)
    ep = back.reshape(m, 4) + n + m
    q = np.concatenate([np.stack([f[:, i], ep[:, i], np.arange(m) + n, ep[:, i-1]], 1) for i in range(4)])
    return apply, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])


def normals(v, t):
    a = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    n = np.stack([np.bincount(t.ravel(), np.repeat(a[:, k], 3), len(v)) for k in range(3)], 1)
    return (n/np.maximum(np.sqrt((n*n).sum(1, keepdims=True)), 1e-12)).astype(f32)


def mix_face(sex, old, extra=()):
    """points of a face at rest. sex: 0 man to 1 woman, old: -1 child, 0 young, 1 old, extra: {shape: amount}"""
    v = data()["v"].astype(float).copy()
    for race, w in RACES.items():
        for s, ws in (("male", 1 - sex), ("female", sex)):
            for a, wa in (("young", 1 - abs(old)), ("old", max(old, 0)), ("child", max(-old, 0))):
                if w*ws*wa > 0:
                    v += w*ws*wa*shape(f"macrodetails/{race}-{s}-{a}")
    for k, w in dict(extra).items():
        v += w*(shape(k) if k in names() else shape(k.replace("*", "l", 1)) + shape(k.replace("*", "r", 1)))
    e = v[np.unique(data()["f_eye_l"])]
    e = (e.min(0) + e.max(0))/2
    return ((v - A(0, e[1], e[2]))/UNIT + A(0, 0, FRONT)).astype(f32)


def move(v, **amounts):
    """the face with expressions added"""
    for k, w in amounts.items():
        if abs(w) > 1e-3:
            v = v + w/UNIT*expression(k.replace("_", "-").replace("-both-", "-*-"))
    return v


def part(v, name, c, mat="skin", **kw):
    f, t = smoothing(name)
    q = f(v)
    return Mesh(q, normals(q, t), c, t, mat, **kw)


# --------------------------------------------------------------------------- a character's own face
def closest(far, q, n):
    """the n nearest for every point of q, in slices to keep memory small. far: points -> distances to all candidates"""
    out = []
    for part in np.array_split(q, len(q)//500 + 1):
        d = far(part)
        i = np.argpartition(d, n, 1)[:, :n]
        out.append((np.take_along_axis(d, i, 1), i))
    return [np.concatenate(x) for x in zip(*out)]


@lru_cache(None)
def rest(key):
    """everything about a face that does not change while it moves. key: (sex, old, extras)"""
    from .face import AXES, SCALP
    v = mix_face(*key)
    f, t = smoothing("skin")
    p = f(v)
    size = lambda *n: np.sqrt((f(sum(np.abs(shape(q)) for q in n))**2).sum(1))
    lips = size("mouth/mouth-lowerlip-volume-incr", "mouth/mouth-upperlip-volume-incr")
    ears = size("ears/l-ear-scale-incr", "ears/r-ear-scale-incr") > .02
    e = [v[np.unique(data()["f_" + k])] for k in ("eye_l", "eye_r")]
    eyes = [((q.min(0) + q.max(0))/2, float(np.ptp(q[:, 0]))/2) for q in e]
    n = normals(p, t)
    # depth of the front of the face on a grid
    g = np.linspace(-1.15, 1.15, 70, dtype=f32)
    front = p[(p[:, 2] > .15) & (n[:, 2] > .05) & (p[:, 1] > -1.35) & (np.abs(p[:, 0]) < 1)]
    X, Y = np.meshgrid(g, g, indexing="ij")
    q = np.stack([X.ravel(), Y.ravel()], 1)
    d, i = closest(lambda q: ((q[:, None] - front[None, :, :2])**2).sum(-1) + .004*(front[:, 2].max() - front[None, :, 2]), q, 4)
    w = 1/(d + 1e-5)
    face = ((front[i, 2]*w).sum(1)/w.sum(1)).reshape(70, 70)
    # how far the skull is from the middle of the scalp in every direction
    s = (p[~ears & (p[:, 1] > -1.0)] - SCALP)/AXES
    r = np.sqrt((s*s).sum(1))
    s = s/r[:, None]
    a, b = np.meshgrid(np.linspace(-np.pi, np.pi, 121), np.linspace(-np.pi/2, np.pi/2, 61), indexing="ij")
    u = np.stack([np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b)], -1).reshape(-1, 3).astype(f32)
    d, i = closest(lambda u: -(u@s.T), u, 5)
    w = 1/(1.0005 + d)
    skull = ((r[i]*w).sum(1)/w.sum(1)).reshape(121, 61).astype(f32)
    # inside of the mouth: points that lie well behind the lips
    mouth = p[lips > .5*lips.max()]
    lo, hi = mouth.min(0), mouth.max(0)
    near = (np.abs(p[:, 0]) < hi[0]*1.5) & (p[:, 1] > lo[1] - .02) & (p[:, 1] < hi[1] + .20) & (p[:, 2] > 0)
    inside = near & (p[:, 2] < np.interp(np.abs(p[:, 0]), [0, hi[0], hi[0]*1.5], [hi[2] - .12, hi[2] - .19, hi[2] - .30]))
    inside |= near & (n[:, 2] < .10) & (p[:, 1] < hi[1]) & (p[:, 2] < hi[2] - .03) & (np.abs(p[:, 0]) < hi[0]*1.12)
    # the line where the lips meet: the highest points that go down when the mouth opens
    low = near & (n[:, 2] > .2) & (f(expression("mouth-open"))[:, 1] < -.10)
    bins = np.linspace(0, hi[0]*1.35, 9)
    q = p[low]
    at = [q[np.abs(np.abs(q[:, 0]) - b) < bins[1]*.75] for b in bins]
    line = np.array([[b, a[:, 1].max(), a[np.argmax(a[:, 1]), 2]] for a, b in zip(at, bins) if len(a)])
    ear = p[(p[:, 0] > p[p[:, 1] > -.5, 0].max() - .10) & (p[:, 1] > -.5)]
    q = p[ears & (p[:, 0] > 0)]
    lp = p[(lips > .45*lips.max()) & near & (n[:, 2] > .2)]
    under = p[(np.abs(p[:, 0]) < .05) & (p[:, 1] > lp[:, 1].max() + .02) & (p[:, 1] < -.1)]
    nose = float(under[np.argmax(under[:, 2] - .4*np.abs(under[:, 1] + .3)), 1]) - .07
    lobe = q[np.argmin(q[:, 1] - .3*q[:, 0])] + A(.01, -.045, 0)
    return dict(lobe=lobe, mouth_top=float(lp[:, 1].max()), mouth_low=float(lp[:, 1].min()), nose=nose, v=v, p=p,
                lips=lips/lips.max(), inside=inside, eyes=eyes, face=face, skull=skull, mouth=mouth.mean(0), wide=float(hi[0]), ear=A(ear[:, 0].max() - .05, .04, ear[:, 2].mean() + .04), ears=ears, near=near & (p[:, 2] > 0), line=line)


def key(c):
    return (c["fem"] if not c["old"] else 1., .85*c["old"] - c.get("young", 0.), tuple(sorted(c["shape"].items())))


def reach(c):
    """like face.surface: distance of the skin from the middle of the scalp for directions u"""
    T = rest(key(c))["skull"]

    def f(u):
        a = (np.arctan2(u[..., 0], u[..., 2]) + np.pi)/(2*np.pi)*120
        b = (np.arcsin(np.clip(u[..., 1], -1, 1)) + np.pi/2)/np.pi*60
        i, j = np.clip(a.astype(int), 0, 119), np.clip(b.astype(int), 0, 59)
        x, y = a - i, b - j
        return ((T[i, j]*(1 - x) + T[i+1, j]*x)*(1 - y) + (T[i, j+1]*(1 - x) + T[i+1, j+1]*x)*y)[..., None]
    return f


@lru_cache(None)
def complexion(k, skin, hair, lip, fem):
    """colour of every point of the skin at rest"""
    r = rest(k)
    p, sk = r["p"], rgb(skin)
    c = np.broadcast_to(sk, p.shape).copy()
    ax = np.abs(p[:, 0])
    dot = lambda x, y, sx, sy: np.exp(-(((ax - x)/sx)**2 + ((p[:, 1] - y)/sy)**2))[:, None]*smooth(p[:, 2], .1, .4)[:, None]
    red, man = sk*A(1.10, .66, .56), max(1 - 2*fem, 0)                                 # a man's face: less colour on cheeks and lips
    line, end = r["line"], r["line"][-1, 0]
    rim = smooth(.012 + .050*np.sqrt(np.clip(1 - (ax/end)**2, 0, 1)) - np.abs(p[:, 1] - np.interp(ax, line[:, 0], line[:, 1])), -.012, .012)*(ax < end)*r["near"]
    c = mix(c, red, (1 - .65*man)*.42*dot(.36, -.30, .17, .13) + .30*dot(0, -.32, .10, .08) + .10*dot(0, -.85, .15, .08))
    c = mix(c, red, (.35*r["ears"])[:, None])
    c = mix(c, sk*A(.80, .70, .68), .30*dot(.255, .09, .15, .05) + .22*dot(.255, -.10, .13, .04))
    c = mix(c, lip if lip is not None else mix(mix(sk*A(.92, .55, .50), rgb("#a8443e"), .12 + .25*fem), sk*A(.80, .60, .55), man), ((.85 - .25*man)*np.maximum(smooth(r["lips"], .30, .55), rim))[:, None])
    c = mix(c, rgb("#7a2c28"), r["inside"][:, None].astype(f32))
    return c.astype(f32)


def skin_paint(c):
    from .face import burn, hairline, low
    skin, hair, old, R = rgb(c["skin"]), rgb(c["hair_color"]), c["old"], c["R"]
    r = rest(key(c))
    dark = skin*A(.52, .36, .31)

    def f(p, col, n, fp):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        ax, col = np.abs(x), col.copy()
        front = smooth(z, .10, .35)

        def lay(k, m):
            col[:] = col + (np.asarray(k, f32) - col)*np.clip(m, 0, 1)[:, None]
        dab = nz(x*.55 + 3, y*.55 + z*.3) + .5*nz(x*1.7 + z, y*1.6 + 2)
        col *= (1 + dab[:, None]*A(.055, .075, .09))
        if old:                                                                      # fine lines
            for k, yy in enumerate((.42, .50, .58)):
                lay(dark, .26*np.exp(-((y - yy - .012*np.sin(x*8 + k*2) + .10*x*x)/.009)**2)*smooth(.36 - ax, 0, .2)*front)
            ex = r["eyes"][0][0][0]
            for k in (-1, 0, 1):
                lay(dark, .30*np.exp(-((y + .01 - k*(ax - ex - .13)*.42 - k*.014)/.008)**2)*smooth(ax, ex + .15, ex + .19)*smooth(ex + .34 - ax, 0, .10))
        if c["hair"] != "bald":
            lay(hair*(.72 if c["grey"] else .45), smooth(-hairline(p, low(c), burn(c)), -.012, .045)*(y > -.7))
        if c["stubble"] and c["facial_hair"] == "none":
            lay(mix(skin, hair, .55), .26*smooth(-y, .40, .62)*smooth(.62 + y*.50 - ax*.9, -.30, .05)*smooth(y, -1.05, -.85)*front)
        if c["facial_hair"] != "none":                                               # the shade under the hairs, see whiskers
            lay(mix(skin*.55, hair, .70), .90*bearded(key(c), c["facial_hair"], p))
        if "bindi" in c["acc"]:
            lay(rgb("#9c1420"), np.clip(.5 - (np.hypot(x, y - .20) - .030)/np.maximum(fp/R, .004), 0, 1)*front)
        return col, n
    return f


def eyeball(c, middle, radius, look):
    eye = rgb(c["eyes"])
    a, b = float(look[0])*.62, float(look[1])*.5
    g = A(np.sin(a)*np.cos(b), np.sin(b), np.cos(a)*np.cos(b))
    sx = unit3(np.cross(A(0, 1, 0), g))
    sy = np.cross(g, sx)

    def f(p, C, n, fp):
        u = p/radius
        x, y = u@sx, u@sy
        aa = np.maximum(fp/c["R"]/radius*1.1, .02)
        ed = lambda d, k=1.: np.clip(.5 - d/(aa*k), 0, 1)[:, None]
        q = np.hypot(x, y)/.53
        shade = smooth(-u[:, 1], -.42, .10)[:, None]                                  # the upper lid's shadow
        C = mix(rgb("#b9a59a"), rgb("#f6efe8"), shade)
        C = mix(C, rgb("#c48a7c"), (.45*smooth(np.abs(u[:, 0]), .55, .95))[:, None])
        ray = nz(np.arctan2(y, x)*1.9 + 2, q*.12)
        iris = mix(eye*.45, eye*2.4 + A(.03, .014, 0), (smooth(-y/.53 + .1, -.7, .9)*(.75 + .5*ray))[:, None])*(1 - .8*smooth(q, .78, 1.))[:, None]
        iris = mix(iris, rgb("#050303"), smooth(q, .48, .40)[:, None])*(.55 + .45*shade)
        C = mix(C, iris, ed((q - 1)*.53, 1.5)*(u@g > 0)[:, None])
        C = mix(C, A(1.7, 1.65, 1.55), ed(np.hypot(x - .15, y - .17) - .085))
        C = mix(C, A(.9, .85, .8), .5*ed(np.hypot(x + .17, y + .19) - .05))
        return C, n
    m = ball(radius*.995, A(1, 1, 1), "eye", 34, 46)
    m.p, m.tex = m.v.copy(), f
    return m.at(tuple(middle))


def bearded(k, facial_hair, p):
    """how thickly a beard or moustache grows at points of the face at rest, 0 to 1"""
    r = rest(k)
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    line, wide = r["line"], r["line"][-1, 0]
    lip = np.interp(x, line[:, 0], line[:, 1])                                       # where the lips meet
    top, low = r["mouth_top"], r["mouth_low"]
    on = smooth(r["lips"], .34, .16) if len(p) == len(r["lips"]) else smooth(np.hypot(x/(wide*1.02), (y - (top + low)/2)/((top - low)*.56)), .95, 1.12)
    tache = smooth(y - lip, .015, .04)*smooth(r["nose"] - .012 - .10*smooth(x, .10, wide*1.25) - y, -.01, .035)*smooth(wide*1.14 - x, -.01, .06)
    if facial_hair == "moustache":
        return tache*on*(z > .3)
    edge = -.60 + .66*smooth(x, wide*1.15, .78)                                      # the cheek line climbs to the ear
    chin = smooth(edge - y, -.03, .09)*smooth(y, -1.08, -.96)*smooth(z, -.05, .07)
    corner = smooth(np.abs(x - wide*1.24), .10, .04)*smooth(y - top, .06, -.02)*smooth(y, -1.2, -1.)*(z > .2)        # joins the moustache
    return np.maximum(np.maximum(tache, corner)*(z > .3), chin)*on


@lru_cache(None)
def roots(k, facial_hair):
    """where the hairs grow: -> (corners of a triangle, weights, random numbers for each hair)"""
    r, rng = rest(k), np.random.default_rng(3)
    p, t = r["p"], smoothing("skin")[1]
    t = t[(p[t].mean(1)[:, 1] < -.05) & (p[t].mean(1)[:, 1] > -1.4)]
    a = np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1)*bearded(k, facial_hair, p)[t].mean(1)
    n = int(min(a.sum()*4200, 9000))
    i, w = rng.choice(len(t), n, p=a/a.sum()), rng.dirichlet((1, 1, 1), n)
    return t[i], w.astype(f32), rng.uniform(0, 1, (n, 5)).astype(f32)


def whiskers(c, v):
    """beard and moustache as short hairs rooted in the skin, so they move with the mouth"""
    from .face import strands, unit
    q = smoothing("skin")[0](v)
    n = normals(q, smoothing("skin")[1])
    k = key(c)
    i, w, u = roots(k, c["facial_hair"])
    p, up, at = ((x[i]*w[..., None]).sum(1) for x in (q, n, rest(k)["p"]))
    up = unit(up)
    lip = at[:, 1] > rest(k)["mouth_low"]
    way = np.stack([np.sign(at[:, 0])*np.where(lip, .30 + 1.1*np.minimum(np.abs(at[:, 0])/.2, 1), .10), np.where(lip, -.55, -1.), np.where(lip, .0, .25)], 1) + (u[:, :3] - .5)*.55
    way = unit(way - (way*up).sum(1, keepdims=True)*up)
    L = np.where(lip, .046, .034 + .026*smooth(-at[:, 1], .70, .95))*(.7 + .6*u[:, 3])*(.45 + .55*(bearded(k, c["facial_hair"], rest(k)["p"])[i]*w).sum(1))
    t = np.linspace(0, 1, 4)[None, :, None]
    P = p[:, None] + way[:, None]*L[:, None, None]*t + up[:, None]*(L[:, None, None]*.42*t*(1.25 - .85*t) + .001)
    hair = rgb(c["hair_color"])*(.62 if c["grey"] else .85)
    C = hair*(.7 + .7*u[:, 4])[:, None, None]*(.8 + .4*t)
    return strands(P.astype(f32), .0040*np.array([1., .95, .7, .15])[None]*np.ones((len(p), 1)), C.astype(f32), np.broadcast_to(up[:, None], P.shape))


unit3 = lambda v: v/np.sqrt((v*v).sum())


def head(c, look, blink, cheer, angry, brow, mouth, smile):
    """-> points of the whole body at rest with this face, and the loose parts of the head (lashes, eyes, teeth)"""
    k = key(c)
    r = rest(k)
    o, wide = float(np.clip(mouth[0], 0, 1)), float(np.clip(mouth[1], -1, 1))
    up, old = max(smile, 0), c["old"]
    v = move(r["v"], mouth_open=-.10*(1 - smooth(o, 0, .12)) + .44*o, mouth_corner_puller=.80*up*(1 - .35*o), mouth_depression=.7*max(-smile, 0), mouth_retraction=.35*max(wide, 0)*o,
             mouth_pursing=.65*max(-wide, 0)*o, eye_both_closure=float(np.clip(blink, 0, 1)), eye_both_slit=(.30*max(cheer, 0) + .10*up)*(1 - blink), eye_both_opened_up=.5*max(brow, 0)*(1 - blink),
             eyebrows_both_up=.8*max(brow, 0), eyebrows_both_down=.9*max(angry, 0), eyebrows_both_inner_up=.8*max(-angry, 0))
    out = [part(v, "lash", rgb("#4a382e") if old else rgb("#1a100c") if c["fem"] > .4 else rgb(c["skin"])*.42, "strand")]
    out += [eyeball(c, m, q, look) for m, q in r["eyes"]]
    if c["facial_hair"] != "none":
        out.append(whiskers(c, v))
    if o > .10:
        out.append(teeth(r, w=float(smooth(o, .10, .45))))
    return v, out


def skin(c, v, Q, hidden=None):
    """the skin over posed points v. Q: rotation of the head. hidden: triangles left after what the clothes cover was cut away, see body.clip"""
    k = key(c)
    r = rest(k)
    lip = tuple(rgb(c["lip_color"])) if c["lip_color"] else None
    f, t = smoothing("skin")
    p = f(v)
    n, col, at = normals(p, t), complexion(k, c["skin"], c["hair_color"], lip, c["fem"]), r["p"]
    q = n[r["near"]]@Q                                                                # folds of the lips must not catch the light from behind
    q[q[:, 2] < .45] = q[q[:, 2] < .45]*A(1, 1, 0) + A(0, 0, .45)
    n[r["near"]] = q@Q.T
    if hidden is not None:
        t, i, j, w = hidden
        p, n, col, at = (np.concatenate([x, x[i]*(1 - w) + x[j]*w]) for x in (p, n, col, at))
    return Mesh(p, n, col, t, "face", p=at, tex=skin_paint(c))


def teeth(r, w):
    """the edge of the upper teeth, as one soft row that hardly shows below the lip"""
    line = r["line"]
    x = np.linspace(-1, 1, 41)*line[-1, 0]*.80
    y0, z0 = line[0, 1], float(line[0, 2]) - .085
    z = z0 - 1.1*x*x
    low = y0 - .020*w + .06*x*x + .003*np.abs(np.sin(x*48))
    v = np.concatenate([np.stack([x, low + h, z - .02*h], 1) for h in (0, .02, .10)]).astype(f32)
    shade = np.tile(1 - .97*np.abs(x/x[-1])**2.5, 3)[:, None]
    i = (np.arange(40)[None] + np.array([0, 41])[:, None]).ravel()
    t = np.concatenate([np.stack([i, i + 1, i + 42], 1), np.stack([i, i + 42, i + 41], 1)])
    return Mesh(v, np.broadcast_to(A(0, 0, 1), v.shape), rgb("#b8a896")*shade, t, "mouth")
