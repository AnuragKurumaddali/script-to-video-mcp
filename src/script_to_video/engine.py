"""A small 3D renderer in numpy: triangle meshes, perspective camera, depth buffer, shadow map,
ambient occlusion, soft lighting, fog, depth of field and anti-aliasing. World units are metres, +y is up."""
from functools import lru_cache
import numpy as np

f32 = np.float32
A = lambda *x: np.array(x, f32)


def norm(v):
    return v / np.maximum(np.sqrt((v * v).sum(-1, keepdims=True)), 1e-9)


def rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], f32)


def smooth(x, a=0., b=1.):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2*x)


def mix(a, b, t):
    return a + (b - a) * t


def rgb(h):
    """'#rrggbb' -> linear light colour"""
    return (np.array([int(h[i:i+2], 16) for i in (1, 3, 5)], f32) / 255) ** 2.2


# --------------------------------------------------------------------------- materials
# spec, gloss, skin-softness, fuzz (soft edge glow), emission, pattern, two-sided
MATS = {
 "matte": (.02, 10, 0, .12, 0, None, 0), "skin": (.06, 16, 1., .24, 0, None, 0), "face": (.06, 16, 1., .24, 0, "call", 0), "rib": (.0, 8, 0, .42, 0, "rib", 0), "wear": (.01, 8, 0, .34, 0, "call", 0), "cloth": (.01, 8, 0, .34, 0, "cloth", 0), "cloth2": (.01, 8, .3, .34, 0, "cloth", 1), "print": (.02, 9, 0, .34, 0, "print", 0), "quilt": (.02, 9, 0, .34, 0, "quilt", 0),
 "hair": (.17, 48, 0, .10, 0, "hair", 0), "fur": (.02, 10, .4, .42, 0, "fur", 0), "furface": (.02, 10, .4, .36, 0, "call", 0), "gloss": (.22, 34, 0, .14, 0, None, 0), "brass": (.75, 26, 0, .30, 0, "brass", 0), "mouth": (.06, 20, .5, 0, .06, None, 1),
 "strand": (.07, 20, .30, .16, 0, None, 1), "eye": (.55, 160, .3, 0, 0, "call", 0),
 "wood": (.07, 18, 0, .08, 0, "wood", 0), "floor": (.10, 22, 0, .06, 0, "tiles", 0), "wall": (.0, 5, 0, .04, 0, "plaster", 0), "grass": (.02, 8, .4, .16, 0, "grass", 0), "leaf": (.06, 12, .9, .16, 0, "leaf", 1), "thatch": (.0, 6, .2, .30, 0, "thatch", 1),
 "bark": (.02, 8, 0, .08, 0, "bark", 0), "glow": (0, 5, 0, 0, 1., None, 1), "rug": (.0, 5, 0, .24, 0, "rug", 0), "tex": (.02, 10, 0, .06, .0, "tex", 1), "texglow": (0, 5, 0, 0, 1., "tex", 1), "knit": (.0, 6, 0, .40, 0, "knit", 1), "weave": (.0, 6, 0, .40, 0, "call", 1),
}
MAT_ID = {k: i for i, k in enumerate(MATS)}
_M = np.array([v[:5] for v in MATS.values()], f32)
_PAT = [v[5] for v in MATS.values()]
_TWO = np.array([v[6] for v in MATS.values()], bool)
TEX = {}      # texture name -> linear image; mesh.tex picks one


class Mesh:
    __slots__ = "v n c p f mat tex shadow".split()

    def __init__(s, v, n, c, f, mat="matte", p=None, tex=None, shadow=True):
        s.v, s.n, s.f, s.mat, s.tex, s.shadow = v.astype(f32), n.astype(f32), f, mat, tex, shadow
        c = np.asarray(c, f32); s.c = np.broadcast_to(c, v.shape) if c.ndim == 1 else c
        s.p = s.v if p is None else p.astype(f32)       # pattern coordinates stay with the object

    def at(s, t=(0, 0, 0), R=None, k=1.):
        """copy, scaled by k, rotated by R, moved to t"""
        k = np.asarray(k, f32); v, n = s.v * k, s.n / k if k.ndim else s.n
        if R is not None: v, n = np.einsum("ij,kj->ki", R, v), np.einsum("ij,kj->ki", R, n)
        if k.ndim: n = norm(n)
        m = Mesh(v + A(*t), n, s.c, s.f, s.mat, s.p, s.tex, s.shadow)
        return m

    def paint(s, c): return Mesh(s.v, s.n, c, s.f, s.mat, s.p, s.tex, s.shadow)


def place(meshes, t=(0, 0, 0), R=None, k=1.):
    return [m.at(t, R, k) for m in meshes]


def join(ms):
    o = np.cumsum([0] + [len(m.v) for m in ms])
    return Mesh(np.concatenate([m.v for m in ms]), np.concatenate([m.n for m in ms]), np.concatenate([m.c for m in ms]),
                np.concatenate([m.f + k for m, k in zip(ms, o)]), ms[0].mat, np.concatenate([m.p for m in ms]), ms[0].tex, ms[0].shadow)


# --------------------------------------------------------------------------- shapes
_faces = {}
def grid(P, c, mat="matte", wrap=False, flip=False, p=None, **kw):
    """surface from a (rows, cols, 3) array of points; wrap closes the columns into a ring"""
    a, b = P.shape[:2]; key = (a, b, wrap, flip)
    if key not in _faces:
        i, j = np.meshgrid(np.arange(a-1), np.arange(b if wrap else b-1), indexing="ij"); j2 = (j+1) % b
        q = np.stack([i*b+j, i*b+j2, (i+1)*b+j2, (i+1)*b+j], -1).reshape(-1, 4)
        f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        _faces[key] = f[:, ::-1] if flip else f
    du = np.gradient(P, axis=0)
    dv = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) if wrap else np.gradient(P, axis=1)
    n = norm(np.cross(dv, du)) * (-1 if flip else 1)
    c = np.asarray(c, f32)
    if c.ndim == 2: c = np.repeat(c[:, None], b, 1)
    return Mesh(P.reshape(-1, 3), n.reshape(-1, 3), c if c.ndim == 1 else c.reshape(-1, 3), _faces[key], mat, None if p is None else p.reshape(-1, 3), **kw)


def tube(pts, r, c, mat="matte", seg=16, side=None, caps=True, p=None, **kw):
    """swept tube. caps: rounded ends (or their height). r: radius per point, or (n,2) for an oval (first radius lies along `side`)"""
    pts = np.asarray(pts, f32); r = np.asarray(r, f32); n = len(pts)
    if side is None: q = np.abs(pts[-1] - pts[0]); side = (0, 0, 1) if q[0] > max(q[1], q[2])*.8 else (1, 0, 0)
    r = np.broadcast_to(r, (n,)) if r.ndim < 2 else r
    if r.ndim == 1: r = np.stack([r, r], 1)
    c = np.asarray(c, f32); c = np.broadcast_to(c, (n, 3))
    T = norm(np.gradient(pts, axis=0))
    if caps:                                             # round both ends
        q = np.array([0.03, .38, .71, .92], f32); d = np.sqrt(1 - q*q); lim = 9 if caps is True else caps; m0, m1 = min(r[0].min(), lim), min(r[-1].min(), lim)
        pts = np.concatenate([pts[0] - T[0]*(d*m0)[:, None], pts, pts[-1] + T[-1]*(d[::-1]*m1)[:, None]])
        r = np.concatenate([r[0]*q[:, None], r, r[-1]*q[::-1, None]]); c = np.concatenate([c[:1].repeat(4, 0), c, c[-1:].repeat(4, 0)])
        T = np.concatenate([T[:1].repeat(4, 0), T, T[-1:].repeat(4, 0)])
        if np.ndim(side) == 2: side = np.concatenate([side[:1].repeat(4, 0), side, side[-1:].repeat(4, 0)])
    S = np.broadcast_to(np.asarray(side, f32), T.shape); S = norm(S - (S*T).sum(-1, keepdims=True)*T); U = np.cross(T, S)
    a = np.arange(seg) * 2*np.pi/seg
    P = pts[:, None] + S[:, None]*(np.cos(a)[None, :, None]*r[:, None, :1]) + U[:, None]*(np.sin(a)[None, :, None]*r[:, None, 1:])
    L = np.concatenate([[0], np.cumsum(np.sqrt((np.diff(pts, axis=0)**2).sum(-1)))])
    if p is None: p = np.stack([np.cos(a)[None]*r[:, :1], np.broadcast_to(L[:, None], (len(L), seg)), np.sin(a)[None]*r[:, 1:]], -1)
    return grid(P.astype(f32), c, mat, wrap=True, p=p, **kw)


def ball(r, c, mat="matte", nu=14, nv=22):
    r = np.broadcast_to(np.asarray(r, f32), (3,)); u = np.linspace(.02, np.pi-.02, nu); a = np.arange(nv)*2*np.pi/nv
    P = np.stack([np.sin(u)[:, None]*np.cos(a)[None], np.broadcast_to(-np.cos(u)[:, None], (nu, nv)), -np.sin(u)[:, None]*np.sin(a)[None]], -1).astype(f32)
    m = grid(P, c, mat, wrap=True); m.n = norm(m.v / r); m.v = m.v * r; m.p = m.v
    return m


def lathe(prof, c, mat="matte", seg=28, **kw):
    """turn a list of (radius, height) around the y axis"""
    pr = np.asarray(prof, f32); a = np.arange(seg)*2*np.pi/seg
    P = np.stack([pr[:, :1]*np.cos(a), np.broadcast_to(pr[:, 1:], (len(pr), seg)), -pr[:, :1]*np.sin(a)], -1)
    return grid(P.astype(f32), c, mat, wrap=True, **kw)


def box(size, c, mat="matte", r=.02, n=5):
    """rounded box centred on the origin"""
    h = np.asarray(size, f32)/2; r = min(r, h.min()*.98); out = []
    for ax in range(3):
        k = [n if h[i] < .4 else n*3 for i in range(3)]; u, v = (ax+1) % 3, (ax+2) % 3
        def ticks(i): e = np.linspace(0, 1, 4)*r; return np.concatenate([-h[i]+e, np.linspace(-h[i]+r, h[i]-r, k[i])[1:-1], h[i]-e[::-1]])
        a, b = np.meshgrid(ticks(u), ticks(v), indexing="ij")
        for s in (1, -1):
            P = np.zeros(a.shape + (3,), f32); P[..., u] = a; P[..., v] = b; P[..., ax] = s*h[ax]
            q = np.clip(P, -(h-r), h-r); N = norm(P - q); m = grid(q + N*r, c, mat, flip=s > 0); m.n = N.reshape(-1, 3)
            out.append(m)
    m = join(out); m.p = m.v
    return m


def sdf_mesh(f, lo, hi, step, c, mat="matte"):
    """smooth blended shape: mesh of f(p) = 0 by surface nets. c: colour or function of position"""
    ax = [np.arange(l, h + step, step, dtype=f32) for l, h in zip(lo, hi)]; g = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    D = f(g); S = D < 0; sh = np.array(D.shape); cs = sh - 1
    acc = np.zeros((*cs, 3), f32); cnt = np.zeros(cs, f32)
    for a in range(3):
        o = [(0, 1) if i != a else (0,) for i in range(3)]; u = np.eye(3, dtype=int)[a]
        for i in o[0]:
            for j in o[1]:
                for k in o[2]:
                    s0 = tuple(slice(q, q+n) for q, n in zip((i, j, k), cs)); s1 = tuple(slice(q+e, q+e+n) for q, e, n in zip((i, j, k), u, cs))
                    d0, d1 = D[s0], D[s1]; x = S[s0] != S[s1]; t = np.where(x, d0 / np.where(x, d0 - d1, 1), 0)
                    q = np.array([i, j, k], f32) + t[..., None]*u; acc += q*x[..., None]; cnt += x
    act = cnt > 0; idx = np.full(cs, -1); idx[act] = np.arange(act.sum())
    v = (np.argwhere(act) + acc[act]/cnt[act][:, None])*step + A(*lo); F = []
    for a in range(3):
        b, d = (a+1) % 3, (a+2) % 3; u = np.eye(3, dtype=int)
        s0 = [slice(1, n-1) for n in cs]; s0[a] = slice(0, cs[a]); s1 = list(s0); s1[a] = slice(1, cs[a]+1)
        e0, e1 = S[tuple(s0)], S[tuple(s1)]; at = np.argwhere(e0 != e1); up = e0[tuple(at.T)]
        at = at + np.array([0 if i == a else 1 for i in range(3)]); q = [idx[tuple((at - x).T)] for x in (0*u[b], u[b], u[b]+u[d], u[d])]
        q = np.stack(q, 1); q[~up] = q[~up][:, ::-1]; F += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    e = step*.5; n = norm(np.stack([f(v + e*u) - f(v - e*u) for u in np.eye(3, dtype=f32)], -1))
    v = v - n*np.clip(f(v), -step, step)[:, None]        # snap to the true surface
    return Mesh(v, n, c(v) if callable(c) else c, np.concatenate(F), mat)


def ell(p, c, r):
    """distance-like field of an ellipsoid"""
    r = A(*r) if np.ndim(r) else A(r, r, r); q = (p - A(*c))/r; k = np.sqrt((q*q).sum(-1)); return (k - 1)*r.min()


def cap(p, a, b, ra, rb=None):
    a, b = A(*a), A(*b); d = b - a; h = np.clip(((p - a)*d).sum(-1)/(d*d).sum(), 0, 1)
    return np.sqrt((((p - a) - h[..., None]*d)**2).sum(-1)) - (ra + ((ra if rb is None else rb) - ra)*h)


def join_soft(k, *d):
    r = d[0]
    for x in d[1:]:
        h = np.clip(.5 + .5*(x - r)/k, 0, 1); r = x + (r - x)*h - k*h*(1-h)
    return r


# --------------------------------------------------------------------------- rasteriser
def raster(x, y, iz, F, two, W, H):
    """visibility pass: for every pixel the nearest triangle. iz: 1/depth (bigger = nearer) -> (z buffer, triangle ids)"""
    zb = np.zeros(W*H, f32); tb = np.full(W*H, -1, np.int32)
    X, Y, Z = x[F], y[F], iz[F]
    ar = (X[:, 1]-X[:, 0])*(Y[:, 2]-Y[:, 0]) - (X[:, 2]-X[:, 0])*(Y[:, 1]-Y[:, 0])
    y0 = np.maximum(np.ceil(Y.min(1) - .5), 0); y1 = np.minimum(np.floor(Y.max(1) - .5), H-1)
    ok = (Z.min(1) > 0) & (y1 >= y0) & (X.max(1) > 0) & (X.min(1) < W) & ((ar < -1e-6) | (two & (ar > 1e-6)))
    ids = np.flatnonzero(ok)
    if not len(ids): return zb, tb
    X, Y, Z, ar, y0, y1 = X[ids], Y[ids], Z[ids], ar[ids], y0[ids].astype(np.int32), y1[ids].astype(np.int32)
    ox = X[:, 0].copy()
    # barycentric b1, b2 as linear functions of (px - ox, py - y0)
    a1 = (Y[:, 2]-Y[:, 0])/ar; c1 = -(X[:, 2]-X[:, 0])/ar; a2 = -(Y[:, 1]-Y[:, 0])/ar; c2 = (X[:, 1]-X[:, 0])/ar
    ry = y0 + .5 - Y[:, 0]; h = y1 - y0 + 1; cost = np.cumsum(h*(X.max(1)-X.min(1) + 2)); s = 0; M = len(ids)
    while s < M:
        e = max(s+1, int(np.searchsorted(cost, (cost[s-1] if s else 0) + 3e6)))
        hh = h[s:e]; k = np.repeat(np.arange(s, e), hh); dy = np.arange(len(k)) - np.repeat(np.cumsum(hh) - hh, hh)
        yy = (ry[k] + dy).astype(f32); r1 = c1[k]*yy; r2 = c2[k]*yy; lo = np.full(len(k), -1e9, f32); hi = np.full(len(k), 1e9, f32)
        for sl, r in ((a1[k], r1), (a2[k], r2), (-a1[k]-a2[k], 1-r1-r2)):     # row span where all three are >= 0
            sl = np.where(np.abs(sl) < 1e-9, 1e-9, sl); q = -r/sl; pos = sl > 0
            lo = np.where(pos, np.maximum(lo, q), lo); hi = np.where(pos, hi, np.minimum(hi, q))
        oxk = ox[k]; xl = np.clip(np.ceil(lo + oxk - .5), 0, W).astype(np.int32); xr = np.clip(np.floor(hi + oxk - .5), -1, W-1).astype(np.int32)
        n = xr - xl + 1; g = n > 0; n, k, xl, dy, r1, r2, oxk = n[g], k[g], xl[g], dy[g], r1[g], r2[g], oxk[g]
        if len(n):
            z0 = Z[k, 0]; d1 = Z[k, 1]-z0; d2 = Z[k, 2]-z0; zx = a1[k]*d1 + a2[k]*d2; z00 = z0 + r1*d1 + r2*d2 + (xl + .5 - oxk)*zx
            off = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)).astype(np.int32)
            z = np.repeat(z00, n) + off*np.repeat(zx, n); p = np.repeat((y0[k] + dy)*W + xl, n) + off
            z = z.astype(f32); np.maximum.at(zb, p, z); w = zb[p] == z; tb[p[w]] = np.repeat(k, n)[w]
        s = e
    v = tb >= 0; tb[v] = ids[tb[v]]
    return zb, tb


class Camera:
    def __init__(s, eye, at, fov=35, roll=0., focus=None, dof=0.):
        s.eye, s.at, s.fov = A(*eye), A(*at), fov; f = norm(s.at - s.eye); r = norm(np.cross(f, A(np.sin(roll), np.cos(roll), 0)))
        s.R = np.stack([r, np.cross(r, f), f]).astype(f32); s.focus = focus or float(np.sqrt(((s.at - s.eye)**2).sum())); s.dof = dof

    def project(s, v, W, H):
        q = np.einsum("ij,kj->ki", s.R, v - s.eye); z = q[:, 2]; g = H/2/np.tan(np.radians(s.fov)/2); ok = z > .06; i = np.where(ok, 1/np.where(ok, z, 1), 0)
        return W/2 + q[:, 0]*g*i, H/2 - q[:, 1]*g*i, i.astype(f32)


def boxblur(im, r, n=2):
    """fast soft blur by running sums"""
    if r < 1: return im
    for _ in range(n):
        for ax in (0, 1):
            p = [(0, 0)]*im.ndim; p[ax] = (r+1, r); c = np.cumsum(np.pad(im, p, mode="edge"), axis=ax, dtype=np.float64)
            N = im.shape[ax]; im = ((np.take(c, np.arange(2*r+1, N+2*r+1), ax) - np.take(c, np.arange(N), ax))/(2*r+1)).astype(f32)
    return im


def half(im): return (im[::2, ::2] + im[1::2, ::2] + im[::2, 1::2] + im[1::2, 1::2])/4


def grow(im, k):
    """smooth upscale by an integer factor"""
    for ax in (0, 1):
        N = im.shape[ax]; q = np.clip((np.arange(N*k) + .5)/k - .5, 0, N-1.001); i = q.astype(int); w = (q - i).astype(f32); w = w.reshape([-1, 1, 1][:im.ndim] if ax == 0 else [1, -1, 1][:im.ndim])
        im = np.take(im, i, ax)*(1-w) + np.take(im, i+1, ax)*w
    return im


# --------------------------------------------------------------------------- surface patterns
_r = np.random.default_rng(3)
def _noise(n, cells):
    s = 0
    for k, c in enumerate(cells):
        g = _r.random((c, c)).astype(f32); q = np.arange(n)*c/n; i = q.astype(int); w = smooth(q - i).astype(f32); a = lambda i, j: g[np.ix_(i % c, j % c)]
        s = s + (mix(mix(a(i, i), a(i, i+1), w[None]), mix(a(i+1, i), a(i+1, i+1), w[None]), w[:, None]) - .5)/(1.6**k)
    return (s/np.abs(s).max()).astype(f32)
NOISE = _noise(512, (8, 16, 32, 64, 128))


def nz(u, v): return NOISE[np.floor(v*512).astype(np.int32) & 511, np.floor(u*512).astype(np.int32) & 511]


def folds(x, y, z, C, N, k):
    """soft drapery: long vertical creases that tilt the light and deepen the colour in the valleys"""
    a = np.arctan2(x, z); w = 2.2*nz(a*.11 + .2, y*.55); f = lambda b: .5*np.sin(b*7 + w*2.2 + y*5) + .35*np.sin(b*13 - y*4 + w*3.1 + 1.); s = f(a); g = f(a + .06) - f(a - .06)
    return C*(1 + (.13*k*s) + .10*nz(a*.2, y*.9))[:, None], N - (g*.62*k)[:, None]*np.stack([np.cos(a), 0*a, -np.sin(a)], 1)


def fleece(x, y, z, C, N):
    """the fine nap of thick soft cloth"""
    s = nz(x*4.1 + z*3.3, y*4.3 + z); return C*(1 + .11*s)[:, None], N + np.stack([s, nz(y*4.7, x*4.1 + z*3.7), 0*s], 1)*.16


GOLD = rgb("#e9b04a")
def pattern(kind, P, C, N, tex=None):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    if kind == "cloth": C, N = folds(x, y, z, C, N, .5); C, N = fleece(x, y, z, C, N)
    elif kind == "rib": a = np.arctan2(x, z); C = C*(.88 + .16*np.cos(a*22))[:, None]; N = N + (.35*np.sin(a*22))[:, None]*np.stack([np.cos(a), 0*a, -np.sin(a)], 1)
    elif kind == "print":                                  # hand block print: rows of little gold flowers
        a = np.arctan2(x, z); n = 22; v = y/.036; i = np.floor(v); u = a/(2*np.pi)*n + (i % 2)*.5; u, v = np.mod(u, 1) - .5, v - i - .5
        d = np.hypot(u, v); t = np.arctan2(v, u); m = smooth(d, .17 + .05*np.cos(4*t), .10 + .04*np.cos(4*t)); C = mix(C, GOLD, (.50*np.clip(m, 0, 1))[:, None]); C, N = folds(x, y, z, C, N, .5); C, N = fleece(x, y, z, C, N)
    elif kind == "quilt":                                  # the same print on cushions, laid flat
        u, v = x/.075, (y + z)/.075; i = np.floor(v); u = u + (i % 2)*.5; u, v = u - np.floor(u) - .5, v - i - .5; d = np.hypot(u, v); t = np.arctan2(v, u); m = smooth(d, .19 + .06*np.cos(4*t), .11 + .05*np.cos(4*t)); C = mix(C, GOLD, (.55*m)[:, None])*(1 + .16*nz(x*1.1, y*1.1 + z))[:, None]
    elif kind == "knit":
        w = np.sin(x*110)*np.sin(z*110 + y*110); s = nz(x*.9, z*.9 + y*.8); C = C*(1 + .10*w + .22*s)[:, None]; N = N + (np.cos(x*110)*.12 + s*.5)[:, None]*A(1, 0, 0) + (np.cos(z*110 + y*110)*.12)[:, None]*A(0, .3, 1)
    elif kind in ("hair", "fur"):
        a = np.arctan2(x, z)
        if kind == "hair": s = .7*nz(a*1.9, y*.35 + .3) + .8*nz(a*6, y*.22) + .3*nz(a*11, y*.3 + .5); C = C*(1 + .40*s)[:, None]; N = N + (s*.12)[:, None]*A(1, 0, .4)
        else: s = nz(x*6 + z*2.2, y*1.6 + z*1.4) + .7*nz(x*13 + z*4, y*4 + z*3); C = C*(1 + .34*s)[:, None]; N = N + np.stack([s, s*.5, nz(z*7 + x, y*2)], 1)*.38
    elif kind == "brass": C = C*(1 + .25*nz(x*2 + z, y*2))[:, None]; N = N + (nz(x*3 + z*2, y*3)*.18)[:, None]*A(1, .5, .5)
    elif kind == "tiles":                                  # old terracotta floor
        u, v = x/.46, z/.46; i, j = np.floor(u), np.floor(v); e = np.maximum(np.abs(u - i - .5), np.abs(v - j - .5)); q = np.sin(i*12.9 + j*78.2)*43.7; q = q - np.floor(q)
        C = C*((.84 + .30*q + .22*nz(x*.5, z*.5) + .12*nz(x*2.1, z*2.1))*(1 - .38*smooth(e, .465, .492)))[:, None]*mix(A(1.05, .98, .92), A(.96, 1.02, 1.06), q[:, None])
    elif kind == "plaster":                                # lime-washed mud wall
        s = nz(x*.22 + z*.22, y*.22) + .5*nz(x*.7 + z*.7 + .4, y*.55); C = C*(1 + .26*s)[:, None]*(1 + s[:, None]*A(.06, 0, -.10)); N = N + (nz(x*1.3 + z*1.3, y*1.1)*.10)[:, None]*A(1, 1, 0)
    elif kind == "thatch":
        s = nz(x*2.5 + z*2.5, y*.22) + .7*nz(x*6 + z*5, y*.5); C = C*(1 + .5*s)[:, None]*(1 - .30*smooth(np.mod(y*5, 1), .75, 1.))[:, None]; N = N + (s*.4)[:, None]*A(1, .2, .3)
    elif kind == "wood":
        g = nz(x*.35 + z*.3, y*2.2 + z*2.2 + x*.05); C = C*(1 + .28*g + .10*np.sin(28*(y + z) + 8*g))[:, None]
    elif kind == "grass":
        s = nz(x*.9, z*.9) + .8*nz(x*4, z*4.5); C = C*(1 + .32*s)[:, None]; N = N + np.stack([s, 0*s, nz(z*5, x*5)], 1)*.35
    elif kind == "leaf": C = C*(1 + .35*nz(x*3 + z, y*3 + z*2))[:, None]
    elif kind == "bark":
        a = np.arctan2(x, z); s = nz(a*.9, y*.35) + .6*nz(a*2.6, y*.9); C = C*(1 + .5*s)[:, None]; N = N + (s*.5)[:, None]*A(1, .2, .4)
    elif kind == "rug":
        d = np.sqrt(x*x*.55 + z*z); a = np.arctan2(z, x*.74); r_ = d*4.4; k = np.floor(r_); f = r_ - k - .5; m = smooth(np.abs(f) + .05*np.cos(a*(8 + 8*np.maximum(k, 0))), .20, .12)*(k > 0); C = np.where((k % 2 < 1)[:, None], C, C*A(.66, .55, .62)); C = mix(C, rgb("#e8b878"), (m*.20)[:, None])*(1 + .3*nz(x*3, z*3))[:, None]
    elif kind == "tex":
        h, w = tex.shape[:2]; u = np.clip(x*w - .5, 0, w-1.01); v = np.clip((1-y)*h - .5, 0, h-1.01); i, j = v.astype(int), u.astype(int); a, b = (v-i)[:, None], (u-j)[:, None]
        C = C*mix(mix(tex[i, j], tex[i, j+1], b), mix(tex[i+1, j], tex[i+1, j+1], b), a)
    return C, N


# --------------------------------------------------------------------------- the renderer
LIGHT = dict(sun=(-.62, .70, .62), sun_c=(1.70, 1.34, .98), sky=(.30, .25, .32), ground=(.25, .15, .10), fill=(.7, .25, .7), fill_c=(.17, .15, .19), rim=(.42, .30, .20), back=(.55, .42, -.72), back_c=(3.3, 2.2, 1.2),
             fog=(1.0, .78, .50), fog_d=.0, fog_0=4., bg=(.9, .75, .55), points=(), center=(0, .8, 0), span=3.2, exposure=1., soft=3.2, beam=None, paint=1., near=None)
_taps = np.array([(np.sqrt((i+.5)/22)*np.cos(i*2.39996), np.sqrt((i+.5)/22)*np.sin(i*2.39996)) for i in range(22)], f32)


def render(meshes, cam, light=None, W=1280, H=720, sparks=()):
    """meshes -> linear-light float image (H, W, 3). sparks: soft glowing dots (pos, radius, colour, alpha)"""
    L = {**LIGHT, **(light or {})}; o = np.cumsum([0] + [len(m.v) for m in meshes])
    V = np.concatenate([m.v for m in meshes]); N = np.concatenate([m.n for m in meshes]); C = np.concatenate([m.c for m in meshes]); P = np.concatenate([m.p for m in meshes])
    F = np.concatenate([m.f + k for m, k in zip(meshes, o)]).astype(np.int32); nf = [len(m.f) for m in meshes]
    fm = np.repeat(np.array([MAT_ID[m.mat] for m in meshes], np.int16), nf); fo = np.repeat(np.arange(len(meshes), dtype=np.int32), nf)
    W2, H2 = W*2, H*2
    x, y, iz = cam.project(V, W2, H2); zb, tb = raster(x, y, iz, F, _TWO[fm], W2, H2)
    # --- shade once per pixel, and once per sub-sample only where an edge crosses the pixel
    zs = zb.reshape(H2, W2); Q = [(0, 0), (0, 1), (1, 0), (1, 1)]; ids = np.append(fo, -1)[tb].reshape(H2, W2); z0 = zs[::2, ::2]; i0 = ids[::2, ::2]
    lin = np.arange(W2*H2, dtype=np.int32).reshape(H2, W2); lst = [lin[::2, ::2].ravel()]; slot = []
    edge = np.zeros((H, W), bool); hairy = np.append(np.array([m.mat == "strand" for m in meshes]), False)[i0]
    for a, b in Q[1:]: edge |= (ids[a::2, b::2] != i0) | (np.abs(zs[a::2, b::2] - z0) > np.where(hairy, .0015, .02)*z0)
    e = np.flatnonzero(edge)
    for a, b in Q[1:]: lst.append(lin[a::2, b::2].ravel()[e])
    px = np.concatenate(lst); T = tb[px]; hit = T >= 0; col = np.empty((len(px), 3), f32); bg = L["bg"]
    ry = (px // W2).astype(f32); rx = (px % W2).astype(f32); g = 1/(H2/2/np.tan(np.radians(cam.fov)/2))
    D = np.stack([(rx + .5 - W2/2)*g, (H2/2 - ry - .5)*g, np.ones(len(px), f32)], 1).astype(f32) @ cam.R      # view rays, z = 1
    if (~hit).any(): col[~hit] = bg(norm(D[~hit])) if callable(bg) else A(*bg)
    # ambient occlusion from the depth buffer, at half resolution
    a0 = z0[::2, ::2]; h, w = a0.shape; zc = 1/np.maximum(a0, 1e-3); occ = np.zeros_like(a0); yy, xx = np.mgrid[0:h, 0:w]; gp = h/2/np.tan(np.radians(cam.fov)/2)
    for r in (.07, .22) if L["near"] is None else (.016, .06, .22):
        R = np.clip(r*gp*a0, 1, 60)
        for q in range(4):
            dx = (np.cos(q*.785 + r*9)*R).astype(np.int32); dy = (np.sin(q*.785 + r*9)*R).astype(np.int32)
            p1 = a0[np.clip(yy+dy, 0, h-1), np.clip(xx+dx, 0, w-1)]; p2 = a0[np.clip(yy-dy, 0, h-1), np.clip(xx-dx, 0, w-1)]
            lim = r*2.2*a0*a0; d1 = p1 - a0; d2 = p2 - a0; d1 = np.where(d1 > lim, 0, np.maximum(d1, -lim)); d2 = np.where(d2 > lim, 0, np.maximum(d2, -lim))
            occ += np.clip((d1 + d2)*.5*zc*zc/r*2.2, 0, 1)
    ao = grow(np.exp(-1.15*boxblur(occ, 2)/2.2), 2)
    # shadow map seen from the sun
    sd = norm(A(*L["sun"])); sr = norm(np.cross(A(0, 1, .01), sd)); su = np.cross(sd, sr); SM = 1536; sp = L["span"]; ctr = A(*L["center"]); cast = np.concatenate([np.full(len(m.f), m.shadow) for m in meshes])
    q = V - ctr; tex = SM/(2*sp); sx, sy, sz = (q@sr)*tex + SM/2, (q@su)*tex + SM/2, (q@sd) + 40
    sm, _ = raster(sx, sy, sz.astype(f32), F[cast], np.ones(cast.sum(), bool), SM, SM)
    if L["near"]:                                        # a second, much sharper map around the faces
        nc, ns = A(*L["near"][0]), L["near"][1]; nt = SM/(2*ns); q = V - nc; nx, ny = (q@sr)*nt + SM/2, (q@su)*nt + SM/2; nm, _ = raster(nx, ny, ((q@sd) + 40).astype(f32), F[cast], np.ones(cast.sum(), bool), SM, SM)
    # --- surface attributes at the visible points
    for k in np.array_split(np.flatnonzero(hit), max(1, H*W//250000)):     # in slices, to keep memory small
        Tk = T[k]; tri = F[Tk]; zi = zb[px[k]]; pos = cam.eye + D[k]/zi[:, None]
        A0 = V[tri[:, 0]]; e1 = V[tri[:, 1]] - A0; e2 = V[tri[:, 2]] - A0; pv = pos - A0; d11 = (e1*e1).sum(1); d12 = (e1*e2).sum(1); d22 = (e2*e2).sum(1); p1 = (pv*e1).sum(1); p2 = (pv*e2).sum(1)
        den = 1/np.maximum(d11*d22 - d12*d12, 1e-20); b1 = np.clip((d22*p1 - d12*p2)*den, 0, 1)[:, None]; b2 = np.clip((d11*p2 - d12*p1)*den, 0, 1)[:, None]; b0 = 1 - b1 - b2
        at = lambda X: X[tri[:, 0]]*b0 + X[tri[:, 1]]*b1 + X[tri[:, 2]]*b2
        n, c, pp = at(N), at(C), at(P); m = fm[Tk]; view = -norm(D[k]); ob = fo[Tk]
        for i in np.unique(m):
            if not _PAT[i]: continue
            s = np.flatnonzero(m == i)
            if _PAT[i] == "call":                            # the mesh brings its own brush: painted faces
                for j in np.unique(ob[s]): t = s[ob[s] == j]; c[t], n[t] = meshes[j].tex(pp[t], c[t], n[t], 2*g/zi[t])
            elif _PAT[i] == "tex":
                for j in np.unique(ob[s]): t = s[ob[s] == j]; c[t], n[t] = pattern("tex", pp[t], c[t], n[t], TEX[meshes[j].tex])
            else: c[s], n[s] = pattern(_PAT[i], pp[s], c[s], n[s])
        n = norm(n); nv = (n*view).sum(1); fl = _TWO[m] & (nv < 0); n[fl] *= -1; nv = np.abs(nv)
        spec, gloss, sss, fuzz, emis = _M[m].T
        q = pp*A(1.7, 1.7, 1.7); w = nz(q[:, 0] + q[:, 2]*.6, q[:, 1] + q[:, 2]*.5)*(emis < .5)*(1 - .85*(sss >= 1)); c = c*(1 + w[:, None]*A(.17, .10, .02)*(1 if L["paint"] else .3))      # pigment that dried unevenly
        # soft shadow: average many shadow-map taps around the point
        q = pos + n*.018 - ctr; ux, uy, uz = (q@sr)*tex + SM/2, (q@su)*tex + SM/2, (q@sd) + 40 + .012; sh = np.zeros(len(k), f32); rad = L["soft"]
        for tx, ty in _taps*rad*2: sh += sm[np.clip(uy+ty, 0, SM-1).astype(np.int32)*SM + np.clip(ux+tx, 0, SM-1).astype(np.int32)] < uz
        sh /= len(_taps); out = (np.abs(ux - SM/2) > SM/2-3) | (np.abs(uy - SM/2) > SM/2-3); sh[out] = 1
        if L["near"]:
            q = pos + n*.009 - nc; ux, uy, uz = (q@sr)*nt + SM/2, (q@su)*nt + SM/2, (q@sd) + 40 + .003; s = np.flatnonzero((np.abs(ux - SM/2) < SM/2 - 24) & (np.abs(uy - SM/2) < SM/2 - 24)); z_ = np.zeros(len(s), f32)
            for tx, ty in _taps*.034*nt: z_ += nm[np.clip(uy[s]+ty, 0, SM-1).astype(np.int32)*SM + np.clip(ux[s]+tx, 0, SM-1).astype(np.int32)] < uz[s]
            w = smooth(SM/2 - 24 - np.maximum(np.abs(ux[s] - SM/2), np.abs(uy[s] - SM/2)), 0, SM*.15); sh[s] = mix(sh[s], z_/len(_taps), w)
        aoq = ao.ravel()[((ry[k]//2)*W + rx[k]//2).astype(np.int32)]
        wrap = sss[:, None]*A(.42, .16, .10) + .06; ndl = (n@sd)[:, None]; dif = np.clip((ndl + wrap)/(1 + wrap), 0, 1)
        shc = sh[:, None]**(1 - sss[:, None]*A(.45, .1, 0)); lit = dif*shc*A(*L["sun_c"])
        up = (n[:, 1]*.5 + .5)[:, None]; aoc = aoq[:, None]**(1 - sss[:, None]*A(.35, .05, 0)); amb = mix(A(*L["ground"]), A(*L["sky"]), up)*aoc
        fd = norm(A(*L["fill"])); lit += amb + np.clip((n@fd)*.6 + .4, 0, 1)[:, None]*A(*L["fill_c"])*aoc
        hv = norm(sd + view); sp_ = (np.clip((n*hv).sum(1), 0, 1)**gloss*spec*sh)[:, None]*A(*L["sun_c"]); hf = norm(fd + view); sp_ += (np.clip((n*hf).sum(1), 0, 1)**gloss*spec*.7)[:, None]*A(*L["fill_c"])
        for pt, pc, pr in L["points"]:
            d = A(*pt) - pos; r2 = (d*d).sum(1); d /= np.sqrt(r2)[:, None]; fall = (1/(1 + r2/(pr*pr)))[:, None]*A(*pc); lit += np.clip(((n*d).sum(1)[:, None] + wrap)/(1+wrap), 0, 1)*fall*aoc
            sp_ += (np.clip((n*norm(d + view)).sum(1), 0, 1)**gloss*spec)[:, None]*fall
        bd = norm(A(*L["back"])); lit += (np.clip((n@bd)*1.1 + .25, 0, 1)*np.clip(1.15 - nv, 0, 1)**2.6*(sss*.5 + fuzz*2.4 + .1)*aoq)[:, None]*A(*L["back_c"])      # golden edge light
        if L["beam"]: lit += (np.clip(n@norm(A(*L["beam"]["d"])), 0, 1)*through(L["beam"], pos))[:, None]*A(*L["beam"]["c"])*2.4*aoc
        fr = (1 - nv)**3; lit += (fr*fuzz*3*aoq*(.4 + .6*up[:, 0]))[:, None]*A(*L["rim"])
        res = c*lit*(1 - emis)[:, None] + c*emis[:, None]*np.where(emis == 1, 1, 2.)[:, None] + sp_
        if L["fog_d"]:
            dist = np.sqrt(((pos - cam.eye)**2).sum(1)); fo_ = 1 - np.exp(-L["fog_d"]*np.maximum(dist - L["fog_0"], 0)); res = mix(res, A(*L["fog"]), (fo_*np.where(emis == 1, .3, 1))[:, None])
        col[k] = res
    img = col[:H*W].reshape(H, W, 3).copy(); j = H*W; ne = len(e)
    if ne:
        s = np.minimum(col[:H*W][e], 3.)                # average the four sub-samples on edges
        for q in range(3): s = s + np.minimum(col[j+q*ne:j+(q+1)*ne], 3.)
        img.reshape(-1, 3)[e] = s/4
    zfull = 1/np.maximum(z0, .02)
    if cam.dof:                                          # background and foreground melt away from the focus distance
        coc = np.clip(np.abs(1/zfull - 1/cam.focus)*cam.focus*cam.dof - .10, 0, 1); hf_ = half(img); b1_ = grow(boxblur(hf_, 2), 2); b2_ = grow(boxblur(half(hf_), 3), 4)
        ck = grow(boxblur(half(half(coc)), 1), 4); ck = np.maximum(np.where(zfull < cam.focus, ck, 0), coc)[..., None]
        img = mix(img, b1_, np.clip(ck*2.5, 0, 1)); img = mix(img, b2_, np.clip(ck*2 - .7, 0, 1))
    if L["paint"]: img = mix(img, gouache(img, H, np.isin(np.append(fm, -1)[tb].reshape(H2, W2)[::2, ::2], [MAT_ID[q] for q in ("face", "furface", "texglow", "skin", "hair", "strand", "eye", "fur", "cloth", "print", "rib", "wear", "gloss", "matte", "brass")])*(.72 if L["near"] else 1.)), L["paint"])
    if L["beam"]:                                        # sunbeams: march each ray and add the lit dust
        S = 8; h, w = H//S, W//S; yy, xx = np.mgrid[0:h, 0:w]; d = np.stack([((xx + .5)*S*2 - W2/2)*g, (H2/2 - (yy + .5)*S*2)*g, np.ones((h, w))], -1).reshape(-1, 3).astype(f32)@cam.R; zf = np.minimum(zfull[S//2::S, S//2::S][:h, :w].ravel(), 7.); a = np.zeros(h*w, f32); K = 26
        for i in range(K): p = cam.eye + d*(zf*(i + .5)/K)[:, None]; a += through(L["beam"], p)*(.75 + .9*nz(p[:, 0]*.35 + L["beam"].get("t", 0)*.010, p[:, 1]*.35 + p[:, 2]*.2))*zf/K
        a = grow(boxblur(a.reshape(h, w), 1), S); a = np.pad(a, ((0, H - a.shape[0]), (0, W - a.shape[1])), mode="edge"); img = img + (1 - np.exp(-a*.30))[..., None]*A(*L["beam"]["c"])*.62
    for p, r, sc, al in sparks:
        X, Y, I = cam.project(A(*p)[None], W, H); X, Y, I = float(X[0]), float(Y[0]), float(I[0])
        if I <= 0: continue
        R = r*H/2/np.tan(np.radians(cam.fov)/2)*I; x0, x1, y0, y1 = int(max(0, X-R)), int(min(W, X+R+2)), int(max(0, Y-R)), int(min(H, Y+R+2))
        if x1 <= x0 or y1 <= y0 or R > 600: continue
        yy, xx = np.mgrid[y0:y1, x0:x1]; d = np.clip(1 - ((xx-X)**2 + (yy-Y)**2)/(R*R + .3), 0, 1); w_ = (d*d*al*(zfull[y0:y1, x0:x1] > 1/I - r))[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1]*(1 - w_) + A(*sc)*w_
    return img*L["exposure"]


def through(b, p):
    """how much sun reaches point p through the window b: at (centre), half (half size), d (towards the sun)"""
    d = norm(A(*b["d"])); t = (b["at"][2] - p[:, 2])/d[2]; x, y = np.abs(p[:, 0] + d[0]*t - b["at"][0]), np.abs(p[:, 1] + d[1]*t - b["at"][1]); hx, hy = b["half"]; e = .03 + .035*np.maximum(t, 0)
    return (smooth(hx - x, -e, e)*smooth(hy - y, -e, e)*(1 - .75*smooth(e*.6 + .025 - x, 0, e))*(1 - .75*smooth(e*.6 + .025 - np.abs(y - hy*.0), 0, e))*(t > 0)).astype(f32)


def gouache(img, H, fine):
    """brush pass (a soft Kuwahara filter): every pixel takes the calmest of the patches around it, so colour gathers
    into flat dabs with crisp edges. Faces get a much finer brush."""
    k = H/1280; g = round(8*k) + 2; x = np.pad(np.sqrt(np.clip(img, 0, 6)), ((g, g), (g, g), (0, 0)), mode="edge"); fine = np.pad(fine, g, mode="edge"); out = []
    for r in (max(1, round(2*k)), max(2, round(4.5*k))):
        q = boxblur(np.concatenate([x, (x*x).sum(-1, keepdims=True)], -1), max(1, r//2) if r > 1 else 1, 1); m = q[..., :3]; v = np.maximum(q[..., 3:] - (m*m).sum(-1, keepdims=True), 0); s = 0; w = 0
        for a in np.arange(8)*np.pi/4:
            sh = (int(round(np.sin(a)*r)), int(round(np.cos(a)*r))); wi = 1/(v + 2e-4)**2.5; wi = np.roll(wi, sh, (0, 1)); s = s + np.roll(m, sh, (0, 1))*wi; w = w + wi
        out.append(s/w)
    f = boxblur(fine.astype(f32), max(1, round(3*k)), 1)[..., None]; big = mix(out[1], x, .45); return mix(big, x, f)[g:-g, g:-g]**2


@lru_cache(None)
def _paper(H, W):
    r = np.random.default_rng(1); n = boxblur(r.normal(size=(H, W)).astype(f32), 1, 1); n = n - np.roll(n, (1, 1), (0, 1)); yy, xx = np.mgrid[0:H, 0:W]; k = 1280/H; return (1 + .007*n/n.std() + .035*nz(xx*k/900, yy*k/900))[..., None]


def finish(img, vignette=.30, real=False):
    """glow, film curve, warm storybook grade, paper grain -> 8-bit sRGB array. real: a neutral film grade without paper"""
    if real: return film(img)
    H, W = img.shape[:2]; k = H/1280; b = half(half(np.minimum(np.maximum(img - .85, 0), 3))); img = img + grow(boxblur(b, max(1, round(5*k))) + .8*boxblur(b, max(2, round(20*k))), 4)*.24
    x = np.maximum(img, 0); x = x*(1 + x*.08)/(1 + x*.62)*1.22                         # soft shoulder
    l = (x@A(.25, .65, .10))[..., None]; x = l + (x - l)*1.10; c = np.clip(x, 0, 1)**(1/2.2); x = mix(x, (c*c*(3 - 2*c))**2.2, .42); x = x*mix(A(1.02, .96, 1.04), A(1.03, 1., .93), smooth(l, .02, .5)) + A(.010, .006, .007)      # plum shadows, honey lights
    yy, xx = np.mgrid[-1:1:H*1j, -1:1:W*1j]; x = x*(1 - vignette*smooth((xx*xx*.7 + yy*yy).astype(f32), .5, 1.9))[..., None]*A(1, 1, 1)
    return (np.clip(np.clip(x, 0, 1)**(1/2.2)*_paper(H, W), 0, 1)*255 + .5).astype(np.uint8)


def film(img):
    """how a camera sees it: a little halation, a filmic curve, natural colour and fine moving-picture grain"""
    H, W = img.shape[:2]; k = H/1280; b = half(half(np.minimum(np.maximum(img - .95, 0), 3))); img = img + grow(boxblur(b, max(1, round(5*k))) + .7*boxblur(b, max(2, round(22*k))), 4)*.13
    tone = lambda x: np.clip(x*(2.51*x + .03)/(x*(2.43*x + .59) + .14), 0, 1); x = np.maximum(img, 0)*.74; l = (x@A(.25, .65, .10))[..., None]; x = mix(tone(x), np.minimum(x*tone(l)/np.maximum(l, 1e-4), 1), .6); l = (x@A(.25, .65, .10))[..., None]; x = l + (x - l)*.90; x = x*mix(A(.96, 1., 1.06), A(1.02, 1., .97), smooth(l, .02, .5))
    yy, xx = np.mgrid[-1:1:H*1j, -1:1:W*1j]; x = x*(1 - .20*smooth((xx*xx*.7 + yy*yy).astype(f32), .5, 1.9))[..., None]
    return (np.clip(np.clip(x, 0, 1)**(1/2.2)*mix(1, _paper(H, W), .35), 0, 1)*255 + .5).astype(np.uint8)


def panel(o, u, v, c, mat="matte", nu=24, nv=14, **kw):
    """flat rectangle from corner o along u and v, facing u x v"""
    a, b = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij"); o, u, v = A(*o), A(*u), A(*v)
    P = o + a[..., None]*u + b[..., None]*v; m = grid(P.astype(f32), c, mat, flip=True, **kw); m.n = np.broadcast_to(norm(np.cross(u, v)), m.v.shape).astype(f32)
    if mat in ("tex", "texglow"): m.p = np.stack([a, b, 0*a], -1).reshape(-1, 3).astype(f32)
    return m
