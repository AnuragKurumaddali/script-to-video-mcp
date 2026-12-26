"""Head, eyes, hair and hands of the realistic look: sculpted lids over real eyeballs, brows and hair made of single strands,
hands with jointed fingers. Units are head radii (hand units for the hands); y = 0 is the height of the eyes."""
import numpy as np

from . import human
from .engine import A, Mesh, ball, cap, ell, f32, join_soft, mix, nz, rgb, rot, sdf_mesh, smooth

STEP = .024
EYE_Z, LID = .610, .022                                   # depth of the eyeball's middle, thickness of the lids
SCALP, AXES = A(0, .20, -.08), A(.80, .83, .91)
# height of the hairline above the middle of the scalp, in radians, from the front (0) to the back (1)
LINE = ((0, .08, .16, .24, .31, .37, .41, .46, .56, .63, 1.), (.55, .57, .56, .45, .22, .00, -.16, .06, -.08, -.50, -.68))
unit = lambda v: v/np.maximum(np.sqrt((v*v).sum(-1, keepdims=True)), 1e-6)


def lids(u, h, fem):
    """the open eye: height of the upper and the lower lid at u, -1 at the nose and 1 at the temple"""
    a = np.clip(1 - np.abs(np.clip(u, -1, 1))**2.4, 0, 1)
    slant = .10*h*u*(1 + .6*fem)
    return h*(.86 - .06*u)*a**.55 + slant, -h*(.70 + .10*u)*a**.62 + slant


def head_field(c):
    jaw, fem, old = c["jaw"], c["fem"], c["old"]
    ex, ey, ew, eh, _ = c["face"]
    my, mw = c["lips"]
    rb = ew*1.16

    def f(p):
        q = p.copy()
        q[..., 0] = np.abs(q[..., 0])
        x, y, z = q[..., 0], q[..., 1], q[..., 2]
        d = join_soft(.26, ell(q, (0, .22, -.10), (.79, .81, .90)), ell(q, (0, -.22, .16), (.575, .62, .625)))
        d = join_soft(.15, d, ell(q, (.235*jaw, -.56, .20), (.255*jaw, .20, .34)))                           # corners of the jaw
        d = join_soft(.10, d, ell(q, (.17*jaw, -.665, .40), (.17, .135, .19)))
        d = join_soft(.20, d, ell(q, (0, -.765, .515), (.150 + .16*(jaw - .8), .105, .145)))                  # chin
        d = join_soft(.15, d, ell(q, (.43, -.17, .46), (.180, .140, .19)))                                   # cheekbones
        d = join_soft(.16, d, ell(q, (.33, -.29, .49), (.17, .17, .18)))                                     # cheeks
        d = join_soft(.12, d, ell(q, (.26, ey + .235, .660), (.26, .075, .100 + .020*(1 - fem))))            # brow
        d = -join_soft(.11, -d, ell(q, (ex - .030, ey + .01, 1.00), (ew*1.30, .165, .215)))                  # sockets
        # nose: bridge, tip, wings and nostrils
        k = 1.04 - .17*fem
        d = join_soft(.085, d, cap(q, (0, ey + .10, .735), (0, -.225, .865), .040*k, .054*k))
        d = join_soft(.050, d, ell(q, (0, -.262, .885), (.076*k, .062, .078)), ell(q, (.076*k, -.282, .815), (.050*k, .046, .070)))
        d = -join_soft(.018, -d, ell(q, (.042*k, -.325, .850), (.024*k, .018, .032)))
        # mouth: a gentle mound with two lips
        d = join_soft(.10, d, ell(q, (0, my + .02, .640), (mw*.95, .105, .085)))
        d = join_soft(.030, d, ell(q, (0, my + .030, .718), (mw*.84, .032, .042)), ell(q, (0, my - .040, .708), (mw*.68, .042, .050)))
        d = -join_soft(.050, -d, ell(q, (0, my - .125, .830), (.11, .030, .040)))                            # the hollow above the chin
        d = -join_soft(.030, -d, ell(q, (0, my + .105, .800), (.022, .040, .026)))
        if old:
            d = join_soft(.12, d, ell(q, (.33, -.50, .40), (.14, .16, .16)))
        # eyelids over the ball of the eye, with the almond opening cut out
        e = np.sqrt((x - ex)**2 + (y - ey)**2 + (z - EYE_Z)**2)
        d = join_soft(.040, d, e - rb - LID)
        T, B = lids((x - ex)/ew, eh, fem)
        gap = np.maximum(np.maximum(y - ey - T, B - y + ey), (np.abs(x - ex) - ew)*.6)
        d = np.where((z > EYE_Z) & (np.abs(x - ex) < ew*1.3), np.maximum(d, -np.maximum(gap, rb - .02 - e)), d)
        a, b = np.cos(.24), np.sin(.24)                                                                      # ears
        r = np.stack([a*(x - .775) + b*(z + .06), y + .06, -b*(x - .775) + a*(z + .06)], -1)/.84
        ear = np.maximum(ell(r, (0, 0, 0), (.070, .205, .130)), -ell(r, (.060, .02, .030), (.050, .140, .082)))
        return join_soft(.05, d, ear, ell(r, (.012, -.02, .055), (.030, .050, .030)))
    return f


def brow_line(c, k, brow, angry):
    """height of the eyebrow, k from -1 at the nose to 1 at the temple"""
    ey, h = c["face"][1], c["face"][3]
    return ey + h + .108 + .040*(1 - k*k) + .020*np.clip(k + .2, -1, .5) - .030*np.clip(k - .3, 0, 1) + brow*.040 + angry*.060*(k - .25)


def pose(c, v, smile, o):
    """moves the skin of the face: a smile lifts the cheeks and pulls the corners of the mouth"""
    x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]
    s = max(smile, 0)*(z > .2)
    my, hw = c["lips"][0], c["lips"][1]*1.08
    bend = smile*.098*(np.minimum((x/hw)**2, 1.5) - .30)*np.exp(-((y - my)/.13)**2)*np.exp(-(x/.33)**4)*(z > .2)
    corner = np.exp(-(((x - .19)/.11)**2 + ((y + .54)/.10)**2))*s
    cheek = np.exp(-(((x - .36)/.17)**2 + ((y + .28)/.14)**2))*s
    return v + np.stack([np.sign(v[:, 0])*.018*corner, bend + .030*cheek, .020*cheek - .012*corner], 1).astype(f32)


def eyeballs(c, look, blink, cheer, angry, brow):
    """both eyes. The part of a closing lid that has left the opening is painted on the ball"""
    ex, ey, w, h, ri = c["face"]
    fem = c["fem"]
    skin, eye = rgb(c["skin"])*A(.86, .74, .70), rgb(c["eyes"])
    blink = float(np.clip(blink, 0, 1))

    def paint(s):
        X, Y = s*ex + float(look[0])*w*.62 - s*w*.04, ey + float(look[1])*h*.80 + h*.10

        def f(p, C, n, fp):
            x, y = p[:, 0], p[:, 1]
            aa = np.maximum(fp/c["R"]*1.1, .003)
            ed = lambda d, k=1.: np.clip(.5 - d/(aa*k), 0, 1)[:, None]
            u, v = (x*s - ex)/w, y - ey
            T, B = lids(u, h, fem)
            shade = smooth(T - v, .0, h*.75)[:, None]                                                         # the lid's shadow
            C = mix(rgb("#cdbab0"), rgb("#fffaf4"), shade)
            C = mix(C, rgb("#c98f80"), (np.exp(-((u + .95)/.13)**2)*.9 + .22*smooth(np.abs(u), .55, 1.))[:, None])
            dx, dy = x - X, y - Y
            q = np.hypot(dx, dy)/ri
            ray = nz(np.arctan2(dy, dx)*1.9 + 2, q*.12)
            iris = mix(eye*.40, eye*2.6 + A(.035, .016, .0), (smooth(-dy/ri + .10, -.7, .9)*(.75 + .50*ray))[:, None])
            iris = iris*(1 - .80*smooth(q, .78, 1.))[:, None]
            iris = mix(iris, rgb("#060303"), smooth(q, .50, .43)[:, None])*(.45 + .55*shade)
            C = mix(C, iris, ed((q - 1)*ri, 1.5))
            g = np.maximum(ed(np.hypot(dx - ri*.30, dy - ri*.36) - ri*.20), .45*ed(np.hypot(dx + ri*.36, dy + ri*.40) - ri*.09))
            C = mix(C, A(1.9, 1.8, 1.65), g)
            drop = np.clip(blink + .30*max(angry, 0)*np.clip(.3 - u, 0, 1) + .26*max(-angry, 0)*np.clip(u + .2, 0, 1) - .1*max(brow, 0), 0, 1)
            low = mix(T, B, .92*drop)
            C = mix(C, skin, ed(low - v)*(drop > .01)[:, None])
            C = mix(C, rgb("#1c100c"), ed(np.abs(low - v) - .012)*(drop > .01)[:, None])
            up = B + (T - B)*(.30*cheer)*(1 - blink)
            C = mix(C, skin*1.1, ed(v - up)*(cheer > .02))
            return C, n
        return f
    out = []
    for s in (1, -1):
        m = ball(w*1.16 - .004, A(1, 1, 1), "eye", 34, 46).at((s*ex, ey, EYE_Z))
        m.p, m.tex = m.v, paint(s)
        out.append(m)
    return out


def painted(c, brow, angry, mouth, smile):
    """the colours of the skin and the lips"""
    ex, ey, w, h, _ = c["face"]
    fem, old, R = c["fem"], c["old"], c["R"]
    skin, hair = rgb(c["skin"]), rgb(c["hair_color"])
    blush, dark, line = skin*A(1.10, .60, .50), skin*A(.46, .29, .24), rgb("#1c100c")
    o, wide, smile = float(np.clip(mouth[0], 0, 1)), mouth[1], float(np.clip(smile, -1, 1))
    my, mw = c["lips"]

    def f(p, col, n, fp):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        aa, ax = np.maximum(fp/R*1.15, .004), np.abs(x)
        front = smooth(z, .10, .35)
        col, n = col.copy(), n.copy()

        def lay(k, m, where=front):
            col[:] = col + (np.asarray(k, f32) - col)*(np.clip(m, 0, 1)*where)[:, None]
        ed = lambda d, s=1.: np.clip(.5 - d/(aa*s), 0, 1)
        dot = lambda cx, cy, sx, sy: np.exp(-(((x - cx)/sx)**2 + ((y - cy)/sy)**2))
        two = lambda cx, cy, sx, sy: np.exp(-(((ax - cx)/sx)**2 + ((y - cy)/sy)**2))
        # --- skin in brushed patches: yellow forehead, red middle, cooler jaw
        dab = nz(x*.55 + 3, y*.55 + z*.3) + .5*nz(x*1.7 + z, y*1.6 + 2)
        col *= (1 + dab[:, None]*A(.075, .10, .12))
        lay(skin*A(1.06, 1.02, .88), .5*smooth(y, .22, .55))
        lay(blush, .55*two(.40, -.25, .20, .14) + .34*dot(0, -.26, .10, .08) + .12*dot(0, -.80, .15, .09))
        lay(blush, .50*two(.86, -.08, .12, .20)*(1 - front), 1.)
        lay(skin*A(.80, .74, .74), .12*smooth(-y, .60, .85))
        lay(dark, .32*two(ex - .02, ey + h*1.45, w*1.0, .045) + .16*old*two(ex, ey - h*1.35, w*.8, .030))
        lay(skin*A(1.12, 1.08, 1.02), .55*two(ex - .02, ey - h*1.55, w*.95, .060)*(1 - .5*old))
        lay(dark, .75*two(.042, -.324, .021, .012))
        fold = np.abs(ax - (.150 + .32*(-.33 - y) + .08*smile))
        lay(dark, (.30*old + .07*max(smile, 0))*np.exp(-(fold/.018)**2)*smooth(y, -.60, -.48)*smooth(-y, .31, .38))
        if old:
            for k, yy in enumerate((.40, .47, .54)):
                g = y - yy - .014*np.sin(x*7 + k*2) + .06*x*x
                lay(dark, .24*np.exp(-(g/.009)**2)*smooth(.40 - ax, 0, .25))
            for k in (-1, 0, 1):
                lay(dark, .36*np.exp(-((y - ey - .01 - k*(ax - .46)*.42 - k*.014)/.008)**2)*smooth(ax, .50, .54)*smooth(.70 - ax, 0, .10))
        if c["facial_hair"] == "none" and c["stubble"]:
            lay(mix(skin, hair, .55), .24*smooth(-y, .40, .60)*smooth(.60 + y*.50 - ax*.9, -.30, .05)*(1 - dot(0, my, .20, .06)))
        if c["hair"] != "bald":
            lay(hair*.45, smooth(-hairline(p), -.012, .045), 1.)
            for s in (1, -1):                                                                                 # a soft base under the hairs of the brow
                k = (x*s - ex + .012)/.215
                mid = brow_line(c, k, brow, angry)
                lay(hair*(.6 if c["grey"] else .9), .80*np.exp(-((y - mid)/(c["brow"]*(1.15 - .55*np.clip(k, 0, 1))))**4)*smooth(1 - np.abs(k), 0, .28))
        # --- rims of the lids
        for s in (1, -1):
            u, v = (x*s - ex)/w, y - ey
            T, B = lids(u, h, fem)
            on = (np.abs(u) < 1.0)*(z > EYE_Z)
            lay(line, .95*ed(np.abs(v - T - .004) - (.013 + .010*fem)*(.55 + .55*np.clip(u*.5 + .5, 0, 1)))*on*smooth(u, -.95, -.55))
            lay(skin*A(1.0, .80, .74), .65*smooth(-u, .72, .95)*(np.abs(v) < h)*(np.abs(u) < 1.12)*(z > EYE_Z))
            lay(blush*.75, .55*ed(np.abs(v - B) - .010, 2)*on)
            lay(dark, .60*np.exp(-((v - T - h*.36)/.012)**2)*smooth(1.0 - np.abs(u), 0, .3)*on)
        # --- mouth
        hw = mw*(1.02 + .13*wide*(.4 + .6*o) + .08*max(smile, 0) - .10*o)
        arc = 1 - np.clip(x/hw, -1, 1)**2
        base = my
        H = o*.200*(1 - .12*wide)
        rn = np.sqrt(np.maximum(arc, 0))
        top, low = base + H*.12*rn, base - H*.88*rn
        near = (z > .3)*(ax < hw + .15)
        lip = rgb(c["lip_color"]) if c["lip_color"] else mix(skin*A(.90, .50, .44), rgb("#b04a44"), .15 + .30*fem)
        up = .056*arc**.7*(1 - .32*np.exp(-(x/.030)**2) + .10*np.exp(-((ax - .055)/.035)**2))
        m = ed(np.maximum(y - top - up, low - .074*arc**.65 - y), 3.)*ed(ax - hw*.98, 2)*near
        lay(lip*A(.88, .82, .82), m*(.62 + .22*fem)*(y > base))
        lay(lip*1.08, m*(.55 + .27*fem)*(y <= base))
        if o > .03:
            gap = ed(np.maximum(y - top, low - y))*ed(ax - hw)*near
            lay(rgb("#3a100d"), gap)
            lay(rgb("#a8433f"), gap*smooth(1.1 - np.hypot(x/(hw*.62), (y - my + H*.80)/(H*.42 + .001)), 0, .3))
            lay(rgb("#e6d8c6")*(1 - .10*smooth(np.abs(np.mod(x/.040, 1) - .5), .43, .5))[:, None]*(1 - .55*smooth(ax/hw, .30, .80))[:, None], gap*smooth(.92 - ax/hw, 0, .14)*ed(top - H*.44*np.sqrt(np.maximum(arc, 0)) - y)*min(1, o*6))
        lay(dark*.5, .90*ed(np.abs(y - top) - .0065*(.4 + .6*arc), 1.5)*ed(ax - hw)*near*(1 - .6*min(1, o*4)))
        lay(dark, .45*np.exp(-(((ax - hw*1.03)/.018)**2 + ((y - my)/.018)**2))*near)
        if "bindi" in c["acc"]:
            lay(rgb("#9c1420"), ed(np.hypot(x, y - ey - .235) - .028))
        return col, n
    return f


# --------------------------------------------------------------------------- strands
def strands(P, width, C, out, k=3, mat="strand"):
    """many thin tubes as one mesh. P: (n, steps, 3), width: (n, steps), C: (n, steps, 3) colours, out: directions away from the skin"""
    n, M = P.shape[:2]
    T = unit(np.gradient(P, axis=1) + 1e-7)
    S = unit(np.cross(T, out) + 1e-7)
    U = np.cross(S, T)
    a = np.arange(k)*2*np.pi/k + np.pi/6
    ring = S[:, :, None]*np.cos(a)[None, None, :, None] + U[:, :, None]*(np.sin(a)[None, None, :, None]*.7)
    V = P[:, :, None] + ring*width[..., None, None]
    N = unit(ring*.35 + out[:, :, None])
    i, j, g = np.meshgrid(np.arange(n), np.arange(M - 1), np.arange(k), indexing="ij")
    at = lambda i, j, g: i*M*k + j*k + g % k
    F = np.concatenate([np.stack([at(i, j, g), at(i, j, g + 1), at(i, j + 1, g + 1)], -1).reshape(-1, 3), np.stack([at(i, j, g), at(i, j + 1, g + 1), at(i, j + 1, g)], -1).reshape(-1, 3)])
    return Mesh(V.reshape(-1, 3), N.reshape(-1, 3), np.repeat(C[:, :, None], k, 2).reshape(-1, 3), F, mat)


def brows(c, depth, brow, angry):
    """eyebrows of single hairs. depth: function (x, y) -> z of the skin"""
    ex, ey, w, h, _ = c["face"]
    r, n, M, out = np.random.default_rng(8), 190 if c["fem"] or not c.get("anatomy") else 330, 5, []
    col = rgb(c["hair_color"])*(.62 if c["grey"] else .85)
    if c.get("anatomy") and not c["old"]:
        col = mix(col, rgb(c["skin"]), (.16 + .20*c.get("young", 0.)) if c["fem"] else .04)
    for s in (1, -1):
        k = r.uniform(-1, 1, n)
        flat = max(1 - 2*c["fem"], 0) if c.get("anatomy") else 0.                       # a man's brows lie lower and straighter
        mid = lambda k, flat=flat: brow_line(c, k, brow, angry)*(1 - .55*flat) + .55*flat*(brow_line(c, np.zeros(1), brow, angry)[0] - .012 - .016*k - .035*np.clip(k - .3, 0, 1)) - .018*flat
        thick = c["brow"]*1.25*(1 - .60*np.clip(k, 0, 1) - .25*np.clip(-k - .5, 0, 1))
        x0, y0 = ex - .012 + k*1.17*w, mid(k) + thick*r.uniform(-1, .7, n)
        t = np.linspace(0, 1, M)[None]
        rise = np.interp(k, [-1, -.5, .2, 1], [.95, .55, .15, -.10])[:, None]
        L = r.uniform(.055, .085, n)[:, None]*min(1, w/.16)
        x, y = x0[:, None] + t*L*np.sqrt(np.maximum(1 - rise**2, .1)), y0[:, None] + t*L*rise + (mid(np.clip(k + .3, -1, 1)) - mid(k))[:, None]*t*.6
        z = depth(s*x, y) + .014 + .008*np.sin(np.pi*t)
        P = np.stack([s*x, y, z], -1).astype(f32)
        W = .0046*np.array([.8, 1, .9, .6, .15])[None]*r.uniform(.8, 1.2, (n, 1))
        out.append(strands(P, W, np.broadcast_to(col*r.uniform(.75, 1.25, (n, 1, 1)), P.shape), np.broadcast_to(unit(A(s*.3, .1, 1)), P.shape)))
    return out


def lashes(c, blink):
    ex, ey, w, h, _ = c["face"]
    n, M, out = 15, 5, []
    for s in (1, -1):
        u = np.linspace(-.35, 1., n)
        T, B = lids(u, h, c["fem"])
        y0 = mix(T, B, .92*float(np.clip(blink, 0, 1))) + ey
        x0, rb = ex + u*w, w*1.16 + LID
        z0 = EYE_Z + np.sqrt(np.maximum(rb**2 - (x0 - ex)**2 - (y0 - ey)**2, .002))
        L, t = (.030 + .045*np.clip(u + .35, 0, 1))[:, None], np.linspace(0, 1, M)[None]
        up = .85 - 1.3*float(np.clip(blink, 0, 1))
        P = np.stack([s*(x0[:, None] + t*L*(.15 + .75*np.clip(u, 0, 1))[:, None]), y0[:, None] + L*(up*t**1.6 - .15*t), z0[:, None] + L*.75*t], -1).astype(f32)
        out.append(strands(P, .0075*np.array([1, .9, .7, .45, .12])[None]*np.ones((n, 1)), np.broadcast_to(rgb("#140b08"), P.shape), np.broadcast_to(A(0, .3, .95), P.shape)))
    return out


def low(c):
    """how much lower the hair starts on a younger forehead"""
    return .10*(1 - c["old"]) if c.get("anatomy") else 0.


def burn(c):
    """sideburns: how much further down a man's hair grows in front of the ear"""
    return .30*max(1 - 2*c["fem"], 0) if c.get("anatomy") else 0.


def hairline(v, down=0., side=0.):
    """how far above the hairline a point of the head is, in radians, below zero inside the hair"""
    d = unit((v - SCALP)/AXES)
    a = np.arctan2(d[..., 0], d[..., 2])
    return np.interp(np.abs(a)/np.pi, *LINE) - down*smooth(np.cos(a), .2, .7) - side*np.exp(-((np.abs(a)/np.pi - .425)/.028)**2) + .014*np.sin(a*7 + 1) - np.arcsin(np.clip(d[..., 1], -1, 1))


def surface(c):
    """-> function: how far the skin is from the middle of the scalp in each direction, in units of AXES"""
    f = head_field(c)

    def reach(u):
        lo, hi = np.full(u.shape[:-1], .6, f32), np.full(u.shape[:-1], 1.5, f32)
        for _ in range(10):
            m = (lo + hi)/2
            inside = f((u*m[..., None]*AXES + SCALP).astype(f32)) < 0
            lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
        return hi[..., None]
    return reach


def locks(c, knot):
    """combed hair: strands grow from the scalp, follow a direction, and gather in tufts. knot: height of the bun or tail, or None"""
    style, r = c["hair"], np.random.default_rng(5)
    long_, N, M = style in ("bob", "long"), 6500, 17
    part = -.24
    q = unit(r.normal(size=(60000, 3)))
    down, burns, whole = low(c), burn(c), c["anatomy"] and not c["old"]
    inside = -hairline(q*AXES + SCALP, down, burns)
    q = q[(inside > .01) & (r.random(len(q)) < .45 + .55*smooth(inside, .16, .02))][:N]      # denser along the edge
    a = r.uniform(-1, 1, 1900)                                                                                # extra rows along the hairline and the parting
    up = np.interp(np.abs(a), *LINE) - down*smooth(np.cos(a*np.pi), .2, .7) - burns*np.exp(-((np.abs(a) - .425)/.028)**2) + .014*np.sin(a*np.pi*7 + 1) + .11*r.random(1900)**1.5
    rows = [np.stack([np.sin(a*np.pi)*np.cos(up), np.sin(up), np.cos(a*np.pi)*np.cos(up)], 1)]
    if long_:
        b, w_ = r.uniform(.56, 2.5, 3200), r.normal(0, .022, 3200)
        rows.append(unit(np.stack([part*np.sin(b) + w_, np.sin(b), np.cos(b)], 1)))
    q = np.concatenate([q, *rows])
    N = len(q)
    edge = smooth(-hairline(q*AXES + SCALP, down, burns), .16, .0)[:, None]
    crown, front = smooth(q[:, 1:2], .15, .75), smooth(q[:, 2:3], -.1, .5)
    length = {"bob": 1.40 if whole else 1.75, "long": 2.9}.get(style, .62)*r.uniform(.82, 1.1, (N, 1))
    if style in ("short", "neat"):
        length = length*(.28 + .77*crown)*(1 - .25*edge)
    whorl, trim = unit(A(.10, .80, -.62)), style in ("short", "neat") and whole
    if trim:                                                                                                  # clipped close at the sides and the nape
        length = (.10 + .38*smooth(q[:, 1:2], .05, .62) + .10*front*crown)*(1 - .45*edge*(1 - front))*r.uniform(.80, 1.12, (N, 1))
    if knot is not None:
        length = np.full((N, 1), 2.6)
    lift, skin, x, pts = r.uniform(.0, .075, (N, 1))*(.45 + .55*crown if style in ("short", "neat") else 1), (human.reach if c["anatomy"] else surface)(c), q.copy(), []
    if trim:
        lift = r.uniform(.0, .05, (N, 1))*(.18 + .82*smooth(q[:, 1:2], .10, .70))
    elif long_ and whole:
        lift = lift*(.25 + .75*smooth(np.abs(q[:, :1] - part), .02, .25))
    side = np.where(q[:, :1] + r.normal(0, .035, (N, 1)) > part, 1., -1.)
    if style == "pigtails":
        side = np.where(q[:, :1] > 0, 1., -1.)
    aim = None if knot is None else unit((A(0, knot, -1.0) - SCALP)/AXES)*np.ones((N, 1))
    if style == "pigtails":                                                                                   # one behind each ear
        aim = unit(np.concatenate([side*.80, 0*side - .22, 0*side - .52], 1))
    grow = np.linspace(.12, 1.7, M)
    grow = grow/grow[1:].sum()                                                                                # short first steps, so roots follow the scalp
    done = np.cumsum(np.concatenate([[0], grow[1:]]))
    for i in range(M):
        t = done[i]
        up = unit(x)
        step = length*(grow[i] if i else 0)
        if knot is not None:
            d = aim - up
            step = np.minimum(step, np.sqrt((d*d).sum(-1, keepdims=True)))
        elif long_:
            free = np.maximum(smooth(np.abs(up[:, :1]), .52, .80), 1 - front)                                # past the face it may fall
            d = A(1, 0, 0)*side*(1.15*smooth(up[:, 1:2], .05, .7) + .9*front*(1 - free)) + A(0, -1, 0)*(.12 + 1.1*free) + A(0, 0, -1)*(.35*front)
        elif trim:                                                                                            # away from the whorl, the front brushed up and to the side
            brushed = mix(A(0, -.45, -1.), A(1.0, .10, -.75) if style == "neat" else A(.80, .35, -.80), smooth(q[:, 1:2], .30, .75))
            d = mix(unit(up - whorl), brushed, smooth(q[:, 2:3], -.30, .20))
        else:
            sweep = A(.60, 0, -.70) if style == "neat" else A(.28, .05, -.80)
            d = sweep*crown + A(0, -.50, -.85)*(1 - crown) + A(0, .60, 0)*crown*smooth(q[:, 2:3], .1, .9)*(t < .45)
        flat = d - (d*up).sum(-1, keepdims=True)*up
        hang = x[:, 1:2] < -.15 if long_ else np.zeros((N, 1), bool)
        x = np.where(hang, x + unit(d*A(.2, 1, .2))*step, unit(x + unit(flat)*step))
        high = {"short": .25, "neat": .20}.get(style, .11 if knot is None else .05)*(crown if not long_ and knot is None else 1)
        if trim:
            high = .13*crown*(.45 + .75*front)
        puff = skin(unit(x)) + .010 + (lift + high*np.sin(np.pi*min(t*.9, 1))**.8)*min(1, t*5)*(1 - .35*edge)
        y = x*puff
        if long_:
            goal = 1.13 + lift*1.7 + .050*np.sin(x[:, 1:2]*4.2 + q[:, :1]*2) - .26*smooth(-x[:, 1:2], .7, 2.2)
            if whole:
                goal = 1.05 + lift*1.3 + .022*np.sin(x[:, 1:2]*3.4 + q[:, :1]*2) - .06*smooth(-x[:, 1:2], .9, 2.2)
            k = goal/np.maximum(np.sqrt((x[:, [0, 2]]**2).sum(-1, keepdims=True)), .2)
            y = mix(y, x*np.concatenate([k, 0*k + 1, k], 1), np.where(hang, smooth(-x[:, 1:2], .15, .75), 0))
            y = y*(1 + A(.045 if whole else .085, 0, .02)*smooth(np.abs(x[:, :1]), .60, .85)*smooth(x[:, 1:2], .55, .10)*smooth(-x[:, 1:2], 1.1, .5))      # over the ears
        pts.append(y*AXES + SCALP)
    P = np.stack(pts, 1).astype(f32)
    heads = r.choice(N, N//{"short": 26, "neat": 30}.get(style, 24), replace=False)                         # each tuft follows one strand
    flip = side[:, 0]*9*long_
    near = np.concatenate([np.argmin(((q[i][:, None] - q[heads][None])**2).sum(-1) + np.abs(flip[i][:, None] - flip[heads][None]), 1) for i in np.array_split(np.arange(N), 8)])
    lead, t = P[heads][near], done[None, :, None]
    pull = .82*t**.8*(1 - .45*edge[:, None]) if knot is None else .40*np.sin(np.pi*t)
    P = mix(P, lead + (P[:, :1] - lead[:, :1])*.40, pull)
    P = (P + (nz(q[:, :1]*3 + t[..., 0]*.6, q[:, 1:2]*3)*(.028 if knot is None else .010)*t[..., 0])[..., None]*A(1, .6, .4)).astype(f32)
    if long_:                                                                                                 # loose hair never crosses the neck
        room = .60*smooth(-P[..., 1], .20, .50)*smooth(P[..., 2], -.60, -.20)
        P[..., 0] = np.where(room > .02, side*np.maximum(side*P[..., 0], room), P[..., 0])
    out = unit((P - SCALP)*A(1, .35 if long_ else 1, 1))
    W = .0155*r.uniform(.7, 1.3, (N, 1))*np.interp(done, [0, .10, .7, 1], [.60, 1., .8, .08])[None]*(1 - .38*edge)
    base = rgb(c["hair_color"])
    shine = base*1.30 if c["grey"] else mix(base*1.8, rgb("#7a4c30"), .10)
    tuft = r.uniform(*((.88, 1.10) if c["grey"] else (.76, 1.24)), len(heads))[near][:, None, None]                                              # whole tufts differ, like brush strokes
    C = mix(base, shine, r.uniform(0, 1, (N, 1, 1))**2)*tuft*(.60 + .55*t)
    C = mix(C, rgb(c["skin"])*.55, (.30 + .30*trim*(1 - front[:, None]))*edge[:, None]*(1 - smooth(t, 0, .22))*smooth(q[:, 2:3], -.1, .3)[:, None])                                 # roots at the edge melt into the skin
    if style in ("ponytail", "pigtails"):
        for sg in (1., -1.)[:1 + (style == "pigtails")]:
            to = aim[side[:, 0] == sg][0]
            P, W, C, out = (np.concatenate([a, b]) for a, b in zip((P, W, C, out), tail(c, to*AXES*(skin(to[None])[0] + .05) + SCALP, unit(to*A(1, 0, 1)), 1.10 if style == "pigtails" else 1.45, base, shine, done, r)))
    return strands(P.astype(f32), W, C.astype(f32), out)


def tail(c, tie, away, length, base, shine, t, r, n=900):
    """hair tied at one point: it springs out from the head, falls and narrows to a tip"""
    t = np.linspace(0, 1, len(t))[None, :, None]
    mid = tie + away*.30*(1 - np.exp(-5*t)) - A(0, length, 0)*t**1.25 + A(0, .10, 0)*np.sin(np.pi*np.minimum(t*2.5, 1))
    turn, far = r.uniform(0, 2*np.pi, (n, 1, 1)), np.sqrt(r.uniform(.05, 1, (n, 1, 1)))
    d = np.concatenate([np.cos(turn), 0*turn, np.sin(turn)], 2)
    P = mid + d*far*np.interp(t, [0, .06, .35, .8, 1], [.085, .075, .17, .12, .02]) - A(0, .16, 0)*r.uniform(-.5, 1, (n, 1, 1))*t
    C = mix(base, shine, r.uniform(0, 1, (n, 1, 1))**2)*r.uniform(.76, 1.2, (n, 1, 1))*(.75 + .35*far)*np.ones_like(t)
    C = np.where(t < .07, rgb(c["trim"])*.9, C)                                                               # the band
    return P, .0165*r.uniform(.7, 1.3, (n, 1))*np.interp(t[..., 0], [0, .7, 1], [1., .9, .15]), C, unit(d + A(0, .15, 0))*np.ones_like(t)


# --------------------------------------------------------------------------- hands
def hand(kind, side, c, fem=0.):
    """fingers along +y, palm towards +z, thumb at -x for side = 1. Three joints a finger, resting in a natural curl"""
    slim = 1 - .14*fem
    curl = {"open": (16, 20, 12), "grip": (72, 88, 45), "thumb": (80, 90, 50)}[kind]
    chains = []
    for i, (x, y0, L, r) in enumerate(((-.300, .86, .74, .092), (-.100, .92, .84, .096), (.100, .89, .78, .092), (.285, .79, .60, .080))):
        p, a, fan = A(x, y0, 0), 0., (x + .02)*.28
        pts = [p]
        for j, share in enumerate((.44, .31, .25)):
            a += np.radians(curl[j]*(1 + .16*i if kind == "open" else 1))
            p = p + A(np.sin(fan)*np.cos(a), np.cos(fan)*np.cos(a), np.sin(a))*L*share
            pts.append(p)
        chains.append((pts, r*slim))
    thumb = {"open": [(-.30, .14, .04), (-.62, .42, .12), (-.78, .70, .16), (-.82, .94, .18)], "grip": [(-.30, .20, .08), (-.46, .48, .28), (-.36, .70, .46), (-.16, .80, .54)],
             "thumb": [(-.30, .30, .06), (-.62, .52, .10), (-.90, .62, .10), (-1.12, .66, .08)]}[kind]

    def f(p):
        q = p.copy()
        q[..., 0] *= side
        k = q/A(1, 1, .62)
        d = join_soft(.12, cap(k, (-.17, .30, 0), (-.19, .76, 0), .215*slim), cap(k, (.02, .28, 0), (.0, .80, 0), .215*slim), cap(k, (.19, .28, 0), (.19, .70, 0), .195*slim))*.8
        d = join_soft(.10, d, cap(q, (0, -.30, 0), (0, .24, 0), .235*slim, .24*slim))                        # wrist
        d = join_soft(.10, d, ell(q, (-.24, .32, .09), (.16, .26, .13)))                                     # ball of the thumb
        for pts, r in chains:
            g = 9.
            for a, b, w0, w1 in zip(pts, pts[1:], (1.06, .98, .92), (.98, .92, .74)):
                g = np.minimum(g, cap(q, a, b, r*w0, r*w1)) if np.isscalar(g) else join_soft(.018, g, cap(q, a, b, r*w0, r*w1))
            d = join_soft(.055, d, g)
        g = join_soft(.03, cap(q, thumb[0], thumb[1], .125*slim, .105*slim), cap(q, thumb[1], thumb[2], .102*slim, .094*slim), cap(q, thumb[2], thumb[3], .094*slim, .070*slim))
        return join_soft(.07, d, g)

    def colour(v):
        q = v*A(side, 1, 1)
        tips = np.min([((q - p[-1])**2).sum(-1) for p, _ in chains] + [((q - A(*thumb[3]))**2).sum(-1)], 0)
        knuckle = np.min([((q - p[j])**2).sum(-1) for p, _ in chains for j in (0, 1)], 0)
        return mix(mix(c, c*A(1.08, .72, .64), (.55*np.exp(-tips/.018))[:, None]), c*A(1.0, .74, .66), (.35*np.exp(-knuckle/.010))[:, None])
    m = sdf_mesh(f, (-1.3, -.55, -.45), (1.3, 1.95, .95), .042, colour, "skin")
    return m


__all__ = ["brows", "eyeballs", "hand", "hairline", "head_field", "lashes", "locks", "painted", "pose", "rot"]
