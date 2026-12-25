"""Rooms, garden, furniture and props."""
from functools import lru_cache
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from .engine import *

W0 = rgb("#f8ead0")
TEAK, DARK, BRASS = rgb("#9a5c30"), rgb("#5e341c"), rgb("#d99c3c")


def font(size, bold=True):
    for p in ("/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p): return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


@lru_cache(None)
def text3d(s, height, depth=.05, colour="#ffffff", mat="gloss"):
    """puffy 3D letters, centred on the origin, facing +z"""
    f = font(80); b = f.getbbox(s); w, h = b[2]-b[0]+24, b[3]-b[1]+24; im = Image.new("L", (w, h)); ImageDraw.Draw(im).text((12-b[0], 12-b[1]), s, 255, font=f)
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(2.2)), f32)/255; k = height/80
    def fld(p):
        u, v = np.clip(p[..., 0]/k + w/2, 0, w-1.01), np.clip(h/2 - p[..., 1]/k, 0, h-1.01); i, j = v.astype(int), u.astype(int); x, y = v-i, u-j
        m = (a[i, j]*(1-y) + a[i, j+1]*y)*(1-x) + (a[i+1, j]*(1-y) + a[i+1, j+1]*y)*x; return np.maximum((.5 - m)*7*k, np.abs(p[..., 2]) - depth/2*np.clip((m-.35)*2.4, .3, 1))
    return sdf_mesh(fld, (-w/2*k, -h/2*k, -depth), (w/2*k, h/2*k, depth), k*1.9, rgb(colour), mat)


# --------------------------------------------------------------------------- props
def car(c="#e3202b"):
    r = rgb(c); o = [box((.19, .045, .095), r, "gloss", .018, 4).at((0, .045, 0)), box((.10, .042, .082), r, "gloss", .018, 4).at((-.008, .082, 0)), box((.082, .026, .086), rgb("#bfe6ff"), "gloss", .008, 3).at((-.008, .084, 0))]
    for x in (-.055, .055):
        for z in (-.046, .046): o += [ball((.025, .025, .013), rgb("#1c1a1d"), "matte", 9, 14).at((x, .025, z)), ball((.011, .011, .015), rgb("#f2b033"), "gloss", 7, 10).at((x, .025, z))]
    return o + [ball(.009, rgb("#fff3b0"), "gloss", 6, 8).at((.094, .05, z)) for z in (-.028, .028)]


def banana(peel=0.):
    t = np.linspace(0, 1, 15); a = (t - .5)*1.7; P = np.stack([np.sin(a)*.12, -np.cos(a)*.12 + .12, 0*a], 1); r = np.interp(t, [0, .06, .14, .5, .88, .95, 1], [.007, .008, .019, .024, .018, .009, .008]); y, w = rgb("#ffd21f"), rgb("#fff3c4")
    c = np.where(((t < .08) | (t > .95))[:, None], rgb("#6b4a1c"), y)
    if peel <= 0: return [tube(P, r, c, "gloss", 10)]
    o = [tube(P, r*.86, np.where((t > .5)[:, None], w, y), "matte", 10), tube(P[:8], r[:8], c[:8], "gloss", 10)]
    for k in range(4): b = k*np.pi/2 + .4; d = A(np.cos(b)*.35, np.sin(b), np.cos(b)); q = np.linspace(0, 1, 7)[:, None]; o.append(tube(P[7] + d*.02 + d*(q*.055*peel) + A(1, 0, 0)*(q*(1-q*1.6)*.05) - A(0, .05, 0)*q*q, np.stack([.013*(1.1-q[:, 0]), .003+0*q[:, 0]], 1), y, "gloss", 8, side=np.cross(d, A(1, 0, 0))))
    return o


def bowl(fill="soup", c="#c98a34", n=9):
    p = [(.001, .004), (.035, .0), (.040, .008), (.060, .020), (.080, .045), (.090, .075), (.0925, .080), (.0895, .081), (.084, .072), (.072, .045), (.05, .026), (.001, .020)]; cl = np.array([W0]*3 + [rgb(c)]*5 + [W0]*4); o = [lathe(p, cl, "brass", 34)]
    if fill == "soup":
        o.append(lathe([(.079, .061), (.05, .063), (.001, .063)], rgb("#f09a35"), "gloss", 30))
        o += [ball((.011, .006, .010), rgb(k), "gloss", 6, 9).at((x, .064, z)) for x, z, k in ((.03, .02, "#5fae3a"), (-.03, .03, "#e2532d"), (-.01, -.035, "#5fae3a"), (.045, -.02, "#e2532d"), (.0, .005, "#ffd76a"))]
    if fill == "banana":
        r = np.random.default_rng(2)
        for i in range(n): a = i*2.4; q = .055*np.sqrt((i % 6 + .3)/6); o.append(slice_()[0].at((np.cos(a)*q, .050 + .017*(i//4) + .004*(i % 3), np.sin(a)*q), rot("x", r.uniform(-.5, .5))@rot("z", r.uniform(-.5, .5))))
    return o


@lru_cache(None)
def slice_():
    return [lathe([(.001, -.009), (.0205, -.008), (.023, .0), (.0205, .008), (.010, .0095), (.001, .009)], np.array([rgb("#fff4cc"), rgb("#fff4cc"), rgb("#fff0b4"), rgb("#fff4cc"), rgb("#ffe9a0"), rgb("#c9a24a")]), "matte", 16)]


def sheet(path, width, c, thick=.012, folds=.010, seed=0, droop=.0, stripe=None, sag=None):
    """a blanket laid along a path (points from top to foot); width runs along world direction `sag` (default x)"""
    path = np.asarray(path, f32); t = np.linspace(0, len(path)-1, 34); P = np.stack([np.interp(t, np.arange(len(path)), path[:, i]) for i in range(3)], 1)
    for _ in range(2): P[1:-1] = (P[:-2] + 2*P[1:-1] + P[2:])/4
    T = norm(np.gradient(P, axis=0)); S = norm(np.broadcast_to(A(*(sag or (1, 0, 0))), T.shape)); U = norm(np.cross(T, S)); U = U*np.where(U[:, 1:2] + U[:, 2:]*.5 < 0, -1, 1); v = np.linspace(-1, 1, 40, dtype=f32)
    q = P[:, None] + S[:, None]*(v[None, :, None]*width/2) - A(0, 1, 0)*(droop*smooth(np.abs(v), .55, 1.))[None, :, None]
    w = np.sin(v*9 + seed)*np.sin(t*.5 + seed*2)[:, None] + .6*np.sin(v*17 + t[:, None]*.9 + seed*3); q = q + U[:, None]*(w*folds)[..., None].astype(f32)
    m = grid(q.astype(f32), rgb(c), "weave"); m.p = np.stack([np.broadcast_to(v[None]*width/2, q.shape[:2]), np.broadcast_to(np.linspace(0, 1.2, 34)[:, None], q.shape[:2]), q[..., 0]*0], -1).reshape(-1, 3).astype(f32); m.tex = weave(c, stripe, width/2, 0); return [m]


def weave(c, stripe, half, across):
    """woven blanket: wide soft stripes with a thin line on each side, and a darker hem. across: 1 for rings around the body"""
    def f(p, C, n, fp):
        u = p[:, 1 if across else 0]/.17 + .5; d = np.abs(np.mod(u, 1) - .5)*.17; e = np.maximum(fp, .0015); on = lambda x, w: np.clip(.5 + (w - x)/e, 0, 1)[:, None]
        if stripe: C = mix(C, rgb(stripe), np.maximum(on(d, .020), on(np.abs(d - .036), .0045)))
        if not across: C = C*(1 - .3*on(half - np.abs(p[:, 0]), .016))
        return pattern("knit", p, C, n)
    return f


def wrap_blanket(c, r, h, stripe=None, seed=0):
    """a blanket worn around the shoulders: a soft cone from y=0 up to y=h"""
    a = np.arange(56)*2*np.pi/56; t = np.linspace(0, 1, 16)[:, None]; f = 1 + .055*(1-t)*np.sin(a*9 + seed) + .03*np.sin(a*4 + t*5); R = np.interp(t, [0, .5, .85, 1], [1.18, 1.05, .82, .52])*f; P = np.stack([np.sin(a)*R*r[0], np.broadcast_to(t*h, R.shape) + .012*np.sin(a*5+seed)*(1-t), np.cos(a)*R*r[1]], -1).astype(f32)
    m = grid(P, rgb(c), "weave", wrap=True); m.tex = weave(c, stripe, 9., 1); return [m]


def heart(c="#ff3d5e", size=.1, mat="gloss"):
    a = np.linspace(0, 2*np.pi, 49)[:-1]; x = 16*np.sin(a)**3/17; y = (13*np.cos(a) - 5*np.cos(2*a) - 2*np.cos(3*a) - np.cos(4*a))/17; q = np.array([(.02, .22), (.4, .21), (.7, .17), (.92, .10), (1, 0), (.92, -.10), (.7, -.17), (.4, -.21), (.02, -.22)])
    return [grid((np.stack([q[:, :1]*x, q[:, :1]*y, np.broadcast_to(q[:, 1:], (9, 48))], -1)*size).astype(f32), rgb(c), mat, wrap=True, flip=False)]


def cushion(c, s=.2): return [sdf_mesh(lambda p: (np.abs(p[..., 0]/s)**3 + np.abs(p[..., 1]/s)**3 + np.abs(p[..., 2]/(s*.42))**2)**(1/2.6)*s - s, (-1.2*s, -1.2*s, -.6*s), (1.2*s, 1.2*s, .6*s), s/9, rgb(c), "cloth")]


def pot_plant():
    o = [lathe([(.001, 0), (.10, 0), (.15, .10), (.165, .19), (.13, .26), (.12, .28), (.145, .30), (.12, .30), (.001, .27)], rgb("#b5623a"), "matte")] + [tube(np.stack([np.cos(a)*q, 0*a + y, np.sin(a)*q], 1), .006, W0, "matte", 5, caps=False) for a in [np.linspace(0, 2*np.pi, 33)] for q, y in ((.163, .16), (.168, .20))]; r = np.random.default_rng(5)
    for i in range(24):
        a = i*2.4; l = r.uniform(.32, .66); t = np.linspace(0, 1, 9)[:, None]; d = A(np.cos(a), 0, np.sin(a)); P = A(0, .26, 0) + d*(t*l*.62) + A(0, 1, 0)*(l*1.25*t - .62*l*t*t*1.3); w = .060*np.sin(np.clip(t[:, 0]*1.0 + .06, 0, 1)*np.pi)**.8 + .004
        o.append(tube(P, np.stack([w, w*0+.006], 1), mix(rgb("#3f6e35"), rgb("#a3b04a"), r.uniform()), "leaf", 8, side=np.cross(d, A(0, 1, 0))))
    return o


def lamp(on=1.):
    """brass oil lamp with a small live flame"""
    return [lathe([(.001, 0), (.10, 0), (.105, .015), (.05, .035), (.022, .06), (.034, .10), (.018, .14), (.030, .20), (.018, .25), (.05, .285), (.095, .30), (.10, .325), (.06, .315), (.001, .31)], BRASS, "brass", 26), ball((.018, .048, .018), A(3.2, 1.7, .5), "glow", 8, 10).at((0, .375, .02)), ball((.009, .024, .009), A(4., 3.2, 1.8), "glow", 6, 8).at((0, .362, .036))]


def garland(a, b, sag=.18, n=26, size=.034):
    """marigolds threaded on a string"""
    t = np.linspace(0, 1, n); P = mix(A(*a), A(*b), t[:, None]) - A(0, 1, 0)*(4*sag*t*(1-t))[:, None]; c = [rgb("#f2921f"), rgb("#ffbe3a"), rgb("#f2921f"), rgb("#d9541e")]
    return [join([ball((size, size*.86, size), c[i % 4], "matte", 7, 10).at(p) for i, p in enumerate(P)])]


def toran(x0, x1, y, z, n=11):
    """mango leaves and marigolds hung across the top of a door or window"""
    o = garland((x0, y, z), (x1, y, z), .03, 18, .026); r = np.random.default_rng(3)
    for i in range(n): x = mix(x0, x1, (i + .5)/n); t = np.linspace(0, 1, 7)[:, None]; w = .026*np.sin(np.clip(t[:, 0] + .08, 0, 1)*np.pi)**.8 + .002; o.append(tube(A(x, y - .02, z) + t*A(r.uniform(-.02, .02), -.17, .02), np.stack([w, 0*w + .004], 1), mix(rgb("#4d7a33"), rgb("#8d9e3c"), r.random()), "leaf", 8, side=(1, 0, 0)))
    return o


def brass_pot(k=1., c=None, mat="brass"): return [lathe([(.001, 0), (.06, 0), (.12, .05), (.145, .11), (.125, .17), (.07, .21), (.065, .235), (.10, .255), (.095, .262), (.055, .24), (.001, .235)], BRASS if c is None else rgb(c), mat, 30).at((0, 0, 0), None, k)]


def paint_tex(name, w, h, draw, bg):
    """folk painting made with pillow, softened like brushwork"""
    if name not in TEX: k = 2; im = Image.new("RGB", (w*k, h*k), bg); draw(ImageDraw.Draw(im), k); TEX[name] = (np.asarray(im.filter(ImageFilter.GaussianBlur(1.2)).resize((w, h), Image.LANCZOS), f32)/255)**2.2
    return name


def _border(d, k):
    c = "#f7e6c6"
    for y in (6, 90): d.line((0, y*k, 768*k, y*k), c, 4*k)
    for i in range(8):
        x = (48 + i*96)*k; y = 48*k; q = [(x, y - 32*k), (x + 32*k, y), (x, y + 32*k), (x - 32*k, y)]; d.line(q + q[:2], c, 4*k); d.ellipse((x - 9*k, y - 9*k, x + 9*k, y + 9*k), "#e9a53c")
        for a in np.arange(4)*np.pi/2 + np.pi/4: u, v = x + np.cos(a)*30*k, y + np.sin(a)*30*k; d.ellipse((u - 6*k, v - 6*k, u + 6*k, v + 6*k), c)
        d.ellipse((x + 44*k, y - 5*k, x + 52*k, y + 5*k), "#e9a53c")


def _tree(d, k):
    """tree of life with two peacocks"""
    P = lambda *q: [v*k for v in q]; d.rectangle(P(10, 10, 390, 550), outline="#e8b65a", width=5*k); d.rectangle(P(22, 22, 378, 538), outline="#f4e2bd", width=2*k); r = np.random.default_rng(2)
    d.line(P(200, 500, 196, 380, 205, 270, 200, 170), "#6b3a1e", 16*k, "curve"); lv = ["#6f8f3f", "#a9a743", "#3f7a5a", "#d88a35"]
    for i in range(14):
        y0 = 390 - i*17; sg = 1 if i % 2 else -1; L = 120 - abs(i - 6)*8; q = [(200 + sg*L*t, y0 - 62*t + 24*t*t) for t in np.linspace(0, 1, 9)]; d.line([(a*k, b*k) for a, b in q], "#6b3a1e", 5*k, "curve")
        for j, (a, b) in enumerate(q[1:]):
            for e in (-1, 1): u, v = a + r.uniform(-4, 4), b + e*11; d.ellipse(P(u - 9, v - 6, u + 9, v + 6), lv[(i + j) % 4])
        a, b = q[-1]; d.ellipse(P(a - 9, b - 9, a + 9, b + 9), "#cf4a34"); d.ellipse(P(a - 4, b - 4, a + 4, b + 4), "#f6cf62")
    for sg in (1, -1):
        x = 200 + sg*88
        for j in range(9): a = np.pi/2 - sg*(.25 + j*.13); u, v = x + sg*20 + np.cos(a)*(-88), 470 + np.sin(a)*-20; d.line(P(x + sg*10, 462, x + sg*(30 + j*9), 520 - j*7), "#2f7f7a", 6*k); d.ellipse(P(x + sg*(32 + j*9) - 7, 520 - j*7 - 7, x + sg*(32 + j*9) + 7, 520 - j*7 + 7), "#e2a63a"); d.ellipse(P(x + sg*(32 + j*9) - 3, 520 - j*7 - 3, x + sg*(32 + j*9) + 3, 520 - j*7 + 3), "#1d4f63")
        d.ellipse(P(x - 26, 440, x + 26, 482), "#1f6a72"); d.line(P(x - sg*16, 452, x - sg*30, 418, x - sg*26, 396), "#1f6a72", 13*k, "curve"); d.ellipse(P(x - sg*28 - 10, 384, x - sg*28 + 10, 404), "#1f6a72"); d.polygon(P(x - sg*36, 392, x - sg*50, 397, x - sg*36, 400), "#e2a63a"); d.ellipse(P(x - sg*30 - 2, 391, x - sg*30 + 2, 395), "#fff3dc")


def hanging(w=.62, h=.86): return [panel((-w/2, -h/2, .0), (w, 0, 0), (0, h, 0), A(1, 1, 1), "tex", 6, 6, tex=paint_tex("tree", 400, 560, _tree, "#8c2f25")), tube(np.array([(-w/2-.05, h/2+.01, 0), (w/2+.05, h/2+.01, 0)]), .014, DARK, "wood", 8), tube(np.array([(-w/2-.02, -h/2, 0), (w/2+.02, -h/2, 0)]), .010, DARK, "wood", 8)]


def picture(kind, w=.42, h=.34):
    def draw(d, k):
        P = lambda *q: [v*k for v in q]
        if kind == "sun": d.ellipse(P(125, 22, 185, 82), "#f0a22e"); [d.line(P(155 + np.cos(a)*36, 52 + np.sin(a)*36, 155 + np.cos(a)*48, 52 + np.sin(a)*48), "#d9682a", 5*k) for a in np.arange(12)*np.pi/6]; d.ellipse(P(-40, 105, 140, 260), "#8f9a45"); d.ellipse(P(80, 118, 290, 260), "#5f7f42"); d.polygon(P(60, 66, 22, 106, 98, 106), "#9a5a2a"); d.rectangle(P(34, 106, 86, 142), "#f3dcb0"); d.rectangle(P(52, 116, 68, 142), "#7a3a22")
        if kind == "elephant": d.ellipse(P(48, 50, 150, 132), "#7a6f78"); d.ellipse(P(118, 36, 178, 96), "#8b808a"); d.ellipse(P(108, 44, 142, 92), "#695e68"); d.line(P(172, 80, 184, 118, 172, 126), "#8b808a", 13*k); d.rectangle(P(66, 110, 84, 152), "#7a6f78"); d.rectangle(P(118, 110, 136, 152), "#7a6f78"); d.ellipse(P(152, 58, 160, 66), "#2a1a14"); d.pieslice(P(64, 40, 128, 116), 180, 360, "#c2402c"); d.line(P(64, 80, 128, 80), "#f0b03e", 6*k)
        if kind == "heart":
            for a in np.linspace(-1.2, 1.2, 7): u, v = 105 + np.sin(a)*40, 104 - np.cos(a)*42; d.polygon(P(105 - np.cos(a)*12, 118 - np.sin(a)*4, u + np.sin(a)*16, v - np.cos(a)*16, 105 + np.cos(a)*12, 118 + np.sin(a)*4), "#d9647a" if int(a*10) % 2 else "#e98a94")
            d.ellipse(P(50, 112, 160, 132), "#5f8a5a")
    n = paint_tex("pic_"+kind, 210, 170, draw, {"sun": "#f3cf8f", "elephant": "#f0c98a", "heart": "#f6e3bf"}[kind]); return [box((w+.07, h+.07, .035), DARK, "wood", .012, 4), panel((-w/2, -h/2, .020), (w, 0, 0), (0, h, 0), A(1, 1, 1), "tex", 4, 4, tex=n)]


def sky_tex(kind):
    if kind == "dusk": return sky_tex("day")*A(1.0, .62, .50)
    n = 256; y, x = np.mgrid[0:1:n*1j, 0:1:n*1j].astype(f32)
    if kind == "day":
        c = mix(rgb("#f6c98a"), rgb("#ffe2a0")*1.35, smooth(y, 0, .8)[..., None]); d = np.hypot(x - .34, y - .50); c = c + (np.exp(-d*5)*1.1)[..., None]*A(1.2, .85, .42); cl = smooth(nz(x*.35, y*1.1 + .2), .1, .55)*(1 - y); c = mix(c, A(1.5, 1.0, .75), cl[..., None]*.6)
        for a, b, f_, k in (("#d8a860", .66, 6, .05), ("#a9984c", .76, 5, .045), ("#6f7f3c", .87, 8, .03)): hl = smooth(y - b - k*np.sin(x*f_ + b*9), 0, .012)[..., None]; c = mix(c, rgb(a)*1.25, hl)
    elif kind == "rain": c = mix(rgb("#5d7690"), rgb("#9fb3c4"), y[..., None]); c = c*(1 + .15*nz(x*.5, y))[..., None]
    else:
        c = mix(rgb("#0c1a4a"), rgb("#2c3f8c"), y[..., None]); r = np.random.default_rng(1)
        for _ in range(60): i, j = r.integers(3, n-3, 2); c[i-1:i+1, j-1:j+1] = W0*r.uniform(.5, 1.6)
        d = np.sqrt((x-.62)**2 + (y-.30)**2); d2 = np.sqrt((x-.68)**2 + (y-.27)**2); c = c + (np.exp(-d*7)*.35)[..., None]*rgb("#ffe9b0"); c[(d < .13) & (d2 > .115)] = rgb("#fff3cf")*1.9
    return c.astype(f32)


def window(kind, w=1.0, h=1.05, curtain="#d9822b"):
    TEX["sky_"+kind] = sky_tex(kind); fr = TEAK*.85; o = [panel((-w/2, -h/2, .004), (w, 0, 0), (0, h, 0), A(1, 1, 1), "texglow", 4, 4, tex="sky_"+kind)]
    for x, sx, y, sy, b in ((0, w+.20, h/2+.05, .11, .09), (0, w+.26, -h/2-.05, .08, .14), (-w/2-.045, .10, 0, h, .08), (w/2+.045, .10, 0, h, .08), (0, .045, 0, h, .05), (0, w, 0, .040, .05)): o.append(box((sx, sy, b), fr, "wood", .014, 5).at((x, y, .02)))
    o += [tube(np.array([(x, -h/2, .03), (x, h/2, .03)]), .008, DARK, "matte", 8) for x in np.linspace(-w/2, w/2, 9)[1:-1] if abs(x) > .02]
    o.append(tube(np.array([(-w/2-.28, h/2+.17, .10), (w/2+.28, h/2+.17, .10)]), .017, BRASS, "brass", 10)); o += toran(-w/2 - .02, w/2 + .02, h/2 + .10, .09, 13)
    for s in (-1, 1):
        u = np.linspace(0, 1, 44)[None]; v = np.linspace(0, 1, 24)[:, None]; wd = .34*(1 - .45*np.exp(-((v-.58)/.2)**2)); X = s*(w/2 + .24 - u*wd); Z = .10 + .032*np.sin(u*np.pi*9 + np.sin(v*3)*.4)*(1 - .4*np.exp(-((v-.58)/.2)**2)); C = np.empty(X.shape + (3,), f32); C[:] = rgb(curtain); C[-3:-1] = rgb("#8c2f25"); m = grid(np.stack([X, np.broadcast_to(h/2 + .17 - v*(h+.42), X.shape), np.broadcast_to(Z, X.shape)], -1).astype(f32), A(1, 1, 1), "cloth2"); m.c = C.reshape(-1, 3); o.append(m)
    return o


def room(wall, dado, floor="#b9653f", gap=None, w=3.3, zb=-1.95, zf=3.4, h=2.75, rug=None, rugp=(0, 0, .35)):
    o = [panel((-w, 0, zf), (2*w, 0, 0), (0, 0, zb-zf), rgb(floor), "floor", 40, 30), panel((-w, .55, zb), (2*w, 0, 0), (0, h-.55, 0), rgb(wall), "wall", 40, 14), panel((-w, 0, zb+.012), (2*w, 0, 0), (0, .56, 0), rgb(dado), "matte", 40, 6),
         panel((-w, .55, zf), (0, 0, zb-zf), (0, h-.55, 0), rgb(wall), "wall", 30, 14), panel((-w+.012, 0, zf), (0, 0, zb-zf), (0, .56, 0), rgb(dado), "matte", 30, 6), panel((w, .55, zb), (0, 0, zf-zb), (0, h-.55, 0), rgb(wall), "wall", 30, 14), panel((w-.012, 0, zb), (0, 0, zf-zb), (0, .56, 0), rgb(dado), "matte", 30, 6)]
    if gap:                                              # leave a doorway in the back wall
        a, b, top = gap; o[1:3] = [panel((-w, .55, zb), (a+w, 0, 0), (0, h-.55, 0), rgb(wall), "wall", 40, 14), panel((b, .55, zb), (w-b, 0, 0), (0, h-.55, 0), rgb(wall), "wall", 8, 14), panel((a, top, zb), (b-a, 0, 0), (0, h-top, 0), rgb(wall), "wall", 8, 6),
                                       panel((-w, 0, zb+.012), (a+w, 0, 0), (0, .56, 0), rgb(dado), "matte", 40, 6), panel((b, 0, zb+.012), (w-b, 0, 0), (0, .56, 0), rgb(dado), "matte", 6, 6)]
    paint_tex("muggu", 768, 96, _border, "#7d3322"); L = 1.28
    for x0, x1 in ([(-w, gap[0]), (gap[1], w)] if gap else [(-w, w)]):                                                       # a white rangoli band painted along the wall
        q = panel((x0, .50, zb+.016), (x1-x0, 0, 0), (0, .16, 0), A(1, 1, 1), "tex", max(3, int((x1-x0)/L*40)), 2, tex="muggu"); q.p = np.stack([np.mod((x1-x0)/L*q.p[:, 0], 1.0001), q.p[:, 1], 0*q.p[:, 0]], -1).astype(f32); k = q.v[:, 0]; n_ = max(1, round((x1-x0)/L)); o += [panel((x0 + (x1-x0)*i/n_, .50, zb+.016), ((x1-x0)/n_, 0, 0), (0, .16, 0), A(1, 1, 1), "tex", 3, 2, tex="muggu") for i in range(n_)]
    for sg in (1, -1): o += [panel((sg*(w-.016), .50, zf + (zb-zf)*i/4) if sg < 0 else (sg*(w-.016), .50, zb + (zf-zb)*i/4), (0, 0, (zb-zf)/4 if sg < 0 else (zf-zb)/4), (0, .16, 0), A(1, 1, 1), "tex", 3, 2, tex="muggu") for i in range(4)]
    o.append(panel((-w, h, zb), (2*w, 0, 0), (0, 0, zf-zb), DARK*1.25, "wood", 20, 20)); o += [box((.13, .17, zf-zb), TEAK*.72, "wood", .02, 9).at((x, h-.08, (zf+zb)/2)) for x in np.arange(-w + .35, w, .72)] + [box((2*w, .14, .16), TEAK*.8, "wood", .02, 14).at((0, h-.24, zb+.08))]
    for x in (-w+.09, w-.09): o += place([lathe([(.13, 0), (.13, .10), (.085, .14), (.07, .20), (.065, 1.2), (.062, 2.05), (.08, 2.10), (.07, 2.16), (.13, 2.34), (.14, 2.50)], TEAK*.8, "wood", 20)], (x, 0, zb+.10))
    if rug: o.append(lathe([(1.0, .001), (1.0, .012), (.97, .018), (.7, .018), (.45, .018), (.2, .018), (.001, .018)], rgb(rug), "rug", 72).at(rugp, None, (1.45, 1, .82)))
    for m in o: m.shadow = False
    return o


SOFA = dict(seat=.40, z=-1.10, x=.93)
def sofa(c="#9c3a2e"):
    """a carved wooden diwan with cushions"""
    k = rgb(c); w = TEAK*.9; o = [box((2.20, .10, .76), w, "wood", .025, 9).at((0, .245, -1.10)), box((2.20, .05, .80), w*.8, "wood", .02, 9).at((0, .18, -1.10)), box((2.20, .09, .10), w, "wood", .03, 9).at((0, .93, -1.47)), box((2.20, .07, .06), w, "wood", .02, 9).at((0, .50, -1.47))]
    o += [lathe([(.020, 0), (.030, .06), (.016, .10), (.032, .20), (.016, .30), (.028, .36), (.018, .42)], w*1.05, "wood", 12).at((x, .50, -1.47)) for x in np.linspace(-1., 1., 15)]
    for s in (-1, 1):
        o += [box((.94, .15, .68), k*1.05, "quilt", .065, 8).at((s*.47, .335, -1.07)), box((.10, .08, .80), w, "wood", .03, 6).at((s*1.13, .60, -1.10)), box((.90, .40, .15), k*.92, "quilt", .07, 8).at((s*.46, .62, -1.34), rot("x", -.12)), tube(np.array([(s*.98, .50, -1.36), (s*.98, .50, -.80)]), .10, rgb("#2f6f6a"), "print", 20)]
        o += [lathe([(.05, 0), (.05, .03), (.032, .06), (.045, .12), (.028, .18), (.04, .24), (.035, .32), (.045, .42), (.030, .50), (.05, .56), (.05, .62), (.035, .66), (.001, .70)], w, "wood", 16).at((s*1.13, 0, z)) for z in (-1.46, -.74)] + [lathe([(.03, 0), (.045, .02), (.032, .06), (.05, .10), (.02, .13), (.001, .15)], BRASS, "brass", 14).at((s*1.13, .96, -1.47))]
    return o


@lru_cache(None)
def living(wall=None, floor=None, sky="day"):
    o = room(wall or "#d3b083", "#7a3426", floor or "#b9653f", rug="#8a3a2c", gap=(1.93, 2.77, 1.98)) + sofa() + place(window(sky, 1.15, 1.1), (-2.05, 1.55, -1.93))
    o += place(picture("sun"), (-.62, 1.42, -1.92)) + place(picture("elephant", .46, .38), (.0, 1.50, -1.92)) + place(picture("heart", .34, .30), (.60, 1.40, -1.92)) + place(pot_plant(), (-1.62, 0, -1.50), None, 1.15) + garland((-1.25, 2.35, -1.80), (.0, 2.35, -1.80), .28, 40) + garland((.0, 2.35, -1.80), (1.25, 2.35, -1.80), .28, 40) + garland((0, 2.36, -1.80), (0, 1.86, -1.80), 0, 15)
    for x, z, y in ((-1.18, -.55, 1.92), (1.12, -.30, 2.02)): o += [tube(np.array([(x, 2.62, z), (x, y + .20, z)]), .006, BRASS, "brass", 6)] + place([lathe([(.001, 0), (.05, .02), (.10, .06), (.11, .10), (.06, .09), (.02, .10), (.015, .20), (.001, .21)], BRASS, "brass", 24), ball((.016, .04, .016), A(3.2, 1.7, .5), "glow", 7, 9).at((.085, .135, 0)), ball((.016, .04, .016), A(3.2, 1.7, .5), "glow", 7, 9).at((-.085, .135, 0))], (x, y, z))
    o += place(hanging(.95, 1.32), (3.24, 1.50, -.40), rot("y", -np.pi/2)) + place(hanging(.95, 1.32), (-3.24, 1.80, -.45), rot("y", np.pi/2)) + place(brass_pot(1.25), (1.72, 0, -.95)) + place(brass_pot(1.5, "#b5623a", "matte"), (3.0, 0, -1.55)) + place(brass_pot(1.1, "#a5532f", "matte"), (2.98, 0, -1.10)) + place(pot_plant(), (3.0, 0, .55), None, 1.2)
    o += [box((.46, .05, .40), TEAK, "wood", .015, 5).at((1.50, .46, -1.45)), box((.40, .30, .34), TEAK*.9, "wood", .015, 5).at((1.50, .28, -1.45)), box((.05, .14, .05), DARK, "wood", .01, 3).at((1.5, .07, -1.45))] + place(lamp(.7), (1.50, .485, -1.45))
    # toy shelf on the left wall, books and blocks
    for y in (.05, .42, .80): o.append(box((.34, .035, .95), TEAK, "wood", .01, 5).at((-3.08, y, -.55)))
    for z in (-1.02, -.08): o.append(box((.34, .80, .035), TEAK, "wood", .01, 5).at((-3.08, .42, z)))
    cs = ["#a83a2c", "#3f6f86", "#e0a03c", "#6f8a48", "#7d4a68", "#cf6f34"]; r = np.random.default_rng(8); z = -.95
    for i in range(11): t = r.uniform(.03, .055); o.append(box((.20, r.uniform(.2, .29), t), rgb(cs[i % 6]), "matte", .006, 3).at((-3.05, .57, z + t/2))); z += t + .004
    for i, (x, y, z) in enumerate(((-3.0, .13, -.8), (-3.0, .13, -.62), (-3.0, .25, -.71))): o.append(box((.11,)*3, rgb(cs[i+1]), "gloss", .015, 3).at((x, y, z)))
    o += [ball(.11, rgb("#c2452f"), "matte").at((-3.0, .93, -.30)), ball((.112, .028, .112), W0, "matte").at((-3.0, .93, -.30))]
    return o


def door(a=0., outside="rain"):
    """front door in the back wall at x = 2.35; a = opening angle"""
    if "sky_rain" not in TEX: TEX["sky_rain"] = sky_tex("rain")
    fr = TEAK*.8; o = [panel((.4, -.3, -4.2), (4.6, 0, 0), (0, 3.4, 0), A(1, 1, 1), "texglow", 6, 6, tex="sky_rain"), panel((.4, -.02, -1.95), (4.6, 0, 0), (0, 0, -2.3), rgb("#6d8a5c"), "grass", 10, 10)] if a > .01 else []
    for x, y, sx, sy in ((1.90, 1.0, .09, 2.08), (2.80, 1.0, .09, 2.08), (2.35, 2.02, .98, .09)): o.append(box((sx, sy, .12), fr, "wood", .015, 6).at((x, y, -1.91)))
    d = [box((.80, 1.94, .05), rgb("#2f6f6a"), "wood", .012, 7).at((.40, .98, 0))] + [box((.27, sy, .064), rgb("#245852"), "wood", .02, 4).at((x, y, 0)) for x in (.22, .58) for y, sy in ((.48, .62), (1.42, .72))] + [ball(.032, BRASS, "brass", 9, 12).at((.73, .98, z)) for z in (.05, -.05)]
    return o + toran(1.95, 2.75, 1.99, -1.83, 10) + place(d, (1.95, 0, -1.88), rot("y", -a)) + [box((.72, .015, .40), rgb("#8b5a34"), "rug", .005, 5).at((2.35, .010, -1.55))]


@lru_cache(None)
def bedroom(wall=None, floor=None, sky="night"):
    o = room(wall or "#6f7596", "#4a3350", floor or "#7a4a3c", w=2.7, zb=-1.95, rug="#8a3a44", rugp=(.2, 0, .75)) + place(window(sky, .95, 1.0, "#7a4a78"), (-1.55, 1.55, -1.93)) + place(picture("elephant"), (1.45, 1.62, -1.92)) + place(hanging(.8, 1.1), (2.64, 1.5, -.5), rot("y", -np.pi/2)) + garland((-.80, 2.30, -1.82), (.80, 2.30, -1.82), .30, 48)
    w = TEAK; o += [box((1.20, .16, 1.95), w, "wood", .03, 7).at((0, .23, -.92)), box((1.28, .60, .07), w, "wood", .05, 7).at((0, .36, -1.88)), box((1.34, .09, .10), w*.85, "wood", .04, 7).at((0, 1.16, -1.88)), box((1.28, .30, .06), w, "wood", .05, 7).at((0, .25, .08)), box((1.14, .16, 1.86), rgb("#efe0c6"), "knit", .06, 8).at((0, .37, -.90))]
    o += [lathe([(.022, 0), (.036, .08), (.018, .13), (.036, .24), (.018, .35), (.034, .42), (.022, .48)], w, "wood", 12).at((x, .66, -1.88)) for x in np.linspace(-.52, .52, 9)] + [lathe([(.06, 0), (.06, .05), (.04, .10), (.055, .30), (.035, .45), (.05, .60), (.04, .9), (.055, 1.1), (.07, 1.18), (.035, 1.24), (.055, 1.30), (.001, 1.38)], w*.9, "wood", 16).at((x, 0, -1.88)) for x in (-.68, .68)]
    o += place(cushion("#d9774a", .25), (-.0, .60, -1.70), rot("x", -.30), (1.35, .8, 1)); o += [box((.42, .44, .38), w*.9, "wood", .02, 5).at((.98, .24, -1.62))] + place(lamp(1.), (.98, .46, -1.62)) + place(brass_pot(1.2), (1.75, 0, -1.55))
    r = np.random.default_rng(3); st = A(2.4, 1.5, .55)
    for i in range(16 if sky == "night" else 0): x, y = r.uniform(-.9, 2.4), r.uniform(1.95, 2.6); o.append(ball((.014, .018, .010), st, "glow", 6, 7).at((x, y, -1.93)))
    o += place(pot_plant(), (2.25, 0, -1.55), None, .9); return o


@lru_cache(None)
def kitchen(wall=None, floor=None, sky="day"):
    o = room(wall or "#d0b081", "#8a4028", floor or "#b0623e") + place(window(sky, 1.0, .85), (-1.35, 1.62, -1.93)); w, t = rgb("#a35a36"), rgb("#7f412a")
    for x in (-2.35, -1.45, -.55, 1.55, 2.45): o += [box((.88, .84, .56), w, "wall", .03, 6).at((x, .43, -1.65)), box((.60, .56, .03), TEAK*.9, "wood", .012, 5).at((x, .42, -1.360)), box((.03, .56, .04), DARK, "wood", .008, 4).at((x, .42, -1.352)), ball(.020, BRASS, "brass", 7, 9).at((x+.08, .46, -1.33))]
    o += [box((2.72, .06, .64), t, "matte", .02, 9).at((-1.45, .88, -1.64)), box((1.84, .06, .64), t, "matte", .02, 9).at((1.98, .88, -1.64))]
    # clay stove with a live fire and a steaming brass pot
    o += [box((.92, .88, .62), rgb("#b5653c"), "wall", .06, 7).at((.50, .45, -1.63))] + [ball((.24, .20, .05), rgb("#2a100a"), "matte", 12, 20).at((.50, .36, -1.33)), ball((.17, .08, .04), A(1.1, .28, .05), "glow", 8, 14).at((.50, .27, -1.31))] + [lathe([(.001, 0), (.026, h*.25), (.022, h*.6), (.008, h*1.2), (.001, h*1.6)], A(2.0, .75, .13), "glow", 10).at((.40 + i*.05, .27, -1.285)) for i, h in enumerate((.07, .11, .08, .12, .06))] + [tube(np.array([(.40 + i*.10, .235, -1.40), (.44 + i*.05, .225, -1.18)]), .022, DARK, "bark", 9) for i in range(3)]
    for x in (.28, .72): o += [lathe([(.13, .0), (.14, .03), (.10, .04), (.09, .006), (.001, .006)], rgb("#8a4327"), "matte").at((x, .885, -1.62)), ball((.09, .012, .09), A(2.2, .7, .15), "glow", 5, 16).at((x, .895, -1.62))]
    o += [m.at((.28, .905, -1.62), None, (1.05, .85, 1.05)) for m in brass_pot()] + place(brass_pot(.9), (-.55, .91, -1.66)) + place(brass_pot(.75, "#b5623a", "matte"), (-.90, .91, -1.62)) + garland((-.70, 2.35, -1.80), (1.20, 2.35, -1.80), .22, 52) + place(picture("heart", .34, .30), (-.30, 1.60, -1.92)) + place(hanging(.8, 1.1), (3.24, 1.5, -.3), rot("y", -np.pi/2))
    for y in (1.55, 1.95): o.append(box((1.5, .035, .24), TEAK, "wood", .01, 6).at((1.75, y, -1.80)))
    cs = ["#b5623a", "#d99c3c", "#8a4a2c", "#5f7f6a", "#c98a4a"]
    for i in range(9): o.append(lathe([(.001, 0), (.055, 0), (.065, .05), (.06, .13), (.045, .14), (.045, .165), (.001, .17)], rgb(cs[i*2 % 5]), "gloss", 20).at((1.15 + (i % 5)*.29, 1.57 + .40*(i//5), -1.80)))
    return o


@lru_cache(None)
def table():
    return [lathe([(.001, .54), (.60, .54), (.63, .555), (.63, .575), (.60, .59), (.001, .59)], TEAK*1.1, "wood", 44).at((0, 0, .05), None, (1.35, 1, .72))] + [tube(np.array([(x, .02, z), (x*.92, .55, z)]), .032, TEAK*.8, "wood", 12) for x in (-.55, .55) for z in (-.20, .30)]


@lru_cache(None)
def garden(wall=None, floor=None, sky="day", homes=True):
    """a mango tree, flowers and a village behind. homes=False: open country"""
    g, r = rgb(floor or "#8f9a42"), np.random.default_rng(11); n = 70; x, z = np.meshgrid(np.linspace(-14, 14, n), np.linspace(5, -24, n), indexing="ij"); y = .9*smooth(-z, 4, 14)*(1 + .5*np.sin(x*.5 + 1)) + .05*np.sin(x*1.3)*np.cos(z*.9)*smooth(-z, 1, 4)
    o = [grid(np.stack([x, y, z], -1).astype(f32), g, "grass", flip=True)]
    if o[0].n[:, 1].mean() < 0: o = [grid(np.stack([x, y, z], -1).astype(f32), g, "grass")]
    for cx, cz, rr, c in ((-9, -26, 8, "#8f8f4a"), (4, -30, 11, "#b59a52"), (14, -26, 8, "#7f8445")): o.append(ball((rr*1.5, rr*.62, rr*.6), rgb(c), "grass", 24, 40).at((cx, -.6, cz)))
    # mango tree
    tr = np.array([(-1.25, -.05, -1.30), (-1.22, .5, -1.30), (-1.12, 1.2, -1.32), (-1.05, 1.9, -1.35), (-.95, 2.6, -1.4)]); bk = rgb("#7a4c2e"); o.append(tube(tr, [.33, .23, .19, .18, .15], bk, "bark", 26)); o += [tube(np.array([(-1.22, .22, -1.3), (-1.22+a*.25, .06, -1.3+b*.25), (-1.22+a*.55, -.05, -1.3+b*.55)]), [.11, .09, .03], bk, "bark", 12) for a, b in ((1, .4), (.3, 1), (-1, .5), (-.6, -.8))]
    o += [tube(np.array([(-1.06, 1.75, -1.35), (-1.06+a*.5, 2.15, -1.35+b*.5), (-1.06+a*1.1, 2.45, -1.35+b*1.1)]), [.11, .08, .04], bk, "bark", 12) for a, b in ((1, .5), (-1, .4), (.4, 1), (-.3, -1))]
    blobs = [(-1.0, 3.0, -1.4, .95), (.05, 2.72, -1.1, .72), (-2.1, 2.75, -1.1, .78), (-.9, 2.75, -.45, .66), (-.3, 3.35, -1.5, .75), (-1.8, 3.4, -1.7, .8), (.75, 2.95, -1.5, .55), (-2.85, 3.0, -1.5, .6)]
    for bx, by, bz, br in blobs: o.append(ball((br*.93, br*.70, br*.88), rgb("#3a5a26"), "leaf", 14, 20).at((bx, by, bz)))
    V, N, C = [], [], []                            # thousands of single leaves
    for bx, by, bz, br in blobs:
        m = int(900*br*br); d = norm(r.normal(size=(m, 3)).astype(f32)); p = A(bx, by, bz) + d*A(br, br*.76, br*.95)*r.uniform(.90, 1.10, (m, 1)); u = norm(np.cross(d, r.normal(size=(m, 3)))+A(0, -.5, 0)); w = norm(np.cross(d + r.normal(size=(m, 3))*.4, u)); L = r.uniform(.10, .17, (m, 1))
        V.append(np.stack([p - u*L*.5, p + w*L*.22 + d*.012, p + u*L*.6, p - w*L*.22 + d*.012], 1)); N.append(np.repeat(norm(d + np.cross(u, w)*.2 + A(0, .25, 0))[:, None], 4, 1)); C.append(np.repeat(mix(rgb("#4a7428"), rgb("#d2c04a"), r.random((m, 1))**1.4)[:, None], 4, 1))
    V, N, C = [np.concatenate(q).reshape(-1, 3) for q in (V, N, C)]; q = np.arange(len(V)//4)[:, None]*4; o.append(Mesh(V, N, C, np.concatenate([q + [0, 1, 2], q + [0, 2, 3]]), "leaf"))
    for i in range(24):
        bx, by, bz, br = blobs[i % 8]; a = r.uniform(-.4, np.pi+.4); p = (bx + np.cos(a)*br*.85, by - br*.62 - r.uniform(.0, .12), bz + np.sin(a)*br*.85); c = mix(rgb("#ffb21f"), rgb("#ff7a2e"), r.uniform()); o += [ball((.058, .078, .054), c, "gloss", 10, 14).at(p, rot("z", r.uniform(-.3, .3))), tube(np.array([(p[0], p[1]+.07, p[2]), (p[0], p[1]+.22, p[2])]), .006, rgb("#4c7a2a"), "matte", 6)]
    # grass blades and flowers
    m = 5200; gx, gz = r.uniform(-4.2, 4.2, m), 2.4 - 6.5*r.random(m)**1.2; h = r.uniform(.03, .085, m); a = r.uniform(0, 6.28, m); b = np.stack([gx, 0*gx, gz], 1); s = np.stack([np.cos(a), 0*a, np.sin(a)], 1)*.007; tp = b + np.stack([np.cos(a*3)*h*.35, h, np.sin(a*3)*h*.35], 1)
    V = np.stack([b - s, b + s, tp], 1).reshape(-1, 3); C = np.repeat(mix(rgb("#66802e"), rgb("#dccb5c"), r.random((m, 1))), 3, 0); o.append(Mesh(V, np.broadcast_to(A(0, 1, .2), V.shape), C, np.arange(3*m).reshape(-1, 3), "leaf", shadow=False))
    for i in range(46):
        x, z = r.uniform(-3.8, 3.8), r.uniform(-3.2, 1.3)
        if abs(x) < 1.0 and z > -.8: continue
        c = rgb(["#e0604a", "#f2b033", "#fff0d0", "#c96a7e", "#ff8a3c"][i % 5]); h = r.uniform(.09, .19); o.append(tube(np.array([(x, 0, z), (x+.01, h, z)]), .005, rgb("#3f8a2f"), "leaf", 5)); o.append(ball(.013, rgb("#ffb71f"), "matte", 6, 8).at((x+.01, h+.006, z+.012))); o += [ball((.017, .017, .006), c, "matte", 5, 7).at((x+.01+np.cos(k)*.022, h+np.sin(k)*.022, z)) for k in np.arange(5)*1.2566]
    if not homes: return o
    for i in range(9): x = -5 + i*1.25; o.append(tube(np.array([(x, 0, -4.6), (x + .02, .58, -4.6)]), .035, TEAK*.8, "bark", 9))
    o += [tube(np.array([(-5.3, y, -4.57), (0, y + .02, -4.57), (5.3, y, -4.57)]), .022, TEAK*.9, "bark", 8) for y in (.20, .44)]
    for x, z, k in ((1.55, -6.2, 1.), (-2.9, -8.2, 1.1), (4.3, -9.5, 1.25)):                       # thatched mud houses
        y0 = .9*float(smooth(-z, 4, 14)); a = np.linspace(0, 1, 9)[:, None]; hut = [box((1.7, 1.05, 1.4), rgb("#c98a52"), "wall", .06, 7).at((0, .5, 0)), box((1.72, .28, 1.42), rgb("#7d3322"), "matte", .05, 6).at((0, .14, 0)), box((.40, .74, .04), DARK, "wood", .02, 4).at((-.2, .38, .70)), box((.30, .28, .04), A(1.9, .95, .30), "glow", .02, 4).at((.42, .62, .70))]
        hut += [lathe([(1.32, .86), (1.34, .92), (1.05, 1.22), (.66, 1.55), (.28, 1.82), (.05, 1.95), (.001, 1.96)], rgb("#c79a55"), "thatch", 40).at((0, 0, 0), None, (1, 1, .86))]; o += place(hut, (x, y0 - .05, z), rot("y", -.25 if x > 0 else .3), k)
    for x, z, h, b in ((2.9, -7.4, 4.2, .5), (-4.6, -9.5, 4.8, -.4), (.35, -10.5, 5.0, .3)):           # coconut palms
        t = np.linspace(0, 1, 9)[:, None]; P = A(x, .2, z) + t*A(b, h, 0) + (t*t)*A(b, 0, 0); o.append(tube(P, np.interp(t[:, 0], [0, .1, 1], [.16, .11, .07]), rgb("#8a6a48"), "bark", 12)); top = P[-1]
        for i in range(13): a = i*.483*2 + b; q = np.linspace(0, 1, 9)[:, None]; L = 1.5 + .3*np.sin(i*3); d = A(np.cos(a), 0, np.sin(a)); w = .20*np.sin(np.clip(q[:, 0]*.92 + .06, 0, 1)*np.pi)**.6; o.append(tube(top + d*(q*L) + A(0, 1, 0)*(.55*q - 1.25*q*q), np.stack([w, 0*w + .012], 1), mix(rgb("#55702c"), rgb("#b9a944"), .5 + .5*np.sin(i*5.)), "leaf", 8, side=np.cross(d, A(0, 1, 0))))
    o += garland((-1.25, 2.05, -.98), (-.2, 2.3, -.75), .30, 34, .04)
    return o


def day_sky(d):
    """sky colour for each viewing direction, with soft clouds"""
    e = np.clip(d[:, 1], 0, 1)[:, None]; c = mix(A(1.12, .66, .30), A(.36, .44, .56), smooth(e, 0, .55)); u, v = d[:, 0]/(np.abs(d[:, 2])+.2), d[:, 1]*2.2; cl = smooth(nz(u*.23 + .1, v*.5 + .35) + .35*nz(u*.7, v*1.4), .05, .45)
    g = np.clip(d@norm(A(.34, .20, -.9)), 0, 1)[:, None]; c = mix(c, A(1.10, .68, .44), (cl*.7)[:, None]); return (c + g**60*A(1.6, 1.1, .5) + g**8*A(.45, .27, .08)).astype(f32)


def rain_sky(d): return np.broadcast_to(rgb("#7b91a6"), d.shape)


def night_sky(d):
    """deep blue with a moon and stars"""
    c = mix(A(.10, .11, .26), A(.012, .022, .09), smooth(d[:, 1:2], 0, .6)); m = d@norm(A(-.16, .36, -.9)); c = c + (np.clip(m, 0, 1)**60*.30)[:, None]*A(1, .9, .7) + smooth(m, .9975, .9985)[:, None]*A(1.9, 1.75, 1.35)
    u, v = np.arctan2(d[:, 0], -d[:, 2])*26, d[:, 1]*30; i, j = np.floor(u), np.floor(v); q = np.sin(i*12.9 + j*78.2)*43758.5; q = q - np.floor(q); return (c + (smooth(np.hypot(u - i - .5, v - j - .5), .10, .03)*(q > .86)*(d[:, 1] > .12))[:, None]*1.4).astype(f32)


SUNBEAM = dict(at=(-2.05, 1.55, -1.93), half=(.575, .55), d=(-.50, .50, -.72), c=(1.9, 1.12, .48))
DAY = dict(sun=(-.62, .66, .60), center=(0, .7, -.7), span=2.9, bg=(1, .75, .45), fog=(1.05, .74, .44), fog_d=.018, fog_0=2.8, beam=SUNBEAM, points=[((1.5, .95, -1.35), (.55, .28, .09), .6)])
DUSK = {**DAY, "sun_c": (1.10, .70, .42), "sky": (.32, .28, .36), "ground": (.27, .17, .13)}
NIGHT = dict(sun=(.75, .70, .72), sun_c=(1.05, .58, .26), sky=(.20, .19, .36), ground=(.19, .12, .12), fill=(-.8, .4, .5), fill_c=(.12, .14, .30), rim=(.26, .22, .34), back=(-.6, .5, -.6), back_c=(.55, .62, 1.25), center=(0, .7, -.7), span=2.7, points=[((.98, .92, -1.45), (1.5, .78, .28), .8), ((0, 1.9, -1.5), (.35, .20, .09), .8)], fog=(.22, .16, .28), fog_d=.03, fog_0=2.6, beam=dict(at=(-1.55, 1.55, -1.93), half=(.475, .50), d=(-.50, .55, -.70), c=(.34, .42, .80)))
QUIET = {**DAY, "sun_c": (.98, .74, .52), "sky": (.32, .30, .38), "fill_c": (.14, .14, .22)}
OUT = dict(sun=(-.55, .70, .62), sun_c=(1.66, 1.30, .92), sky=(.33, .31, .38), ground=(.23, .19, .10), fill_c=(.18, .16, .18), rim=(.46, .34, .22), back=(.45, .40, -.75), back_c=(2.8, 1.65, .65), center=(-.2, 1.3, -.7), span=3.3, bg=day_sky, fog=(1.10, .74, .44), fog_d=.030, fog_0=5.0, soft=2.8)
KITCHEN = {**DAY, "beam": {**SUNBEAM, "at": (-1.35, 1.62, -1.93), "half": (.5, .425)}, "points": [((.5, .45, -1.05), (1.0, .42, .10), .5)]}


@lru_cache(None)
def plain(wall=None, floor=None, sky="day"):
    """an empty room to furnish with props"""
    return room(wall or "#d8c6a4", "#6f4a3a", floor or "#a8683f") + place(window(sky, 1.0, 1.05, "#8f5a3a"), (-1.75, 1.55, -1.93))


def field(wall=None, floor=None, sky="day"): return garden(wall, floor, sky, False)


# name -> (builder, indoors, half width people can walk in, where people stand (z), warm lamp for the night, window)
SETS = dict(living=(living, True, 2.9, .15, (1.5, .95, -1.35), SUNBEAM), bedroom=(bedroom, True, 2.3, .55, (.98, .92, -1.45), NIGHT["beam"]), kitchen=(kitchen, True, 2.9, .10, (.5, .45, -1.05), KITCHEN["beam"]),
            room=(plain, True, 2.9, .15, (1.3, 1.9, -.6), {**SUNBEAM, "at": (-1.75, 1.55, -1.93), "half": (.5, .525)}), garden=(garden, False, 3.6, .25, None, None), field=(field, False, 3.6, .25, None, None))
LIGHTS = ("day", "dusk", "night", "rain")


def light(name, kind, t=0.):
    """the lighting of a set at a time of day"""
    _, inside, _, _, lamp, beam = SETS[name]
    if inside:
        L = dict({"day": KITCHEN if name == "kitchen" else DAY, "dusk": DUSK, "night": NIGHT, "rain": QUIET}[kind]); L["beam"] = None if kind == "rain" else {**beam, "c": {"day": (1.9, 1.12, .48), "dusk": (1.5, .62, .28), "night": (.34, .42, .80)}[kind], "t": t}
        if kind == "night": L["points"] = [(lamp, (1.5, .78, .28), .8), ((0, 1.9, -1.2), (.35, .20, .09), .8)]
        return L
    return {"day": OUT, "dusk": {**OUT, "sun_c": (1.45, .72, .36), "sky": (.34, .26, .36), "fog": (1.0, .52, .34), "bg": lambda d: day_sky(d)*A(.95, .66, .62)},
            "night": {**OUT, "sun_c": (.42, .50, .86), "sky": (.13, .15, .30), "ground": (.07, .08, .10), "fill_c": (.20, .15, .12), "rim": (.20, .22, .34), "back_c": (.45, .60, 1.2), "bg": night_sky, "fog": (.09, .11, .24)},
            "rain": {**OUT, "sun_c": (.62, .66, .70), "sky": (.42, .46, .52), "back_c": (.6, .7, .8), "bg": rain_sky, "fog": (.36, .43, .50), "fog_d": .05}}[kind]


# --------------------------------------------------------------------------- props the storyboard can place
def tree():
    r = np.random.default_rng(5); bk = rgb("#7a4c2e"); o = [tube(np.array([(0, -.05, 0), (.03, .6, 0), (.0, 1.4, 0), (.05, 2.0, 0)]), [.20, .13, .11, .08], bk, "bark", 20)]
    for x, y, z, k in ((0, 2.45, 0, .72), (.55, 2.15, .1, .50), (-.55, 2.2, .05, .52), (.1, 2.2, .45, .48), (0, 2.95, -.05, .45)):
        m = int(700*k*k); d = norm(r.normal(size=(m, 3)).astype(f32)); p = A(x, y, z) + d*k*r.uniform(.9, 1.1, (m, 1)); u = norm(np.cross(d, r.normal(size=(m, 3))) + A(0, -.5, 0)); w = norm(np.cross(d + r.normal(size=(m, 3))*.4, u)); l = r.uniform(.10, .17, (m, 1)); q = np.arange(m)[:, None]*4
        o += [ball(k*.92, rgb("#3a5a26"), "leaf", 14, 20).at((x, y, z)), Mesh(np.stack([p - u*l*.5, p + w*l*.22 + d*.012, p + u*l*.6, p - w*l*.22 + d*.012], 1).reshape(-1, 3), np.repeat(norm(d + A(0, .25, 0)), 4, 0), np.repeat(mix(rgb("#4a7428"), rgb("#a8b848"), r.random((m, 1))**1.4), 4, 0), np.concatenate([q + [0, 1, 2], q + [0, 2, 3]]), "leaf")]
    return o


def book(c): return [box((.17, .035, .23), rgb(c), "matte", .008, 4), box((.155, .026, .215), rgb("#f6ecd4"), "matte", .004, 3).at((.010, 0, 0))]


@lru_cache(None)
def prop(kind, c="", text=""):
    """meshes of a prop standing on y = 0. c: '#rrggbb' or '' for its usual colour"""
    k = lambda d: rgb(c or d)
    if kind == "ball": return [ball(.11, k("#c2452f"), "gloss", 18, 28).at((0, .11, 0)), ball((.112, .028, .112), W0, "gloss", 8, 28).at((0, .11, 0))]
    if kind == "car": return car(c or "#e3202b")
    if kind == "book": return place(book(c or "#3f6f86"), (0, .018, 0))
    if kind == "bowl": return bowl("soup", c or "#c98a34")
    if kind == "banana": return place(banana(), (0, .03, 0), rot("x", np.pi/2))
    if kind == "apple": return [ball((.050, .046, .050), k("#c8372d"), "gloss", 12, 18).at((0, .046, 0)), tube(np.array([(0, .085, 0), (.008, .112, 0)]), .005, DARK, "matte", 6)]
    if kind == "flower": return [tube(np.array([(0, 0, 0), (.01, .13, 0), (0, .25, 0)]), .007, rgb("#3f8a2f"), "leaf", 7), ball(.022, rgb("#ffb71f"), "matte", 8, 10).at((0, .255, .012))] + [ball((.032, .032, .010), k("#e0604a"), "matte", 6, 9).at((np.cos(a)*.040, .255 + np.sin(a)*.040, 0)) for a in np.arange(6)*np.pi/3]
    if kind == "gift": return [box((.22, .20, .22), k("#b8342a"), "gloss", .012, 4).at((0, .10, 0)), box((.226, .206, .04), rgb("#f2c04a"), "gloss", .006, 4).at((0, .10, 0)), box((.04, .206, .226), rgb("#f2c04a"), "gloss", .006, 4).at((0, .10, 0))] + [ball((.055, .032, .028), rgb("#f2c04a"), "gloss", 8, 10).at((g*.05, .225, 0), rot("z", g*.4)) for g in (1, -1)]
    if kind == "umbrella": return [lathe([(.001, .92), (.14, .905), (.30, .84), (.42, .74), (.47, .655), (.465, .650), (.40, .73), (.28, .82), (.001, .89)], k("#c8372d"), "cloth", 32), tube(np.array([(0, .08, 0), (0, .97, 0)]), .009, DARK, "matte", 8), tube(np.array([(0, .08, 0), (.02, .02, 0), (.06, .03, 0)]), .011, DARK, "gloss", 8)]
    if kind == "bag": return [ball((.15, .15, .12), k("#b98a52"), "cloth", 16, 24).at((0, .14, 0)), lathe([(.05, .26), (.085, .33), (.06, .33), (.03, .27)], k("#b98a52"), "cloth", 24), lathe([(.056, .262), (.060, .275), (.056, .288)], DARK, "cloth", 20)]
    if kind == "pot": return brass_pot(1.2, c or None, "matte" if c else "brass")
    if kind == "plant": return pot_plant()
    if kind == "lamp": return lamp(1.)
    if kind == "table": return table()
    if kind == "sofa": return place(sofa(c or "#9c3a2e"), (0, 0, 1.10))
    if kind == "stool": return [lathe([(.001, .36), (.17, .36), (.19, .38), (.19, .41), (.17, .42), (.001, .42)], k("#9a5c30"), "wood", 30)] + [tube(np.array([(x*.15, .01, z*.15), (x*.11, .37, z*.11)]), .018, k("#9a5c30")*.8, "wood", 9) for x in (1, -1) for z in (1, -1)]
    if kind == "tree": return tree()
    if kind == "rock": return [sdf_mesh(lambda p: ell(p, (0, .10, 0), (.24, .17, .20)) + .05*nz(p[..., 0]*.9 + p[..., 2]*.5, p[..., 1]*.9 + p[..., 2]*.4), (-.36, -.16, -.32), (.36, .36, .32), .025, k("#8d867c"), "bark")]
    if kind == "box": return [box((.36, .30, .30), k("#a9743f"), "wood", .012, 5).at((0, .15, 0))]
    if kind == "heart": return place(heart(c or "#ff3d5e", .1), (0, .12, 0))
    if kind == "sign": w = max(.5, .085*len(text) + .12); return [box((w, .26, .035), TEAK*1.15, "wood", .015, 8).at((0, .85, 0)), tube(np.array([(0, 0, -.01), (0, .75, -.01)]), .022, TEAK*.8, "wood", 10)] + ([text3d(text, .13, .02, c or "#fff3dc", "matte").at((0, .85, .028))] if text.strip() else [])
    raise KeyError(kind)


PROPS = ("ball", "car", "book", "bowl", "banana", "apple", "flower", "gift", "umbrella", "bag", "pot", "plant", "lamp", "table", "sofa", "stool", "tree", "rock", "box", "heart", "sign")
