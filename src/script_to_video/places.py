"""Places and things of study and work, and objects the storyboard describes itself out of simple parts."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from . import sets
from .engine import TEX, A, Mesh, ball, box, f32, grid, lathe, mix, panel, place, rgb, rot, smooth, tube
from .sets import DARK, SETS, SUNBEAM, TEAK, font, pot_plant, tree

WHITE, INK, STEEL, OAK = rgb("#e9e7e2"), rgb("#23262b"), rgb("#8d949b"), rgb("#b98d5e")
FINISH = dict(matte="matte", gloss="gloss", metal="brass", wood="wood", cloth="cloth", leaf="leaf", stone="bark", glow="glow", wall="wall")


# --------------------------------------------------------------------------- small helpers
def bricks(items, mat="matte"):
    """many plain blocks as one light mesh. items: (size, position, colour)"""
    c = np.array([(x, y, z) for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)], f32)
    sides = [((4, 6, 7, 5), (1, 0, 0)), ((0, 1, 3, 2), (-1, 0, 0)), ((2, 3, 7, 6), (0, 1, 0)), ((0, 4, 5, 1), (0, -1, 0)), ((1, 5, 7, 3), (0, 0, 1)), ((0, 2, 6, 4), (0, 0, -1))]
    corner, n = c[[i for q, _ in sides for i in q]], np.repeat(np.array([k for _, k in sides], f32), 4, 0)
    f = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4*i for i in range(6)])
    V = np.concatenate([corner*A(*s) + A(*p) for s, p, _ in items])
    return Mesh(V, np.tile(n, (len(items), 1)), np.concatenate([np.repeat(np.asarray(k, f32)[None], 24, 0) for *_, k in items]),
                np.concatenate([f + 24*i for i in range(len(items))]), mat)


def written(text, w, h, ink="#1f2f4a", paper="#f7f6f2", size=.16, frame=None):
    """words on a sheet, wrapped to fit -> name of the texture"""
    name = f"text|{text}|{w:.3f}|{h:.3f}|{ink}|{paper}|{size}|{frame}"
    if name not in TEX:
        W, H = int(900*min(1, w/h)), int(900*min(1, h/w))
        im = Image.new("RGB", (W, H), paper)
        d = ImageDraw.Draw(im)
        if frame:
            d.rectangle((W*.04, H*.05, W*.96, H*.95), outline=frame, width=max(3, W//110))
        px = int(H*size)
        while px > 12:
            f, rows = font(px), [""]
            for word in text.split():
                rows = [*rows[:-1], (rows[-1] + " " + word).strip()] if f.getlength((rows[-1] + " " + word).strip()) < W*.86 else [*rows, word]
            if len(rows)*px*1.25 < H*.84 and max(f.getlength(r) for r in rows) < W*.90:
                break
            px = int(px*.88)
        for i, r in enumerate(rows):
            d.text((W/2, H/2 + (i - (len(rows) - 1)/2)*px*1.25), r, ink, font=f, anchor="mm")
        TEX[name] = (np.asarray(im, f32)/255)**2.2
    return name


def sheet(text, w, h, z=0., **k):
    return panel((-w/2, -h/2, z), (w, 0, 0), (0, h, 0), A(1, 1, 1), "tex", 4, 4, tex=written(text, w, h, **k))


def city(kind):
    """the town seen through a window"""
    name = "city_" + kind
    if name not in TEX:
        W, H = 640, 480
        top, low = {"day": ("#8fb4d6", "#dfe8ec"), "dusk": ("#5d6a94", "#f0b184"), "night": ("#0b1226", "#26304c"), "rain": ("#7d8b98", "#aab4bb")}[kind]
        a, b = rgb(top), rgb(low)
        im = mix(a, b, np.linspace(0, 1, H)[:, None, None]**.8)*np.ones((H, W, 1))
        r = np.random.default_rng(4)
        for far, base in ((1, .52), (0, .66)):
            x = -10
            while x < W:
                w, h = int(r.uniform(38, 88)), int(H*r.uniform(.12, .40))
                y0 = int(H*base) - h
                wall = mix(rgb(["#8f8a86", "#a89a8b", "#7d8891", "#b3a596"][r.integers(4)]), b, .55*far + .15)*({"day": 1, "dusk": .6, "night": .10, "rain": .7}[kind])
                im[max(y0, 0):, max(x, 0):x + w] = wall
                for yy in range(y0 + 8, H, 15):
                    for xx in range(x + 6, x + w - 8, 12):
                        lit = r.random() < {"day": .0, "dusk": .35, "night": .40, "rain": .12}[kind]
                        im[max(yy, 0):yy + 8, max(xx, 0):max(xx + 6, 0)] = A(1.5, 1.05, .5)*(.55 if far else .9) if lit else wall*.62
                x += w + int(r.uniform(0, 10))
        TEX[name] = im.astype(f32)*(1.15 if kind == "day" else 1.)
    return name


def window(kind, w, h, frame=WHITE):
    o = [panel((-w/2, -h/2, .004), (w, 0, 0), (0, h, 0), A(1, 1, 1), "texglow", 4, 4, tex=city(kind))]
    bars = [((w + .12, .07, .10), (0, h/2 + .03, .02)), ((w + .18, .05, .18), (0, -h/2 - .03, .06)), ((.07, h, .10), (-w/2 - .03, 0, .02)), ((.07, h, .10), (w/2 + .03, 0, .02))]
    n = max(2, round(w/.75))
    bars += [((.035, h, .05), (-w/2 + w*i/n, 0, .02)) for i in range(1, n)]
    return [*o, *(box(s, frame, "matte", .006, 3).at(p) for s, p in bars)]


def shell(wall, floor, w=3.3, zb=-1.95, zf=3.4, h=2.75, boards=True, ceiling=WHITE):
    """plain modern room: walls, skirting, ceiling with light panels"""
    k = rgb(wall)
    o = [panel((-w, 0, zf), (2*w, 0, 0), (0, 0, zb - zf), rgb(floor), "wood" if boards else "floor", 40, 30),
         panel((-w, 0, zb), (2*w, 0, 0), (0, h, 0), k, "matte", 30, 14), panel((-w, 0, zf), (0, 0, zb - zf), (0, h, 0), k*.96, "matte", 24, 14),
         panel((w, 0, zb), (0, 0, zf - zb), (0, h, 0), k*.96, "matte", 24, 14), panel((-w, h, zb), (2*w, 0, 0), (0, 0, zf - zb), ceiling, "matte", 20, 20),
         bricks([((2*w, .10, .02), (0, .05, zb + .01), WHITE*.9), ((.02, .10, zf - zb), (-w + .01, .05, (zf + zb)/2), WHITE*.9), ((.02, .10, zf - zb), (w - .01, .05, (zf + zb)/2), WHITE*.9)]),
         bricks([((1.1, .02, .28), (x, h - .012, z), A(1.7, 1.62, 1.5)) for x in (-1.7, 0, 1.7) for z in (-.6, 1.4)], "glow")]
    if boards:
        o.append(bricks([((.006, .002, zf - zb), (x, .001, (zf + zb)/2), rgb(floor)*.45) for x in np.arange(-w + .16, w, .16)]))
    for m in o:
        m.shadow = False
    return o


COVERS = [rgb(c) for c in ("#6d2f2b", "#2f4a5e", "#8a6a3a", "#3f5a45", "#57415f", "#a3825a", "#26303c", "#7d4a35", "#bdb29c")]


def shelf(w=1.2, h=2.0, d=.30, wood=OAK*.75, seed=1, full=.93):
    """a bookcase full of books, standing on the floor"""
    r, n = np.random.default_rng(seed), max(2, round(h/.36))
    o = [((w, .028, d), (0, h*i/n + .014 if i < n else h - .014, 0), wood) for i in range(n + 1)] + [((.028, h, d), (g*(w/2 - .014), h/2, 0), wood*.95) for g in (1, -1)]
    o.append(((w, h, .012), (0, h/2, -d/2 + .006), wood*.7))
    books = []
    for i in range(n):
        x = -w/2 + .04
        while x < w/2 - .06:
            t = r.uniform(.018, .048)
            if r.random() < full:
                k = r.uniform(.58, .86)*h/n
                books.append(((t, k, d*.72), (x + t/2, h*i/n + .028 + k/2, d*.06), COVERS[r.integers(len(COVERS))]*r.uniform(.8, 1.25)))
            x += t + .002
    return [bricks(o, "wood"), bricks(books)]


# --------------------------------------------------------------------------- things
def desk(c=OAK, w=1.30, d=.62, h=.74):
    return [box((w, .035, d), c, "wood", .008, 5).at((0, h - .018, 0)), bricks([((.035, h - .035, .035), (x*(w/2 - .05), (h - .035)/2, z*(d/2 - .05)), INK*1.4) for x in (1, -1) for z in (1, -1)]),
            box((w - .16, .26, .018), c*.85, "wood", .004, 3).at((0, h - .20, -d/2 + .06))]


def chair(c=INK, seat=.46):
    """an office chair, facing +z"""
    o = [box((.46, .07, .45), c, "cloth", .03, 5).at((0, seat - .035, .02)), box((.43, .50, .055), c, "cloth", .026, 5).at((0, seat + .36, -.235), rot("x", -.10)), box((.06, .26, .03), INK*1.5, "gloss", .01, 3).at((0, seat + .08, -.255)),
         tube(np.array([(0, .08, 0), (0, seat - .06, 0)]), .026, STEEL, "brass", 12)]
    for i in range(5):
        a = i*2*np.pi/5 + .3
        o += [tube(np.array([(0, .095, 0), (np.sin(a)*.27, .065, np.cos(a)*.27)]), [.022, .015], INK*1.5, "gloss", 8), ball(.026, INK, "gloss", 7, 9).at((np.sin(a)*.27, .027, np.cos(a)*.27))]
    return o


def screen(w, h, text=""):
    """what a display shows: words, or a quiet page with a chart"""
    if text:
        t = written(text, w, h, "#e8eef5", "#1d3350", .15)
    else:
        t = "screen"
        if t not in TEX:
            im = Image.new("RGB", (480, 300), "#eef2f6")
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 480, 26), "#2b4a6f")
            for i in range(7):
                d.rectangle((24, 52 + i*30, 24 + (190, 160, 200, 120, 180, 150, 90)[i], 60 + i*30), "#aeb9c4")
            for i, v in enumerate((60, 90, 75, 130, 118, 170)):
                d.rectangle((262 + i*32, 264 - v, 284 + i*32, 264), "#3f7fb5" if i < 5 else "#e08a3c")
            TEX[t] = (np.asarray(im, f32)/255)**2.2
    return panel((-w/2, -h/2, 0), (w, 0, 0), (0, h, 0), A(.95, .95, .95), "texglow", 3, 3, tex=t)


def laptop(c=STEEL, text=""):
    """open, with the screen towards -z where its user sits, so the camera sees the lid"""
    R = rot("y", np.pi)@rot("x", -.30)
    o = [box((.33, .014, .23), c, "gloss", .004, 3).at((0, .008, 0)), box((.29, .004, .10), INK, "matte", .001, 3).at((0, .016, -.02))]
    return o + place([box((.33, .22, .009), c, "gloss", .004, 3), screen(.305, .195, text).at((0, 0, .0055)), ball((.016, .016, .002), WHITE, "gloss", 6, 10).at((0, 0, -.005))], (0, .118, .148), R)


def monitor(text=""):
    return [box((.54, .32, .022), INK, "gloss", .006, 3).at((0, .32, 0)), screen(.515, .295, text).at((0, .32, .0125)), box((.05, .17, .02), STEEL, "gloss", .005, 3).at((0, .10, -.02)), box((.22, .012, .15), STEEL, "gloss", .005, 3).at((0, .006, -.01))]


def clock(hour=10, minute=10):
    disc = lambda r, z, col, mat: lathe([(r, -.01), (r, z), (.001, z)], col, mat, 40).at((0, 0, 0), rot("x", np.pi/2))
    o = [disc(.155, .022, INK, "gloss"), disc(.140, .030, WHITE, "matte")]
    marks = [((.010, .026, .004), rot("z", -i*np.pi/6)@A(0, .118, .036), INK) for i in range(12)]
    a, b = -(hour + minute/60)*np.pi/6, -minute*np.pi/30
    return [*o, bricks(marks), box((.013, .080, .004), INK, "matte", .001, 2).at(rot("z", a)@A(0, .034, .040), rot("z", a)), box((.009, .112, .004), INK, "matte", .001, 2).at(rot("z", b)@A(0, .048, .044), rot("z", b))]


def board(text="", w=1.7, h=.95, dark=False):
    face, ink = ("#24463a", "#eef0e6") if dark else ("#f5f6f5", "#22406b")
    return [box((w + .07, h + .07, .03), OAK*.8 if dark else STEEL, "wood" if dark else "gloss", .006, 5), sheet(text, w, h, .017, ink=ink, paper=face, size=.17), box((w*.7, .022, .07), STEEL, "gloss", .004, 4).at((0, -h/2 - .045, .04))]


def door():
    return [box((.92, 2.06, .06), WHITE*.85, "matte", .008, 5).at((0, 1.03, 0)), box((.80, 1.98, .05), OAK*.85, "wood", .006, 6).at((0, .99, .02)), tube(np.array([(.30, .98, .055), (.30, .98, .085), (.20, .98, .085)]), .010, STEEL, "brass", 8)]


@lru_cache(None)
def thing(kind, c="", text=""):
    """the props of this file, standing on y = 0; None for a kind drawn elsewhere"""
    k = lambda d: rgb(c) if c else d
    if kind == "desk":
        return desk(k(OAK))
    if kind == "chair":
        return chair(k(INK*1.3))
    if kind == "laptop":
        return laptop(k(STEEL), text)
    if kind == "monitor":
        return monitor(text)
    if kind == "phone":
        return place([box((.074, .152, .009), k(INK), "gloss", .004, 3), screen(.067, .140, text or " ").at((0, 0, -.0055), rot("y", np.pi))], (0, .076, 0))
    if kind == "open_book":                                                              # lying open, the text towards the reader at -z
        o = [box((.36, .006, .25), k(rgb("#3f5f7a")), "matte", .002, 4).at((0, .004, 0))]
        for g in (1, -1):
            R, at = rot("z", g*.09), A(g*.084, .021, 0)
            lines = [((.066 if i % 5 == 4 else .124, .0012, .0045), at + R@A(0, .0075, .082 - i*.0135), INK*1.6) for i in range(13)]
            o += [box((.166, .014, .236), rgb("#f3ead4"), "matte", .004, 4).at(tuple(at), R), bricks(lines)]
        return o
    if kind == "papers":
        r = np.random.default_rng(2)
        lines = [((.150*r.uniform(.6, 1), .0008, .004), (-.012, .0092, -.115 + i*.017), INK*3) for i in range(14)]
        return place([box((.21, .008, .297), k(WHITE), "matte", .001, 3).at((0, .004, 0)), box((.21, .003, .297), WHITE*.95, "matte", .001, 3).at((.006, .001, .004), rot("y", .05)), bricks(lines)], (0, 0, 0))
    if kind == "certificate":
        return [box((.42, .31, .018), k(DARK), "wood", .004, 4).at((0, .155, 0)), sheet(text or "Certificate", .385, .275, .0100, ink="#2a3550", paper="#f6efdc", size=.17, frame="#b08a3e").at((0, .155, 0))]
    if kind == "poster":
        return [sheet(text or "Learn", .60, .84, .004, ink="#f4efe4", paper=c or "#2f5d73", size=.13, frame="#f4efe4").at((0, .42, 0))]
    if kind == "trophy":
        return [box((.11, .06, .11), DARK, "wood", .006, 3).at((0, .03, 0)), lathe([(.001, .06), (.035, .06), (.014, .09), (.014, .13), (.040, .16), (.062, .22), (.066, .29), (.060, .29), (.050, .21), (.001, .17)], k(rgb("#d2a03c")), "brass", 28)] + [
            tube(np.array([(g*.062, .275, 0), (g*.100, .265, 0), (g*.098, .215, 0), (g*.050, .195, 0)]), .007, k(rgb("#d2a03c")), "brass", 8) for g in (1, -1)]
    if kind == "backpack":
        q = k(rgb("#2f4a5e"))
        return [box((.30, .42, .16), q, "cloth", .06, 6).at((0, .21, 0)), box((.23, .19, .06), q*.8, "cloth", .025, 5).at((0, .14, .095)), tube(np.array([(-.05, .41, -.02), (0, .46, -.02), (.05, .41, -.02)]), .009, q*.6, "cloth", 8)]
    if kind == "cup":
        return [lathe([(.001, .002), (.030, 0), (.036, .03), (.039, .092), (.035, .092), (.032, .02), (.001, .015)], k(WHITE), "gloss", 24), lathe([(.034, .078), (.001, .078)], rgb("#3a1f12"), "gloss", 20), tube(np.array([(.036, .075, 0), (.062, .068, 0), (.060, .035, 0), (.034, .028, 0)]), .006, k(WHITE), "gloss", 8)]
    if kind == "briefcase":
        q = k(rgb("#4a2f1f"))
        return [box((.40, .28, .10), q, "gloss", .015, 5).at((0, .14, 0)), box((.402, .010, .102), q*.5, "matte", .002, 3).at((0, .19, 0)), tube(np.array([(-.06, .275, 0), (-.05, .315, 0), (.05, .315, 0), (.06, .275, 0)]), .009, q*.7, "gloss", 8)]
    if kind == "clock":
        return place(clock(), (0, .16, 0))
    if kind == "whiteboard":
        return place(board(text, 1.5, .90), (0, 1.35, 0)) + [bricks([((.035, 1.80, .035), (g*.72, .90, -.04), STEEL) for g in (1, -1)] + [((.05, .03, .50), (g*.72, .015, -.02), STEEL) for g in (1, -1)])]
    if kind == "bookshelf":
        return shelf(.95, 1.75, .28, k(OAK*.75))
    if kind == "podium":
        q = k(TEAK*.9)
        return [box((.56, 1.02, .38), q, "wood", .012, 6).at((0, .51, 0)), box((.66, .035, .48), q*.8, "wood", .010, 5).at((0, 1.07, -.01), rot("x", -.16))] + ([sheet(text, .44, .30, .192, ink="#f4e9cf", paper="#4a2c1a", size=.24).at((0, .68, 0))] if text else [])
    if kind == "bench":
        return [box((1.30, .05, .36), k(OAK), "wood", .01, 6).at((0, .43, 0)), bricks([((.05, .41, .30), (g*.52, .205, 0), INK*1.6) for g in (1, -1)])]
    if kind == "door":
        return door()
    return None


def custom(parts):
    """an object made of the parts the storyboard lists; y = 0 is its foot"""
    o = []
    for p in parts:
        w, h, d = p.size
        c, mat = rgb(p.color)*(2.2 if p.finish == "glow" else 1), FINISH[p.finish]
        if p.shape == "box":
            m = [box((w, h, d), c, mat, min(p.round, min(w, h, d)*.49) if p.round else .002, 4)]
        elif p.shape == "ball":
            m = [ball((w/2, h/2, d/2), c, mat, 18, 28)]
        elif p.shape in ("cylinder", "cone"):
            t = .02 if p.shape == "cone" else 1.
            e = min(.004, h*.1)
            m = [lathe([(.001, -h/2), (.49, -h/2), (.5, -h/2 + e), (.5*t, h/2 - e), (.49*t, h/2), (.001, h/2)], c, mat, 32).at((0, 0, 0), None, (w, 1, d))]
        elif p.shape == "ring":
            a = np.linspace(0, 2*np.pi, 41)
            m = [tube(np.stack([np.cos(a)*(w - d)/2, np.sin(a)*(h - d)/2, 0*a], 1), d/2, c, mat, 10, side=(0, 0, 1), caps=False)]
        else:                                                                            # words on a flat sheet
            m = [sheet(p.text, w, h, 0., ink=p.color, paper=p.paper, size=.30)]
        x, y, z = np.radians(p.turn)
        o += place(m, p.at, rot("y", y)@rot("x", x)@rot("z", z))
    return o


# --------------------------------------------------------------------------- places
@lru_cache(None)
def office(wall=None, floor=None, sky="day"):
    o = shell(wall or "#c9ccca", floor or "#8b8f92", boards=False) + place(window(sky, 2.3, 1.25), (-1.35, 1.62, -1.94))
    for x, s in ((-2.25, 0), (-.75, 1)):
        o += place(desk(OAK*1.05, 1.25, .60), (x, 0, -1.52)) + place(monitor(), (x - .1, .74, -1.62)) + place(chair(INK*1.3), (x + .1, 0, -1.02), rot("y", np.pi + (.4 if s else -.3))) + place(thing("papers"), (x + .38, .74, -1.45), rot("y", .3)) + place(thing("cup"), (x - .50, .74, -1.40))
    o += place(shelf(1.05, 1.25, .34, WHITE*.8, 5, .8), (1.62, 0, -1.76)) + place(pot_plant(), (1.40, 1.25, -1.78), None, .52) + place(thing("trophy"), (1.92, 1.25, -1.74)) + place(clock(), (.62, 2.12, -1.93)) + place(door(), (2.72, 0, -1.93))
    return o + place(pot_plant(), (-3.0, 0, -.55), None, 1.15) + place(thing("poster", "#33506b", "Do good work"), (3.27, 1.15, -.4), rot("y", -np.pi/2))


@lru_cache(None)
def classroom(wall=None, floor=None, sky="day"):
    o = shell(wall or "#d8cfb6", floor or "#8c7f70", boards=False) + place(board("", 2.6, 1.15, True), (0, 1.52, -1.92)) + place(window(sky, 1.1, 1.2), (-2.45, 1.62, -1.94)) + place(clock(9, 0), (0, 2.38, -1.93)) + place(door(), (2.55, 0, -1.93))
    for i, x in enumerate((-2.35, 2.35)):
        for z in (-.95, .05):
            o += place(thing("bench"), (x, 0, z + .42)) + place(desk(OAK*.9, 1.25, .40, .72), (x, 0, z)) + place(thing("papers"), (x + (.2 if i else -.2), .72, z), rot("y", .2))
    return o + place(thing("poster", "#3f5a45", "Read. Think. Ask."), (3.27, 1.2, -.7), rot("y", -np.pi/2)) + place(thing("poster", "#7d4a35", "Science"), (-3.27, 1.2, -.7), rot("y", np.pi/2))


@lru_cache(None)
def library(wall=None, floor=None, sky="day"):
    o = shell(wall or "#cbbfa8", floor or "#7d5a3c") + place(window(sky, 1.0, 1.25), (0, 1.62, -1.94))
    for i, x in enumerate((-2.72, -1.55, 1.55, 2.72)):
        o += place(shelf(1.12, 2.35, .34, OAK*.55, 20 + i), (x, 0, -1.76))
    for g in (1, -1):
        for i in range(2):
            o += place(shelf(1.2, 2.35, .34, OAK*.55, 30 + i + 4*g), (g*3.12, 0, -.85 + i*1.25), rot("y", -g*np.pi/2))
    o += place(desk(OAK*.8, 1.5, .62), (0, 0, -1.40))
    for x, k in ((-.45, 3), (.52, 2)):
        o.append(bricks([((.17, .030, .23), (x + .01*(i % 2), .757 + i*.031, -1.42), COVERS[(i*3 + k) % 9]) for i in range(k + 1)]))
    return o


@lru_cache(None)
def study(wall=None, floor=None, sky="night"):
    """a student's small room"""
    o = shell(wall or "#b9b3a2", floor or "#80603f", w=2.7) + place(window(sky, 1.0, 1.05), (-.95, 1.65, -1.94)) + place(desk(OAK*.95, 1.35, .60), (-.95, 0, -1.55))
    o += place(thing("papers"), (-.80, .74, -1.46), rot("y", .2)) + [bricks([((.17, .028, .23), (-1.42, .755 + i*.029, -1.55), COVERS[(i*2) % 9]) for i in range(5)])]
    o += [tube(np.array([(-.42, .75, -1.66), (-.42, 1.05, -1.68), (-.56, 1.16, -1.60)]), .008, INK, "gloss", 8), lathe([(.025, .06), (.075, 0), (.070, 0), (.020, .055)], rgb("#8a2f28"), "gloss", 22).at((-.58, 1.10, -1.58), rot("z", -.35)), ball(.024, A(3., 2.1, 1.1), "glow", 8, 10).at((-.585, 1.115, -1.58)), lathe([(.001, .02), (.07, .015), (.075, 0)], INK, "gloss", 22).at((-.42, .74, -1.66))]
    o += place(shelf(.95, 1.75, .28, OAK*.6, 9), (.62, 0, -1.79)) + [box((1.0, .30, 1.9), OAK*.6, "wood", .02, 6).at((2.12, .17, -.92)), box((.96, .15, 1.84), rgb("#5f7487"), "cloth", .05, 7).at((2.12, .39, -.92)), box((.60, .11, .36), WHITE, "cloth", .05, 6).at((2.12, .50, -1.62))]
    return o + [box((.80, .56, .02), OAK*1.1, "wood", .004, 4).at((2.05, 1.62, -1.93)), bricks([((.14, .11, .004), (1.80 + .19*(i % 4), 1.74 - .19*(i//4), -1.916), COVERS[i]*.3 + WHITE*.7) for i in range(8)])]


@lru_cache(None)
def hall(wall=None, floor=None, sky="day"):
    """the stage of an auditorium"""
    k = rgb(wall or "#5a1f26")
    o = shell("#3a3432", floor or "#7a5230", h=3.2, ceiling=INK)
    u, v = np.meshgrid(np.linspace(0, 1, 260), np.linspace(0, 1, 8), indexing="ij")
    P = np.stack([-3.25 + 6.5*u, 3.1*v, -1.80 + .055*np.sin(u*2*np.pi*34) + .02*np.sin(u*2*np.pi*13)], -1).astype(f32)
    m = grid(P, k, "matte", flip=True)
    m.n = m.n*np.sign(m.n[:, 2:3] + 1e-6)
    return [*o, m] + place(thing("podium"), (2.05, 0, -.95), rot("y", -.35)) + place(pot_plant(), (-2.75, 0, -1.25), None, .9) + place(pot_plant(), (2.85, 0, -1.30), None, .9)


@lru_cache(None)
def street(wall=None, floor=None, sky="day"):
    """a town street: pavement in front, shops and offices behind"""
    r = np.random.default_rng(6)
    o = [panel((-16, 0, 5), (32, 0, 0), (0, 0, -7.2), rgb(floor or "#8d8a86"), "floor", 60, 20), panel((-16, -.06, -2.2), (32, 0, 0), (0, 0, -4.2), rgb("#3b3d40"), "bark", 50, 12), panel((-16, 0, -6.4), (32, 0, 0), (0, 0, -20), rgb("#8d8a86"), "floor", 40, 12),
         bricks([((32, .14, .16), (0, -.01, z), STEEL*1.2) for z in (-2.2, -6.4)] + [((1.1, .004, .10), (x, -.056, -4.3), WHITE) for x in np.arange(-15, 15, 2.2)])]
    x = -14.
    items, panes = [], []
    while x < 14:
        w, h = r.uniform(2.6, 4.2), r.uniform(4.5, 9.5)
        c = rgb(wall) if wall else rgb(["#b5a48e", "#9a7f6b", "#a8adb0", "#c4b79d", "#8f8078"][r.integers(5)])
        items += [((w - .06, h, 3), (x + w/2, h/2, -9.4), c), ((w + .02, .18, 3.1), (x + w/2, h, -9.4), c*.7), ((w - .06, .5, .5), (x + w/2, 2.75, -7.75), [rgb("#7d3328"), rgb("#2f5d73"), rgb("#3f5a45")][r.integers(3)])]
        lit = {"day": 0, "dusk": .5, "night": .5, "rain": .3}[sky]
        panes.append(((w*.78, 1.9, .04), (x + w/2, 1.15, -7.89), A(1.3, 1., .6) if lit else rgb("#5d7480")))
        for y in np.arange(3.5, h - .9, 1.35):
            for q in np.arange(.55, w - .4, .95):
                panes.append(((.55, .85, .04), (x + q, y + .4, -7.89), A(1.4, 1.0, .5) if r.random() < lit else rgb("#4a5d6b")))
        x += w
    o += [bricks(items), bricks([p for p in panes if p[2].max() <= 1.]), *([bricks([p for p in panes if p[2].max() > 1.], "glow")] if any(p[2].max() > 1. for p in panes) else [])]
    for x in (-4.4, 4.6):
        o += [tube(np.array([(x, 0, -2.0), (x, 3.6, -2.0), (x + .35, 3.95, -1.9), (x + .8, 3.95, -1.8)]), .045, INK*2, "gloss", 10), ball((.17, .05, .09), A(2.4, 2., 1.3) if sky in ("night", "dusk") else WHITE, "glow" if sky in ("night", "dusk") else "matte", 8, 12).at((x + .85, 3.90, -1.8))]
    return o + place(tree(), (-2.7, 0, -1.75), None, 1.15) + place(tree(), (2.9, 0, -1.8), None, 1.) + place(thing("bench"), (2.1, 0, -1.15))


def city_sky(d):
    e = np.clip(d[:, 1], 0, 1)[:, None]
    return mix(A(.86, .90, .94), A(.30, .48, .74), smooth(e, 0, .6)).astype(f32)


def golden(L, faces):
    """the light of the realistic look: a nearly white key on the skin, the gold kept for the rim and the air.
    faces: middle and half size of the box around the heads, which get finer shadows"""
    out = dict(L)
    for k, share, gain in (("sun_c", .62, .98), ("sky", .45, 1.10), ("ground", .45, 1.10), ("fill_c", .4, 1.25), ("rim", .3, .6), ("back_c", .20, .60), ("fog", .45, .92)):
        if k in L:
            c = A(*L[k])
            out[k] = tuple(float(x) for x in mix(c, np.full(3, c.mean(), f32), share)*gain)
    if L.get("beam"):
        c = A(*L["beam"]["c"])
        out["beam"] = {**L["beam"], "c": tuple(mix(c, np.full(3, c.mean(), f32), .35)*.5)}
    x, y, z = L.get("sun", (-.60, .70, .60))
    out.update(sun=(x*.72, y*1.05, z*1.35), paint=.8, near=faces)
    return out


# the same columns as sets.SETS, which these join
MODERN = dict(office=(office, True, 2.9, .30, (0, 2.5, .2), {**SUNBEAM, "at": (-1.35, 1.62, -1.93), "half": (1.15, .62)}), classroom=(classroom, True, 1.6, .15, (0, 2.5, .2), {**SUNBEAM, "at": (-2.45, 1.62, -1.93), "half": (.55, .60)}),
              library=(library, True, 2.6, .15, (0, 2.4, .2), {**SUNBEAM, "at": (0, 1.62, -1.93), "half": (.5, .62)}), study=(study, True, 2.2, .20, (-.58, 1.15, -1.30), {**SUNBEAM, "at": (-.95, 1.65, -1.93), "half": (.5, .52)}),
              hall=(hall, True, 2.9, .15, (0, 2.9, .6), None), street=(street, False, 3.6, .25, None, None))
SETS.update(MODERN)
OBJECTS = {}                                             # id -> meshes, filled by stage.cast
THINGS = ("desk", "chair", "laptop", "monitor", "phone", "papers", "open_book", "certificate", "poster", "trophy", "backpack", "cup", "briefcase", "clock", "whiteboard", "bookshelf", "podium", "bench", "door")


def prop(kind, c="", text="", name=None):
    """any prop the storyboard can name, standing on y = 0"""
    return OBJECTS[name] if kind == "custom" else thing(kind, c, text) if kind in THINGS else sets.prop(kind, c, text)


def light(name, kind, t=0., faces=None):
    L = sets.light(name, kind, t)
    if name == "street" and kind == "day":
        L = {**L, "bg": city_sky}
    return golden(L, faces) if faces else L
