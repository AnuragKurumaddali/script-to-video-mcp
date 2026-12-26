"""People and animals as triangle meshes. person() and animal() turn a pose (plain keyword values) into meshes, using
inverse kinematics for limbs. Who they are comes from CAST, which cast_person() and cast_animal() fill from the storyboard.
Character space: +y up, +z forward, +x the character's own left. Head shapes are in units of the head radius."""
from functools import lru_cache
import numpy as np
from . import adults
from . import body as bodies
from . import face as fc
from . import human
from .engine import *

PI = np.pi
WHITE, BLACK = rgb("#f7f3ea"), rgb("#120d0c")
# R head radius, neck/shoulder/hip heights, shoulder half width, arm and leg bones, thickness
# face: eye centre, half width, half height, iris radius. lips: height and half width of the mouth
BODIES = {
 "child": dict(R=.170, neck=.655, sh=.605, hip=.36, w=.108, arm=(.135, .125), leg=(.15, .15), ra=.034, rl=.045, body=(.098, .080), hand=.060, foot=.066, brow=.045*1.05, kid=True, jaw=.60, inset=.012, face=(.400, -.10, .220, .215, .172), lips=(-.575, .200)),
 "small_child": dict(R=.160, neck=.555, sh=.512, hip=.31, w=.090, arm=(.112, .105), leg=(.125, .125), ra=.030, rl=.038, body=(.085, .072), hand=.053, foot=.058, brow=.036*1.05, kid=True, jaw=.60, inset=.012, face=(.405, -.10, .235, .235, .188), lips=(-.575, .200)),
 "woman": dict(R=.150, neck=1.135, sh=1.075, hip=.72, w=.142, arm=(.235, .215), leg=(.33, .33), ra=.034, rl=.058, body=(.122, .088), hand=.066, foot=.082, brow=.034*1.05, kid=False, jaw=.50, inset=.012, face=(.385, -.05, .205, .182, .150), lips=(-.62, .205)),
 "man": dict(R=.156, neck=1.235, sh=1.17, hip=.77, w=.182, arm=(.255, .235), leg=(.355, .355), ra=.043, rl=.068, body=(.152, .112), hand=.070, foot=.096, brow=.055*1.15, kid=False, jaw=.62, inset=.038, face=(.375, -.02, .182, .155, .130), lips=(-.655, .225)),
 "elder": dict(R=.150, neck=.985, sh=.93, hip=.60, w=.140, arm=(.205, .19), leg=(.27, .27), ra=.036, rl=.060, body=(.140, .115), hand=.058, foot=.080, brow=.040*1.05, kid=False, jaw=.56, inset=.012, face=(.375, -.04, .185, .155, .130), lips=(-.62, .225))}
BUILD = dict(slim=.90, average=1., plump=1.16)
LONG = ("sari", "wide_sari", "robe")                     # clothes that hide the legs
CAST = {}


# what the storybook look puts on instead of clothes only the realistic look has
PLAIN = dict(blazer="shirt", sweater="tshirt")
BODIES["teen"] = {**BODIES["woman"], "jaw": .9}


# bodies that have a head with real anatomy, and what makes their faces their own
YOUNG = {"teen": .35, "child": .85, "small_child": 1.}      # on the way from a grown-up to a child
_MALE = "macrodetails/universal-male-young-"               # the build of a grown man, with some muscle
ANATOMY = {"man": {_MALE + "averagemuscle-averageweight": 1.6, _MALE + "minmuscle-averageweight": -.6,
                   "nose/nose-scale-horiz-decr": 0.2, "head/head-rectangular": 0.3, "chin/chin-width-incr": 0.1, "chin/chin-bones-incr": 0.25, "chin/chin-height-incr": 0.1, "chin/chin-prominent-incr": 0.35, "eyebrows/eyebrows-trans-down": 0.45, "cheek/*-cheek-bones-incr": 0.35, "cheek/*-cheek-volume-decr": 0.35, "eyes/*-eye-scale-incr": 0.35, "mouth/mouth-scale-horiz-incr": 0.25, "nose/nose-hump-incr": 0.15},
           "woman": {"eyes/*-eye-scale-incr": .75, "head/head-oval": .5, "chin/chin-width-decr": .5, "nose/nose-scale-horiz-decr": .45, "nose/nose-volume-decr": .35, "mouth/mouth-lowerlip-height-incr": .35, "mouth/mouth-upperlip-height-incr": .35},
           "teen": {"eyes/*-eye-scale-incr": .7, "head/head-age-decr": .5, "nose/nose-volume-decr": .3, "cheek/*-cheek-volume-incr": .2},
           "child": {"eyes/*-eye-scale-incr": .9, "head/head-age-decr": .9, "head/head-round": .35, "nose/nose-volume-decr": .5, "nose/nose-scale-vert-decr": .4, "cheek/*-cheek-volume-incr": .5, "chin/chin-height-decr": .3,
                     "head/head-scale-horiz-incr": .5, "head/head-scale-vert-incr": .5, "head/head-scale-depth-incr": .5, "neck/neck-scale-horiz-decr": .5},
           "small_child": {"eyes/*-eye-scale-incr": 1.1, "head/head-age-decr": 1.2, "head/head-round": .5, "nose/nose-volume-decr": .7, "nose/nose-scale-vert-decr": .6, "cheek/*-cheek-volume-incr": .7, "chin/chin-height-decr": .5,
                           "head/head-scale-horiz-incr": 1., "head/head-scale-vert-incr": 1., "head/head-scale-depth-incr": 1., "neck/neck-scale-horiz-decr": .7},
           "elder": {"eyes/*-eye-scale-incr": .9, "nose/nose-scale-horiz-decr": .35, "nose/nose-volume-decr": .3, "cheek/*-cheek-volume-incr": .4, "head/head-oval": .4, "mouth/mouth-upperlip-height-incr": .3}}


def cast_person(name, body="child", height=1., build="average", skin="#dba27c", eyes="#c57f35", hair="short", hair_color="#33211b", outfit="tshirt", bottom="shorts", color="#dd9a2c", trim="#f3e4c6", bottom_color="#4a6a94",
                shoe_color="#b8342a", facial_hair="none", hat="none", hat_color="#c8372d", lashes=False, lip_color=None, accessories=(), shoe="auto", tie=False, look="storybook"):
    real = look == "realistic"; whole = real and body in ANATOMY
    outfit = outfit if real else PLAIN.get(outfit, outfit); b = dict((adults.BODIES if real else BODIES)[body]); k = height; g = BUILD[build]
    for q in ("neck", "sh", "hip", "w", "ra", "rl", "hand", "foot"): b[q] = b[q]*k
    b["R"] *= k**.5*((.78 if body == "small_child" else .92) if whole else 1); b["arm"], b["leg"] = [tuple(x*k for x in b[q]) for q in ("arm", "leg")]; b["body"] = tuple(x*k*g for x in b["body"]); b["w"] *= g**.6; b["ra"] *= g**.6; b["rl"] *= g**.7
    b.update(human=True, real=real, anatomy=whole, young=YOUNG.get(body, 0.), shape=ANATOMY.get(body, {}) if whole else {}, stubble=body == "man", tie=tie, body_type=body, skin=skin, eyes=eyes, hair=hair, hair_color=hair_color, grey=float(rgb(hair_color).mean()) > .30, outfit=outfit, bottom=bottom, color=color, trim=trim, bottom_color=bottom_color, shoe_color=shoe_color,
             shoe=("sneakers" if b["kid"] else "sandals" if whole and outfit in ("kurta", "dress", "robe", "sari", "wide_sari") else "plain") if shoe == "auto" else shoe, facial_hair=facial_hair, hat=hat, hat_color=hat_color, lashes=lashes, lip_color=lip_color, acc=frozenset(accessories)); CAST[name] = b
    if b["anatomy"]: b.update(bodies.measures(human.key(b), b["R"]))  # the clothes and poses follow the real body


# ears, snout length, tail length, belly colour share
SPECIES = dict(dog=("floppy", 1., 1.), cat=("pointed", .45, 1.35), fox=("pointed", 1.05, 1.25), rabbit=("long", .40, .25), bear=("round", .80, .2), lion=("round", .75, 1.3))


def cast_animal(name, species="dog", size=1., fur="#c98544", belly="#f7e4c4", ear_color=None, collar=None):
    ears, snout, tail = SPECIES[species]; CAST[name] = dict(human=False, real=False, species=species, size=size, fur=rgb(fur), belly=rgb(belly), ear=rgb(ear_color or {"dog": "#8a4f28", "cat": fur, "rabbit": fur, "bear": fur}.get(species, "#5a3420")), collar=collar, ears=ears, snout=snout, tail=tail, R=.128, face=(.37, .16, .175, .195, .160))


def head_field(who):
    if CAST[who]["real"]: return fc.head_field(CAST[who])
    big, jaw = not CAST[who]["kid"], CAST[who]["jaw"]; ex, ey, ew, eh, _ = CAST[who]["face"]
    def f(p):
        q = p.copy(); q[..., 0] = np.abs(q[..., 0])
        d = join_soft(.30, ell(q, (0, .13, -.07), (.92, .92, .94)), ell(q, (0, -.40 if big else -.34, .14), (jaw, .54 if big else .50, .68)), ell(q, (.42, -.32, .40), (.38, .33, .38) if not big else (.33, .32, .36)))
        d = join_soft(.22, d, ell(q, (0, -.78 if big else -.70, .46), (.19, .15, .17)))                                                # chin
        d = -join_soft(.16, -d, ell(q, (ex, ey + .02, 1.02), (ew*1.35, eh*1.35, .16)))                                               # eye sockets
        d = join_soft(.07, d, ell(q, (ex, ey, .60 if not big else .62), (ew*1.12, eh*1.18, .245 if not big else .235)))                                          # the eyes swell gently under the skin
        d = join_soft(.10, d, ell(q, (0, -.33, .91), (.080, .068, .10) if not big else (.092, .080, .14)), ell(q, (.062, -.35, .86), (.052, .042, .07)))
        if big: d = join_soft(.12, d, cap(q, (0, .10, .84), (0, -.20, .95), .05, .07))
        ear = np.maximum(ell(q, (.94, -.10, -.08), (.14, .23, .16)), -ell(q, (1.06, -.09, .02), (.08, .14, .10)))
        return join_soft(.06, d, ear)
    return f


BACK = ("bun", "high_bun", "ponytail", "pigtails")        # hair combed back from a centre parting
KNOT = dict(bun=-.02, high_bun=.30, ponytail=.42, pigtails=-.02)      # height of the knot
def hair_field(who):
    """the soft cap under the locks"""
    h = CAST[who]["hair"]
    def f(p):
        q = p.copy(); q[..., 0] = np.abs(q[..., 0]); x, y, z = q[..., 0], q[..., 1], q[..., 2]
        lo = {"short": -.42, "neat": -.45, "bun": -.62}.get(h, -.55)
        d = ell(q, (0, .15, -.12), (1.0, 1.0, 1.01)); cut = z*.75 - y*.64 - .06 + (.17 - .38*x if h in BACK else 0) + (.11 if CAST[who]["real"] else 0)
        side = np.maximum(cut, lo - y + .5*z); d = -join_soft(.06, -d, -side)
        if h in ("bun", "high_bun"): d = join_soft(.05, d, ell(p, (0, KNOT[h], -1.12), (.40, .40, .34)))
        return d
    return f


def locks(who):
    """hair as a few hundred fine combed strands. They take the skull's normals, so light runs across them in one glossy ring"""
    h = CAST[who]["hair"]; r = np.random.default_rng({"short": 4, "bob": 7, "long": 7}.get(h, 2)); base = rgb(CAST[who]["hair_color"]); warm = rgb("#fff6ea") if CAST[who]["grey"] else mix(base, rgb("#7a4a34"), .6) if base.max() > .12 else rgb("#7a4a34"); out = []; C = A(0, .13, -.10); N = 14
    def strand(P, w):
        P = np.array(P, f32); t = np.linspace(0, len(P)-1, N); P = np.stack([np.interp(t, np.arange(len(P)), P[:, i]) for i in range(3)], 1)
        for _ in range(3): P[1:-1] = (P[:-2] + 2*P[1:-1] + P[2:])/4
        u = np.linspace(0, 1, N); W = w*np.interp(u, [0, .15, .6, .9, 1], [.25, 1, 1, .55, .08]); T = norm(np.gradient(P, axis=0)); S = np.cross(T, norm(P - C)); c = mix(base*r.uniform(.72, 1.30), warm, r.uniform(0, .16))
        m = tube(P, np.stack([W, W*.45], 1), np.linspace(.85, 1.15, N)[:, None]*c, "hair", 6, side=S, caps=False); q = m.v - C; q[:, 1] = np.where(q[:, 1] < 0, q[:, 1]*.25, q[:, 1]); m.n = norm(m.n*.38 + norm(q)); out.append(m)
    def lay(pts, w, lift=1.03, tip=.0):                    # pts: directions on the skull
        P = np.array(pts, f32); t = np.linspace(0, len(P)-1, N); P = np.stack([np.interp(t, np.arange(len(P)), P[:, i]) for i in range(3)], 1); u = np.linspace(0, 1, N); strand(C + norm(P)*A(.95, .95, .97)*(lift + r.uniform(-.012, .012) + .05*np.sin(u*np.pi) + tip*u**4)[:, None], w)
    sph = lambda a, e: A(np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e))                                                             # azimuth from the front, elevation
    if h in ("short", "neat"):
        for ring, (n, w, li) in enumerate(((110, .062, 1.03), (95, .062, 1.065), (75, .058, 1.095))):
            for i in range(n):
                a = (i + r.uniform(-.4, .4))/n*2*np.pi - np.pi; fr = np.cos(a); k = abs(a)/np.pi; sw = (.50 if h == "short" else .75)*(fr > 0)*fr + .10
                if CAST[who]["real"]: end = np.interp(k, [0, .20, .30, .42, .55, 1], [.80, .74, .46, .10, -.22, -.52]) + ring*.05 + .03*np.sin(a*9 + ring) + r.uniform(-.04, .04); s_ = 1.38; lay([sph(a - sw*.2, s_), sph(a, mix(s_, end, .4)), sph(a + sw*.25, mix(s_, end, .75)), sph(a + sw*.45, end)], w*.62*r.uniform(.7, 1.15), 1.0 + (li - 1)*np.interp(k, [0, .3, .5, 1], [1.35, .9, .35, .5]), .02); continue
                end = np.interp(k, [0, .22, .36, .5, 1], [.38, .34, .05, -.40, -.60] if h == "short" else [.64, .58, .10, -.36, -.58]) + ring*.10 + .06*np.sin(a*9 + ring) + r.uniform(-.05, .05); s_ = 1.40; o = -.35 if h == "short" else -.55
                lay([sph(a - sw*.4 + o*.3*fr, s_), sph(a - sw*.1, mix(s_, end, .35)), sph(a + sw*.35, mix(s_, end, .7)), sph(a + sw*.75, end)], w*r.uniform(.7, 1.15), li, r.uniform(.0, .05) + .02*ring if h == "short" else .0)
    elif h in ("bob", "long"):                             # side-parted: a bob curls in at the jaw, long hair falls past the shoulders
        for lay_, n in ((0, 130), (1, 110)):
            for i in range(n):
                a = mix(.98, 2*np.pi - .98, (i + r.uniform(-.4, .4))/n); z = np.cos(a); l = 1.0 + .035*lay_ + r.uniform(-.012, .012); e = sph(a, .28); root = norm(A(-.20 + r.uniform(-.02, .02), 1, .10 + .55*z)); e1 = norm(mix(root, e, .38)); e2 = norm(mix(root, e, .74)); h_ = A(np.sin(a), 0, np.cos(a)*.98); y = -.76 + r.uniform(-.05, .05) + .05*lay_
                strand([C + root*l, C + e1*(l + .07), C + e2*(l + .07), C + e*(l + .06), h_*1.09*l + A(0, .02, -.08), h_*1.16*l + A(0, -.32, -.07), h_*1.17*l + A(0, y + .16, -.05), h_*(1.02 + r.uniform(-.04, .06))*l + A(0, y - .04, -.03)] + ([h_*A(.98, 0, .55) + A(0, y - .55, -.42), h_*A(.86, 0, .40) + A(0, y - 1.05 + r.uniform(-.12, .1), -.50)] if h == "long" else []), .060*r.uniform(.7, 1.15))
        for g, n, a0, a1 in ((1, 84, -.30, 1.14), (-1, 44, -.16, -1.12)):                                                                  # the fringe sweeps away from the parting
            for i in range(n):
                t = max(0, (i + r.uniform(-.4, .4))/n); a = mix(a0, a1, t); e = mix((.70 if g > 0 else .74) if CAST[who]["real"] else .36 if g > 0 else .44, -.16, t**(1.9 if CAST[who]["real"] else 1.3)) + r.uniform(-.025, .025); root = norm(A(-.20, 1, mix(.80, .30, t))); m_ = norm(mix(root, sph(a, e), .45) + A(-g*.10, .10, .10)); lay([root, m_, sph(a - g*.22, e + .26), sph(a, e)], .056*r.uniform(.7, 1.1), 1.05 + .035*(i % 2), .02)
        for i in range(9): a = r.uniform(1.2, 5.0); h_ = A(np.sin(a), 0, np.cos(a)); strand([C + sph(a, .9)*1.08, C + sph(a, .3)*1.17, h_*1.26 + A(0, -.3, 0), h_*1.24 + A(0, -.72, 0), h_*1.12 + A(0, -.92, 0)], .010)      # flyaways
    else:
        bun = A(0, KNOT[h], -1.12); be = {"bun": -.14, "pigtails": -.14}.get(h, .17)
        for g in (1, -1):                                  # drawn back from a centre parting
            for i in range(76):
                k = i/75; a0 = g*r.uniform(.02, .07); lay([sph(a0, mix(.66, 1.50, min(k*2.2, 1))) if k < .45 else sph(np.pi - g*.04, mix(1.5, .9, (k-.45)/.55)), sph(g*mix(1.0, 2.4, k), mix(.40, .80, k)), sph(g*mix(1.75, 2.6, k), mix(.02, .5, k)), sph(g*2.6, mix(-.2, .2, k)), sph(g*3.0, be)], .062*r.uniform(.75, 1.1), 1.03 + .014*(i % 3))
            for i in range(24): q = i/5; lay([sph(g*(1.25 + q*.25), -.05 - q*.06), sph(g*(1.7 + q*.2), -.2 - q*.06), sph(g*2.4, -.25), sph(g*2.95, be)], .055, 1.025)
        if h in ("ponytail", "pigtails"):                  # a tail tied high at the back, or one behind each ear
            for x, y, z, s_ in (((0, .30, -1.02, 0),) if h == "ponytail" else ((.86, -.30, -.42, 1), (-.86, -.30, -.42, -1))):
                for i in range(60):
                    a = i*2.4; q = .20*np.sqrt((i + .5)/60); o = A(np.cos(a)*q, np.sin(a)*q*.7, np.sin(a)*q); L = r.uniform(.86, 1.08); k = A(x, y, z)
                    strand([k + o*.45, k + A(s_*.26, .10 - .12*abs(s_), -.24*(1 - abs(s_))) + o*1.1, k + A(s_*.34, -.42*L, -.40*(1 - abs(s_)) - .04) + o*1.5, k + A(s_*.30, -.95*L, -.34*(1 - abs(s_)) - .06) + o*1.2, k + A(s_*.24, -1.32*L, -.20*(1 - abs(s_)) - .02) + o*.3], .060)
        for i in range(44 if h in ("bun", "high_bun") else 0):      # the bun is a coil
            a = i*2*np.pi/44; q = np.linspace(0, 1, 9)[:, None]; b = a + q*2.4; rr = .38*(1 - .55*q); strand(bun + np.concatenate([np.cos(b)*rr, np.sin(b)*rr, -.12 - .22*np.sin(q*np.pi/2)], 1), .045)
    return join(out)


def stroke(x, y, q, aa):
    """distance from each point to a polyline q -> (distance, position along it 0..1)"""
    best = np.full(len(x), 9., f32); at = np.zeros(len(x), f32); n = len(q) - 1
    for i in range(n):
        (ax, ay), (bx, by) = q[i], q[i+1]; dx, dy = bx - ax, by - ay; t = np.clip(((x - ax)*dx + (y - ay)*dy)/(dx*dx + dy*dy + 1e-9), 0, 1); d = np.hypot(x - ax - t*dx, y - ay - t*dy); w = d < best; best = np.where(w, d, best); at = np.where(w, (i + t)/n, at)
    return best, at


def painted(who, look, blink, cheer, angry, brow, mouth, smile, wet=1.):
    """the face as a brush would lay it: a function that colours points on the head mesh"""
    if CAST[who]["real"]: return fc.painted(CAST[who], brow, angry, mouth, smile)
    K = CAST[who]; ex, ey, w, h, ri = K["face"]; dog = not K["human"]; sk = K["fur"] if dog else rgb(K["skin"]); kid, fem, grey = (False, False, False) if dog else (K["kid"], K["lashes"], K["grey"]); R = K["R"]; eye = rgb("#c57f35" if dog else K["eyes"]); deep = rgb("#3b1a0c") if eye[0] >= eye[2] else eye*.16
    ink = rgb("#4a2f24") if grey else rgb("#2a140d"); warm = mix(sk, rgb("#e0564c"), .66); blink = float(np.clip(blink, 0, 1)); cheer = float(np.clip(cheer, 0, 1)); o, wide = mouth; o = float(np.clip(o, 0, 1)); smile = float(np.clip(smile, -1, 1))
    def f(p, c, n, fp):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]; aa = np.maximum(fp/R*1.1, .010); on = z > .05; c = c.copy(); n = n.copy()
        def lay(col, m): m = np.clip(m, 0, 1)*on; c[:] = c + (np.asarray(col, f32) - c)*m[:, None]
        ed = lambda d, s=1.: np.clip(.5 - d/(aa*s), 0, 1)     # soft-edged shape from a signed distance
        if not dog:
            lay(warm, .95*np.exp(-(((np.abs(x) - .56)/.21)**2 + ((y + .43)/.145)**2)) if kid else (.72 if fem else .45)*np.exp(-(((np.abs(x) - .50)/.20)**2 + ((y + .40)/.14)**2)))
            lay(warm, .42*np.exp(-((x/.16)**2 + ((y + .34)/.10)**2))*(z > .6)); lay(sk*A(.62, .45, .40), .42*np.exp(-((x/.12)**2 + ((y + .425)/.026)**2))*(z > .6))
            lay(sk*1.25 + .04, .30*np.exp(-(((x + .02)/.035)**2 + ((y + .295)/.032)**2))*(z > .8)); lay(sk*A(.72, .52, .46), .30*smooth(y, .22, .62))      # shade under the hair
        for s in (1, -1):
            u = (x*s - ex)/w; v = y - ey; near = (np.abs(u) < 2.3) & (np.abs(v) < h*2.6) & on
            if not near.any(): continue
            a = np.clip(1 - np.abs(np.clip(u, -1, 1))**2.3, 0, 1); T0 = h*(.84*a**.58 + (.05 if not dog else 0)*u + .30*angry*u - .10*max(-smile, 0)); B0 = -h*(.90 - .42*cheer)*a**.66; cl = h*(mix(-.46, .30, cheer)*a**.8 - .20)
            T = mix(T0, cl, blink); B = mix(B0, cl, blink**1.6); ins = ed(np.maximum(v - T, B - v)*.85)*ed((np.abs(u) - 1)*w)*near
            lay(sk*A(.78, .60, .55), .30*np.exp(-(np.maximum(np.hypot(u*w, v*.95)/max(w, h) - .85, 0)/.32)**2)*near)        # soft socket
            if blink > .05: lay(sk*A(.90, .72, .66), ed(np.maximum(v - T0, T - v))*(np.abs(u) < 1)*.8)                        # eyelid
            white = mix(rgb("#fff4e2"), rgb("#c99a86"), (.75*smooth(v - T, -h*.62, .02) + .22*smooth(np.abs(u), .5, 1.))[:, None]*1.) if not dog else np.broadcast_to(rgb("#5a2c14"), c.shape); c[:] = c + (white - c)*ins[:, None]
            X, Y = s*ex + look[0]*w*1.15 - s*w*.07, ey + look[1]*h*.95 + .012; dx, dy = x - X, y - Y; d = np.hypot(dx, dy); q = d/ri
            iris = mix(deep, eye, smooth(-dy/ri + .12*np.cos(np.arctan2(dy, dx)*9)*smooth(q, .4, .9), -.25, .95)[:, None]); iris = iris*(1 - .72*smooth(q, .74, 1.0))[:, None]; iris = mix(iris, rgb("#140806"), smooth(q, .66, .56)[:, None]); iris = iris*(1 - .45*smooth(v - T, -h*.45, 0))[:, None]
            c[:] = c + (iris - c)*(ed(d - ri)*ins)[:, None]
            for hx, hy, hr, hv in ((.30, .40, .20, 1.7), (-.34, -.42, .10, .8), (-.02, -.70, .30, .22)): c[:] = c + (A(1., .96, .88)*hv - c)*(ed(np.hypot(dx/ri - hx, (dy/ri - hy)*1.12)*ri - hr*ri)*ins*(.92 if hv > .5 else .22))[:, None]
            uu = np.clip(u, -1.12, 1.12); thick = (.034 if not dog else .026)*(.35 + .65*np.clip(1 - np.abs(u)**3, 0, 1) + .35*np.clip(u, 0, 1))*(1.15 if fem else 1.); lay(ink, ed(np.abs(v - T - thick*.35)*.80 - thick)*ed((np.abs(u) - 1.06)*w)*near)
            lay(ink, .40*ed(np.abs(v - B)*.8 - .007)*(np.abs(u) < .93)*near*(1 - blink)); lay(sk*A(.62, .30, .27), .70*(1 - blink)*ed(np.abs(v - T0 - .055 - .02*(1 - u*u))*.8 - .008)*smooth(1.05 - np.abs(u), 0, .4)*near)
            if fem or kid:                                 # lashes sweep out from the corner
                for k in (range(9) if fem else range(4)):
                    u0 = .98 - .15*k; t0 = float(np.interp(u0, np.linspace(-1, 1, 81), np.interp(np.linspace(-1, 1, 81), np.sort(np.linspace(-1, 1, 81)), mix(h*(.84*(1 - np.abs(np.linspace(-1, 1, 81))**2.3)**.58 + .05*np.linspace(-1, 1, 81) + .30*angry*np.linspace(-1, 1, 81)), h*(mix(-.46, .30, cheer)*(1 - np.abs(np.linspace(-1, 1, 81))**2.3)**.8 - .20), blink)))); L = (.135 - .007*k) if fem else .045 - .004*k; sl_ = .62 - .13*k; dr = mix(.75, -.35, blink*(1 - cheer))
                    d_, t_ = stroke(x*s, v, [(ex + u0*w, t0), (ex + u0*w + L*.55*sl_, t0 + L*.45*dr), (ex + u0*w + L*sl_, t0 + L*1.05*dr)], aa); lay(ink, ed(d_ - .015*(1 - t_))*near)
        # brows: one loaded stroke each
        if not dog:
            q = np.linspace(-1, 1, 9); th = K["brow"]; bc = rgb(K["hair_color"]); bc = bc*A(.602, .555, .553) if grey else bc*.85; by = ey + h + (.17 if kid else .165)
            for s in (1, -1): d_, t_ = stroke(x*s, y, [(ex + .02 + k*.215, by + .055*(1 - k*k) + brow*.10 + angry*.12*k - .02*k) for k in q], aa); lay(bc, .92*ed(d_ - th*(1.0 - .62*np.abs(t_*2 - 1.0 + .35)**1.8), 2.2))
        if not dog:                                         # mouth
            my, mw = K["lips"]; hw = mw*(1 + .18*wide*(.4 + .6*o) + .26*max(smile, 0) - .12*o); s = np.clip(x/hw, -1, 1); arc = 1 - s*s; base = my + smile*.16*(s*s - .35); H = o*.30*(1 - .10*wide); rn = np.sqrt(np.maximum(arc, 0)); tp = base + H*.26*rn; bt = base - H*.74*rn; near = (z > .2) & (np.abs(x) < hw + .2); lc = rgb(K["lip_color"]) if K["lip_color"] else mix(sk, rgb("#8f3a2a"), .62); ink2 = mix(lc, rgb("#4a1a12"), .62)
            lay(lc, .62*ed(np.maximum(y - tp - .020*arc, bt - .052*arc - y))*ed((np.abs(x) - hw*.97))*near)
            if o > .03:
                m = ed(np.maximum(y - tp, bt - y)*.9)*ed(np.abs(x) - hw)*near; lay(rgb("#5a1a18"), m); lay(rgb("#dd6a62"), m*smooth(1.1 - np.hypot(x/(hw*.62), (y - my + H*.66)/(H*.42 + .001)), 0, .25)); lay(rgb("#fff3e2"), m*ed(tp - min(.075, H*.38) - y)*ed(np.abs(x) - hw*.80)*min(1, o*6))
            lay(ink2, .9*ed(np.abs(y - tp)*.9 - .013*(.35 + .65*arc))*ed(np.abs(x) - hw*1.0)*near); 
            for s_ in (1, -1): lay(ink2, .55*np.exp(-(((x - s_*hw*1.03)/.030)**2 + ((y - my - smile*.16*.65 - .008)/.026)**2))*near)
            lay(sk*A(.70, .50, .45), .28*np.exp(-((x/.13)**2 + ((y - my + .115 + H*.74)/.028)**2))*near)
            if "bindi" in K["acc"]: lay(rgb("#c01a22"), ed(np.hypot(x, y - .40) - .052)*on)
        return c, n
    return f


@lru_cache(None)
def models(who):
    """everything about a character that never changes shape"""
    m = {}; f = head_field(who); sk = rgb(CAST[who]["skin"])
    real = CAST[who].get("anatomy") and human.rest(human.key(CAST[who]))
    m["head"] = None if real else sdf_mesh(f, (-1.3, -1.15, -1.25), (1.3, 1.25, 1.35), fc.STEP if CAST[who]["real"] else .05, sk, "face")
    # depth of the face at (x, y), used to lay lips, brows and glasses on the skin
    g = np.linspace(-1.15, 1.15, 70, dtype=f32); zz = np.linspace(1.3, 0, 90, dtype=f32); X, Y, Z = np.meshgrid(g, g, zz, indexing="ij")
    D = f(np.stack([X, Y, Z], -1)); i = np.argmax(D < 0, -1); i = np.where((D < 0).any(-1), i, 89); m["face"] = zz[i] + (D[np.arange(70)[:, None], np.arange(70)[None], i])*1.0*(D < 0).any(-1) - 0
    if real: m["face"] = real["face"]; m["real"] = real
    hc = rgb(CAST[who]["hair_color"])
    m["top"] = [] if CAST[who]["hair"] == "bald" else [sdf_mesh(hair_field(who), (-1.3, -1.0, -1.7), (1.3, 1.6, 1.25), .06, hc*.6, "hair"), locks(who)]
    if CAST[who]["real"] and m["top"]:
        h = CAST[who]["hair"]; m["top"] = [fc.locks(CAST[who], KNOT.get(h, .1 if h == "ponytail" else -.2) if h in BACK else None)]
        if h in ("bun", "high_bun"): m["top"] += [q for q in place([ball((.36, .36, .30), hc, "hair", 16, 24)], (0, KNOT[h], -1.10 if not real else float(real["p"][np.abs(real["p"][:, 1] - KNOT[h]) < .1, 2].min()) - .16))]
    if CAST[who]["facial_hair"] == "beard" and not CAST[who]["real"]:                # hugs the jaw and leaves the mouth free
        my, mw = CAST[who]["lips"]; b = lambda p: np.maximum(np.maximum(f(p/A(1., 1.10, 1.06)) - .045, p[..., 1] + .34 - .22*smooth(np.abs(p[..., 0]), .45, .85)), np.maximum(-ell(p, (0, my + .01, .95), (mw*1.28, .125, .5)), -.12 - p[..., 2]))
        m["beard"] = sdf_mesh(b, (-1.2, -1.45, -.35), (1.2, .1, 1.35), .05, hc*.9, "hair")
    for nm in ("open", "grip", "thumb"): m[nm] = [fc.hand(nm, s, sk, CAST[who]["fem"]) if CAST[who]["real"] else hand(nm, s, sk) for s in (1, -1)]
    return m


def face_z(m, x, y):
    g = (np.stack([np.asarray(x, f32), np.asarray(y, f32)]) + 1.15)/2.3*69; g = np.clip(g, 0, 67.99); i = g.astype(int); w = g - i; T = m["face"]
    return (T[i[0], i[1]]*(1-w[0]) + T[i[0]+1, i[1]]*w[0])*(1-w[1]) + (T[i[0], i[1]+1]*(1-w[0]) + T[i[0]+1, i[1]+1]*w[0])*w[1]


def hand(kind, side, c):
    """fingers along +y, palm towards +z. side = 1 for the left hand"""
    def f(p):
        q = p.copy(); q[..., 0] *= side; d = ell(q, (0, .45, 0), (.44, .52, .22)); d = join_soft(.15, d, cap(q, (0, -.15, 0), (0, .2, 0), .36, .30))
        for i, x in enumerate((-.32, -.11, .11, .31)):
            l = (.52, .60, .56, .42)[i]; b = (x, .82, 0)
            if kind == "open": d = join_soft(.07, d, cap(q, b, (x*1.25, .82 + l*.9, .08), .115, .095))
            else: e = (x, 1.02, .22 if kind == "grip" else .16); d = join_soft(.05, d, cap(q, b, e, .12), cap(q, e, (x, .78 if kind == "grip" else .55, .46 if kind == "grip" else .36), .12, .105))
        t = {"open": ((-.36, .30, .02), (-.72, .72, .16)), "grip": ((-.34, .35, .05), (-.42, .75, .46)), "thumb": ((-.30, .55, .05), (-1.05, .62, .10))}[kind]
        return join_soft(.09, d, cap(q, *t, .145, .125))
    return sdf_mesh(f, (-1.3, -.55, -.5), (1.3, 1.65, .75), .075, c, "skin")


def bone2(a, t, l1, l2, pole):
    """two-bone inverse kinematics: elbow or knee position, and the reachable end"""
    d = t - a; L = float(np.sqrt((d*d).sum())); u = d/max(L, 1e-6); L = min(max(L, abs(l1-l2) + 1e-3), (l1+l2)*.999)
    k = (l1*l1 - l2*l2 + L*L)/(2*L); h = np.sqrt(max(l1*l1 - k*k, 0)); q = pole - (pole@u)*u; q = q/max(np.sqrt(q@q), 1e-6)
    return a + u*k + q*h, a + u*L


def limb(a, b, c, soft=.32, n=12):
    """smooth path a-b-c with a rounded joint at b"""
    t = np.linspace(0, 1, n)[:, None]; p, q = b + (a-b)*soft, b + (c-b)*soft; s = np.concatenate([mix(a, p, np.linspace(0, .9, 4)[:, None]), (1-t)**2*p + 2*t*(1-t)*b + t*t*q, mix(q, c, np.linspace(.1, 1, 4)[:, None])])
    return s.astype(f32)


def wear(style, trim, top=0.):
    """draws the tailoring on a garment: zip, pockets, V-neck, ribbing, borders. p: x sideways, y up from the hem, -z to the front"""
    def f(p, C, n, fp):
        x, y, z = p[:, 0], p[:, 1], -p[:, 2]; e = np.maximum(fp, .0009); on = lambda d: np.clip(.5 - d/e, 0, 1)[:, None]; front = (z > 0)[:, None]; C, n = pattern("cloth", p, C, n) if style not in ("sari", "pallu") else (C, n); T = np.asarray(trim, f32)
        rib = lambda m, k=34: (C*(1 - m*(.16 - .16*np.cos(np.arctan2(x, z)*k))[:, None]), n + m*(.35*np.sin(np.arctan2(x, z)*k))[:, None]*np.stack([z, 0*z, -x], 1)/np.maximum(np.hypot(x, z), .01)[:, None])
        if style == "hoodie":
            h = on(y - .026); C, n = rib(h); C = C*(1 - .35*on(np.abs(y - .027) - .0011)); C = C*(1 - .16*front*on(np.abs(x) - .0115)); C = C*(1 - .30*front*on(np.abs(np.abs(x) - .0115) - .0007))
            C = mix(C, rgb("#c9c2b4")*(.80 + .25*np.sin(y*1100))[:, None], front*on(np.abs(x) - .0036)); q = np.abs(x); k = np.clip(((q - .036)*.020 + (y - .040)*.052)/(.020**2 + .052**2), 0, 1); d = np.hypot(q - .036 - k*.020, y - .040 - k*.052); C = C*(1 - .42*front*on(d - .0013)); C = C*(1 - .10*front*on(np.abs(d - .005) - .0007))
        elif style == "vest":
            y0 = top*.60; v = np.where(y > y0, (np.abs(x) - (y - y0)*.42)*.92, 9); v = np.where(front[:, 0], v, 9); C = C*(1 + .10*np.cos(np.arctan2(x, z)*76)*np.cos(y*420))[:, None]; h = np.maximum(on(y - .030), on(np.abs(v - .006) - .006)); C, n = rib(h, 60); C = mix(C, T*(1 + .08*np.sin(x*900))[:, None], on(v)); C = C*(1 - .30*on(np.abs(v) - .0010)); C = C*(1 - .22*on(v)*on(np.abs(np.abs(x) - .009) - .0006))
            for q in (.70, .80, .90): C = mix(C, rgb("#fff6e4"), front*on(v)*on(np.hypot(x, y - top*q) - .0042))
        elif style in ("sari", "skirt"):
            if style == "sari": C, n = pattern("print", p, C, n)
            for lo, hi in (((.0, .030), (.036, .040)) if style == "sari" else ((.014, .021), (.026, .029))): C = mix(C, T, on(np.maximum(lo - y, y - hi)))
            if style == "sari": C = C*(1 - .30*on(np.abs(np.mod(y, .010) - .005) - .0012)*on(y - .029))
        elif style == "pallu":                             # soft lengthwise pleats, a woven border along both edges
            u = np.sqrt(np.clip(1 - (z/.0141)**2, 0, 1)); w = np.abs(x)/np.maximum(u, .05); a = np.abs(x); s = np.sin(x*230); C, n = pattern("print", p, C, n) if top else (C, n); C = C*(1 - .13 + .13*s)[:, None]; n = n + (.30*np.cos(x*230))[:, None]*A(-.82, .57, 0); C = mix(C, T, on(w - .011 - a)); C = C*(1 - .3*on(np.abs(w - .014 - a) - .0012))
        return C, n
    return f


def pleat(m, seg, k, amp, front=0.):
    """press sharp pleats into a skirt, deeper towards the hem. front > 0: only in that half-angle at the front"""
    q = m.p; a = np.arctan2(q[:, 0], -q[:, 2]); w = 1 - q[:, 1]/q[:, 1].max(); h = 1 - np.abs(np.mod(a*k/(2*np.pi), 1)*2 - 1)**1.6; s = (h - .5)*amp*(.25 + .75*w)*(smooth(front - np.abs(a), 0, .25) + .15 if front else 1)
    g = grid((m.v + m.n*s[:, None]).reshape(-1, seg, 3), m.c.reshape(-1, seg, 3)[:, 0], "wear", wrap=True, p=m.p.reshape(-1, seg, 3)); g.c = m.c*(.80 + .28*h*1.0)[:, None]; return g


def person(who, pos=(0, 0, 0), yaw=0., hip=0., lean=0., side=0., twist=0., hl=None, hr=None, fl=None, fr=None, world=True, head=(0, 0, 0), look=(0, 0), at=None, mouth=(0, 0), smile=.5,
           blink=0., cheer=0., brow=0., angry=0., hat=True, grip=("open", "open"), palm=(None, None), thumb=(None, None), hdir=(None, None), frame=None, squash=1., shoes=(1, 1), foot=(0, 0), elbow=(None, None), wet=0., sway=0., breath=0., nose=0.):
    """hl/hr: hand targets, fl/fr: ankle targets (character space). at: world point the head and eyes turn to.
    frame: (rotation, hip position) replaces standing, e.g. for lying down. head: (yaw, pitch, roll)"""
    d, m, sk = CAST[who], models(who), rgb(CAST[who]["skin"]); R, bd = d["R"], d["body"]; out = []
    Rw = rot("y", yaw) if frame is None else frame[0]; Hy = d["hip"] + hip; ah = d["foot"]*.62
    # --- spine: a chain that bends forward by lean and sideways by side
    H = A(0, Hy, 0); n = 9; s = np.linspace(0, 1, n); Lsp = d["neck"] - d["hip"]; seg = Lsp/(n-1); pts = [H]
    for q in s[1:]: a = lean*(.35 + .75*q); b = side*q; pts.append(pts[-1] + A(np.sin(b), np.cos(b)*np.cos(a), np.cos(b)*np.sin(a))*seg)
    pts = np.array(pts, f32); Rc = rot("z", -side)@rot("x", lean*1.05)@rot("y", twist); neck = pts[-1]; chest = pts[0] + (pts[-1] - pts[0])*((d["sh"] - d["hip"])/Lsp); whole = bodies.Pose(d, pts, lean, side, twist) if d.get("anatomy") else None
    # --- legs
    knees = []; legs = []
    for i, (sg, ft) in enumerate(((1, fl), (-1, fr))):
        a = H + rot("y", twist*-.4)@A(sg*bd[0]*.50, -.02, 0) if whole is None else whole.hip(sg); t = A(sg*bd[0]*.62, ah, 0) if ft is None else A(*ft); k, e = bone2(a, t, *d["leg"], A(sg*.12, 0, 1.)); knees.append(k); legs.append((a, k, e))
    # --- clothes: shape follows spine, hem follows the thighs
    th = norm(A(*((knees[0] + knees[1])/2 - H))); hemd = norm(th*.85 + A(0, -1, 0)*.35); W, Dp = bd; br = 1 + .02*breath
    def torso(prof, colr, mat="cloth", hem=(), seg=36, style=None, trim=(0, 0, 0), pl=None):
        P = [H + hemd*h for h, *_ in hem[::-1]] ; r = [(a*W, b*Dp) for _, a, b, _ in hem[::-1]]; c = [k for *_, k in hem[::-1]]
        for t, a, b, k in prof: j = t*(n-1); i = min(int(j), n-2); P.append(pts[i]*(1-(j-i)) + pts[i+1]*(j-i)); r.append((a*W*(1 + .02*breath), b*Dp*br)); c.append(k)
        g = tube(np.array(P), np.array(r), np.array(c), mat, seg, side=Rc@A(1, 0, 0), caps=.012)
        if pl: g = pleat(g, seg, *pl)
        if style: g.mat = "wear"; g.tex = wear(style, trim, float(g.p[:, 1].max()))
        return g
    def hood(c, lining):                                   # a soft hood lying on the shoulders, with two cords
        q = np.linspace(-2.55, 2.55, 26); mid = neck - (pts[-1] - pts[-2])*.55; F = lambda x, y, z: mid + Rc@A(x, y, z); P = np.array([F(np.sin(b)*W*.74, .012 - .046*smooth(abs(b), 1.2, 2.55), -np.cos(b)*Dp*.86 + .004) for b in q]); w = np.interp(np.abs(q), [0, 1.3, 2.55], [.030, .024, .013])
        out.append(tube(P, np.stack([w, w*.72], 1), c, "cloth", 18, side=(0, 1, 0))); out.append(tube(P + A(0, .010, 0) - (P - mid)*.10, w*.55, lining, "cloth", 10)); out.append(ball((W*.62, .052, .034), c, "cloth", 12, 20).at(F(0, -.026, -Dp*1.02), Rc))
        for g_ in (1, -1): out.append(tube(np.array([F(g_*W*.34, -.030, Dp*.92), F(g_*W*.36, -.060, Dp*1.12), F(g_*W*.33, -.105, Dp*1.17)]), .0042, lining, "matte", 8)); out.append(ball(.0068, rgb("#c9c2b4"), "gloss", 6, 8).at(F(g_*W*.33, -.108, Dp*1.17)))
    def drape(a, b):                                       # the free end of a sari, over the left shoulder
        q = lambda x, y, z: pts[0] + (pts[-1] - pts[0])*y + Rc@A(x*W, 0, z*Dp); lie = frame is not None or hip < -.05
        pal = np.array([q(-.80, .06, .95), q(-.38, .26, 1.24), q(.08, .50, 1.30), q(.50, .74, 1.16), q(.76, .92, .58), q(.80, .955, 0), q(.66, .82, -.86)] + ([q(.60, .7, -.95)] if lie else [q(.45, .4, -1.22), q(.40, -.1, -1.45), q(.38, -.4, -1.55)])); w = np.array([.05, .065, .072, .068, .060, .058, .07, .09, .10, .10])[:len(pal)] if len(pal) == 10 else np.array([.05, .065, .072, .068, .060, .058, .066, .05]); pal = np.concatenate([[q(-1.12, -.02, -.25), q(-1.08, .0, .45)], pal]); w = np.concatenate([[.03, .042], w]); k = len(pal)
        t = np.linspace(0, k-1, 34); pal = np.stack([np.interp(t, np.arange(k), pal[:, i]) for i in range(3)], 1); pal = (np.roll(pal, 1, 0)+pal*2+np.roll(pal, -1, 0))[1:-1]/4; w = np.interp(t, np.arange(k), w)[1:-1]
        g = tube(pal, np.stack([w*1.08, w*0+.014], 1), a, "wear", 40, side=(-.82, .57, 0)); g.tex = wear("pallu", b, 1.); out.append(g)
    shell = lambda c: out.append(torso([(0, 1.02, 1.08, c), (.10, 1.0, 1.06, c)], c, hem=[(.055, .96, 1.0, c)]))      # seat of the shorts or trousers
    fit = np.array([1.12, 1.16, 1.18]); gold = rgb("#dba640"); band = None
    wearing, a, lin, pant = d["outfit"], rgb(d["color"]), rgb(d["trim"]), rgb(d["bottom_color"]); legs_on = d["bottom"]; skirt = legs_on == "skirt"
    lap = th[1] > -.75; q_ = d["leg"][0]                    # sitting: the skirt lies over the thighs down to the knees
    if lap and (skirt or wearing == "dress"): hemd = norm(th + A(0, .06, 0))
    bell = lambda c, k=1.: [(.0, 1.20, 1.24, c), (q_*.35, 1.40, 1.16, c), (q_*.75, 1.46, 1.04, c), (q_*1.08, 1.50, .92, c), (q_*1.02, 1.40, .78, c*.22)] if lap else [(.0, 1.26, 1.28, c), (.04*k, 1.55, 1.55, c), (.085*k, 1.88, 1.84, c), (.120*k, 2.10, 2.04, c)]
    if d["real"]:
        if wearing in ("sari", "wide_sari") and whole is None: drape(a, lin); out.append(torso([(.13, 1.16, 1.13, a*.92), (.20, 1.10, 1.08, a*.92)], a, "wear")); out[-1].tex = adults.tailor("band", d, 0, 1)
        sl, slc, cuff = adults.TOPS[wearing][0], a, a; collar = {"shirt": a, "vest": a, "blazer": lin, "kurta": a}.get(wearing)
        if collar is not None and whole is None:           # a folded collar
            for g_ in (1, -1): q = np.linspace(0, 1, 9)[:, None]; mid = neck - (pts[-1] - pts[-2])*.18; b_ = 2.95*q; w_ = R*d["nk"]; P = mid + (Rc@np.concatenate([g_*np.sin(b_)*w_*1.22, .012 - .030*q**2, -np.cos(b_)*w_*(1.16 + .22*q) + .004], 1).T).T; out.append(tube(P, np.stack([.013 + .012*q[:, 0]**2, .0030 + 0*q[:, 0]], 1), mix(collar, rgb("#ffffff"), .10), "matte", 12, side=norm(A(g_*.30, .85, .42))))
        if wearing == "hoodie": hood(a, lin)
    elif wearing in ("hoodie", "tshirt", "shirt", "vest", "kurta"):
        if skirt: out.append(torso([(.04, 1.10, 1.14, pant), (.14, 1.02, 1.08, pant)], pant, hem=bell(pant, d["hip"]/.31), seg=120, style="skirt", trim=lin if wearing != "hoodie" else a, pl=(20, .012)))
        else: shell(pant)
    if d["real"]: pass
    elif wearing == "hoodie":                                # zip hoodie with a soft hood
        if skirt: out.append(torso([(.08, 1.26, 1.32, a), (.30, 1.18, 1.26, a), (.56, 1.10, 1.18, a), (.76, 1.04, 1.06, a), (.89, .80, .86, a), (1.0, .56, .66, a)], a, hem=[(-.012, 1.27, 1.33, a), (.006, 1.24, 1.30, a), (.020, 1.24, 1.30, a)], seg=48, style="hoodie")); 
        else: out.append(torso([(.05, 1.24, 1.32, a), (.30, 1.18, 1.28, a), (.56, 1.12, 1.20, a), (.74, 1.06, 1.08, a), (.88, .82, .86, a), (1.0, .52, .62, a)], a, hem=[(.012, 1.24, 1.32, a), (.030, 1.15, 1.22, a), (.050, 1.13, 1.20, a)], seg=48, style="hoodie")); 
        hood(a, lin); sl, slc, cuff = .80, a, a; fit = np.array([1.22, 1.38, 1.62]); band = "rib"
    elif wearing == "tshirt":
        out.append(torso([(.05, 1.16, 1.24, a), (.30, 1.12, 1.22, a), (.56, 1.08, 1.16, a), (.76, 1.03, 1.02, a), (.88, .80, .82, a), (.96, .50, .60, a), (1.0, .42, .52, lin)], a, hem=[(.012, 1.17, 1.25, a), (.050, 1.18, 1.26, lin)])); sl, slc, cuff = .40, a, lin; fit = np.array([1.20, 1.36, 1.55])
    elif wearing == "kurta":                               # a long tunic with a border
        L = d["hip"]*.52; out.append(torso([(.05, 1.14, 1.24, a), (.30, 1.08, 1.18, a), (.56, 1.07, 1.13, a), (.76, 1.03, 1.0, a), (.88, .80, .80, a), (.96, .50, .60, a), (1.0, .42, .54, lin)], a, hem=[(.02, 1.17, 1.28, a), (L*.5, 1.30, 1.42, a), (L, 1.44, 1.56, a)], seg=64, style="sari", trim=lin)); sl, slc, cuff = .84, a, lin; fit = np.array([1.16, 1.28, 1.44]); band = "cloth"
    elif wearing == "dress":                               # fitted top, pleated skirt
        L = d["hip"]/.31; out.append(torso([(.16, 1.04, 1.10, a), (.24, 1.0, 1.06, a)], a, hem=bell(a, L), seg=120, style="skirt", trim=lin, pl=(20, .012))); out.append(torso([(.20, 1.03, 1.09, lin), (.27, 1.02, 1.08, lin), (.30, 1.02, 1.09, a), (.56, 1.06, 1.14, a), (.76, 1.02, 1.0, a), (.88, .78, .80, a), (.96, .48, .58, a), (1.0, .40, .52, lin)], a)); sl, slc, cuff = .34, a, lin; fit = np.array([1.24, 1.50, 1.50])
    elif wearing == "sari":                                # pleated at the front, with a fitted blouse
        b = g = None; b, g = gold, lin; pant = a; out.append(torso([(.10, 1.0, 1.06, a), (.30, .86, .97, a)], a, "print", [(.02, 1.10, 1.14, a)])); out.append(torso([(.26, .83, .94, sk), (.46, .84, .95, sk)], sk, "skin")); out.append(torso([(.421, .89, 1.01, g), (.50, .93, 1.05, g), (.66, .98, 1.14, g), (.80, .97, .98, g), (.90, .70, .76, g), (.945, .52, .62, g)], g, "cloth")); out.append(torso([(.90, .60, .66, sk), (.96, .42, .50, sk), (1.0, .26, .34, sk)], sk, "skin")); sl, slc, cuff = .34, g, b; drape(a, b)
        ks = np.array([limb(*q, soft=.45) for q in legs]); P = ks.mean(0); L = np.linspace(0, 1, len(P)); sp = np.abs(ks[0] - ks[1])/2; r_ = d["rl"]*np.interp(L, [0, .12, .5, 1], [1.9, 2.0, 1.55, 1.95]); P = (P - A(0, .012, 0)*L[:, None])[::-1]; R2 = np.stack([np.maximum(sp[:, 0]*.75 + r_*.72, bd[0]*1.18*(L < .1)), np.maximum(np.hypot(sp[:, 1], sp[:, 2])*.9 + r_*.95, bd[1]*1.12*(L < .1))], 1)[::-1]      # the skirt wraps both legs
        g_ = pleat(tube(P, R2, a, "wear", 96, side=Rc@A(1, 0, 0), caps=.01), 96, 26, .012, .75); g_.tex = wear("sari", b); out.append(g_)
    elif wearing in ("shirt", "vest"):                     # rolled sleeves and a collar; the vest is knitted, with a V-neck
        k_ = lin; out.append(torso([(.05, 1.03, 1.14, a), (.60, 1.0, 1.0, a), (.78, .98, .90, a), (.88, .74, .72, a), (.96, .46, .58, a), (1.0, .38, .50, a)], a, hem=[(.055, 1.10, 1.20, a)]))
        if wearing == "vest": out.append(torso([(.05, 1.12, 1.24, k_), (.30, 1.10, 1.23, k_), (.55, 1.12, 1.17, k_), (.75, 1.10, 1.07, k_), (.86, .90, .90, k_), (.93, .62, .74, k_)], k_, hem=[(.012, 1.12, 1.24, k_), (.040, 1.09, 1.20, k_)], seg=56, style="vest", trim=a)); 
        sl, slc, cuff = .52, a, mix(a, rgb("#ffffff"), .35); fit = np.array([1.14, 1.24, 1.40]); band = "cloth"
        for g_ in (1, -1): q = np.linspace(0, 1, 9)[:, None]; mid = neck - (pts[-1] - pts[-2])*.35; b_ = 2.95*q; P = mid + (Rc@np.concatenate([g_*np.sin(b_)*W*.46, .014 - .034*q**2, -np.cos(b_)*Dp*(.62 + .20*q)], 1).T).T; out.append(tube(P, np.stack([.013 + .009*q[:, 0], .0045 + 0*q[:, 0]], 1), mix(a, rgb("#ffffff"), .35), "cloth", 12, side=norm(A(g_*.35, .85, .45))))
    else:                                                  # a sari worn wide with a border, or a robe that reaches the floor
        b, g = lin, pant; L = d["hip"] - .025 + hip; f = [(.0, 1.10, 1.14, a), (L*.3, 1.22, 1.24, a), (L*.6, 1.30, 1.32, a), (L*.86, 1.42, 1.44, a), (L, 1.5, 1.5, a)]; hemd = A(0, -1, 0)
        if wearing == "robe": g = a
        out.append(torso([(.10, 1.04, 1.12, a), (.30, .98, 1.10, a)], a, hem=f, seg=96, style="sari", trim=b, pl=(30, .014, .8))); out.append(torso([(.26, .95, 1.06, g), (.50, .98, 1.10, g), (.72, .99, 1.07, g), (.86, .82, .84, g), (.95, .48, .58, g), (1.0, .38, .5, g)], g))
        if wearing == "robe": sl, slc, cuff = .86, a, b; fit = np.array([1.24, 1.5, 1.9]); band = "cloth"; out.append(torso([(.36, 1.04, 1.14, b), (.42, 1.04, 1.15, b)], b))
        else: sl, slc, cuff = .40, g, b; drape(a, b)
    nape = np.array([neck - (pts[-1]-pts[-2])*.8, neck + (pts[-1]-pts[-2])*.4, neck + Rc@A(0, R*.45, R*.05)])
    if d.get("anatomy"): pass                              # the head brings its own neck
    elif d["real"]: q = np.linspace(0, 2, 13); out.append(tube(np.stack([np.interp(q, [0, 1, 2], nape[:, k]) for k in range(3)], 1), R*d["nk"]*np.interp(q, [0, .5, 1, 2], [1.24, 1.12, 1.05, 1.03]), sk, "skin", 40))
    else: out.append(tube(nape, [R*.27, R*.29, R*.33], sk, "skin", 14))
    # --- legs and shoes
    for i, (a, k, e) in enumerate(legs):
        P = limb(a, k, e); L = np.linspace(0, 1, len(P)); r = d["rl"]*np.interp(L, [0, .5, .85, 1], [1.12, .80, .60, .56])
        if wearing in LONG: pass
        elif whole: pass
        elif d["real"]:
            if legs_on != "trousers" or wearing == "dress": out.append(tube(P, r*.98, sk, "skin", 18))
        elif legs_on == "trousers" and wearing != "dress": out.append(tube(P, r*np.interp(L, [0, .5, 1], [1.10, 1.22, 1.50]), pant, "cloth", 20))
        else:
            out.append(tube(P, r*.94, sk, "skin", 18)); j = int(np.argmax(L > .66)); q = np.linspace(j, len(P)-1.01, 10); g_ = lambda X, q: np.stack([np.interp(q, np.arange(len(X)), X[:, i_]) for i_ in range(3)], 1); out.append(tube(g_(P, q), np.interp(q, np.arange(len(r)), r)*np.interp(np.arange(10), [0, 1, 2, 9], [1.22, 1.24, 1.12, 1.12]), rgb("#fbf3e4"), "rib", 24, caps=.004))      # socks
            if legs_on == "shorts" and wearing != "dress": j = int(np.argmax(L > .40)); w = r[:j+1]*np.interp(L[:j+1], [0, .4], [1.16, 1.62]); out.append(tube(P[:j+1], w, pant, "cloth", 28, caps=.006)); out.append(tube(P[j-1:j+1], w[-2:]*1.05, mix(pant, rgb("#dfe8f0"), .30), "cloth", 28, caps=.006))
        fs = d["foot"]; Rf = rot("y", (.16 if i == 0 else -.16))@rot("x", foot[i])
        if frame is not None: Rf = Rf@rot("x", -.35)
        if whole: low = A(0, 0 if shoes[i] or frame is not None else .13, 0); whole.leg(1 if i == 0 else -1, a, k - low*.6, e - low, Rf)
        if whole and not shoes[i]: continue                 # in bed: under the blanket
        if whole and d["shoe"] == "sandals": continue      # drawn on the real foot, see body.py
        if shoes[i]: out += place(shoe(d["shoe_color"], d["shoe"], d["real"]), e, Rf, fs if whole is None else A(1.05, 1, 1.20)*fs)
        else: out += place(sock(), e, Rf, fs)
    # --- arms and hands
    for i, (sg, h) in enumerate(((1, hl), (-1, hr))):
        S = chest + Rc@A(sg*(d["w"] - d["inset"]), -.012, 0); l1, l2 = d["arm"]; rest = S + (Rc@A(sg*adults.hang(d), -(l1+l2)*.975, .035) if d["real"] else Rc@A(sg*(.045 + l1*.12), -(l1+l2)*.955, .02)) if frame is None else S + Rc@A(sg*.05, -(l1+l2)*.93, .04); t = rest if h is None else A(*h)
        if whole: S = whole.shoulder(sg, t); t = S + Rc@A(sg*adults.hang(d), -(l1+l2)*.985, .055) if h is None else t
        k, e = bone2(S, t, l1, l2, (A(*elbow[i]) if elbow[i] is not None else whole.elbow(sg, t)) if whole else Rc@(A(sg*.22, -.30, -.90) if d["real"] else A(sg*.55, -.55, -.62))); P = limb(S, k, e, .55); P[0] += Rc@A(-sg*d["w"]*.30, d["w"]*.10, 0); L = np.linspace(0, 1, len(P)); ra = d["ra"]; r = ra*np.interp(L, [0, .25, .6, 1], [1.10, 1.04, .92, .72]); c = np.where((L < sl)[:, None], slc, sk); c = np.where(((L >= sl) & (L < sl+.06))[:, None], cuff, c)
        if whole: pass
        elif d["real"]: out.append(tube(P[max(int(np.argmax(L >= min(sl, .9))) - 2, 0):], r[max(int(np.argmax(L >= min(sl, .9))) - 2, 0):]*.92, sk, "skin", 20))
        else: out.append(tube(P[max(int(np.argmax(L >= sl)) - 2, 0):], r[max(int(np.argmax(L >= sl)) - 2, 0):], sk, "skin", 20)); j = int(np.argmax(L >= sl)); w = r[:j+1]*np.interp(L[:j+1]/sl, [0, .45, 1], fit)
        if not d["real"]: out.append(tube(P[:j+1], w, slc, "cloth", 28, caps=.006))
        if d["real"]: pass
        elif band: j2 = min(j + (2 if band == "rib" else 0), len(P)-1); q = P[j-1:j2+1] if band == "rib" else P[j-2:j+1]; out.append(tube(q, np.linspace(w[-1]*(.98 if band == "rib" else 1.06), r[j2]*1.30 if band == "rib" else w[-1]*1.10, len(q)), cuff, band, 28, caps=.006))
        else: out.append(tube(np.array([mix(P[j], P[j-1], .35), P[j] + (P[j]-P[j-1])*.05]), w[-1]*1.03, cuff, "cloth", 28, caps=.004))
        Y = norm(e - k) if hdir[i] is None else norm(A(*hdir[i])); hm = None if whole else m[grip[i]][i]
        if thumb[i] is not None: X = norm(A(*thumb[i]))*-sg; X = norm(X - (X@Y)*Y); Z = np.cross(X, Y)
        else: Z = Rc@A(-sg, 0, .25) if palm[i] is None else A(*palm[i]); Z = norm(Z - (Z@Y)*Y); X = np.cross(Y, Z)
        if whole: whole.arm(sg, S, k, e, X, Y, Z, grip[i])
        else: out.append(hm.at(e, np.stack([X, Y, Z], 1), d["hand"]))
        if "bangles" in d["acc"]: out.append(tube(np.array([e - Y*d["hand"]*q for q in (.62, .40)]), ra*.88, rgb("#e0a03a"), "brass", 14))
    # --- head
    hp = neck + Rc@A(0, R*.98, R*.12 if whole is None else -R*whole.base[2]); yw, pt, rl = head; ex, ey = look
    if at is not None:
        v = (A(*at) - (A(*pos) if frame is None else frame[1] - Rw@H)); v = Rw.T@v - hp; v = Rc.T@v; a = np.arctan2(v[0], v[2]); b = np.arctan2(v[1], np.hypot(v[0], v[2])); a, b = np.clip(a, -1.5, 1.5), np.clip(b, -.9, .9)
        yw += a*.68; pt -= b*.62; ex += np.clip(a*.32, -.42, .42); ey += np.clip(b*.38, -.35, .35)
    Rh = Rc@rot("y", yw)@rot("x", pt)@rot("z", rl); hd = []; o, wide = mouth; jaw = o*.10
    an = m.get("real")
    if an:
        hp = whole.head(Rc, Rh); v, loose = human.head(d, (ex, ey), blink, cheer, angry, brow, (o, wide), smile); hd += loose
        if any(shoes): out += adults.clothes(d, pts, Rc@A(1, 0, 0), legs, adults.tailor, None if d["outfit"] in ("sari", "wide_sari") else bodies.outline(d, whole))
        out += bodies.dress(d, whole, v, Rh, any(shoes))
    h = m["head"]
    if not an: v = fc.pose(d, h.v, smile, o) if d["real"] else h.v; w = smooth(-v[:, 1], .42, .85)*smooth(v[:, 2], -.3, .35); inm = smooth(1.25 - (v[:, 0]/.30)**2 - ((v[:, 1] + .50 + o*.08)/(.05 + .22*o))**2, 0, .6)*(v[:, 2] > .3)*smooth(o, .05, .3)
    if not an: hd.append(Mesh(v - A(0, jaw, 0)*w[:, None] - A(0, 0, .02 if d["real"] else .06)*inm[:, None], h.n, h.c, h.f, "face", h.p, painted(who, (ex, ey), blink, cheer, angry, brow, (o, wide), smile)))
    if d["real"]:
        dz = lambda x, y: face_z(m, x, y); hd += fc.brows({**d, "face": (float(an["eyes"][0][0][0]), .0, .135, .055, 0)}, dz, brow*.7, angry) if an else fc.eyeballs(d, (ex, ey), blink, cheer, angry, brow) + fc.brows(d, dz, brow, angry) + (fc.lashes(d, blink) if d["lashes"] or d["fem"] > .8 else [])
    worn = d["hat"] if hat else "none"; top = m["top"] if worn in ("none", "crown") else [Mesh(np.where(q.v[:, 1:2] > .30, q.v*A(.90, .78, .90), q.v), q.n, q.c, q.f, q.mat, q.p) for q in m["top"]]      # a hat presses the hair flat
    if top and d["hair"] in ("bob", "long") and not d["real"]: k = top[1]; w = smooth(-k.v[:, 1:2], -.25, .85)*.16*sway; top = [top[0], Mesh(k.v + w*A(1, 0, .4), k.n, k.c, k.f, k.mat, k.p)]        # loose hair swings
    hd += top + ([Mesh(adults.fit(q.v)*(A(.90, 1, .94) if worn == "crown" else 1), q.n, q.c, q.f, q.mat, q.p) for q in hats(worn, d["hat_color"])] if d["real"] else hats(worn, d["hat_color"])) + ([m["beard"]] if "beard" in m else [])
    if d["facial_hair"] in ("moustache", "beard") and not an:
        for sg in (1, -1): q = np.linspace(0, 1, 9, dtype=f32); x = sg*(.03 + q*.36); x = x*(.62 if d["real"] else 1); y = (-.455 if d["real"] else -.500) - .050*np.sin(q*PI*.8) + .035*q*q + .03*o*(not d["real"]); hd.append(tube(np.stack([x, y, face_z(m, x, y) + (.012 if d["real"] else .03)], -1), (.040 if d["real"] else .062)*(1 - .72*q**1.6), rgb(d["hair_color"]), "hair", 10))
    if "earrings" in d["acc"]:
        for sg in (1, -1): hd.append(ball(.055, rgb("#e9a93a"), "brass", 7, 10).at(tuple(an["lobe"]*A(sg, 1, 1)) if an else (sg*.83, -.27, .0) if d["real"] else (sg*1.0, -.36, 0)))
    if "flowers" in d["acc"]:                              # a ring of blossoms round the bun, or a clip at the side
        if d["hair"] in ("bun", "high_bun"): hd += [ball((.095, .095, .08), rgb("#fff3dc") if i % 3 else rgb("#f08a2c"), "matte", 6, 8).at((np.cos(a)*.45, KNOT[d["hair"]] + np.sin(a)*.45, -1.0)) for i, a in enumerate(np.arange(15)*2*np.pi/15)]
        else: hd += [ball(.062, [rgb("#f29a2e"), rgb("#fff0d4"), rgb("#e8672a")][i % 3], "matte", 6, 8).at((.80 + .10*np.cos(k), .56 + .11*np.sin(k), .52 - .10*np.cos(k))) for i, k in enumerate(np.arange(7)*.8976)]
    if "glasses" in d["acc"] and an: q = an["ear"]; hd += adults.round_glasses(tube, (float(an["eyes"][0][0][0]) + .005, -.045, float(an["eyes"][0][0][2]) + .20), q)
    elif "glasses" in d["acc"]: hd += adults.glasses(tube, float(face_z(m, 0., .04)) + .05) if d["real"] else glasses(m)
    if nose: hd.append(ball((.098, .084, .09), mix(sk, rgb("#e2473a"), .50*nose), "skin", 8, 12).at((0, -.335, .945 if d["kid"] else .985)))
    # Rh rotates about the neck joint
    out += place(place(hd, (0, 0, 0), None, R), hp, Rh)
    if frame is None: k = A(1/np.sqrt(squash), squash, 1/np.sqrt(squash)); return place(out, pos, Rw, k)
    return place(place(out, -H), frame[1], Rw)


def glasses(m, lift=0.):
    g = []; a = np.linspace(0, 2*np.pi, 25); gold = rgb("#8a5a1c"); z = .99
    for s in (1, -1):
        g.append(tube(np.stack([s*.38 + np.cos(a)*.315, .0 + np.sin(a)*.26 + lift, z - .10*np.abs(np.cos(a)*.3 + s*.0) - .02*0*a], -1), .036, gold, "gloss", 8, side=(0, 0, 1), caps=False)); g.append(tube(np.array([(s*.695, .08+lift, z-.08), (s*.90, .08+lift, .62), (s*.99, .02+lift, .02)]), .022, gold, "gloss", 8))
    g.append(tube(np.array([(-.075, .08+lift, z), (0, .12+lift, z+.03), (.075, .08+lift, z)]), .024, gold, "gloss", 8)); return g


@lru_cache(None)
def hats(kind, c):
    c = rgb(c)
    if kind == "crown":
        gold = rgb("#e2a63a"); a = np.arange(8)*np.pi/4; return [lathe([(.80, .62), (.86, .62), (.90, .98), (.86, .98), (.80, .64)], gold, "brass", 40)] + [tube(np.array([(np.cos(q)*.88, .94, np.sin(q)*.88), (np.cos(q)*.95, 1.34, np.sin(q)*.95)]), [.15, .02], gold, "brass", 10) for q in a] + [ball(.07, c, "gloss", 8, 10).at((np.cos(q)*.96, 1.36, np.sin(q)*.96)) for q in a] + [ball(.065, c, "gloss", 8, 10).at((np.cos(q)*.90, .80, np.sin(q)*.90)) for q in a + np.pi/8]
    if kind == "turban":                                   # a long cloth wound round the head
        t = np.linspace(0, 1, 150)[:, None]; a = t*2*np.pi*4.5; r = np.interp(t, [0, .35, .8, 1], [.90, 1.0, .72, .30]); P = np.concatenate([np.sin(a)*r, .46 + .62*t + .11*np.cos(a), np.cos(a)*r - .08], 1)
        return [ball((.86, .72, .88), c*.8, "cloth", 14, 24).at((0, .52, -.08)), tube(P, np.stack([np.full(150, .20), np.full(150, .15)], 1), c, "cloth", 14, side=(0, 1, 0))]
    if kind == "straw_hat": return [lathe([(.82, .40), (1.25, .40), (1.72, .28), (1.76, .30), (1.26, .46), (.90, .50), (.86, .95), (.62, 1.16), (.001, 1.20)], rgb("#d9b566"), "thatch", 48).at((0, .08, -.06), rot("x", -.10)), lathe([(.92, .50), (.925, .64)], c, "cloth", 40).at((0, .08, -.06), rot("x", -.10))]
    if kind == "cap": return [lathe([(1.0, .38), (1.02, .44), (.98, .72), (.78, .98), (.40, 1.12), (.001, 1.15)], c, "cloth", 40).at((0, .04, -.06), rot("x", -.12)), ball((.62, .05, .55), c*.8, "cloth", 10, 24).at((0, .54, .98), rot("x", .12))]
    return []


@lru_cache(None)
def shoe(c, style, real=False):
    if real: top, sole = adults.shoe_fields(style); return [sdf_mesh(top, (-.5, -.7, -.45), (.5, .2, 1.45), .055, rgb(c), "matte"), sdf_mesh(sole, (-.5, -.72, -.5), (.5, -.3, 1.5), .055, rgb("#e6e2da") if style == "sneakers" else rgb(c)*.35, "matte")]
    f = lambda p: np.maximum(join_soft(.25, ell(p, (0, -.18, .62), (.44, .42, .72)), ell(p, (0, -.05, .0), (.40, .50, .46))), -p[..., 1] - .52)
    s = lambda p: np.maximum(np.maximum(join_soft(.25, ell(p, (0, -.30, .62), (.49, .60, .77)), ell(p, (0, -.30, 0), (.45, .60, .51))), p[..., 1] + .42), -p[..., 1] - .62)
    o = [sdf_mesh(f, (-.7, -.8, -.7), (.7, .7, 1.5), .09, rgb(c), "matte"), sdf_mesh(s, (-.7, -.8, -.7), (.7, .1, 1.6), .07, rgb("#f6ecda") if style != "plain" else rgb(c)*.45, "matte")]
    if style == "sneakers": o += [tube(np.array([(-.24, y, z), (0, y+.10, z+.03), (.24, y, z)]), .045, rgb("#fbf3e4"), "matte", 8) for y, z in ((.17, .42), (.10, .62))]
    if style == "strap": q = np.linspace(-1, 1, 11); o += [tube(np.stack([q*.42, .30 - .42*np.abs(q)**2.2, .34 + 0*q], 1), np.stack([.085 + 0*q, .030 + 0*q], 1), rgb("#e88aa0"), "matte", 10, side=(0, 0, 1))]
    return o


@lru_cache(None)
def sock():
    f = lambda p: np.maximum(join_soft(.25, ell(p, (0, -.26, .55), (.34, .32, .62)), ell(p, (0, -.05, .0), (.33, .50, .38))), -p[..., 1] - .58)
    return [sdf_mesh(f, (-.7, -.8, -.7), (.7, .7, 1.5), .09, lambda v: np.where((np.mod(v[:, 1]*4 + v[:, 2]*2, 1) < .5)[:, None], rgb("#f6ead0"), rgb("#c96a3c")), "cloth")]


# --------------------------------------------------------------------------- movement helpers
PACE = (1.30, 3.0)                                        # metres a second of a grown-up walking and running


def strides(body, outfit, look):
    """who moves with full human strides: not the old, and not in a sari or a robe down to the floor"""
    return look == "realistic" and body in ANATOMY and body != "elder" and outfit not in LONG


def steps(D, T, leg, run, free=False):
    """how many footfalls carry someone D metres in T seconds: quick short steps for little legs, long ones for grown-ups"""
    if free: return max(2, int(round(D/(leg*(1.28 if run else .66)*np.clip(D/T/leg/(3.5 if run else 1.54), .5, 1.6)**.55))))
    size = leg*(1.05 if run else .60)*np.clip(D/T/leg/(4. if run else 1.8), .72, 1.35); return max(2, int(round(D/size)))


def travel(u, run):
    """share of the way covered at share u of the time: speeds up, keeps going, slows down. u may be an array"""
    r = .16 if run else .20; v = 1/(1 - r); u = np.clip(u, 0, 1); return np.where(u < r, v*u*u/(2*r), np.where(u > 1-r, 1 - v*(1-u)**2/(2*r), v*(u - r/2)))


def gait(who, a, b, t, t0, t1, run, yaw, yaw0, yaw1):
    """Body pose while going from a to b between t0 and t1. The footfalls are planned first; a foot on the ground stays exactly
    where it landed and the body travels over it. yaw: where the body faces now, yaw0 and yaw1: at the start and at the end."""
    d = CAST[who]; leg = sum(d["leg"]); ah = d["foot"]*.62; way = b - a; D = float(np.hypot(way[0], way[2])); T = t1 - t0; free = strides(d["body_type"], d["outfit"], "realistic" if d.get("anatomy") else ""); n = steps(D, T, leg, run, free); h = T/n; q = (t - t0)/h       # q: time counted in steps
    X = lambda q: float(travel(q/n, run)); here = a + way*X(q); face = np.arctan2(way[0], way[2]); air = 1.36 if run else .84; mid = (.40 if run and free else .46 if free else .5)*(2 - air); k = float(smooth(q, 0, 1.)*(1 - smooth(q, n - 1., n + .15)))
    side = lambda y, w: rot("y", y)@A(w, 0, 0); out = {}; pitch = []; low = 0.
    for i, sg in enumerate((1, -1)):
        wide = d["body"][0]*.62; land = [(-9., 0., side(yaw0, sg*wide))]                       # (when, share of the way, offset sideways)
        mine = [j for j in range(1, n + 2) if j % 2 == (i + 1) % 2]                          # left foot takes the odd steps
        for j in mine:
            last = j >= n; land.append((min(j, n + .25 if j > n else j), 1. if last else X(j + mid), side(yaw1, sg*wide) if last else side(face, sg*wide*(.45 if run else .60))))
        p = a + land[0][2]; y = 0.; tip = 0.
        for (_, x0, s0), (j, x1, s1) in zip(land, land[1:]):
            c = max(j - air, 0.); f = np.clip((q - c)/(j - c), 0, 1); p0, p1 = a + way*x0 + s0, a + way*x1 + s1; far = np.hypot(*(p1 - p0)[[0, 2]])
            if q >= j: p, y, tip = p1, 0., -.34*(1 - smooth(q, j, j + .22))*min(1, far/leg) if j < n else 0.; continue      # heel first, then flat
            if f > 0:                                                                        # in the air: the heel flicks up behind, then the knee brings the foot forward
                g = f*f*(3 - 2*f); g = .55*g + .45*f if run else g; p = mix(p0, p1, g); m = min(1, far/(leg*.8)); y = leg*((.20 if d["outfit"] in LONG else .28 if free and (d["outfit"] in ("kurta", "dress") or d["bottom"] == "skirt") else .46) if run else .13 if free else .17)*m*np.sin(np.pi*f**(.72 if run else .80))**1.15; tip = m*np.interp(f, [0, .18, .45, .80, 1], [.75, 1.25, .75, -.10, -.34] if run and d["outfit"] not in LONG else [.60, .70, .25, -.22, -.34])
            break
        loc_ = rot("y", yaw).T@(p - here); back = -loc_[2]/leg                                # a foot left behind rolls up onto its toes
        if y == 0. and back > .12: tip = max(tip, (.85*smooth(back, .10, .46) if free else .60*smooth(back, .12, .50)) if not run else .75*smooth(back, .08, .45))
        if tip > 0 and y < d["foot"]: y = max(y, d["foot"]*.80*np.sin(min(tip, 1.2)))
        out["fl" if i == 0 else "fr"] = (float(loc_[0]), float(ah + y), float(loc_[2])); pitch.append(float(tip))
        if y < d["foot"]: low = max(low, d["hip"] - .02 - (ah + y) - np.sqrt(max((leg*(.997 if free else .985))**2 - loc_[2]**2 - (abs(loc_[0]) - d["body"][0]*.5)**2, .02)))     # sink until the standing leg reaches the floor
    w = np.cos(np.pi*(q - 1)); fly = np.cos(2*np.pi*(q - mid))                                # w: +1 left foot in front. fly: +1 while passing over the standing foot
    hip = -max(low, 0.)*(.0 if run else .9) - leg*((.055 if free else .10) if run else .030 if free else .015)*k - leg*((.040 if free else .065)*fly if run else .0 if free else -.018*fly)*k; hip = min(hip, -low + (leg*.10 if run else .01)) if low > 0 else hip
    lean = ((.17 if free else .27) if run else .035 if free else .06)*k + (.05*np.sin(2*np.pi*(q - mid)) if run else 0)*k; tw = -(.30 if run else .15)*w*k; res = dict(out, foot=tuple(pitch), hip=float(hip), lean=float(lean), twist=float(tw), side=float((.05 if run else .045)*np.sin(np.pi*(q - 1) + .5)*k))
    loose = bool(d.get("anatomy"))                            # every real body lets its arms hang and swing, the old ones less
    if loose: res["elbow"], res["swing"] = [None, None], k
    far_ = 1. if free else .62
    l1, l2 = d["arm"]; sh = d["sh"] + hip; fwd = np.sin(lean)*(d["sh"] - d["hip"])*.8
    for nm, sg in (("hl", 1), ("hr", -1)):
        v = -sg*np.cos(np.pi*(q - 1.12)); up = k*(-.05 + .72*v if run else .06 + .46*v) + .02; bend = k*(1.85 + .20*v if run else .28 + .20*v) + .10       # the arm swings against the leg, elbows bent when running
        if loose:                                             # the arms hang relaxed and swing from the shoulder, past the body and back
            v = -sg*np.cos(np.pi*(q - (1.06 if run else 1.12))); turned = -sg*d["w"]*np.sin(tw)
            up = k*(-.12 + .62*far_*v if run else -.09*far_ + .40*far_*v) + .03; bend = k*(1.58 + .22*v if run else .24 + .14*v) + .10; x = sg*(d["w"] + (.040 if not run else .055 - .075*k*max(v, 0)))
            res["elbow"][sg < 0] = (sg*.18, -np.cos(up), np.sin(up)); res[nm] = (x, sh - l1*np.cos(up) - l2*np.cos(up + bend), fwd + turned + l1*np.sin(up) + l2*np.sin(up + bend)); continue
        res[nm] = (sg*(d["w"] + .045 - (.045 if run else .01)*k*max(v, 0)), sh - l1*np.cos(up) - l2*np.cos(up + bend), fwd + l1*np.sin(up) + l2*np.sin(up + bend))
    res["head"] = (float(-tw*.75), float(-lean*.55 + .05*k*fly*(1 if run else .4)), 0); res["sway"] = float(np.sin(2*np.pi*q + .6)*k*(1.6 if run else 1)); return tuple(here), res


def blinking(t, seed=0):
    p = (t + seed*1.37) % 3.1; return float(np.exp(-((p - .2)/.055)**2))


# --------------------------------------------------------------------------- animals
@lru_cache(None)
def animal_models(who):
    K = CAST[who]; FUR, CREAM, sn = K["fur"], K["belly"], K["snout"]
    def f(p):
        q = p.copy(); q[..., 0] = np.abs(q[..., 0]); d = join_soft(.25, ell(q, (0, .10, 0), (.98, .90, .90)), ell(q, (.35, -.25, .35), (.42, .40, .45)))
        d = join_soft(.08, d, ell(q, (.37, .16, .62), (.20, .22, .25))); return join_soft(.18, d, ell(q, (0, -.26, .84 - .20*(1 - sn)), (.42, .31, .50*(.35 + .65*sn))))
    def col(v):
        w = smooth(1 - np.sqrt((v[:, 0]/.52)**2 + ((v[:, 1] + .30)/.42)**2 + ((v[:, 2] - .85)/.65)**2), -.15, .15); w = np.maximum(w, smooth(.17 + .05*v[:, 1] - np.abs(v[:, 0]), 0, .08)*(v[:, 2] > .2)*smooth(v[:, 1], 1.0, .7))
        return mix(FUR, CREAM, w[:, None])
    m = {"head": sdf_mesh(f, (-1.3, -1., -1.2), (1.3, 1.3, 1.6), .055, col, "furface")}
    g = np.linspace(-1.15, 1.15, 70, dtype=f32); zz = np.linspace(1.5, 0, 100, dtype=f32); X, Y, Z = np.meshgrid(g, g, zz, indexing="ij"); D = f(np.stack([X, Y, Z], -1)); i = np.argmax(D < 0, -1); m["face"] = np.where((D < 0).any(-1), zz[i], 0)
    j = lambda p: ell(p, (0, -.02, .42), (.33, .13, .46)); m["tip"] = m["face"][34, 32] + .02; m["jaw"] = sdf_mesh(j, (-.5, -.3, -.2), (.5, .3, 1.1), .05, CREAM, "fur")
    m["paw"] = sdf_mesh(lambda p: join_soft(.08, ell(p, (0, 0, .2), (.75, .5, .95)), *[ell(p, (x, -.08, .95), (.27, .30, .30)) for x in (-.45, 0, .45)]), (-1.2, -.8, -1), (1.2, .8, 1.5), .13, CREAM, "fur")
    return m


def animal(who, pos=(0, 0, 0), yaw=0., rump=.0, chest=.0, feet=None, head=(0, 0, 0), look=(0, 0), at=None, jaw=0., tongue=0., blink=0., cheer=0., wag=0., ears=0., neck=(0, 0, 0), roll=0., size=1., brow=0., extra=()):
    """rump/chest: height offsets of the back and front of the body. feet: 4 paw positions (front left, front right, back left, back right)"""
    K = CAST[who]; FUR, CREAM, EAR, size = K["fur"], K["belly"], K["ear"], size*K["size"]; m = animal_models(who); out = []; hs, cs = A(0, .215 + rump, -.155), A(0, .235 + chest, .13); ax = norm(cs - hs); n = 11; s = np.linspace(-.12, 1.10, n)[:, None]; P = hs + (cs - hs)*s; P[:, 1] += .015*np.sin(np.clip(s[:, 0], 0, 1)*np.pi)
    r = np.interp(s[:, 0], [-.12, .1, .5, .85, 1.1], [.070, .100, .094, .108, .082]); b = tube(P, np.stack([r*.96, r], 1), FUR, "fur", 22); up = np.cross(ax, A(1, 0, 0)); w = smooth(b.n@up*-1 if up[1] > 0 else b.n@up, .35, .75); b.c = mix(FUR, CREAM, w[:, None]*.9); out.append(b)
    base = [(.058, .022, .135), (-.058, .022, .135), (.062, .022, -.165), (-.062, .022, -.165)]; feet = feet or base
    for i, ft in enumerate(feet):
        s_ = 1 if i % 2 == 0 else -1; j = (cs + A(s_*.055, -.045, 0)) if i < 2 else (hs + A(s_*.060, -.03, .0)); k, e = bone2(j, A(*ft), .11, .11, A(0, 0, -1. if i < 2 else 1.)); q = limb(j, k, e, .4, 8); L = np.linspace(0, 1, len(q)); out.append(tube(q, np.interp(L, [0, .5, 1], [.052 if i < 2 else .066, .036, .029]), np.where((L < .72)[:, None], FUR, CREAM), "fur", 12))
        out.append(m["paw"].at(e - A(0, .006, 0), None, .034))
    tq = np.linspace(0, 1, 9)[:, None]; tb = P[0] + A(0, .03, 0); a = np.sin(wag)*.9; out.append(tube(tb + np.concatenate([np.sin(a*tq)*.15*tq, .17*np.sin(tq*1.5), -.13*tq*np.cos(a*tq*.6)], 1)*K["tail"], np.interp(tq[:, 0], [0, .5, 1], np.array([.026, .034, .012])*(1.4 if K["species"] == "fox" else 1.6 if K["tail"] < .3 else .7 if K["species"] in ("cat", "lion") else 1.)), np.where(tq < .72, FUR, CREAM), "fur", 12))
    R = .128; nb = cs + ax*.03; hp = nb + A(0, .155, .085) + A(*neck); out.append(tube(np.array([nb, mix(nb, hp, .45), hp]), [.085, .074, .070], FUR, "fur", 16)); cl = mix(nb, hp, .36); d = norm(hp - nb)
    a = np.linspace(0, 2*np.pi, 25); u = np.cross(d, A(1, 0, 0)); 
    if K["collar"]: out.append(tube(cl + np.cos(a)[:, None]*A(.082, 0, 0) + np.sin(a)[:, None]*u*.082, .0125, rgb(K["collar"]), "gloss", 8, caps=False)); out.append(ball(.024, rgb("#ffc93c"), "gloss", 10, 14).at(cl + norm(A(0, -.55, 1.))*.098))
    yw, pt, rl = head; ex, ey = look
    if at is not None:
        v = rot("y", yaw).T@(A(*at) - A(*pos))/size - hp; a_, b_ = np.arctan2(v[0], v[2]), np.arctan2(v[1], np.hypot(v[0], v[2])); yw += np.clip(a_, -1.4, 1.4)*.75; pt -= np.clip(b_, -.9, .9)*.7; ex += np.clip(a_*.3, -.4, .4); ey += np.clip(b_*.3, -.3, .3)
    Rh = rot("y", yw)@rot("x", pt)@rot("z", rl); h = m["head"]; pf = painted(who, (ex, ey), blink, cheer, 0, 0, (0, 0), 0); hd = [Mesh(h.v, h.n, h.c, h.f, "furface", h.p, lambda p, c, n, fp: pf(p, *pattern("fur", p*.13, c, n), fp)), ball((.16, .115, .11), BLACK*2 if K["species"] != "rabbit" else rgb("#d9828a"), "gloss", 10, 14).at((0, -.09, float(m["tip"])), None, .70 + .30*K["snout"])]
    for sg in (1, -1):
        x = sg*(.36 + np.linspace(-1, 1, 6)*.12); y = .58 + .04*(1 - np.linspace(-1, 1, 6)**2) + brow*.1; hd.append(tube(np.stack([x, y, face_z(m, x, y) + .02], -1), .045, EAR, "fur", 8))
        if K["ears"] == "floppy": q = np.linspace(0, 1, 10)[:, None]; f = ears*.5; b0, b1, b2 = A(sg*.58, .78, -.10), A(sg*(1.20 + f), .90 + f, .02), A(sg*(1.10 + f*1.2), -.34 + f*1.5, .22); hd.append(tube((1-q)**2*b0 + 2*q*(1-q)*b1 + q*q*b2, np.stack([np.interp(q[:, 0], [0, .3, .75, 1], [.18, .27, .33, .16]), q[:, 0]*0 + .085], 1), EAR, "fur", 18, side=(sg*.75, .15, .65)))
        elif K["ears"] == "round": hd += [ball((.30, .30, .14), EAR, "fur", 12, 18).at((sg*.68, .82 + .06*ears, -.02)), ball((.19, .19, .10), CREAM, "fur", 10, 14).at((sg*.69, .82 + .06*ears, .08))]
        else:
            long = K["ears"] == "long"; q = np.linspace(0, 1, 9)[:, None]; b0, b2 = A(sg*.42, .66, -.05), A(sg*(.52 if long else .80) + sg*ears*.2, 1.95 if long else 1.42, -.12 if long else .0); w = np.interp(q[:, 0], [0, .3, .7, 1], [.17, .22, .19, .06] if long else [.36, .30, .16, .03])
            for c_, k_, z_ in ((EAR, 1., 0.), (mix(CREAM, rgb("#e79a93"), .5), .62, .07)): P_ = b0 + (b2 - b0)*(q*.94 + .02) + A(0, 0, z_); hd.append(tube(P_, np.stack([w*k_, w*.30*k_ + .02], 1), c_, "fur", 16, side=(1, 0, 0)))
        q = np.linspace(0, 1, 8); x = sg*q*.27; y = -.33 - .10*np.sin(q*np.pi*.80) + .06*q; hd.append(tube(np.stack([x, y, face_z(m, x, y) + .008], -1), .020, rgb("#4a2412"), "matte", 7))
    if jaw > .02:
        n0 = len(hd); Rj = rot("x", jaw*.55); hd.append(m["jaw"].at((0, -.48, .55), Rj)); hd.append(ball((.27, .06, .36), rgb("#7a1820"), "mouth", 8, 12).at(A(0, -.44, .55) + Rj@A(0, .07, .38), Rj)); tl = .30 + tongue*.32; q = np.linspace(0, 1, 7)[:, None]
        hd.append(tube(A(0, -.42, .58) + (Rj@np.concatenate([0*q, .13 - .30*tongue*q**2.5, .2 + tl*q*1.7], 1).T).T, np.stack([np.interp(q[:, 0], [0, .7, 1], [.15, .17, .12]), 0*q[:, 0] + .035], 1), rgb("#f0707c"), "skin", 10))
        if K["snout"] < 1: hd[n0:] = place(hd[n0:], (0, 0, 0), None, (1, 1, float(m["tip"])/1.36))
    if K["species"] == "lion":                               # a mane of thick tufts
        for ring, (z, l) in enumerate(((.18, .52), (-.16, .60), (-.48, .50))): hd += [tube(np.array([(np.cos(a)*.80, .05 + np.sin(a)*.78, z), (np.cos(a)*(.95 + l*.55), .05 + np.sin(a)*(.93 + l*.55), z - .10), (np.cos(a + .12)*(.95 + l), .02 + np.sin(a + .12)*(.90 + l), z - .32)]), [.24, .23, .05], EAR*(1 + .25*np.sin(i*2.3 + ring)), "fur", 9) for i, a in enumerate(np.arange(17)*2*np.pi/17 + ring*.18)]
    if K["species"] == "cat": hd += [tube(np.array([(g_*.20, -.24 + y_*.3, m["tip"] - .06), (g_*.85, -.20 + y_, m["tip"] - .14)]), [.012, .005], rgb("#fff6e6"), "matte", 5) for g_ in (1, -1) for y_ in (-.10, .0, .10)]
    hd += extra; out += place(place(hd, (0, 0, 0), None, R), hp, Rh)
    return place(out, pos, rot("y", yaw)@rot("z", roll), size)


def trot(dist, amp=1.):
    """diagonal pairs of legs move together"""
    st = .50; res = []; ph = dist/st
    for x, z, off in ((.058, .135, 0), (-.058, .135, .5), (.062, -.165, .5), (-.062, -.165, 0)):
        p = (ph + off) % 1; rch = st*.21
        if p < .42: zz, y = rch*(1 - 2*p/.42), 0                # paw on the ground: slides back as fast as he runs
        else: u = (p - .42)/.58; zz, y = -rch + 2*rch*smooth(u), .075*np.sin(np.pi*u**.8)
        res.append((x, .022 + y*amp, z + zz*amp))
    b = abs(np.sin(2*np.pi*ph)); return dict(feet=res, chest=.030*b*amp, rump=.030*(1-b)*amp, neck=(0, .010*b, .006*(1-b)), ears=.40*b*amp)


SIT = dict(rump=-.115, chest=.0, feet=[(.055, .022, .085), (-.055, .022, .085), (.085, .022, -.045), (-.085, .022, -.045)], neck=(0, .015, -.03))
LIE = dict(rump=-.125, chest=-.13, feet=[(.07, .022, .26), (-.07, .022, .26), (.095, .022, -.06), (-.095, .022, -.06)], neck=(0, -.02, .02))
