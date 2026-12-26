"""A whole human body with joints: the MakeHuman body of human.py, bent by the same hip, spine, elbow, knee and hand positions
that characters.person() works out for every picture. Rest units as in human.py (head radii, 0 at the eyes), results in metres."""
from functools import lru_cache

import numpy as np

from . import human
from .engine import A, f32, mix, smooth

SOLE = .09                                                 # thickness of a sandal
TOP = -.98                                                 # where the spine ends and the neck begins
CURL = {"rest": ((.12, .22, .18), (.42, .55, .32)), "fist": ((.22, .40, .35), (.95, 1.15, .65)), "open": ((.02, .06, .06), (.10, .16, .12)), "grip": ((.25, .45, .40), (1.05, 1.25, .75)), "hold": ((.10, .35, .30), (-.10, .02, .04)),
        "thumb": ((-.35, -.20, -.10), (1.25, 1.35, .85))}      # thumb, fingers


def bent(grip, finger, j):
    """bend of a joint; grip may be (from, to, share)"""
    a, b, w = grip if isinstance(grip, tuple) else (grip, grip, 0.)
    return CURL[a][finger][j]*(1 - w) + CURL[b][finger][j]*w


def unit(v):
    return v/np.maximum(np.sqrt((v*v).sum(-1, keepdims=True)), 1e-9)


def turn(axis, a):
    """rotation by a around any axis"""
    x, y, z = axis
    K = np.array([(0, -z, y), (z, 0, -x), (-y, x, 0)])
    return np.eye(3) + np.sin(a)*K + (1 - np.cos(a))*K@K


def between(Q0, Q1, t):
    """rotation part of the way from Q0 to Q1"""
    D = Q1@Q0.T
    a = np.arccos(np.clip((np.trace(D) - 1)/2, -1, 1))
    if a < 1e-5:
        return Q0
    w = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])/(2*np.sin(a) + 1e-12)
    return turn(unit(w), a*t)@Q0


def swing(a, b):
    """the shortest rotation that brings direction a to direction b"""
    c = np.cross(a, b)
    s = np.sqrt(c@c)
    return np.eye(3) if s < 1e-6 else turn(c/s, np.arctan2(s, a@b))


def frame(along, normal):
    y = unit(along)
    x = unit(normal - (normal@y)*y)
    return np.stack([x, y, np.cross(x, y)], 1)


@lru_cache(None)
def skeleton(key):
    """{bone: resting position of its joint}"""
    d, v = human.data(), human.rest(key)["v"]
    return {str(b): v[d["joint_v"][i:j]].mean(0).astype(float) for b, i, j in zip(d["bones"], d["joint_at"], d["joint_at"][1:])}


@lru_cache(None)
def measures(key, R):
    """the measurements the poses, the clothes and the camera work with, in metres"""
    J, v = skeleton(key), human.rest(key)["v"]
    size = lambda a, b: float(np.linalg.norm(J[a + ".L"] - J[b + ".L"]))*R
    v = v[np.unique(human.data()["f_skin"])]
    floor = v[:, 1].min()
    leg, ankle = (size("upperleg01", "lowerleg01"), size("lowerleg01", "foot")), (J["foot.L"][1] - floor + SOLE)*R
    fingers = float(np.linalg.norm(J["finger3-1.L"] - J["wrist.L"]))*R
    hip = sum(leg)*.996 + ankle
    # half width, half depth and middle of the trunk at each height, as the clothes see it
    y, arm, _ = places(key)
    q, base = human.smoothing("skin")[0](taut(key, 3))[arm < 0], J["upperleg01.L"]
    T, rows = np.linspace(0, 1, 21), []
    for i, t in enumerate(T):
        k = np.abs(q[:, 1] - (base[1] + t*(TOP - base[1]))) < (.12 if i else .35)
        x, z = np.abs(q[k, 0]).max(), q[k, 2] - base[2]
        rows.append((x, np.ptp(z)/2, (z.max() + z.min())/2))
    a, b, mid = np.array(rows).T
    k = np.abs(q[:, 1] - (.6*base[1] + .4*J["lowerleg01.L"][1])) < .1
    thigh = np.ptp(q[k, 2])/2
    # how thick a trouser leg is around the bones, from the hip (0) over the knee (1) to the ankle (2)
    q, tall = legs_of(key, (.92, .74)), level(key)(human.rest(key)["v"][:, 1])
    q, joints = q[(tall < -6.0) & (tall > -11.6) & (q[:, 0] > 0) & (human_share(ARM) < .02)], [J[b + ".L"] for b in ("upperleg01", "lowerleg01", "foot")]
    round_ = np.zeros(17)
    for i in (0, 1):
        d = joints[i+1] - joints[i]
        u = (q - joints[i])@d/(d@d)
        r = np.linalg.norm(q - joints[i] - u[:, None]*d, axis=1)
        for j in range(17):
            k = np.abs(u + i - j/8) < .09
            if k.any() and i <= j/8 <= i + 1:
                round_[j] = max(round_[j], np.quantile(r[k], .93))
    round_[:4] = round_[4]*np.array([0, .45, .85, .97])
    return dict(around=round_*R, hip=hip, neck=hip + (TOP - J["upperleg01.L"][1])*R, sh=hip + (J["upperarm01.L"][1] - J["upperleg01.L"][1])*R, w=float(J["upperarm01.L"][0])*R,
                arm=(size("upperarm01", "lowerarm01"), size("lowerarm01", "wrist")), leg=leg, foot=ankle/.62, hand=fingers/.82, inset=0.,
                rl=float(thigh)*R, lap=max(float(thigh)*1.10, b[0]*.80)*R + .040, girth=(T, a*R, b*R, mid*R))


class Pose:
    """joint positions and rotations of one picture. pts: the spine from the hips to the neck"""

    def __init__(s, c, pts, lean, side, twist):
        from .engine import rot
        s.c, s.R, s.J, s.pts = c, c["R"], skeleton(human.key(c)), np.asarray(pts, float)
        s.base, s.T = s.J["upperleg01.L"], {}
        s.bend = lambda t: np.asarray(rot("z", -side*t)@rot("x", lean*(.35 + .70*t))@rot("y", twist*(1.4*t - .4)), float)
        for b, tail in zip(("root", "spine05", "spine04", "spine03", "spine02", "spine01"), ("spine05", "spine04", "spine03", "spine02", "spine01", "neck01")):
            s.T[b] = s.trunk(s.J[b], s.up((s.J[b] + s.J[tail])/2))
        for g in "LR":
            s.T["pelvis." + g] = s.T["root"]
        s.chest = s.trunk(s.J["spine01"], s.up(s.J["clavicle.L"]))

    def up(s, p):
        return float(np.clip((p[1] - s.base[1])/(TOP - s.base[1]), 0, 1))

    def trunk(s, joint, t):
        """transform of a piece of the trunk"""
        h = (joint[1] - s.base[1])/(TOP - s.base[1])
        q = np.clip(h, 0, 1)*(len(s.pts) - 1)
        i = min(int(q), len(s.pts) - 2)
        p = s.pts[i] + (s.pts[i+1] - s.pts[i])*(q - i)
        Q, at = s.bend(float(np.clip(h, 0, 1))), joint - A(0, np.clip(joint[1], s.base[1], TOP), s.base[2])
        return s.fix(s.bend(t), joint, p + Q@(s.R*at))

    def fix(s, Q, joint, to):
        """turns by Q around a joint that lands on `to` -> (matrix, offset) from rest units to metres"""
        return s.R*Q, to - s.R*Q@joint

    @staticmethod
    def go(T, p):
        return T[0]@p + T[1]

    def shoulder(s, g, target):
        """where the arm starts; the shoulder rises with a raised arm"""
        k = "LR"[g < 0]
        S = s.go(s.chest, s.J["upperarm01." + k])
        d = unit(np.asarray(target, float) - S)@s.bend(1.)
        reach = np.linalg.norm(np.asarray(target, float) - S)/sum(s.c["arm"])
        up = float(smooth(d[1], -.35, .95)*smooth(reach, .55, .95))
        ahead = float(smooth(d[2], .2, 1.)*(1 - up))
        rest = float(smooth(-d[1], .3, .9)*(1 - s.c["old"]))                           # and drops when the arm hangs
        return S + s.bend(1.)@A(-g*(.012*up + .012*rest), .045*up - .026*rest, .018*ahead)*(s.R/.12)

    def elbow(s, g, target):
        """the side the elbow points to: back and down, but out to the front when the hand is near the face"""
        d = s.bend(1.).T@(np.asarray(target, float) - s.go(s.chest, s.J["upperarm01." + "LR"[g < 0]]))/sum(s.c["arm"])
        w = float(smooth(d[1], -.45, -.05)*smooth(np.sqrt(d@d), .95, .65))
        return s.bend(1.)@(A(g*.25, -.80, -.50)*(1 - w) + A(g*.75, -.75, .40)*w)

    def hip(s, g):
        return s.go(s.T["root"], s.J["upperleg01." + "LR"[g < 0]])

    def head(s, Rc, Rh):
        """-> where the middle of the head lands"""
        J, chest = s.J, s.trunk(s.J["neck01"], 1.)
        foot = s.go(chest, J["head"])
        s.T["head"] = s.fix(np.asarray(Rh, float), J["head"], foot)
        for b, w in (("neck01", .18), ("neck02", .42), ("neck03", .72)):
            s.T[b] = s.fix(between(s.bend(1.), np.asarray(Rh, float), w), J[b], (1 - w)*s.go(chest, J[b]) + w*s.go(s.T["head"], J[b]))
        return s.T["head"][1]

    def arm(s, g, S, k, e, X, Y, Z, grip):
        """S, k, e: shoulder, elbow, wrist. X, Y, Z: the hand, fingers along Y and palm to Z"""
        q = "." + "LR"[g < 0]
        J = {b[:-2]: p for b, p in s.J.items() if b.endswith(q)}
        a0, b0 = J["lowerarm01"] - J["upperarm01"], J["wrist"] - J["lowerarm01"]
        a1, b1 = k - S, e - k
        n0, n1 = np.cross(a0, b0), np.cross(a1, b1)
        up, low = frame(a1, n1)@frame(a0, n0).T, frame(b1, n1)@frame(b0, n0).T
        chest = s.bend(1.)
        collar0, collar1 = J["upperarm01"] - J["clavicle"], S - s.go(s.chest, J["clavicle"])
        clav = swing(unit(chest@collar0), unit(collar1))@chest
        free = swing(unit(clav@a0), unit(a1))@clav                                     # the arm without any twist
        s.T["clavicle" + q] = s.fix(clav, J["clavicle"], s.go(s.chest, J["clavicle"]))
        s.T["shoulder01" + q] = s.fix(between(clav, free, .35), J["upperarm01"], S)
        s.T["upperarm01" + q] = s.fix(between(free, up, .45), J["upperarm01"], S)
        s.T["upperarm02" + q] = s.fix(up, J["upperarm01"], S)
        # the hand: its own axes at rest, then the twist shared out along the forearm
        y0 = unit(J["finger3-1"] - J["wrist"])
        z0 = np.cross(J["finger2-1"] - J["finger5-1"], y0)
        curl = unit(J["finger3-3"] - J["finger3-2"]) - unit(J["finger3-2"] - J["finger3-1"])
        z0 = unit(z0*np.sign(z0@curl))
        rest = np.stack([np.cross(y0, z0), y0, z0], 1)
        hand = np.stack([X, Y, Z], 1).astype(float)@rest.T
        # only the part of the twist around the forearm
        ax = unit(b1)
        flat = swing(unit(hand@unit(b0)), ax)@hand
        s.T["lowerarm01" + q] = s.fix(between(low, flat, .25), J["lowerarm01"], k)
        s.T["lowerarm02" + q] = s.fix(between(low, flat, .70), J["lowerarm02"], k + (e - k)*(np.linalg.norm(J["lowerarm02"] - J["lowerarm01"])/np.linalg.norm(b0)))
        s.T["wrist" + q] = W = s.fix(hand, J["wrist"], e)
        for i in range(1, 6):
            Q, at = np.eye(3), J[f"finger{i}-1"]
            for j in (1, 2, 3):
                me = J[f"finger{i}-{j}"]
                on = J[f"finger{i}-{j+1}"] - me if j < 3 else me - J[f"finger{i}-2"]
                axis = np.cross(unit(on), z0) if i > 1 else np.cross(unit(on), unit(z0*.5 + unit(J["finger5-1"] - J["finger2-1"])))
                if j > 1:
                    at = at + Q@(me - J[f"finger{i}-{j-1}"])
                Q = Q@turn(unit(axis), bent(grip, i > 1, j - 1)*(1 + .06*(i - 3)*(i > 1)))
                s.T[f"finger{i}-{j}" + q] = (W[0]@Q, W[0]@(at - Q@me) + W[1])

    def leg(s, g, a, k, e, foot):
        q = "." + "LR"[g < 0]
        J = {b[:-2]: p for b, p in s.J.items() if b.endswith(q)}
        a0, b0, a1, b1 = J["lowerleg01"] - J["upperleg01"], J["foot"] - J["lowerleg01"], k - a, e - k
        line = unit(e - a)
        ahead = k - a - ((k - a)@line)*line
        n = np.cross(-line, ahead) if ahead@ahead > 1e-7 else s.bend(0.)@A(1, 0, 0)
        up, low = frame(a1, n)@frame(a0, A(1, 0, 0)).T, frame(b1, n)@frame(b0, A(1, 0, 0)).T
        s.T["upperleg01" + q] = s.fix(between(s.bend(0.), up, .7), J["upperleg01"], a)
        s.T["upperleg02" + q] = s.fix(up, J["upperleg01"], a)
        s.T["lowerleg01" + q] = s.T["lowerleg02" + q] = s.fix(low, J["lowerleg01"], k)
        s.T["foot" + q] = s.fix(np.asarray(foot, float), J["foot"], e)

    def skin(s, v, bone=None, weight=None):
        """points at rest -> points of this pose"""
        d = human.data()
        T = [s.T[str(b)] for b in d["bones"]]
        M, t = np.array([q[0] for q in T]), np.array([q[1] for q in T])
        bone, weight = d["bone"] if bone is None else bone, d["weight"] if weight is None else weight
        m = np.einsum("nk,nkij->nij", weight.astype(float), M[bone])
        return (np.einsum("nij,nj->ni", m, v) + np.einsum("nk,nkj->nj", weight.astype(float), t[bone])).astype(f32)


def clip(t, field, size):
    """cuts triangles along field = 0 and keeps the part below. -> (triangles, i, j, w): new points are p[i]*(1-w) + p[j]*w.
    The first `size` points stay the old ones"""
    inside = field < 0
    n = inside[t].sum(1)
    out, pairs = [t[n == 3]], []
    for count in (1, 2):
        q = t[n == count]
        odd = np.argmax(inside[q] == (count == 1), 1)                                  # the corner that is alone on its side
        a, b, c = (np.take_along_axis(q, ((odd + k) % 3)[:, None], 1)[:, 0] for k in range(3))
        pairs.append((a, b, c))
    (a, b, c), (d, e, f) = pairs
    P = np.sort(np.concatenate([np.stack(x, 1) for x in ((a, b), (a, c), (d, e), (d, f))]), 1)
    P, back = np.unique(P, axis=0, return_inverse=True)
    ab, ac, de, df = np.split(back.ravel() + size, np.cumsum([len(a), len(a), len(d)]))
    out += [np.stack([a, ab, ac], 1), np.stack([de, e, f], 1), np.stack([de, f, df], 1)]
    fi, fj = field[P[:, 0]], field[P[:, 1]]
    return np.concatenate(out), P[:, 0], P[:, 1], (fi/(fi - fj))[:, None].astype(f32)


# --------------------------------------------------------------------------- clothes that lie on the body
@lru_cache(None)
def share(names):
    """how much every point of the resting skin belongs to these bones"""
    return human.smoothing("skin")[0](np.stack([human_share(names)]*3, 1))[:, 0]


def human_share(names):
    """the same for the points before they are smoothed"""
    d = human.data()
    pick = np.array([str(b).split(".")[0] in names for b in d["bones"]])
    return (d["weight"]*pick[d["bone"]]).sum(1).astype(f32)


ARM = ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist", *(f"finger{i}-{j}" for i in range(1, 6) for j in (1, 2, 3)))


# heights of the first body these clothes were cut for: floor, ankle, knee, crotch, hip joint, shoulder, neck, eyes, top
LEVELS = (-12.11, -11.49, -8.43, -6.05, -5.42, -1.83, -1.14, 0., 2.)


@lru_cache(None)
def level(key):
    """-> function: a height on this body -> the same place on the body the clothes were cut for"""
    J, p = skeleton(key), human.rest(key)["p"]
    seat = p[(share(ARM) < .02) & (np.abs(p[:, 0]) < .06) & (p[:, 1] < J["upperleg01.L"][1] + .5), 1].min()
    own = (p[:, 1].min(), J["foot.L"][1], J["lowerleg01.L"][1], seat, J["upperleg01.L"][1], J["upperarm01.L"][1], J["neck01"][1], 0., 2.)
    return lambda y: np.interp(y, own, LEVELS).astype(f32)


@lru_cache(None)
def taut(key, rounds):
    """the resting body as cloth sees it: stretched over the hollows"""
    d = human.data()
    F = d["f_skin"].astype(int)
    v = human.rest(key)["v"].astype(float)
    e = np.unique(np.sort(np.concatenate([F[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
    n = np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1)[:, None]
    near = lambda x: np.stack([np.bincount(e[:, 0], x[e[:, 1], k], len(v)) + np.bincount(e[:, 1], x[e[:, 0], k], len(v)) for k in range(3)], 1)/n
    t = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]])
    out = v.copy()
    for _ in range(rounds):
        for _ in range(6):
            out = out + .6*(near(out) - out)*(n > 1)
        N = human.normals(out, t)
        out = out + N*np.maximum(((v - out)*N).sum(1), 0)[:, None]*.9
    for _ in range(4):
        out = out + .5*(near(out) - out)*(n > 1)
    # loose over the chest, close at the arms: rounded sections, the way sewn cloth hangs
    tall = level(key)(v[:, 1])
    free = smooth(1 - human_share(ARM), .55, 1.)*smooth(-tall, 1.5, 2.3)*smooth(tall, -5.6, -5.0)
    own = human_share(ARM) < .05
    tall = level(key)(out[:, 1])
    h = np.linspace(-5.8, -1.5, 30)
    rows = []
    for y in h:
        q = out[own & (np.abs(tall - y) < .16)]
        rows.append((np.abs(q[:, 0]).max(), q[:, 2].max(), q[:, 2].min()))
    k = np.hanning(9)[1:-1]
    a, zf, zb = (np.interp(tall, h, np.convolve(np.pad(r, 3, "edge"), k/k.sum(), "valid")) for r in np.array(rows).T)
    m, b = (zf + zb)/2, (zf - zb)/2
    u = np.arctan2(out[:, 0]/a, (out[:, 2] - m)/b)
    round_ = np.stack([a*np.sign(np.sin(u))*np.abs(np.sin(u))**.88, out[:, 1], m + b*np.sign(np.cos(u))*np.abs(np.cos(u))**.88], 1)
    out = out + (round_ - out)*free[:, None]
    for _ in range(6):
        out = out + .5*(near(out) - out)*(n > 1)*free[:, None]
    return out.astype(f32)


@lru_cache(None)
def places(key):
    """for every point of the resting skin: height, share of the way down the arm (below 0: not on the arm), side"""
    J, p = skeleton(key), human.rest(key)["p"]
    q = p*A(1, 1, 1)
    q[:, 0] = np.abs(q[:, 0])
    s, k, e = (J[b + ".L"].astype(f32) for b in ("upperarm01", "lowerarm01", "wrist"))
    l1, l2 = np.linalg.norm(k - s), np.linalg.norm(e - k)
    u = ((q - s)@(k - s)/l1).clip(None, l1) + np.maximum((q - k)@(e - k)/l2, 0)*(((q - k)@(k - s)) > -.2)
    return p[:, 1], np.where(share(ARM) > .02, u/(l1 + l2), -1.), p[:, 0]



@lru_cache(None)
def sari(key, feet):
    """the pieces of blouse, skin and sari end that show, cut once on the resting body. feet: bare feet, in sandals"""
    f, t = human.smoothing("skin")
    y, arm, x = places(key)
    p, n = f(taut(key, 5)), len(y)
    y = level(key)(y)
    p[:, 1] = level(key)(p[:, 1])
    z = p[:, 2]
    base = skeleton(key)["upperleg01.L"][2]
    neck = 1 - np.sqrt((x/.74)**2 + ((y + 1.25)/np.where(z > base, .86, .80))**2)
    neck = np.maximum(neck, np.where(y > -1.6, (y + 1.24)*1.4, -1.))*.7
    blouse = np.maximum(np.maximum(neck, -4.14 - y), np.where(arm > 0, (arm - .31)*3.6, -1.)).astype(f32)
    skirt = np.where(arm < 0, np.maximum(y + 4.75, (-10.75 if feet else -11.30) - y), 1.)
    shoe = np.where((arm < 0) & (not feet), y + 11.72, 1.)
    skin = -np.minimum(np.minimum(blouse + .10, skirt), shoe).astype(f32)
    # the end of the sari: from the right hip across the chest, over the left shoulder and down the back
    a, b = np.array([-1.20, -4.60]), np.array([.74, -1.45])
    d = (b - a)/np.linalg.norm(b - a)
    along, off = (p[:, 0] - a[0])*d[0] + (p[:, 1] - a[1])*d[1], (p[:, 0] - a[0])*d[1] - (p[:, 1] - a[1])*d[0]
    far = np.linalg.norm(b - a)
    w0 = .50 + .62*smooth(along, far, far*.15)
    w1 = .46 + .10*smooth(y, -1.5, -4.5)
    front = smooth(z, base - .25, base + .15)
    u = off/w0*front + (p[:, 0] - .76)/w1*(1 - front)
    half = w0*front + w1*(1 - front)
    s = along*front + (far + (-1.3 - y))*(1 - front)
    pallu = np.maximum(np.maximum((np.abs(u) - 1)*half, -4.72 - y), np.where(p[:, 0] < 0, (share(ARM) - .30)*1.5, np.where(arm > 0, (arm - .10)*3.6, -1.)))
    pallu = np.maximum(pallu, np.where((p[:, 0] < 0) & (y > -1.6), 1., -1.))
    pallu = np.maximum(pallu, np.where(p[:, 0] < 0, base - .1 - z, -1.)).astype(f32)
    # where the free end leaves the back
    row = []
    back = np.flatnonzero((arm < 0) & (z < base) & (y > -5.2) & (y < -4.0))
    for g in np.linspace(-1, 1, 25):
        q = (p[back, 0] - .76 - g*.56)**2 + (y[back] + 4.22)**2
        i = np.argsort(q)[:4]
        k = 1/(q[i] + 1e-4)
        row.append((back[i], k/k.sum()))
    return dict(blouse=clip(t, blouse, n), skin=clip(t, skin, n), pallu=clip(t, pallu, n), across=np.stack([u*half, s, half], 1).astype(f32),
                row=(np.array([r[0] for r in row]), np.array([r[1] for r in row], f32)))


def silk(c):
    """the end of a sari: gathered in soft pleats, a woven border along both edges and small motifs. p: across, along, half width"""
    from .engine import mix, nz, rgb
    main, trim, R = rgb(c["color"]), rgb(c["trim"]), c["R"]

    def f(p, C, n, fp):
        u, s, w = p[:, 0], p[:, 1], np.maximum(p[:, 2], .1)
        e = np.maximum(fp/R, .006)
        on = lambda d: np.clip(.5 - d/e, 0, 1)[:, None]
        a = u/w
        bend = a*11 + .9*np.sin(s*1.1) + 1.2*nz(a*.13, s*.05)
        C = main*(1 + .13*np.cos(bend) + .05*np.cos(bend*2.3 + 1))[:, None]
        m = np.hypot(np.mod(a*3.5 + .5*np.mod(np.floor(s/.30), 2), 1) - .5, np.mod(s/.30, 1) - .5)
        C = mix(C, trim, np.clip(.5 - (m - .13)/np.maximum(e/.3, .05), 0, 1)[:, None]*.75*(np.abs(a) < .80)[:, None])
        rim = w - np.abs(u)
        C = mix(C, trim*(1 + .10*np.sin(s*42))[:, None], on(rim - .105)*.95)
        C = mix(C, main*.75, on(np.abs(rim - .055) - .009)*.8)
        C = mix(C, trim, on(np.abs(rim - .140) - .008)*.9)
        n = n + (np.sin(bend)*.30)[:, None]*np.stack([np.full_like(u, .82), np.full_like(u, -.45), 0*u], 1)
        return C, n
    return f


def tucked(c):
    """how high the waistband of a skirt or trousers sits when the top is worn inside, else None"""
    if c["bottom"] == "skirt" and c["outfit"] not in ("kurta", "blazer", "dress", "robe"):
        return -4.10
    return -4.45 if c["outfit"] == "shirt" and c["bottom"] == "trousers" else None


def under(c):
    """what the legs wear below the top"""
    return "bare" if c["outfit"] in ("dress", "robe") else c["bottom"]


@lru_cache(None)
def sandals(key):
    """-> (band over the foot, cut from the skin; middle, half width of the left sole from heel to toes)"""
    f, t = human.smoothing("skin")
    y, arm, x = places(key)
    p = human.rest(key)["p"]
    low = (arm < 0) & (y < skeleton(key)["foot.L"][1] + .49)
    q = p[low & (x > 0)]
    heel, toe, floor = q[:, 2].min(), q[:, 2].max(), q[:, 1].min()
    long_ = toe - heel
    at = (p[:, 2] - heel)/long_ + (np.abs(x) - q[:, 0].mean())*.10
    band = np.where(low, np.maximum(np.abs(at - .60) - .10, (floor + .03 - y)/long_), 1.).astype(f32)
    s = -np.cos(np.linspace(0, np.pi, 40))                                               # close together at both ends, so they come out round
    z = (heel + toe)/2 + s*long_/2
    q = q[q[:, 1] < floor + .30]
    side = np.array([(q[k, 0].min(), q[k, 0].max()) for k in (np.abs(q[:, 2] - np.clip(h, heel + .12, toe - .34)) < .10 for h in z)])
    w = np.hanning(9)[1:-1]
    side = np.stack([np.convolve(np.pad(s, 3, "edge"), w/w.sum(), "valid") for s in side.T], 1)
    end = np.sqrt(np.clip(1 - np.abs(s)**5, .004, 1))
    mid = np.stack([side.mean(1), np.full(40, floor - SOLE/2 + .012), (heel + toe)/2 + s*(long_/2 + .065)], 1)
    return clip(t, band, len(y)), mid, ((side[:, 1] - side[:, 0])/2 + .055)*end


# width, depth in front and at the back of the neck opening
NECKS = {"tshirt": (.62, .44, .24), "sweater": (.60, .40, .24), "hoodie": (.62, .44, .24), "dress": (.72, .80, .40), "shirt": (.56, .30, .20), "vest": (.56, .30, .20),
         "blazer": (.56, .30, .20), "kurta": (.56, .55, .22), "robe": (.56, .42, .22)}
COLLARS = {"shirt": "folded", "vest": "folded", "blazer": "folded", "kurta": "band"}


@lru_cache(None)
def top_of(key):
    """the resting body in a sewn top: loose on the chest, lying on the skin around the neck"""
    v = human.rest(key)["v"]
    w = smooth(level(key)(v[:, 1]), -2.15, -1.55)*(human_share(ARM) < .3)
    return mix(taut(key, 4), v, w[:, None]).astype(f32)


@lru_cache(None)
def legs_of(key, wide):
    """the resting body with the legs in trousers. wide: how much room at the knee and the ankle"""
    out, tall = taut(key, 3).astype(float), level(key)(human.rest(key)["v"][:, 1])
    on = (tall < -5.9) & (tall > -11.9) & (human_share(ARM) < .02)
    h = np.linspace(-11.9, -5.9, 34)
    for g in (1, -1):
        i = np.flatnonzero(on & (out[:, 0]*g > 0))
        rows = []
        for y in h:
            q = out[i][np.abs(tall[i] - y) < .22]
            m = (q[:, [0, 2]].min(0) + q[:, [0, 2]].max(0))/2 if len(q) else rows[-1][:2]
            rows.append((*m, np.sqrt(((q[:, [0, 2]] - m)**2).sum(1)).mean() if len(q) else rows[-1][2]))
        rows = np.array(rows)
        foot = h < -11.2
        rows[foot] = rows[~foot][0]                                                       # the foot itself is not dressed
        k = np.hanning(7)[1:-1]
        x, z, r = (np.interp(tall[i], h, np.convolve(np.pad(q, 2, "edge"), k/k.sum(), "valid")) for q in rows.T)
        top = np.interp(-6.6, h, rows[:, 2])
        room = np.maximum(r, np.interp(tall[i], [-11.5, -8.4, -6.6], [top*wide[1], top*wide[0], top]))
        d = out[i][:, [0, 2]] - np.stack([x, z], 1)
        s = np.sqrt((d*d).sum(1))
        w = smooth(-tall[i], 6.0, 7.0)
        out[i[:, None], [0, 2]] += d/np.maximum(s, .05)[:, None]*(np.maximum(room - s, 0)*w)[:, None]
    return out.astype(f32)


@lru_cache(None)
def folded(key):
    """a shirt collar at rest: from the edge of the neck opening up the neck, folded over and lying on the shoulders. -> (rows, around, 3)"""
    p, (y, arm, x), base = human.rest(key)["p"], places(key), skeleton(key)["neck01"][2]
    y = level(key)(y)
    r = np.sqrt((x/.54)**2 + ((y + 1.22)/np.where(p[:, 2] > base, .24, .20))**2)
    q = p[(arm < .02) & (np.abs(np.maximum(1 - r, np.where(y > -1.45, (y + 1.20)*1.4, -1.))) < .10)]
    ang, a = np.arctan2(q[:, 0], q[:, 2] - base), np.linspace(.09, 2*np.pi - .09, 61)     # open in front
    d = np.abs(np.angle(np.exp(1j*(a[:, None] - ang[None]))))
    w = np.exp(-(d/.16)**2)
    edge = w@q/w.sum(1, keepdims=True)
    out = np.stack([np.sin(a), 0*a, np.cos(a)], 1)
    front, tip = smooth(np.cos(a), -.2, .9), smooth(np.cos(a), .80, .97)
    size = 1 - .40*max(-key[1], 0)                                  # a smaller collar on a child
    high, out = (.27 - .09*front)*size, out*size
    rows = [edge + out*far + (high*up - down*(1 + 1.6*tip))[:, None]*A(0, 1, 0) for up, down, far in
            ((-.1, 0, .0), (.5, 0, .015), (1, 0, .02), (1.05, 0, .045), (.8, 0, .075), (.35, 0, .115), (.0, .01, .165), (0, .06, .20))]
    return np.array(rows, f32)[:, ::-1]                                                  # this way round it faces outwards


@lru_cache(None)
def cuts(key, outfit, bottom, bare, collar=None, tucked=None):
    """which part of the resting skin the top, the legs and the skin itself take. bare: feet in sandals"""
    from .adults import TOPS
    f, t = human.smoothing("skin")
    y, arm, x = places(key)
    y, n, z = level(key)(y), len(y), f(human.rest(key)["v"])[:, 2]
    wide, front, back = NECKS[outfit] if not collar else (.54, .24, .20)
    base = skeleton(key)["neck01"][2]
    around = np.sqrt((x/wide)**2 + ((y + 1.22)/np.where(z > base, front, back))**2)
    neck = np.maximum(1 - around, np.where((arm < 0) & (y > -1.45), (y + 1.20)*1.4, -1.))*.6
    sleeve = (arm - TOPS[outfit][0])*3.6
    top = np.maximum(np.maximum(neck, (-5.0 if tucked is None else tucked) - y), np.where(arm > 0, sleeve, -1.)).astype(f32)
    cuff = np.where(arm > .05, np.maximum(sleeve, TOPS[outfit][0]*3.6 - .20 - arm*3.6), 1.).astype(f32)
    end = {"trousers": -11.72, "shorts": -7.45}.get(bottom)
    under_ = 5.42 + (TOPS[outfit][1] - (.07 if TOPS[outfit][1] < .3 else .14))*6.07        # nothing is drawn under a long top
    if tucked is not None:
        under_ = -tucked - .03
    legs = np.where(arm < 0, np.maximum(y + under_, (end or 0) - y), 1.).astype(f32) if end else None
    shown = -np.minimum(top + .10, np.where(arm < 0, np.maximum(y + (4.75 if tucked is None else -.12 - tucked), ((end + .10) if end else -8.7) - y), 1.))
    skin = np.maximum(shown, np.where((arm < 0) & (not bare), -(y + 11.72), -1.)).astype(f32)
    ring = None
    if collar:                                                                            # up the neck from the edge of the opening, open in front
        at = smooth(z, base + .1, base + .75)
        high = -.98 - .20*at
        gap = np.where(z > base, (.035 + .10*np.maximum(y + 1.35, 0)) - np.abs(x), -1.)
        ring = np.where(arm < .02, np.maximum(np.maximum(around - 1.12, y - high), gap), 1.).astype(f32)
    belt = None if tucked is None or bottom == "skirt" else np.where(arm < 0, np.abs(y - tucked + .10) - .135, 1.).astype(f32)
    return dict(belt=None if belt is None else clip(t, belt, n), ring=clip(t, ring, n) if collar else None, top=clip(t, top, n), cuff=clip(t, cuff, n), legs=None if legs is None else clip(t, legs, n), skin=clip(t, skin, n))


def outline(c, pose):
    """trunk and legs as they are posed, with trousers if worn, and how far down the legs each point lies (0 hip, 1 ankle)"""
    k = human.key(c)
    f, _ = human.smoothing("skin")
    y, arm, _ = places(k)
    i = np.flatnonzero(arm < 0)
    wide = {"trousers": (.92, .74), "shorts": (1.06, 1.)}.get(under(c))
    return f(pose.skin(legs_of(k, wide) if wide else human.rest(k)["v"]))[i], (-level(k)(y[i]) - 5.42)/6.07


def dress(c, pose, v, Q, shod=True):
    """the skin that shows and the clothes that lie on it"""
    from .engine import Mesh, grid, mix, rgb
    k, R = human.key(c), c["R"]
    bare, draped = shod and c["shoe"] == "sandals", c["outfit"] in ("sari", "wide_sari")
    collar = None if draped or c["outfit"] == "kurta" and c["fem"] > .5 else COLLARS.get(c["outfit"])
    cut = sari(k, bare) if draped else cuts(k, c["outfit"], under(c), bare, collar, tucked(c))
    f, t = human.smoothing("skin")
    out = [human.skin(c, pose.skin(v), Q, cut["skin"])]
    p, rest = human.rest(k)["p"], (human.rest(k)["p"] - A(0, pose.base[1], pose.base[2]))*R

    def layer(rounds, gap, piece, col, tex, at):
        q = f(pose.skin(legs_of(k, rounds) if isinstance(rounds, tuple) else top_of(k) if rounds == "top" else taut(k, rounds) if rounds else human.rest(k)["v"]))
        n = human.normals(q, t)
        q = q + n*(gap[:, None] if np.ndim(gap) else gap)
        tri, i, j, w = piece
        full = q
        q, n, at = (np.concatenate([x, x[i]*(1 - w) + x[j]*w]) for x in (q, n, at))
        m = Mesh(q, n, col, tri, "wear" if tex else "cloth", p=at)
        m.tex = tex
        out.append(m)
        return full
    from .adults import tailor
    _, arm, _ = places(k)
    if draped:
        layer(4, .009 + .004*smooth(arm, .12, .31), cut["blouse"], rgb(c["trim"] if c["outfit"] == "sari" else c["bottom_color"]), tailor("sari", c, 1.28*R, 1.), rest)
        full = layer(5, .006 + .013*smooth(level(k)(human.rest(k)["p"][:, 1]), -4.55, -4.20), cut["pallu"], rgb(c["color"]), silk(c), cut["across"])
    else:
        from .adults import TOPS
        kind, main = c["outfit"], rgb(c["color"])
        end, L = -TOPS[kind][1]*sum(c["leg"]), c["neck"] - c["hip"]
        if cut["legs"] is not None:
            layer((.92, .74) if under(c) == "trousers" else (1.06, 1.), .005, cut["legs"], rgb(c["bottom_color"]), tailor("trousers", c, -9., L), rest)
        slack = .004 + TOPS[kind][2]*(.60*smooth(level(k)(human.rest(k)["p"][:, 1]), -1.9, -2.9)*(arm < .05) + .45*smooth(arm, .20, .45)*(arm > .05))
        layer("top", slack, cut["top"], main, tailor(kind, c, end, L), rest)
        if cut["belt"] is not None:
            from .engine import box
            full = layer("top", .0150, cut["belt"], rgb(c["shoe_color"]), None, rest)
            out[-1].mat = "matte"
            q = full[(np.abs(p[:, 0]) < .12) & (p[:, 2] > pose.base[2]) & (np.abs(level(k)(p[:, 1]) - tucked(c) + .10) < .12)]
            out += [box((.050, .040, .006), rgb("#b9a27a"), "brass").at(tuple(q.mean(0) + pose.bend(0.)@A(0, 0, .003)), pose.bend(0.))]
        if kind not in ("blazer", "tshirt", "dress"):
            layer("top", slack + .0012, cut["cuff"], rgb(c["trim"]) if kind in ("kurta", "robe") else main*(.94 if kind in ("shirt", "vest") else .86), None, rest)
        if collar:
            col = rgb(c["trim"]) if kind == "blazer" else main
            if collar == "band":
                layer(0, .0065, cut["ring"], col*.92, None, rest)
            else:
                P = folded(k)
                m = grid((P@pose.chest[0].T + pose.chest[1]).astype(f32), mix(col, rgb("#ffffff"), .10), "cloth", p=(P*R).astype(f32))
                out.append(m)
    if bare:
        from .characters import tube
        band, mid, w = sandals(k)
        layer(0, .0022, band, rgb(c["shoe_color"]), None, rest)
        out[-1].mat = "matte"
        for g, q in ((1, ".L"), (-1, ".R")):
            T = pose.T["foot" + q]
            P = (mid*A(g, 1, 1))@T[0].T + T[1]
            for lift, wide, tall, col in ((0, 1., .5, .55), (SOLE*.42, .97, .14, 1.15)):    # dark sole, lighter footbed
                out.append(tube(P + T[0]@A(0, lift, 0), np.stack([w*wide, np.full(40, SOLE*tall)], 1)*R, rgb(c["shoe_color"])*col, "matte", 20, side=unit(T[0]@A(1, 0, 0)), caps=.002))
    if not draped:
        return out
    # the free end hangs straight down from the back
    i, w = cut["row"]
    top = (full[i]*w[..., None]).sum(1)
    s = np.linspace(0, 1, 16)[:, None]
    long_ = float(np.clip(top[:, 1].mean() - .30, .05, .40))
    g = np.linspace(-1, 1, 25)
    back = pose.bend(0.)@A(0, 0, -1)
    P = top[None] + s[..., None]*long_*A(0, -1, 0) + (.03*s + .006*s*np.cos(g*9))[..., None]*back
    _, wide, deep, mid = c["girth"]                                                  # clear of the skirt
    x = np.clip((P - pose.pts[0])@pose.bend(0.)[:, 0]/(wide[0] + .02), -.95, .95)
    clear = -mid[0] + (deep[0] + .026)*np.sqrt(1 - x*x)*smooth(s, -.05, .20)
    P = P + np.maximum(clear - (P - pose.pts[0])@back, 0)[..., None]*back
    at = np.stack([np.broadcast_to(g*.56, (16, 25)), np.broadcast_to(5.2 + s*long_/R, (16, 25)), np.full((16, 25), .56)], -1).astype(f32)
    m = grid(P.astype(f32), rgb(c["color"]), "wear", p=at)
    m.tex = silk(c)
    out.append(m)
    return out
