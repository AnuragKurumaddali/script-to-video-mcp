"""The realistic look: true human proportions, a modelled face and quiet skin. characters.py uses these parts when a storyboard
says look = "realistic". Same units as there: metres for bodies, head radii for everything on the head."""
import numpy as np

from .engine import A, ell, f32, join_soft, mix, nz, rgb, smooth

# the same keys as characters.BODIES. nk: neck thickness, fem: a softer face, old: lines and looser skin
BODIES = {
    "man": dict(R=.134, neck=1.475, sh=1.372, hip=.925, w=.176, arm=(.290, .255), leg=(.425, .420), ra=.047, rl=.078, body=(.150, .104), hand=.098, foot=.140, brow=.034, kid=False, jaw=1.,
                inset=.022, face=(.300, .0, .170, .112, .110), lips=(-.505, .165), nk=.36, fem=0., old=0.),
    "woman": dict(R=.130, neck=1.375, sh=1.282, hip=.875, w=.146, arm=(.268, .235), leg=(.400, .398), ra=.037, rl=.074, body=(.130, .094), hand=.087, foot=.124, brow=.017, kid=False, jaw=.86,
                  inset=.018, face=(.300, .0, .182, .126, .119), lips=(-.500, .150), nk=.285, fem=1., old=0.),
    "teen": dict(R=.133, neck=1.330, sh=1.240, hip=.845, w=.147, arm=(.262, .230), leg=(.385, .385), ra=.036, rl=.066, body=(.124, .088), hand=.086, foot=.126, brow=.021, kid=False, jaw=.88,
                 inset=.018, face=(.300, -.01, .180, .126, .119), lips=(-.500, .150), nk=.31, fem=.5, old=0.),
    "elder": dict(R=.132, neck=1.300, sh=1.208, hip=.820, w=.150, arm=(.255, .225), leg=(.372, .372), ra=.039, rl=.072, body=(.146, .112), hand=.086, foot=.124, brow=.020, kid=False, jaw=.94,
                  inset=.016, face=(.298, .0, .164, .104, .106), lips=(-.505, .155), nk=.33, fem=.5, old=1.),
    "child": dict(R=.132, neck=.985, sh=.915, hip=.610, w=.128, arm=(.190, .170), leg=(.272, .272), ra=.030, rl=.054, body=(.102, .078), hand=.066, foot=.100, brow=.017, kid=False, jaw=.82,
                  inset=.014, face=(.310, -.05, .192, .142, .130), lips=(-.520, .135), nk=.29, fem=.6, old=0.),
    "small_child": dict(R=.130, neck=.800, sh=.739, hip=.480, w=.110, arm=(.155, .140), leg=(.212, .212), ra=.027, rl=.048, body=(.094, .076), hand=.056, foot=.086, brow=.015, kid=False, jaw=.80,
                        inset=.012, face=(.315, -.07, .196, .150, .134), lips=(-.530, .130), nk=.28, fem=.6, old=0.),
}
HAIR_FIT = (A(.845, .93, .96), A(0, .035, .0))           # the hair and hats of characters.py, fitted to a narrower skull


def fit(v):
    """moves points made for the storybook head onto this one"""
    return v*HAIR_FIT[0] + HAIR_FIT[1]


# --------------------------------------------------------------------------- body and clothes
# half width and half depth of the trunk at each height: hips, waist, chest, shoulders, neck
TOPS = {      # sleeve length (share of the arm), hem below the hip (share of the leg), looseness in metres
    "tshirt": (.36, .16, .012), "shirt": (.97, .15, .012), "vest": (.97, .10, .014), "hoodie": (.98, .15, .024), "sweater": (.98, .13, .018), "kurta": (.93, .58, .014),
    "blazer": (.97, .20, .020), "dress": (.34, .95, .012), "robe": (.95, 1.75, .026), "sari": (.34, -.22, .004), "wide_sari": (.46, -.12, .008)}


def hang(c):
    """how far a resting hand stays from the side of the body: clear of a long, wide garment"""
    return .012 + c["arm"][0]*.09 + (.055 if TOPS[c["outfit"]][1] > .3 or c["bottom"] == "skirt" else .012)


def wrap(c, pts, side, legs, paint, kind="gown", color=None, top=.245, share=1., ease=(.012, .012), folds=1., bundle=1., body=None):
    """cloth hanging around both legs on the real body, from the waist over the hips and knees as far as the ankles.
    top: where it starts on the trunk, share: how far down the legs it goes, ease: room at the start and at the hips in metres"""
    from .engine import grid
    T, a, b, mid = c["girth"]
    up = pts[-1] - pts[0]
    L = float(np.sqrt((up*up).sum()))
    up = up/L
    ahead = np.cross(side, up)
    lap = min(1 - float(a_[1] - k_[1])/c["leg"][0] for a_, k_, _ in legs)                # 0 on straight legs, 1 on a chair
    stand = 1 - float(smooth(lap, .30, .60))
    hem = share
    if body is not None and .3 < share < .74:
        share = mix(.74, share, stand)                                                   # seated: the hem falls over the knees
    knee, end = (legs[0][1] + legs[1][1])/2, (legs[0][2] + legs[1][2])/2
    gap = [np.abs((legs[0][i] - legs[1][i])/2) for i in (1, 2)]
    if share < .3:                                                                       # a short hem follows the hips, not the knees
        gap = [q*.45 for q in gap]
    wide = [float(q@np.abs(side)) for q in gap]
    hips = (.245, .16, .08, 0.) if top == .245 else (top, top*.8, top*.6, top*.35, 0.)
    room = np.linspace(*ease, len(hips))
    at = lambda q, t: float(np.interp(t, T, q))
    P = np.array([pts[0] + up*t*L + ahead*at(mid, t) for t in hips] + [knee, knee + (end - knee)*.96])
    W = np.array([at(a, t) + e for t, e in zip(hips, room)] + [max(wide[0] + c["rl"]*.95, a[0]*.93) + ease[1] - .012, max(wide[1] + .066, a[0]*.90) + ease[1] - .012])
    D = np.array([at(b, t) + e for t, e in zip(hips, room)] + [max(c["rl"]*1.10, b[0]*.80) + gap[0][2]*.8, b[0]*.80 + gap[1][2]])
    # rings along a softly bent path
    s = np.concatenate([[0], np.cumsum(np.sqrt((np.diff(P, axis=0)**2).sum(1)))])
    n, m = 84, 168
    q = np.linspace(0, float(np.interp(share, (0, .5, 1), s[[-3, -2, -1]])), n)
    X = np.stack([np.interp(q, s, v) for v in (*P.T, W, D)], 1)
    r = int(np.ceil(.075/(s[-1]/n)))
    k = np.hanning(2*r + 3)[1:-1]
    E = np.concatenate([2*X[:1] - X[r:0:-1], X, 2*X[-1:] - X[-2:-r-2:-1]])
    X = np.stack([np.convolve(v, k/k.sum(), "valid") for v in E.T], 1)
    C, W, D = X[:, :3], X[:, 3:4], X[:, 4:5]
    d = np.gradient(C, axis=0)
    ahead = np.cross(d/np.sqrt((d*d).sum(1, keepdims=True)), -side)
    u = np.linspace(0, 2*np.pi, m, endpoint=False)
    fall = smooth(q, s[2], s[-1])[:, None]                                               # the folds open towards the hem
    pleat = np.exp(-((np.mod(u - .25 + np.pi, 2*np.pi) - np.pi)/.42)**2)                 # and a bundle of pleats in front
    fold = folds*(.003 + .011*fall)*(.6*np.cos(u*9 + .8*np.sin(u*2) + fall) + .4*np.cos(u*15 + 1)) + bundle*(.002 + .010*fall)*pleat*np.cos(u*34)
    si, co = np.sin(u), np.cos(u)
    si, co = np.sign(si)*np.abs(si)**.86, np.sign(co)*np.abs(co)**.86
    G = C[:, None] + ((W + fold)*si)[..., None]*side + ((D + fold)*co)[..., None]*ahead[:, None]
    if share < 1 or kind != "gown":                                                      # never through the trousers or the knees
        near, tight = 2*share - .30, .84 if share > .3 else 1.                           # close over the thighs, roomy where the trousers begin to show

        def fit(G):
            for _ in range(3):
                for leg in legs:
                    for i in (0, 1):
                        d = leg[i+1] - leg[i]
                        w = ((G - leg[i])@d/(d@d)).clip(0, 1)
                        o = G - leg[i] - w[..., None]*d
                        far = np.sqrt((o*o).sum(-1))
                        r = np.interp(w + i, np.linspace(0, 2, 17), c["around"])*np.interp(w + i, (near - .25, near - .05), (tight, 1.05)) + ease[1] + fold*.4
                        G = G + o/np.maximum(far, 1e-4)[..., None]*np.maximum(r - far, 0)[..., None]*(q > s[1])[:, None, None]
            return G
        G = fit(G)
        k = np.array([.25, .5, .25])
        for _ in range(3 if share > .3 else 10):                                         # and no dents where it was moved
            H = np.stack([np.concatenate([2*G[:1] - G[1:2], G[:-1]]), G, np.concatenate([G[1:], 2*G[-1:] - G[-2:-1]])])
            G = np.tensordot(k, H, 1)
        if stand > 0:
            G = mix(G, drape(pts, side, body, q, u, fold, top, hem, ease), stand)
            G = mix(G, fit(G), min(1, 8*stand*(1 - stand)))                              # halfway up from a chair it is neither of the two
    p = np.stack([np.broadcast_to(np.sin(u)*.16, (n, m)), np.broadcast_to(-q[:, None], (n, m)), np.broadcast_to(np.cos(u)*.16, (n, m))], -1)
    if kind != "gown" or top != .245:                                                    # on from the pattern of the top
        p = np.stack([W*si, np.broadcast_to(top*L - q[:, None], (n, m)), D*co], -1)
    g = grid(G.astype(f32), rgb(color or c["color"]), "wear", wrap=True, p=p.astype(f32))         # the pattern goes round the legs and down
    if ((g.v - np.repeat(C, m, 0))*g.n).sum() < 0:
        g.n = -g.n
    g.tex = paint(kind, c, float(p[-1, 0, 1]), L)
    return [g]


def drape(pts, side, body, q, u, fold, top, share, ease):
    """cloth on someone who stands, walks or runs: it lies on whatever reaches out furthest, hips, thigh or knee, and hangs
    down from there. body: the posed points of trunk and legs and how far down the legs each lies.
    -> points, one ring for each length q of cloth below the waist and each direction u"""
    x = side*A(1, 0, 1)
    x = x/np.sqrt(x@x)
    z = np.cross(A(0, 1, 0), x)                                                          # backwards, so the cloth faces outwards
    U = np.sin(u)[:, None]*x + np.cos(u)[:, None]*z                                      # directions, level with the ground
    first, hip = float((pts[0] + (pts[-1] - pts[0])*top)[1]), float(pts[0][1])
    v, low = body
    v = v[(low < share + .14) & (v[:, 1] < first + .02)]
    heights, spots, slack = [], [], []
    for h in np.arange(first, v[:, 1].min() - .02, -.022):                               # the outline of the body, slice by slice
        w = v[np.abs(v[:, 1] - h) < .018]
        if len(w):
            heights.append(h)
            spots.append(w[(w@U.T).argmax(0)]*A(1, 0, 1) + A(0, h, 0) + U*(np.interp(h, [hip, first], ease[::-1]) + .003))
            slack.append(np.interp(h, [hip - .12, hip], [.10, .04]))
    H, S = np.array(heights), np.array(spots)
    y = first - np.linspace(0, q[-1]*1.02, len(q))
    down = H[:, None] - y                                                                # how far a ring hangs below each support
    value = (S*U).sum(-1)[:, None] - np.where(down > 0, np.array(slack)[:, None]*down, -.9*down)[..., None]
    w = np.exp((value - value.max(0))/.007)
    w /= w.sum(0)
    G = np.einsum("jiu,juk->iuk", w, S)
    G = G + (value.max(0) - (G*U).sum(-1))[..., None]*U + fold[..., None]*U
    G[..., 1] = y[:, None]
    for _ in range(4):                                                                   # soft where it leaves a support
        G[1:-1] = .25*G[:-2] + .5*G[1:-1] + .25*G[2:]
        G = .25*np.roll(G, 1, 1) + .5*G + .25*np.roll(G, -1, 1)
    # the same length of cloth on every side, so the hem rises over a lifted knee
    far = np.concatenate([np.zeros((1, len(u))), np.cumsum(np.sqrt((np.diff(G, axis=0)**2).sum(-1)), 0)])
    k = np.hanning(43)[1:-1]
    far = np.stack([np.convolve(np.pad(v, 20, "wrap"), k/k.sum(), "valid") for v in far])                 # an even hem, without corners
    G = G + .004*U
    return np.stack([np.stack([np.interp(q, far[:, m], G[:, m, k]) for k in range(3)], 1) for m in range(len(u))], 1)


def clothes(c, pts, side, legs, paint, body=None):
    """what hangs below the waist: the sari, a skirt, the lower part of a top that is not tucked in. The rest lies on the body
    itself, see body.py. legs: (joint, middle, end). -> meshes"""
    from .body import tucked
    kind, out = c["outfit"], []
    if kind in ("sari", "wide_sari"):
        stride = abs(float((legs[0][1] - legs[1][1])@np.cross(side, A(0, 1, 0))))       # one knee ahead of the other
        room = .012 + .016*float(smooth(stride/c["leg"][0], .15, .50))                  # a leg swung back pushes the seat out
        return wrap(c, pts, side, legs, paint, ease=(room, room))
    if c["bottom"] == "skirt" and kind not in ("dress", "robe"):
        if tucked(c):                                                                   # the top is tucked in
            return wrap(c, pts, side, legs, paint, color=c["bottom_color"], top=.34, share=.66, ease=(.016, .016), folds=1.2, bundle=0., body=body)
        out += wrap(c, pts, side, legs, paint, color=c["bottom_color"], top=.10, share=.66, ease=(-.004, .004), folds=1.2, bundle=0., body=body)
    if tucked(c):
        return out
    loose = TOPS[kind][2]
    long_ = {"dress": .72, "robe": .99}.get(kind, TOPS[kind][1])
    return out + wrap(c, pts, side, legs, paint, kind="gown" if kind == "dress" else kind, top=.50, share=long_, ease=(loose*.5 - .012, loose*.6 + .010),
                      folds=.9 if long_ > .3 else .25, bundle=0., body=body)


def tailor(kind, c, bottom, L):
    """seams, buttons, lapels, weave and creases, drawn on the garment"""
    main, trim, shirt = rgb(c["color"]), rgb(c["trim"]), rgb(c["bottom_color"])

    def f(p, C, n, fp):
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        e = np.maximum(fp, .0008)
        on = lambda d: np.clip(.5 - d/e, 0, 1)[:, None]
        front = (z > 0)[:, None]
        q = np.abs(x)
        # long soft creases, stronger at the waist and the elbows
        a = np.arctan2(x, z + .02)
        w = nz(a*.21 + y*.10, y*.23 + .2) + .5*nz(a*.55 - y*.2 + .3, y*.45)
        g = nz(a*.21 + y*.10 + .010, y*.23 + .2) - nz(a*.21 + y*.10 - .010, y*.23 + .2)
        C = C*(1 + .05*w)[:, None]
        n = n - (g*.65)[:, None]*np.stack([np.cos(a), 0*a, -np.sin(a)], 1)
        fine = np.clip(1.6 - e/.0011, 0, 1)
        th = np.sin(a*c['body'][0]*2600)*np.sin(y*2600)
        C = C*(1 + .035*th*fine + .05*nz(x*9 + z*8, y*9.3))[:, None]
        n = n + (np.cos(y*2600)*.035*fine)[:, None]*A(0, 1, 0)
        if kind == "trousers":
            leg = np.abs(q - c["body"][0]*.56)
            C = C*(1 - .16*front*on(leg - .0012)*(y < -.10)[:, None])
        elif kind == "gown" and c["outfit"] in ("sari", "wide_sari"):
            C = C*(1 - .10 + .10*np.sin(x*150 + 2*nz(x, y*.3)))[:, None]*1.02
            h = y - bottom
            C = mix(C, trim, on(np.abs(h - .045) - .026)*.92)
            C = mix(C, trim, on(np.abs(h - .085) - .003)*.8)
            X = np.arctan2(x, z)*.16 if "girth" in c else x
            m = np.hypot(np.mod(X/.05, 1) - .5, np.mod(y/.05 + .5*np.mod(np.floor(X/.05), 2), 1) - .5)
            C = mix(C, trim, np.clip(.5 - (m - .10)/np.maximum(e/.05, .02), 0, 1)[:, None]*.45)
        elif kind == "gown":
            C = C*(1 - .07 + .07*np.sin(np.arctan2(x, z)*34))[:, None]
        if kind in ("shirt", "vest", "blazer"):
            top = L*.97
            if kind == "vest":                                                          # knitted vest over a shirt
                v = np.where(z > 0, q - np.maximum(y - L*.58, 0)*.40, 9.)
                body = (q < c["body"][0]*1.32)[:, None]
                C = np.where(body, trim*(1 + .10*np.sin(y*520)*np.cos(x*420))[:, None]*(1 + .12*w)[:, None], C)
                C = mix(C, main*(1 + .08*w)[:, None], on(v)*(y > L*.58)[:, None])
                C = C*(1 - .35*on(np.abs(v) - .0016)*(y > L*.58)[:, None])
            if kind == "blazer":                                                        # open jacket, shirt and tie
                v = np.where(z > 0, q - (.006 + np.maximum(y - L*.30, 0)*.235), 9.)
                sh = on(v)*(y > L*.26)[:, None]
                C = mix(C, trim*(1 + .06*w)[:, None], sh)
                if c["tie"]:
                    t = q - (.010 + .013*smooth(L*.94 - y, 0, L*.55))
                    C = mix(C, shirt*(1 + .10*np.sin((x + y)*520))[:, None], on(t)*sh*(y < L*.95)[:, None])
                lap = np.where(z > 0, q - (.012 + np.maximum(y - L*.30, 0)*.235 + .046*smooth(y, L*.30, L*.74)), 9.)
                C = C*(1 - .28*on(np.abs(lap) - .0014)*(1 - sh)*(y > L*.32)[:, None])
                C = C*(1 + .10*on(lap)*(1 - sh)*(y > L*.32)[:, None])
                C = C*(1 - .45*on(np.abs(v) - .0015)*(y > L*.26)[:, None])
                C = C*(1 - .55*front*on(q - .0012)*(y < L*.30)[:, None])
                for b in (.24, .08):
                    C = mix(C, main*.35, front*on(np.hypot(x - .012, y - L*b) - .0075))
                C = C*(1 - .30*front*on(np.maximum(np.abs(y - L*.07) - .0016, np.abs(q - c["body"][0]*.72) - .055)))
            else:                                                                       # button placket and chest pocket
                show = front*(1. if kind == "shirt" else 0.)
                C = C*(1 - .20*show*on(np.abs(q - .015) - .0009))
                b = np.mod(y + .02, .088) - .044
                C = mix(C, rgb("#e8e2d6")*.8, show*on(np.hypot(x, b) - .0052)*(y < top)[:, None])
                C = C*(1 - .16*show*on(np.abs(np.maximum(np.abs(x - c["body"][0]*.55) - .042, np.abs(y - L*.66) - .050)) - .0009))
        if kind == "hoodie":
            C = C*(1 - .40*front*on(q - .0016))
            C = C*(1 - .20*front*on(np.abs(np.maximum(q - .115 - (y - .04)*-.25, np.abs(y - .03) - .085)) - .0011))
        if kind in ("hoodie", "sweater"):
            rib = on(y - bottom - .055)
            C = C*(1 - rib*(.12 + .12*np.sin(np.arctan2(x, z)*90))[:, None])
            if kind == "sweater":
                C = C*(1 + .07*np.sin(y*560)*np.cos(np.arctan2(x, z)*95))[:, None]
        if kind in ("kurta", "robe"):
            C = C*(1 - .22*front*on(np.abs(q - .016) - .0009)*(y > L*.45)[:, None])
            C = mix(C, trim, front*on(q - .0230)*(y > L*.45)[:, None]*.80)
            stitch = lambda u, v, k: np.clip(.5 + (np.abs(np.abs(np.mod(u/k, 1) - .5) + np.abs(np.mod(v/k, 1) - .5) - .32) - .10)/np.maximum(e/k*1.5, .05), 0, 1)[:, None]
            C = mix(C, mix(main, rgb("#fff0cf"), .55), (1 - stitch(x + .0115, y, .023))*front*on(q - .0215)*(y > L*.45)[:, None]*.75)
            b = np.mod(y, .06) - .03
            C = mix(C, trim*.7, front*on(np.hypot(x, b) - .0048)*(y > L*.45)[:, None])
            C = mix(C, trim, on(np.abs(y - bottom - .026) - .017)*.85)
            C = mix(C, mix(main, rgb("#fff0cf"), .55), (1 - stitch(np.arctan2(x, z)*c["body"][0]*1.6, y - bottom - .015, .023))*on(np.abs(y - bottom - .026) - .013)*.75)
        if kind in ("sari", "wide_sari"):
            C = mix(C, main, on(np.abs(y - bottom - .008) - .006)*.7)
        return C, n
    return f


def shoe_fields(style):
    """(upper, sole) of a shoe in foot units: ankle at the origin, the floor at y = -.62"""
    trainer = style == "sneakers"
    top = lambda p: np.maximum(join_soft(.22, ell(p, (0, -.42, .70), (.32, .30 if trainer else .235, .60)), ell(p, (0, -.30, .10), (.29, .42, .40)), ell(p, (0, -.34, .38), (.27, .34, .40))), np.maximum(-p[..., 1] - .54, p[..., 1] - .06))
    s = .035 if trainer else .012
    sole = lambda p: np.maximum(np.maximum(join_soft(.22, ell(p, (0, -.42, .70), (.33 + s, .9, .62 + s)), ell(p, (0, -.42, .06), (.29 + s, .9, .38 + s))), p[..., 1] + (.46 if trainer else .53)), -p[..., 1] - .62)
    return top, sole


def round_glasses(tube, m, ear):
    """round metal spectacles. m: middle of the left lens, ear: where the arm rests"""
    out, a, c = [], np.linspace(0, 2*np.pi, 41), rgb("#4a3a2c")
    for s in (1, -1):
        x, y, z = s*m[0], m[1], m[2]
        out.append(tube(np.stack([x + np.cos(a)*.186, y + np.sin(a)*.186, z - .10*np.clip(np.cos(a)*s, 0, 1)**2], -1), .0115, c, "gloss", 8, side=(0, 0, 1), caps=False))
        out.append(tube(np.array([(x + s*.184, y + .04, z - .10), (x + s*.27, y + .05, z - .20), (s*(ear[0] + .015), ear[1] + .01, ear[2] + .10), (s*ear[0], ear[1] - .02, ear[2] - .05)]), .0105, c, "gloss", 8))
    q = m[0] - .184
    out.append(tube(np.array([(-q, m[1] + .03, m[2]), (-q*.5, m[1] + .065, m[2] + .02), (q*.5, m[1] + .065, m[2] + .02), (q, m[1] + .03, m[2])]), .0115, c, "gloss", 8))
    return out


def glasses(tube, z):
    """thin metal frames that sit on the nose"""
    out, a, c = [], np.linspace(0, 2*np.pi, 33), rgb("#3a3230")
    for s in (1, -1):
        rim = np.stack([s*.300 + np.sign(np.cos(a))*np.abs(np.cos(a))**.8*.240, .0 + np.sign(np.sin(a))*np.abs(np.sin(a))**.8*.190, z + .02 - .10*np.abs(s*.300 + np.cos(a)*.240)**1.6], -1)
        out.append(tube(rim, .0125, c, "gloss", 7, side=(0, 0, 1), caps=False))
        out.append(tube(np.array([(s*.555, .055, z - .015), (s*.70, .055, .52), (s*.80, .03, .02)]), .0115, c, "gloss", 7))
    out.append(tube(np.array([(-.076, .030, z + .015), (0, .055, z + .035), (.076, .030, z + .015)]), .0115, c, "gloss", 7))
    return out
