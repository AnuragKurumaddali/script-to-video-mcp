"""The realistic body: its joints, its clothes, and getting up from a seat."""
import numpy as np
import pytest

from script_to_video import body, human
from script_to_video import characters as ch
from script_to_video.engine import A


@pytest.fixture(scope="module")
def elder():
    ch.CAST.clear()
    ch.cast_person("granny", body="elder", look="realistic", hair="bun", outfit="sari")
    yield ch.CAST["granny"]
    ch.CAST.clear()


def standing(c):
    s = np.linspace(0, 1, 9)[:, None]
    pose = body.Pose(c, A(0, c["hip"], 0) + s*A(0, c["neck"] - c["hip"], 0), 0., 0., 0.)
    pose.head(np.eye(3), np.eye(3))
    return pose


def limbs(pose, bend):
    """both arms and legs as they are at rest, or with the left wrist moved by `bend`"""
    J, c = pose.J, pose.c
    for g, q in ((1, ".L"), (-1, ".R")):
        go = lambda b, q=q: pose.go(pose.chest, J[b + q])
        S, e = go("upperarm01"), go("wrist") + (bend if g == 1 else 0)
        k = go("lowerarm01") if g == -1 or not np.any(bend) else ch.bone2(S, e, *c["arm"], A(.25, -.8, -.5))[0]
        y = body.unit(J["finger3-1" + q] - J["wrist" + q])
        z = np.cross(J["finger2-1" + q] - J["finger5-1" + q], y)
        z = body.unit(z*np.sign(z@(body.unit(J["finger3-3" + q] - J["finger3-2" + q]) - body.unit(J["finger3-2" + q] - J["finger3-1" + q]))))
        pose.arm(g, S, k, e, np.cross(y, z), y, z, "open")
        a = pose.hip(g)
        k, e = ch.bone2(a, A(g*.09, .08, .25), *c["leg"], A(g*.12, 0, 1))      # one step forward
        pose.leg(g, a, k, e, np.eye(3))


def test_an_unbent_body_is_the_body_at_rest(elder):
    pose, v = standing(elder), human.rest(human.key(elder))["v"]
    limbs(pose, 0)
    d = human.data()
    moving = np.array([str(b).startswith(("finger", "upperleg", "lowerleg", "foot")) for b in d["bones"]])      # fingers rest a little curled
    still = ((d["weight"]*moving[d["bone"]]).sum(1) < .01)
    want = v*elder["R"] + (A(0, elder["hip"], 0) - elder["R"]*A(0, pose.base[1], pose.base[2]))
    skin = np.isin(np.arange(len(v)), d["f_skin"])
    assert (still & skin).sum() > 5000
    assert np.abs(pose.skin(v) - want)[still & skin].max() < .001      # 1 mm


def test_knee_and_ankle_stay_in_one_piece(elder):
    pose = standing(elder)
    limbs(pose, 0)
    for a, b, j in (("upperleg02.L", "lowerleg01.L", "lowerleg01.L"), ("lowerleg02.L", "foot.L", "foot.L")):
        assert np.allclose(pose.go(pose.T[a], pose.J[j]), pose.go(pose.T[b], pose.J[j]), atol=.002)


def test_the_hand_lands_where_it_is_sent(elder):
    pose = standing(elder)
    limbs(pose, A(-.05, .10, .08))
    J = pose.J["wrist.L"]
    assert np.allclose(pose.go(pose.T["wrist.L"], J), pose.go(pose.chest, J) + A(-.05, .10, .08), atol=1e-4)
    assert np.allclose(pose.go(pose.T["lowerarm02.L"], J), pose.go(pose.T["wrist.L"], J), atol=.01)      # no gap between arm and hand


def test_clip_cuts_exactly_at_the_edge():
    p = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], float)
    t, i, j, w = body.clip(np.array([(0, 1, 2), (1, 3, 2)]), p[:, 0] - .25, 4)
    q = np.concatenate([p, p[i]*(1 - w) + p[j]*w])
    assert q[t][..., 0].max() == pytest.approx(.25)
    u, v = q[t[:, 1]] - q[t[:, 0]], q[t[:, 2]] - q[t[:, 0]]
    assert (u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]).sum()/2 == pytest.approx(.25)      # the area left, all triangles still facing the same way


def test_a_sandal_lies_under_the_whole_foot(elder):
    key = human.key(elder)
    y, arm, x = body.places(key)
    p = human.rest(key)["p"]
    foot = p[(arm < 0) & (y < -11.4) & (x > 0)]
    _, mid, w = body.sandals(key)
    assert mid[0, 2] < foot[:, 2].min() and mid[-1, 2] > foot[:, 2].max()
    assert mid[:, 1].max() < foot[:, 1].min() + .02
    k = len(w)//2
    near = foot[np.abs(foot[:, 2] - mid[k, 2]) < .1]
    near = near[near[:, 1] < foot[:, 1].min() + .15]
    assert np.abs(near[:, 0] - mid[k, 0]).max() < w[k]


@pytest.mark.parametrize("who", ["man", "woman", "child"])
def test_every_outfit_fits_and_stands_on_the_floor(who):
    from script_to_video.adults import TOPS
    for outfit in TOPS:
        for bottom in ("trousers", "shorts", "skirt") if outfit in ("shirt", "kurta") else ("trousers",):
            name = f"{who}-{outfit}-{bottom}"
            ch.cast_person(name, body=who, look="realistic", outfit=outfit, bottom=bottom)
            c = ch.CAST[name]
            v = np.concatenate([m.v for m in ch.person(name)])
            assert np.isfinite(v).all(), name
            assert abs(v[:, 1].min()) < .04, (name, v[:, 1].min())
            assert np.abs(v[:, 0]).max() < c["neck"]*.35, name                          # no cloth flying off
            del ch.CAST[name]


def test_trousers_stay_inside_a_long_top():
    """from the hem up to the hands, the hanging kurta is outside the trousers on every side"""
    ch.cast_person("ravi", body="man", look="realistic", outfit="kurta", bottom="trousers", color="#ff0000", bottom_color="#0000ff")
    hip = ch.CAST["ravi"]["hip"]
    wear = [m for m in ch.person("ravi") if m.mat == "wear"]
    kurta = min(wear, key=lambda m: len(m.v)).v                                              # the hanging sheet; the rest are whole bodies, partly hidden
    trousers = next(m for m in wear if np.asarray(m.c).reshape(-1, 3)[0, 2] > .5).v
    for y in np.linspace(kurta[:, 1].min() + .02, hip - .31, 8):
        a, b = (q[np.abs(q[:, 1] - y) < .015][:, [0, 2]] for q in (kurta, trousers))
        assert len(a) and len(b)
        assert (a.min(0) < b.min(0)).all() and (a.max(0) > b.max(0)).all(), y
    ch.CAST.clear()


def test_tied_hair_has_its_tail():
    low = {}
    for hair in ("bun", "ponytail", "pigtails"):
        ch.cast_person(hair, body="woman", look="realistic", hair=hair)
        v = ch.models(hair)["top"][0].v
        low[hair] = v[:, 1].min()
    assert low["ponytail"] < low["bun"] - .3 and low["pigtails"] < low["bun"] - .3
    assert v[v[:, 1] < -.9][:, 0].min() < -.5 and v[v[:, 1] < -.9][:, 0].max() > .5      # one on each side
    ch.CAST.clear()


@pytest.mark.parametrize("run", [False, True])
def test_a_grown_up_strides_without_sliding(run):
    """long steps, planted feet, little bobbing, and arms that swing behind the body as well as in front"""
    ch.cast_person("ravi", body="man", look="realistic", outfit="shirt", bottom="trousers")
    c, T = ch.CAST["ravi"], 4.
    D = ch.PACE[run]*T
    a, b = np.array([0., 0, 0]), np.array([D, 0, 0.])
    n = ch.steps(D, T, sum(c["leg"]), run, True)
    assert (.85 if run else .5) < D/n < (1.4 if run else .8)
    hips, hands, down = [], [], []
    for t in np.arange(1.2, 2.8, 1/48):
        p, w = ch.gait("ravi", a, b, t, 0., T, run, np.pi/2, np.pi/2, np.pi/2)
        hips.append(w["hip"])
        hands.append(w["hl"][2])
        down.append((p[0] + w["fl"][2], w["fl"][1] < c["foot"]*.62 + .001))
    assert np.ptp(hips) < (.12 if run else .07)
    assert max(hands) > .15 and min(hands) < (.12 if run else -.05)
    x, flat = np.array([q for q, _ in down]), np.array([f for _, f in down])
    assert np.abs(np.diff(x)[flat[1:] & flat[:-1]]).max() < 1e-3
    ch.CAST.clear()


def test_a_beard_grows_on_the_jaw_and_leaves_the_lips_free():
    ch.cast_person("ravi", body="man", look="realistic", facial_hair="beard")
    k = human.key(ch.CAST["ravi"])
    r = human.rest(k)
    much = human.bearded(k, "beard", r["p"])
    assert much[r["lips"] > .6].max() < .1
    assert much[r["p"][:, 1] > .1].max() == 0
    assert much[(np.abs(r["p"][:, 0]) < .1) & (r["p"][:, 1] < -.75) & (r["p"][:, 1] > -.9) & (r["p"][:, 2] > .5)].mean() > .8
    ch.CAST.clear()


def test_a_lifted_knee_stays_under_the_kurta():
    """running in a kurta: the cloth reaches further forward than the knee inside it, and is not inside out"""
    ch.cast_person("meera", body="woman", look="realistic", outfit="kurta", bottom="trousers", color="#ff0000", bottom_color="#0000ff")
    c, T, D = ch.CAST["meera"], 2., 6.
    a, b = np.array([0., 0, 0]), np.array([0., 0, D])
    for t in np.linspace(.8, 1.2, 7):
        _, w = ch.gait("meera", a, b, t, 0., T, True, 0., 0., 0.)
        w.pop("swing")
        wear = [m for m in ch.person("meera", **w) if m.mat == "wear"]
        cloth = min(wear, key=lambda m: len(m.v))
        v, n = cloth.v, cloth.n
        assert ((v - v.mean(0))*n)[:, [0, 2]].sum(1).mean() > 0
        trousers = next(m for m in wear if np.asarray(m.c).reshape(-1, 3)[0, 2] > .5).v
        for y in np.linspace(v[:, 1].min() + .16, c["hip"] + w["hip"] - .16, 5):
            q, leg = (x[np.abs(x[:, 1] - y) < .015] for x in (v, trousers))
            leg = leg[np.abs(leg[:, 0]) < .16]                          # without the hands
            assert q[:, 2].max() > np.quantile(leg[:, 2], .97) - .004, (t, y)
    ch.CAST.clear()


def test_no_knees_through_the_kurta_while_getting_up():
    from script_to_video import adults
    ch.cast_person("meera", body="woman", look="realistic", outfit="kurta", bottom="trousers")
    c = ch.CAST["meera"]
    l1, l2 = c["leg"]
    pts = np.array([[0, y, 0] for y in np.linspace(0, c["neck"] - c["hip"], 9)])
    for a in np.radians([25, 40, 50, 60, 75]):                           # the thigh from almost upright to almost level
        legs = [(np.array([x, 0., 0]), np.array([x, -l1*np.cos(a), l1*np.sin(a)]), np.array([x, -l1*np.cos(a) - l2, l1*np.sin(a)])) for x in (.09, -.09)]
        rng = np.random.default_rng(0)
        u, ts = rng.uniform(0, 2*np.pi, 4000), rng.uniform(0, 1.2, 4000)
        body = []
        for h, k, e in legs:
            o = h + (k - h)*np.minimum(ts, 1)[:, None] + (e - k)*np.maximum(ts - 1, 0)[:, None]
            r = np.interp(ts, np.linspace(0, 2, 17), c["around"])*.9
            body.append(o + np.stack([np.cos(u)*r, 0*u, np.sin(u)*r], 1))
        body = np.concatenate(body), np.concatenate([ts, ts])*.5
        v = adults.wrap(c, pts, np.array([1., 0, 0]), legs, adults.tailor, kind="kurta", top=.5, share=.58, ease=(0., .018), folds=.9, bundle=0., body=body)[0].v
        for _, k, _ in legs:
            d = v - k
            assert np.sqrt((d*d).sum(1)).min() > c["around"][8]*.85, np.degrees(a)
    ch.CAST.clear()
