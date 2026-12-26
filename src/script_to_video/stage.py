"""Directing: turns the storyboard into a timeline, and any moment of it into a picture."""
import numpy as np

from . import adults, audio, engine, places
from . import characters as ch
from . import sets as st
from .engine import A, f32, mix, place, rgb, rot, smooth
from .spec import FPS, MARKS, MAX_SECONDS, Storyboard

PI = np.pi
FACES = {  # what each feeling does to the face
    "neutral": dict(smile=.35), "happy": dict(smile=.95, cheer=.45, brow=.3), "laughing": dict(smile=1., cheer=.95, brow=.4, open=.35),
    "sad": dict(smile=-.55, angry=-.7, brow=.4, blink=.22, nod=.16), "crying": dict(smile=-.85, angry=-.9, brow=.6, blink=.45, nod=.22, open=.18),
    "angry": dict(smile=-.6, angry=.95, brow=-.5), "surprised": dict(smile=.1, brow=1.2, open=.45), "worried": dict(smile=-.3, angry=-.6, brow=.8),
    "sleepy": dict(smile=.1, blink=.62, nod=.14), "proud": dict(smile=.8, cheer=.2, nod=-.12, brow=.3)}
HOLD_SIZE = dict(backpack=.95, briefcase=.95, phone=1., cup=1., papers=.9, open_book=.9, monitor=.7, poster=.6, custom=1., ball=.8, car=1., book=1., bowl=1., banana=1., apple=1.1,
                 flower=1., gift=.9, bag=.8, heart=1.2, box=.7, lamp=.8, pot=.75, umbrella=1.05, laptop=.9, certificate=.8, trophy=.9)
# half width of what is held in both hands
WIDE = dict(gift=.11, ball=.09, box=.13, bowl=.09, pot=.10, bag=.11, book=.09, laptop=.15, papers=.10, open_book=.16, certificate=.17, trophy=.05, monitor=.25, poster=.26, desk=.5)
WAVES = ("wave", "point", "cheer", "clap", "think", "dance", "type", "write", "head_in_hands")


# --------------------------------------------------------------------------- time
def spot(where):
    """a mark or [x, z] as (x, 0, z)"""
    x, z = MARKS[where] if isinstance(where, str) else where
    return np.array([x, 0., z])


def place_in(sb, shot, where):
    """where someone stands: marks sit in the free part of each set, and nobody walks through a wall"""
    _, _, wide, front, _, _ = st.SETS[shot.set]
    p = spot(where)
    if isinstance(where, str):
        p[2] += front
    if where in ("offscreen_left", "offscreen_right"):
        p[0] = np.sign(p[0])*(.9 + 1.1*sb.width/sb.height)               # just outside the picture, whatever its shape
    p[0] = np.clip(p[0], -wide, wide)
    return p


def guess_seconds(text):
    """how long a line takes to say when there is no recording yet"""
    return max(.7, audio.weight(text)*.068)


def plan(sb: Storyboard):
    """-> {frames, shots: [{start, frames, music, lines: [{speaker, text, at, seconds, clip, lips}], sounds}], notes}, exact to the frame"""
    lines = [n for s in sb.shots for n in s.lines]
    clips, notes, cuts = [None]*len(lines), [], [None]*len(lines)
    if sb.voice and lines:
        x = audio.load(sb.voice)
        if lines[0].start is not None:
            cuts = [(n.start, n.end) for n in lines]
            if cuts != sorted(cuts) or cuts[-1][1] > len(x)/audio.SR + .05:
                raise audio.VoiceError(f"line times must go forward and stay inside the recording, which lasts {len(x)/audio.SR:.1f} seconds")
        else:
            cuts = audio.split(x, [n.text for n in lines])
        clips = [audio.trim(x[int(a*audio.SR):int(b*audio.SR)]) for a, b in cuts]
        if any(len(c) < .1*audio.SR for c in clips):
            raise audio.VoiceError("a line is shorter than a tenth of a second: check its start and end")
    elif lines:
        clips = [audio.trim(audio.load(n.voice)) if n.voice else None for n in lines]
    if any(c is None for c in clips):
        notes.append(f"{sum(c is None for c in clips)} of {len(clips)} lines have no voice recording and will be silent")
    out, frame, i = [], 0, 0
    for s in sb.shots:
        t, said = .35 if s.lines else 0., []
        for n in s.lines:
            clip = clips[i]
            d = len(clip)/audio.SR if clip is not None else guess_seconds(n.text)
            said.append(dict(speaker=n.speaker, text=n.text, at=t, seconds=d, clip=clip, cut=cuts[i],
                             lips=audio.lips(clip) if clip is not None else audio.pretend(n.text, d)))
            t += d + n.pause
            i += 1
        ends = [a.start + action_seconds(sb, s, a) + .4 for a in s.actors if a.action in ("walk", "run")]
        frames = int(np.ceil(max([t + .3, s.seconds or (0 if s.lines or ends else 3.), *ends])*FPS))
        out.append(dict(id=s.id, start=frame, frames=frames, music=s.music, lines=said))
        frame += frames
        if frame > MAX_SECONDS*FPS:
            raise ValueError(f"the video would be longer than {MAX_SECONDS//60} minutes")
    for s, info in zip(sb.shots, out):
        info["sounds"] = sounds(sb, s, info)
    return dict(frames=frame, shots=out, notes=notes)


def action_seconds(sb, shot, a):
    """how long an action lasts"""
    if a.seconds:
        return a.seconds
    if a.action in ("walk", "run"):
        who = next(c for c in sb.characters if c.id == a.who)
        way = np.linalg.norm(place_in(sb, shot, a.to) - place_in(sb, shot, a.at))
        size = {"small_child": .75, "child": .8, "elder": .75}.get(getattr(who, "body", ""), 1.) if who.kind == "person" else .8*who.size**.5
        if who.kind == "person" and ch.strides(who.body, who.outfit, sb.look):
            return float(max(.8, way/(ch.PACE[a.action == "run"]*size)))
        return float(max(.8, way/((2.3 if a.action == "run" else 1.05)*size)))
    return {"nod": 1.2, "shake_head": 1.4, "bow": 1.8, "jump": .7, "stand_up": 2.4, "sit_down": 2.4}.get(a.action, 60.)


def sounds(sb, shot, info):
    """every sound effect of a shot: (seconds, name, volume, left to right)"""
    out = [(e.at, e.sound, e.volume, 0.) for e in shot.effects]
    length = info["frames"]/FPS
    for a in shot.actors:
        c = next(c for c in sb.characters if c.id == a.who)
        t0, T = a.start, action_seconds(sb, shot, a)
        if a.action in ("walk", "run"):
            p, q, run = place_in(sb, shot, a.at), place_in(sb, shot, a.to), a.action == "run"
            way = float(np.linalg.norm(q - p))
            if way < .05:
                continue
            if c.kind == "person":
                n, name, vol = ch.steps(way, T, sum((adults if sb.look == "realistic" else ch).BODIES[c.body]["leg"])*c.height, run, ch.strides(c.body, c.outfit, sb.look)), "step", .5 if c.body in ("man", "woman") else .32
            else:
                n, name, vol = max(2, int(way/.14/c.size)), "paw", .35
            out += [(t0 + T*j/n, name, vol*(1.25 if run else 1.), float(np.clip((p + (q - p)*j/n)[0]/3, -.6, .6))) for j in range(1, n + 1)]
        if a.action == "jump":
            out += [(t, name, v, 0.) for k in range(int(max(1, (a.seconds or .7)/.7))) for t, name, v in ((t0 + k*.7, "boing", .5), (t0 + k*.7 + .55, "step", .6))]
        if a.action == "clap":
            out += [(t, "click", .5, 0.) for t in np.arange(t0 + .25, min(t0 + T, length - .2), 1/3.2)]
    if shot.light == "rain":
        out += [(t, "rain", .9, 0.) for t in np.arange(0, length, 5.)]
    if shot.light == "night":
        out += [(0., "crickets", .5, 0.)]
    return [(float(t), n, v, p) for t, n, v, p in out if t < length]


# --------------------------------------------------------------------------- acting
class Scene:
    """one shot at one moment"""

    def __init__(self, sb, tl, index, t):
        self.sb, self.shot, self.info, self.t = sb, sb.shots[index], tl["shots"][index], t
        self.clock = t + self.info["start"]/FPS                      # keeps blinking and dust going across cuts
        self.length, self.sparks = self.info["frames"]/FPS, []
        self.kind = {c.id: c for c in sb.characters}
        self.where = {a.who: self.track(a, t) for a in self.shot.actors}

    # --- where everybody is
    def track(self, a, t):
        """-> (position, height of the eyes, share of the action done)"""
        p, T = place_in(self.sb, self.shot, a.at), action_seconds(self.sb, self.shot, a)
        q = np.clip((t - a.start)/T, 0, 1)
        if a.action in ("walk", "run"):
            p = p + (place_in(self.sb, self.shot, a.to) - p)*float(ch.travel(q, a.action == "run"))
        c = ch.CAST[a.who]
        if not c["human"]:
            return p, (.42 if a.pose == "stand" else .38)*c["size"], q
        eye = c["neck"] + c["R"]
        if a.pose == "sit":
            w, fz = self.seated(a, t), self.feet_ahead(c)
            yaw = self.facing(a) if self.shot.set != "living" else float(np.clip(self.facing(a), -.35, .35))
            p, eye = self.seat(a, p) + rot("y", yaw)@A(0, 0, fz*(1 - w)), eye + (self.seat_height(c) - c["hip"])*w      # standing up, the body moves over the feet
        if a.pose == "in_bed":
            p, eye = np.array([0, 0, -1.42]), eye + .525 - c["hip"]
        if a.pose == "sleep":
            p, eye = np.array([0, 0, -1.60]), .68
        return p, eye, q

    def seat(self, a, p):
        return np.array([np.clip(p[0]*1.35, -.72, .72), 0, -1.03 if not ch.CAST[a.who]["kid"] else -.98]) if self.shot.set == "living" else p

    def seated(self, a, t):
        """1 while sitting, 0 while standing, for someone who gets up or sits down"""
        if a.action not in ("stand_up", "sit_down"):
            return 1.
        w = float(smooth((t - a.start)/action_seconds(self.sb, self.shot, a), .22, .92))
        return w if a.action == "sit_down" else 1 - w

    def feet_ahead(self, c):
        """how far the feet are in front of someone who sits"""
        return (.37 if not c["kid"] else .275) if self.shot.set == "living" else c["leg"][0]*1.05

    def seat_height(self, c):
        k = c["leg"][0]*2
        if self.shot.set == "living":
            return .475 if c["kid"] else .51
        return min(.44, .16 + k)                                     # a stool of the right size is put under them

    def speaking(self, t):
        for n in self.info["lines"]:
            if n["at"] - .1 <= t < n["at"] + n["seconds"] + .2:
                return n
        return None

    def mouth(self, who):
        for n in self.info["lines"]:
            i = int((self.t - n["at"])*100)
            if n["speaker"] == who and 0 <= i < len(n["lips"]):
                if self.sb.look == "realistic":                         # real lips glide: a soft average over a sixth of a second
                    q = n["lips"][max(0, i - 8):i + 9]
                    w = np.hanning(19)[1:-1][max(0, 8 - i):][:len(q)]
                    o, wide = (q*w[:, None]).sum(0)/w.sum()
                    return float(o)*.85, float(wide)
                return tuple(float(x) for x in n["lips"][i])
        return 0., 0.

    def gaze(self, a):
        """the point someone looks at, gliding over when it changes"""
        me, eye, _ = self.where[a.who]
        eyes, out, weight = np.array([me[0], eye, me[2]]), 0, 0
        for d, w in zip(range(-5, 6), np.hanning(13)[1:-1]):
            t = float(np.clip(self.t + d/FPS, 0, self.length))
            goal = a.look_at
            if goal is None:
                n = self.speaking(t)
                others = [b.who for b in self.shot.actors if b.who != a.who]
                goal = n["speaker"] if n and n["speaker"] in others else others[0] if n and n["speaker"] == a.who and others else None
            if goal in (None, "camera"):
                ahead = goal is None and a.action in ("walk", "run") and a.start - .1 < t < a.start + action_seconds(self.sb, self.shot, a)
                v = place_in(self.sb, self.shot, a.to) - place_in(self.sb, self.shot, a.at) if ahead else np.array([-me[0]*.35, -.02, 3.])
            else:
                b = next(b for b in self.shot.actors if b.who == goal)
                p, h, _ = self.track(b, t)
                v = np.array([p[0], h, p[2]]) - eyes
            if goal not in (None, "camera") and v[1] < 0 and ch.CAST[a.who]["human"]:
                v[1] *= .35                                          # look down mostly with the eyes, so the mouth stays in view
            v = v/max(np.linalg.norm(v), 1e-3) + np.array([0, 0, 0 if goal in (None, "camera") else .5 if self.shot.camera.framing == "wide" else 1.])      # like on a stage: never quite turned away from the audience
            out, weight = out + v*w, weight + w
        return tuple(eyes + out/weight*2)

    def facing(self, a):
        """the direction the body stands in"""
        if a.facing != "auto":
            return {"camera": 0., "left": -1.25, "right": 1.25, "away": PI}[a.facing]
        me = place_in(self.sb, self.shot, a.to if a.to is not None else a.at)
        others = [place_in(self.sb, self.shot, b.to if b.to is not None and b.action in ("walk", "run") else b.at) for b in self.shot.actors if b.who != a.who]
        if not others:
            return 0.
        v = np.mean(others, 0) - me
        return float(np.clip(np.arctan2(v[0], abs(v[2]) + .6)*.75, -.75, .75))      # turned to the others, still open to the camera

    # --- poses
    def actor(self, a):
        return self.person(a) if ch.CAST[a.who]["human"] else self.animal(a)

    def walk(self, a, c, face):
        """walk or run with planted feet, turning at both ends"""
        p, q = place_in(self.sb, self.shot, a.at), place_in(self.sb, self.shot, a.to)
        run, t0 = a.action == "run", a.start
        T = action_seconds(self.sb, self.shot, a)
        t1, way = t0 + T, float(np.arctan2(q[0] - p[0], q[2] - p[2]))
        near = lambda x: way + (x - way + PI) % (2*PI) - PI
        y0, y1, turn = near(face), near(face), min(.45, T*.3)
        if a.at in ("offscreen_left", "offscreen_right"):
            y0 = way
        if a.to in ("offscreen_left", "offscreen_right"):
            y1 = way
        yaw = way + (y0 - way)*(1 - smooth(self.t, t0 - .20, t0 + turn*.7)) + (y1 - way)*smooth(self.t, t1 - turn, t1 + .22)
        if np.linalg.norm(q - p) < .05:
            return q, float(face), {}
        if not c["human"]:
            return self.where[a.who][0], float(yaw), {}
        pos, w = ch.gait(a.who, p, q, self.t, t0, t1, run, float(yaw), float(y0), float(y1))
        return pos, float(yaw), w

    def person(self, a):
        c, t, seed = ch.CAST[a.who], self.t, sum(map(ord, a.who)) % 97
        f, (o, wide) = FACES[a.emotion], self.mouth(a.who)
        n = self.speaking(t)
        talking = bool(n) and n["speaker"] == a.who                  # also in the short pauses between words, so the hands stay calm
        say = float(smooth(t, n["at"], n["at"] + .4)*(1 - smooth(t, n["at"] + n["seconds"] - .3, n["at"] + n["seconds"] + .1))) if talking else 0.
        whole = c.get("anatomy")
        face = self.facing(a)
        pos, _, q = self.where[a.who]
        kw, out = dict(pos=tuple(pos), yaw=face), []
        reach, up = sum(c["arm"]), lambda x, y, z: (x*reach, c["sh"] + y*reach, z*reach)       # hands, measured from the shoulders in arm lengths
        T = action_seconds(self.sb, self.shot, a)
        slow = min(.65, T*.3) if whole else .3                       # a hand takes its time to come down
        k = float(smooth(t, a.start, a.start + max(.35, slow*.8))*(1 - smooth(t, a.start + T - slow, a.start + T)))
        if a.action in ("type", "write"):                             # at the desk from the first picture on: hands never pass through the wood
            k = 1.
        side, swing = c["w"]/reach, 0.
        if a.action in ("walk", "run"):
            pos, yaw, w = self.walk(a, c, face)
            swing = w.pop("swing", 0.)
            kw.update(w, pos=tuple(pos), yaw=yaw)
        hang = lambda g: np.array(up(g*(side + .16), -.93, .06))
        hands = {1: kw.get("hl"), -1: kw.get("hr")}
        palms, dirs, grips = {1: None, -1: None}, {1: None, -1: None}, {1: "open", -1: "open"}
        if swing:                                                    # relaxed fingers on the way
            grips = {g: ("open", "fist" if a.action == "run" else "rest", min(swing, 1.)) for g in (1, -1)}
        lean, roll, hip, squash, lift, nod, shake = kw.get("lean", 0.), kw.get("side", 0.), kw.get("hip", 0.), 1., 0., 0., 0.
        if a.pose == "sit":
            h = self.seat_height(c)
            wide_ = c["body"][0]*.62
            knee = c["leg"][0]
            on_sofa = self.shot.set == "living"
            w = self.seated(a, t)
            hip = (h - c["hip"])*w
            ankle = c["foot"]*.62
            fz = self.feet_ahead(c)
            fy = ankle if whole else max(ankle, h - knee*.98 - (0 if on_sofa else .02))
            kw.update(fl=(wide_, fy, fz*w), fr=(-wide_, fy, fz*w))
            hands = {g: np.array((g*(wide_ + .01), h + (c["lap"] if whole else .158 if c.get("real") else .075), knee*(.50 if c.get("real") else .62))) for g in (1, -1)}
            if w < 1:
                hands = {g: mix(hang(g) + A(0, hip, 0), hands[g] + A(0, hip - (h - c["hip"]), 0)*.5, w) for g in (1, -1)}
                u = float(np.clip((t - a.start)/action_seconds(self.sb, self.shot, a), 0, 1))
                lean += .62*np.sin(PI*(u if a.action == "stand_up" else 1 - u)**.75)**1.5       # the weight goes forward first
                nod -= .30*np.sin(PI*u)**1.5
            if whole and a.holding is None:                          # palms down on the lap, open and half up while talking
                e = say if a.action == "idle" else 0.
                turn_ = lambda lap, free, air: mix(mix(A(*free), A(*lap), w), A(*air), e if g == 1 else 0.)      # the right hand stays on the lap
                for g in (1, -1):
                    palms[g] = turn_((0, -1, .1), (-g, 0, .25), (-g*.75, .55, .1))
                    dirs[g] = turn_((-g*.25, -.16, 1), (0, -1, .10), (-g*.10, .30, 1))
            elif c.get("real") and a.action == "idle" and a.holding is None and not talking:      # palms down on the lap
                palms, dirs = {1: (0, -1, .1), -1: (0, -1, .1)}, {g: (-g*.25, -.16, 1) for g in (1, -1)}
            if on_sofa:
                kw["yaw"] = float(np.clip(face, -.35, .35))
            else:
                s = h - (.075 if whole else .06)
                pos = pos - rot("y", kw["yaw"])@A(0, 0, fz*(1 - w))
                modern = self.shot.set in places.MODERN
                out += place(places.prop("chair" if modern else "stool"), tuple(pos), rot("y", kw["yaw"]), (1., s/(.46 if modern else .42), 1.))
        if a.pose == "in_bed":
            hip, reach_z = .525 - c["hip"], sum(c["leg"])*.95
            kw.update(yaw=0., fl=(.06, .50, reach_z), fr=(-.06, .50, reach_z), shoes=(0, 0), hat=False)
            hands = {g: np.array(up(g*(side*.8), -.62, .62)) for g in (1, -1)}
            out += quilt(reach_z)
        # --- what the arms and the body do
        if talking and a.action == "idle" and a.holding is None and a.pose != "in_bed":
            for g in (1, -1):                                     # people talk with their hands
                s = .5 + .5*np.sin(t*2.3 + seed + g)
                rest = hang(g) if hands[g] is None else hands[g]
                hands[g] = mix(rest, np.array(up(g*(side + (.04 if whole else .22)), -.50 + .16*s, .55)), say*(.85 if g == 1 else 0. if whole and a.pose == "sit" else .45))
        if a.action in WAVES:
            swing, beat = np.sin(t*9), np.sin(t*5.5)
            desk = .81 - hip if a.pose == "sit" else c["sh"] - .55*reach
            goal = {
                "wave": {-1: up(-(side + .40) + .16*swing, .30, .32)},
                "point": {-1: up(-(side + .10), .02, .92)} if a.look_at is None or self.where.get(a.look_at, (pos,))[0][0] <= pos[0] else {1: up(side + .10, .02, .92)},
                "cheer": {g: up(g*(side + .32), .82 + .06*swing, .12) for g in (1, -1)},
                "clap": {g: up(g*(.10 + .16*abs(np.sin(t*PI*3.2))), -.18, .66) for g in (1, -1)},
                "think": {-1: (-.045, c["neck"] - .062, c["R"]*1.34) if whole else (-.02, c["neck"] + c["R"]*.02, c["R"]*1.02), 1: up(.10, -.52, .42)},
                "dance": {g: up(g*(side + .42), .10 + .50*g*beat, .30) for g in (1, -1)},
                "type": {g: (g*.10, desk + .012*np.sin(t*17 + g*2), .62*reach) for g in (1, -1)},
                "write": {-1: (-.10 + .035*np.sin(t*2.1), desk + .008*np.sin(t*19), .62*reach), 1: (.15, desk, .56*reach)},
                "head_in_hands": {g: (g*c["R"]*.70, c["neck"] + (-.05 if whole else c["R"]*.30), c["R"]*.95) for g in (1, -1)}}[a.action]
            if whole and a.pose == "sit" and a.action == "think":
                goal.pop(1)                                      # the other hand stays on the lap
            for g, h in goal.items():
                hands[g] = mix(hang(g) if hands[g] is None else hands[g], np.array(h), k)
            if a.action in ("wave", "cheer") and k > .5:
                for g in goal:
                    palms[g], dirs[g] = (0, 0, 1), (g*.12 - (.5*swing if a.action == "wave" else 0), 1, .1)
            if a.action == "think":
                grips[-1], shake, nod = "grip", .10*k*np.sin(t*1.3), -.08*k
                if whole:                                         # the fist turns up under the chin
                    shake, nod, over = shake*.3, 0., A(0, 0, .8*np.sin(PI*k))
                    dirs[-1], palms[-1] = mix(A(0, -1, .10), A(.32, 1, -.10), k) + over, mix(A(1, 0, .25), A(.35, .10, -1), k)
            if a.action in ("type", "write"):
                nod += .16*k
                lean += .10*k
                grips[-1] = "grip" if a.action == "write" else "open"
            if a.action == "head_in_hands":
                nod += .30*k
                lean += .18*k
                shake = .06*k*np.sin(t*1.1)
                for g in goal:
                    palms[g], dirs[g] = (-g, 0, -.4), (0, 1, .1)
            if a.action == "dance":
                roll, squash, hip = roll + .16*k*beat, 1 + .035*k*np.sin(t*11), hip - .02*k*abs(beat)
        if a.action == "nod":
            nod = .22*k*np.sin((t - a.start)*2*PI*1.7)
        if a.action == "shake_head":
            shake = .42*k*np.sin((t - a.start)*2*PI*1.6)
        if a.action == "bow":
            lean += .75*k
            nod += .2*k
        if a.action == "jump":
            u = (t - a.start)/.7
            hops = max(1, int((a.seconds or .7)/.7))
            if 0 <= u < hops:
                u %= 1
                fly = 4*u*(1 - u)
                lift = .30*c["hip"]/.36*fly**1.1 if c["kid"] else .20*fly
                squash = 1 + .10*fly - .16*np.exp(-min(u, 1 - u)*16)
                for g in (1, -1):
                    hands[g] = np.array(up(g*(side + .40), -.35 + .9*fly, .2))
                kw.update(fl=(c["body"][0]*.7, c["foot"]*.62 + .10*fly*c["hip"], -.05*fly), fr=(-c["body"][0]*.7, c["foot"]*.62 + .04*fly*c["hip"], .06*fly))
        if a.holding and a.pose != "sleep":
            size = HOLD_SIZE.get(a.holding, .5)
            thing = places.prop(a.holding, a.holding_color or "", "", a.holding_object)
            half = WIDE.get(a.holding, .035)*(1 if c["kid"] else 1.1)
            if a.holding == "custom":
                half = min(.28, max(float(np.abs(m.v[:, 0]).max()) for m in thing)*size)
            low_hand = a.holding in ("briefcase", "backpack")
            one = low_hand or a.holding in ("umbrella", "flower", "apple", "banana", "heart", "car", "lamp", "phone", "cup") or half < .04
            y, z = -.55 + .02*np.sin(t*2), .72
            spot_ = np.array(up(0, y, z))
            if one:
                spot_ = np.array(up(side + .10, -.93, .06) if low_hand else up(side*.9 + .1, -.30 if a.holding == "umbrella" else y, .62))
                hands[1] = spot_
            else:
                for g in (1, -1):
                    hands[g] = spot_ + np.array([g*(half + .02), .02, -.01])
            grips[1] = grips[-1] if not one and a.action == "think" else "grip"
            if not one:
                grips[-1] = "grip"
            low, tilt = .06 if one else .10*size, np.eye(3)
            if whole and not one:                                 # hands follow the shape: flat things lie on both palms, others are held at the sides
                v = np.concatenate([m.v for m in thing])*size
                lo, hi = v.min(0), v.max(0)
                flat = hi[1] - lo[1] < .07
                tilt = rot("x", -.70) if flat else tilt           # a page leans towards the reader
                spot_ = np.array(up(0, -.36 + .02*np.sin(t*2), .74 if flat else .66))      # in front of the chest
                foot_ = spot_ + A(0, -low, .035)
                for g in (1, -1):
                    if flat:
                        wrist, dirs[g], palms[g] = A(g*(hi[0] + .012), lo[1] - .030, (lo[2] + hi[2])/2 - .070), tilt@A(-g*.55, -.06, .85), tilt@A(-g*.10, 1, 0)
                    else:
                        wrist, dirs[g], palms[g] = A(g*(hi[0] + .024), (lo[1] + hi[1])*.45, (lo[2] + hi[2])/2 - .085), A(-g*.12, .05, 1), A(-g, .15, 0)
                    hands[g], grips[g] = foot_ + tilt@wrist, "hold" if flat else "open"
            if a.holding == "umbrella":
                low = .20
            if low_hand:
                low = dict(briefcase=.31, backpack=.45)[a.holding]*size
            Ry = rot("y", kw["yaw"])
            base_ = A(*kw["pos"]) + A(0, hip if a.pose != "stand" else 0, 0)
            out += place(thing, base_ + Ry@A(*(spot_ + np.array([0, lift - low, .035]))), Ry@tilt, size)
            if a.pose != "stand":
                for g in (1, -1):
                    if hands[g] is not None and (g == 1 or not one):
                        hands[g] = np.array(hands[g]) + np.array([0, hip, 0])
        elif a.pose != "stand" and (a.action in WAVES or talking):
            for g in (1, -1):                                     # shoulders are lower when sitting
                if hands[g] is not None:
                    rest = np.array((g*(c["body"][0]*.62 + .01), c["hip"] + hip + (c["lap"] if whole else .075), c["leg"][0]*(.50 if whole else .62)))
                    w = np.clip(np.linalg.norm(np.array(hands[g]) - rest)/.12, 0, 1)
                    hands[g] = np.array(hands[g]) + np.array([0, hip*w, 0])
        # --- the face
        breath = np.sin(t*2.1 + seed)
        h = kw.pop("head", (0, 0, 0))
        head = (h[0] + .025*np.sin(t*1.1 + seed) + shake, h[1] - o*.05 + .015*np.sin(t*1.7 + seed) + nod + f.get("nod", 0),
                h[2] + .02*np.sin(t*.9 + seed*2) + .05*np.sin(t*3.1)*say + (.10*np.sin(t*2.2) if a.emotion == "laughing" else 0))
        blink = max(f.get("blink", 0.), ch.blinking(self.clock, seed))
        mouth = (min(max(o*1.15, f.get("open", 0)*(1 - .7*say)*(.8 + .2*np.sin(t*9))), 1), wide)
        looks = dict(at=self.gaze(a), mouth=mouth, smile=f["smile"]*(1 - .35*min(o, 1)), blink=blink, cheer=f.get("cheer", 0.), brow=f.get("brow", 0.) + .25*o, angry=f.get("angry", 0.), breath=breath)
        if a.pose == "sleep":
            H = A(0, .56, -1.60 + c["neck"] - c["hip"] + c["R"]*1.9)
            R = np.stack([A(1, 0, 0), A(0, .10, -.995), A(0, .995, .10)], 1)
            looks.update(at=None, blink=1., cheer=0., mouth=(.06 + .05*breath, 0), smile=.3)
            out += sleeping_cover(c, H, breath)
            return out + ch.person(a.who, frame=(R, H), shoes=(0, 0), hat=False, head=(.10, .42, .06), **looks)
        kw.update(hip=hip, lean=lean, side=roll, squash=squash, hl=hands[1] if hands[1] is None else tuple(hands[1]), hr=hands[-1] if hands[-1] is None else tuple(hands[-1]),
                  palm=(palms[1], palms[-1]), hdir=(dirs[1], dirs[-1]), grip=(grips[1], grips[-1]), pos=(kw["pos"][0], kw["pos"][1] + lift, kw["pos"][2]))
        if a.emotion == "crying":
            self.tears(kw, c, hip)
        return out + ch.person(a.who, head=head, **kw, **looks)

    def tears(self, kw, c, hip):
        for i in range(6):
            u, g = (self.t*.9 + i/6) % 1, 1 if i % 2 else -1
            p = A(*kw["pos"]) + rot("y", kw["yaw"])@A(g*c["R"]*.42, c["neck"] + hip + c["R"]*(.72 - u*1.1), c["R"]*1.08)
            self.sparks.append((p, .008*(1 + c["R"]), (1.1, 1.5, 2.), .85*np.sin(u*PI)))

    def animal(self, a):
        c, t, seed = ch.CAST[a.who], self.t, sum(map(ord, a.who)) % 97
        f, (o, _) = FACES[a.emotion], self.mouth(a.who)
        pos, _, q = self.where[a.who]
        yaw, kw, lift = self.facing(a), {}, 0.
        if a.action in ("walk", "run") and self.t > a.start - .2:
            p, yaw, _ = self.walk(a, c, yaw)
            gone = float(np.linalg.norm(pos - place_in(self.sb, self.shot, a.at)))/c["size"]
            still = float(smooth(q, 0, .06)*(1 - smooth(q, .94, 1.)))
            kw = ch.trot(gone, (1. if a.action == "run" else .65)*still)
        elif a.pose == "sit":
            kw = dict(ch.SIT)
        if a.action in ("jump", "cheer", "dance") and t > a.start:
            u = ((t - a.start)/.6) % 1
            if a.action != "jump" or t - a.start < (a.seconds or .6):
                lift = .22*4*u*(1 - u)
        k = float(smooth(t, a.start, a.start + .3))
        head = (.05*np.sin(t*1.3 + seed) + (.4*k*np.sin(t*10) if a.action == "shake_head" else 0), f.get("nod", 0.)*1.5 + (.2*k*np.sin(t*10) if a.action == "nod" else 0), .08*np.sin(t*1.7 + seed))
        joy = a.emotion in ("happy", "laughing", "proud")
        ears = kw.pop("ears", 0.) + (.30 if a.emotion == "surprised" else -.1 if a.emotion in ("sad", "crying") else 0) + .05*np.sin(t*3)
        return ch.animal(a.who, (pos[0], lift, pos[2]), yaw, head=head, at=self.gaze(a), ears=ears, jaw=min(1., o*.9 + (.18 if joy else 0)), tongue=.25 if joy else 0.,
                         wag=t*12 if joy else np.sin(t*1.5)*.4, blink=max(f.get("blink", 0.), ch.blinking(self.clock, seed)), cheer=f.get("cheer", 0.)*.6, brow=f.get("brow", 0.), **kw)

    # --- camera
    def camera(self, aspect):
        """frames the people in any picture shape: as near as possible while everything still fits both ways"""
        cam = self.shot.camera
        _, inside, wide, front, _, _ = st.SETS[self.shot.set]
        people = [a for a in self.shot.actors if cam.focus in (None, a.who)]
        lo, hi, z = [], [], []
        for a in people:
            c = ch.CAST[a.who]
            tall = c["R"]*(2.45 if c["hat"] in ("none", "cap") else 3.) if c["human"] else (.34 + (.12 if c["ears"] == "long" else 0))*c["size"]
            spots = [self.where[a.who]] if cam.move == "follow" or cam.framing != "wide" and a.action not in ("stand_up", "sit_down") else [self.track(a, 0.), self.track(a, 1e3)]
            on = [s for s, w in zip(spots, (a.at, a.to)) if w not in ("offscreen_left", "offscreen_right")] if len(spots) == 2 else spots      # both ends of the way
            for p, eye, _ in on or spots[-1:]:
                top = eye + tall*.62
                half = {"wide": .52 if cam.move == "follow" else .34, "medium": .30, "close": .165 if self.sb.look == "realistic" else .24}[cam.framing]
                half = .50 if a.holding == "umbrella" and cam.framing != "close" else half*(1. if c["human"] else 1.1*c["size"])
                if c.get("anatomy") and a.action in ("wave", "cheer", "point", "dance") and cam.framing == "medium":
                    half += .16                                  # real arms reach further
                low = {"wide": 0., "medium": eye - max(.38, c["neck"]*.42) if c["human"] else 0., "close": eye - tall*.72}[cam.framing]
                if a.pose in ("in_bed", "sleep"):
                    low, half = min(low, .35), max(half, .45)
                lo.append((p[0] - half, max(low, 0.)))
                hi.append((p[0] + half, top + (0 if cam.framing == "close" else .45 if a.holding == "umbrella" else .30 if a.action in ("cheer", "jump") else 0)))
                z.append(p[2] + (.45 if c.get("anatomy") and a.pose == "sit" and cam.framing != "close" else 0))      # the knees come nearer than the face
        if not people:
            lo, hi, z = [(-1.1, 0.)], [(1.1, 1.9)], [-.8]
        for p in self.shot.props if cam.focus is None and cam.framing == "wide" else ():
            x = place_in(self.sb, self.shot, p.at)
            lo.append((x[0] - .15*p.size, 9.))
            hi.append((x[0] + .15*p.size, 0.))
        (x0, y0), (x1, y1) = np.min(lo, 0), np.max(hi, 0)
        near = max(z)
        margin = {"wide": 1.16, "medium": 1.10, "close": 1.10}[cam.framing]
        w, h = (x1 - x0)*margin, (y1 - y0)*margin
        lens = np.tan(np.radians(17.))                               # half the angle across the short side
        ty, tx = (lens/aspect, lens) if aspect < 1 else (lens, lens*aspect)
        dist = max(h/2/ty, w/2/tx, 1.15)
        far = (3.25 if inside else 5.2) - near                       # stay inside the room and open the lens instead
        q = float(smooth(self.t, 0, self.length))
        zoom = {"push_in": 1.06 - .12*q, "pull_out": .94 + .12*q}.get(cam.move, 1.)
        pan = {"pan_left": .16 - .32*q, "pan_right": -.16 + .32*q}.get(cam.move, 0.)*(x1 - x0 + .5)
        d = min(dist, far)
        if cam.framing == "close" and self.sb.look == "realistic":      # a portrait lens: step back and let the face fill the picture
            d, ty = min(max(dist, 1.7), far), 0.
        ty = max(h/2/d, w/2/d/aspect, ty)*zoom
        cx, cy = (x0 + x1)/2 + pan, (y0 + y1)/2 + h*.02
        turn, rise = {"front": (.07, .10), "left": (-.50, .10), "right": (.50, .10), "low": (.05, -.22), "high": (.08, .42)}[cam.angle]
        if any(a.pose == "sleep" for a in people):               # look down at a sleeper from beside the bed
            turn, rise, cy = .62, .62, cy - .12
        eye = np.array([cx + d*np.sin(turn), max(.16, cy + d*np.sin(rise)), near + d*np.cos(turn)])
        if inside:
            eye[0], eye[1] = np.clip(eye[0], -wide - .1, wide + .1), min(eye[1], 2.3)
        return engine.Camera(eye, (cx, cy, near - .05), float(np.degrees(2*np.arctan(ty))), dof={"wide": .10, "medium": .22, "close": .32}[cam.framing])

    def dust(self, cam, night):
        """motes in the light, drifting through whatever the camera looks at"""
        r, T = np.random.default_rng(5), self.clock
        far, k = float(np.linalg.norm(cam.at - cam.eye)), np.tan(np.radians(cam.fov)/2)
        quiet = self.sb.look == "realistic"
        for i in range(20 if quiet else 60):
            z, a, b, f, v = r.uniform(.45, 1.35)*far, r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(0, 6), r.uniform(.6, 1.4)
            b = (b + 1 + T*.022*v) % 2 - 1
            p = cam.eye + cam.R[2]*z + cam.R[0]*(a*k*z + .05*np.sin(T*.35*v + f)) + cam.R[1]*(b*k*1.05*z)
            self.sparks.append((p, z*k*(.0042 if i % 6 or quiet else .011)*v, (.9, .95, 1.5) if night else (2.4, 1.6, .75), (.25 if quiet else .62 if i % 6 else .20)*(.6 + .4*np.sin(T*1.3*v + f))))

    def build(self, aspect):
        s = self.shot
        make, inside = st.SETS[s.set][:2]
        meshes = list(make(s.wall_color, s.floor_color, s.light)) + (st.door() if s.set == "living" else [])
        for p in s.props:
            x = place_in(self.sb, s, p.at)
            meshes += place(places.prop(p.kind, p.color or "", p.text, p.object), (x[0], p.height, x[2]), rot("y", np.radians(p.turn)), p.size)
        for a in s.actors:
            meshes += self.actor(a)
        cam = self.camera(aspect)
        if s.light == "rain" and not inside:
            meshes += rain(self.t)
        elif s.light != "rain":
            self.dust(cam, s.light == "night")
        faces = None
        if self.sb.look == "realistic":                          # the box around the heads
            heads = [m.v.mean(0) for m in meshes if m.mat == "face" and np.ptp(m.v[:, 1]) < .5]
            heads += [A(p[0], eye, p[2]) for who, (p, eye, _) in self.where.items() if ch.CAST[who].get("anatomy")] or ([] if heads else [cam.at])
            lo, hi = np.min(heads, 0), np.max(heads, 0)
            faces = (tuple((lo + hi)/2), float(min(max(.40, np.linalg.norm(hi - lo)/2 + .30), 1.4)))
        return meshes, places.light(s.set, s.light, self.clock, faces), cam


# --------------------------------------------------------------------------- things only some shots need
def quilt(length):
    """the blanket over someone sitting up in bed"""
    foot = min(0., -1.42 + length + .25)
    y, z = [.72, .66, .64, .52, .475, .475], [-1.27, -1.18, -1.02, -.80, mix(-.8, foot, .5), foot]
    return st.sheet([(0, b, c) for b, c in zip(y, z)], 1.20, "#c9652b", folds=.012, droop=.20, stripe="#f3dcae", seed=2)


def sleeping_cover(c, H, breath):
    """a blanket from the chest to the feet of a sleeper"""
    top, foot = float(H[2]) - (c["sh"] - c["hip"])*.55, min(.10, float(H[2]) + sum(c["leg"]) + .30)
    y = .545 + c["body"][1] + .035 + .006*breath
    z = np.linspace(top, foot, 7)
    return st.sheet([(0, y + q, b) for q, b in zip((-.02, .02, .01, -.01, .0, .09, -.02), z)], 1.12, "#c9652b", folds=.014, droop=.22, stripe="#f3dcae", seed=2)


def rain(t, n=420):
    r = np.random.default_rng(6)
    x, z, f, v = r.uniform(-4, 4, n), r.uniform(-4, 3, n), r.random(n), r.uniform(5, 7, n)
    b = np.stack([x, 3.4 - ((t*v/3.4 + f) % 1)*3.4, z], 1)
    w, tail = A(.0022, 0, 0), A(-.01, .15, 0)
    V, q = np.stack([b - w, b + w, b + w + tail, b - w + tail], 1).reshape(-1, 3), np.arange(n)[:, None]*4
    return [engine.Mesh(V, np.broadcast_to(A(0, 0, 1), V.shape), rgb("#c4d2e0")*.8, np.concatenate([q + [0, 1, 2], q + [0, 2, 3]]), "glow", shadow=False)]


# --------------------------------------------------------------------------- pictures
def cast(sb):
    """registers the characters of a storyboard. One storyboard per process: shapes are cached by id"""
    ch.CAST.clear()
    places.OBJECTS = {o.id: places.custom(o.parts) for o in sb.objects}
    for c in sb.characters:
        d = c.model_dump(exclude={"kind", "id"})
        if c.kind == "person":
            d["look"] = sb.look
        (ch.cast_person if c.kind == "person" else ch.cast_animal)(c.id, **d)


def render_frame(sb, tl, index, t, width=None, height=None):
    """the picture of shot number `index` at t seconds, as a (height, width, 3) array of bytes"""
    W, H = width or sb.width, height or sb.height
    W8, H8 = -(-W//8)*8, -(-H//8)*8                                  # the renderer works in blocks of 8 pixels
    scene = Scene(sb, tl, index, t)
    meshes, light, cam = scene.build(W8/H8)
    img = engine.finish(engine.render(meshes, cam, light, W8, H8, scene.sparks), real=sb.look == "realistic")
    y, x = (H8 - H)//2, (W8 - W)//2
    img = img[y:y+H, x:x+W]
    now = tl["shots"][index]["start"]/FPS + t
    fade = min(smooth(now, -.02, .5), 1 - smooth(now, tl["frames"]/FPS - .7, tl["frames"]/FPS - .04)) if tl["frames"] > 3*FPS else 1.
    return (img.astype(f32)*fade).astype(np.uint8)

