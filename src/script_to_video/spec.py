"""The storyboard: everything a video needs, as checked data. Unknown fields and out-of-range values are refused."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Color = Annotated[str, Field(pattern=r"^#[0-9a-fA-F]{6}$", description="hex colour such as #c8372d")]
Name = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,31}$", description="short id: small letters, digits, underscore")]
Spot = Annotated[
    str | tuple[Annotated[float, Field(ge=-3.6, le=3.6)], Annotated[float, Field(ge=-1.2, le=1.6)]],
    Field(description="a mark (far_left, left, center, right, far_right, back_left, back, back_right, front, offscreen_left, "
          "offscreen_right) or [x, z] in metres: x to the right of the picture, z towards the camera"),
]
MARKS = {"far_left": (-1.2, 0), "left": (-.45, 0), "center": (0, 0), "right": (.45, 0), "far_right": (1.2, 0), "back_left": (-.7, -.55),
         "back": (0, -.55), "back_right": (.7, -.55), "front": (0, .5), "offscreen_left": (-9, 0), "offscreen_right": (9, 0)}
Size = Annotated[float, Field(gt=0, le=6)]
Place = Annotated[float, Field(ge=-6, le=6)]
Turn = Annotated[float, Field(ge=-360, le=360)]
Emotion = Literal["neutral", "happy", "laughing", "sad", "crying", "angry", "surprised", "worried", "sleepy", "proud"]
Mood = Literal["none", "happy", "playful", "warm", "lullaby", "sad", "hopeful", "inspiring", "tense"]
SetName = Literal["living", "bedroom", "kitchen", "room", "garden", "field", "office", "classroom", "library", "study", "hall", "street"]
PropKind = Literal["ball", "car", "book", "bowl", "banana", "apple", "flower", "gift", "umbrella", "bag", "pot", "plant", "lamp", "table",
                   "sofa", "stool", "tree", "rock", "box", "heart", "sign", "desk", "chair", "laptop", "monitor", "phone", "papers", "open_book", "certificate",
                   "poster", "trophy", "backpack", "cup", "briefcase", "clock", "whiteboard", "bookshelf", "podium", "bench", "door", "custom"]
Sound = Literal["boing", "plop", "pop", "bubble", "click", "bell", "ding", "clink", "twinkle", "whoosh", "cloth", "thump", "puff", "rain",
                "door", "slurp", "lick", "sniff", "whine", "woof", "squeak", "zip", "oops", "tick", "sigh", "bubbling", "crickets", "birds"]
FPS = 24
MAX_SECONDS = 600


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Person(Model):
    """A human character."""
    kind: Literal["person"] = "person"
    id: Name
    body: Literal["small_child", "child", "teen", "woman", "man", "elder"] = "child"
    height: float = Field(1., ge=.85, le=1.15, description="1 = usual height for that body")
    build: Literal["slim", "average", "plump"] = "average"
    skin: Color = "#dba27c"
    eyes: Color = "#5a3a22"
    hair: Literal["short", "neat", "bob", "long", "bun", "high_bun", "ponytail", "pigtails", "bald"] = "short"
    hair_color: Color = "#33211b"
    facial_hair: Literal["none", "moustache", "beard"] = "none"
    outfit: Literal["tshirt", "shirt", "vest", "hoodie", "kurta", "dress", "robe", "sari", "wide_sari", "sweater", "blazer"] = Field(
        "tshirt", description="blazer: an open jacket over a shirt. sweater and blazer belong to the realistic look")
    bottom: Literal["shorts", "trousers", "skirt"] = Field("trousers", description="worn with tshirt, shirt, vest, hoodie, kurta, sweater and blazer")
    tie: bool = Field(False, description="with the blazer, in the bottom_color")
    color: Color = Field("#dd9a2c", description="main colour of the outfit (for vest: the shirt)")
    trim: Color = Field("#f3e4c6", description="collar, border, hood lining; the knitted vest itself; the blouse of a sari; the shirt under a blazer")
    bottom_color: Color = Field("#4a6a94", description="shorts, trousers or skirt; the blouse of a wide_sari")
    shoe_color: Color = "#5a3a28"
    shoe: Literal["auto", "sneakers", "strap", "sandals", "plain"] = "auto"
    hat: Literal["none", "cap", "straw_hat", "turban", "crown"] = "none"
    hat_color: Color = "#c8372d"
    lashes: bool = False
    lip_color: Color | None = None
    accessories: list[Literal["glasses", "earrings", "bangles", "flowers", "bindi"]] = Field([], max_length=5)


class Animal(Model):
    """A four-legged character. It can talk, too."""
    kind: Literal["animal"]
    id: Name
    species: Literal["dog", "cat", "fox", "rabbit", "bear", "lion"] = "dog"
    size: float = Field(1., ge=.6, le=2.2, description="1 = a small dog; a lion or bear looks right at about 1.8")
    fur: Color = "#c98544"
    belly: Color = "#f7e4c4"
    ear_color: Color | None = Field(None, description="ears, and the mane of a lion")
    collar: Color | None = None


class Actor(Model):
    """One character in one shot. One action per shot: for the next action, start a new shot."""
    who: Name
    at: Spot = "center"
    pose: Literal["stand", "sit", "in_bed", "sleep"] = Field("stand", description="sit: on the sofa in the living set, on an office chair in modern places, otherwise on a stool; animals sit "
                                                             "on the floor. in_bed and sleep need the bedroom set")
    action: Literal["idle", "walk", "run", "wave", "point", "cheer", "jump", "clap", "think", "nod", "shake_head", "bow", "stand_up", "sit_down", "dance", "type", "write",
                    "head_in_hands"] = Field("idle", description="type and write: hands on a desk standing in front of the person")
    to: Spot | None = Field(None, description="where walk or run ends")
    start: float = Field(.2, ge=0, le=60, description="when the action starts, in seconds from the start of the shot")
    seconds: float | None = Field(None, gt=.2, le=60, description="how long the action lasts; walking picks a natural speed when empty")
    emotion: Emotion = "neutral"
    look_at: str | None = Field(None, description="id of a character, or 'camera'. Empty: at whoever is speaking")
    facing: Literal["auto", "camera", "left", "right", "away"] = "auto"
    holding: PropKind | None = None
    holding_color: Color | None = None
    holding_object: Name | None = Field(None, description="with holding = custom: the id of an object")


class Part(Model):
    """One simple shape of an object. at is its centre, in metres from the middle of the object's foot."""
    shape: Literal["box", "ball", "cylinder", "cone", "ring", "text"]
    size: tuple[Size, Size, Size] = Field(description="width, height, depth in metres. cylinder and cone stand upright; a ring stands like a wheel and depth is its thickness")
    at: tuple[Place, Place, Place] = (0, 0, 0)
    turn: tuple[Turn, Turn, Turn] = Field((0, 0, 0), description="degrees around x, y and z")
    color: Color = "#b98d5e"
    finish: Literal["matte", "gloss", "metal", "wood", "cloth", "leaf", "stone", "glow", "wall"] = "matte"
    round: float = Field(.01, ge=0, le=.3, description="rounded edges of a box, in metres")
    text: str = Field("", max_length=80, description="the words of a text part, facing the camera")
    paper: Color = Field("#f7f6f2", description="what the words are written on")


class Object(Model):
    """Something the script needs that is not in the list of props, built from parts."""
    id: Name
    parts: list[Part] = Field(min_length=1, max_length=40)


class Prop(Model):
    kind: PropKind
    at: Spot = "back"
    height: float = Field(0, ge=0, le=2.6, description="metres above the ground; 0.59 is the top of the table, 0.74 the top of the desk")
    size: float = Field(1., ge=.3, le=4.)
    turn: float = Field(0, ge=-360, le=360, description="degrees")
    color: Color | None = None
    text: str = Field("", max_length=80, description="for a sign (at most 24 letters), whiteboard, poster, certificate, laptop, monitor, phone and podium")
    object: Name | None = Field(None, description="with kind = custom: the id of an object")


class Camera(Model):
    framing: Literal["wide", "medium", "close"] = "wide"
    focus: Name | None = Field(None, description="character to frame; empty: everyone")
    move: Literal["still", "push_in", "pull_out", "pan_left", "pan_right", "follow"] = Field("push_in", description="follow: the camera travels beside whoever walks or runs, best with focus and framing wide")
    angle: Literal["front", "left", "right", "low", "high"] = "front"


class Line(Model):
    speaker: Name = Field(description="id of a character, or 'narrator'")
    text: str = Field(min_length=1, max_length=600)
    voice: str | None = Field(None, max_length=1000, description="full path of a recording of just this line")
    start: float | None = Field(None, ge=0, description="where this line starts in the storyboard's single voice recording, in seconds")
    end: float | None = Field(None, gt=0, description="where it ends")
    pause: float = Field(.25, ge=0, le=5, description="silence after the line")


class Effect(Model):
    sound: Sound
    at: float = Field(0, ge=0, le=60)
    volume: float = Field(1., ge=0, le=2)


class Shot(Model):
    id: Name
    set: SetName = "living"
    light: Literal["day", "dusk", "night", "rain"] = "day"
    wall_color: Color | None = Field(None, description="indoor sets only")
    floor_color: Color | None = Field(None, description="floor, or the ground outdoors")
    music: Mood = "happy"
    camera: Camera = Camera()
    actors: list[Actor] = Field([], max_length=6)
    props: list[Prop] = Field([], max_length=24)
    lines: list[Line] = Field([], max_length=12)
    effects: list[Effect] = Field([], max_length=12)
    seconds: float | None = Field(None, ge=.5, le=60, description="shortest length; a shot always lasts until its lines and walks are over")


class Storyboard(Model):
    """A whole video."""
    title: str = Field(min_length=1, max_length=120)
    width: int = Field(1080, ge=240, le=2560, multiple_of=2, description="1080x1920 Shorts and Reels, 1920x1080 YouTube, 1080x1080 square, 1080x1350 feed")
    height: int = Field(1920, ge=240, le=2560, multiple_of=2)
    look: Literal["storybook", "realistic"] = Field("realistic", description="realistic: people with true human bodies, faces and movement, natural light and film "
                                                    "colour, for everyone. storybook: big-eyed painted dolls for small children")
    voice: str | None = Field(None, max_length=1000, description="full path of one recording with every line in order. It is cut at the pauses "
                              "unless every line has start and end. Leave empty when each line has its own voice file")
    music_volume: float = Field(1., ge=0, le=2)
    characters: list[Annotated[Person | Animal, Field(discriminator="kind")]] = Field(max_length=12)
    objects: list[Object] = Field([], max_length=24, description="things to use as props or to hold, with kind or holding = custom")
    shots: list[Shot] = Field(min_length=1, max_length=120)

    @model_validator(mode="before")
    @classmethod
    def _people_by_default(cls, data):
        if isinstance(data, dict) and isinstance(data.get("characters"), list):
            data = {**data, "characters": [{"kind": "person", **c} if isinstance(c, dict) else c for c in data["characters"]]}
        return data

    @model_validator(mode="after")
    def _fits_together(self):
        if self.width*self.height > 2560*1440:
            raise ValueError("the picture is too big: at most 2560x1440 or 1440x2560")
        if not 1/3 <= self.width/self.height <= 3:
            raise ValueError("the picture is too narrow: the long side can be at most 3 times the short side")
        kinds = {c.id: c for c in self.characters}
        if len(kinds) < len(self.characters) or "narrator" in kinds or "camera" in kinds:
            raise ValueError("every character needs its own id, and 'narrator' and 'camera' are taken")
        if len({s.id for s in self.shots}) < len(self.shots):
            raise ValueError("every shot needs its own id")
        things = {o.id for o in self.objects}
        if len(things) < len(self.objects):
            raise ValueError("every object needs its own id")
        for s in self.shots:
            for what, name in [(p.kind, p.object) for p in s.props] + [(a.holding, a.holding_object) for a in s.actors]:
                if (what == "custom") != (name is not None) or name is not None and name not in things:
                    raise ValueError(f"shot {s.id}: custom needs the id of one of the objects, and only custom does")
            here = {a.who for a in s.actors}
            if len(here) < len(s.actors):
                raise ValueError(f"shot {s.id}: a character can appear only once")
            for a in s.actors:
                if a.who not in kinds:
                    raise ValueError(f"shot {s.id}: there is no character called {a.who}")
                if a.look_at not in (None, "camera") and a.look_at not in here:
                    raise ValueError(f"shot {s.id}: {a.who} looks at {a.look_at}, who is not in the shot")
                for spot in (a.at, a.to):
                    _check_mark(s.id, spot)
                if a.action in ("walk", "run") and (a.to is None or a.pose != "stand"):
                    raise ValueError(f"shot {s.id}: {a.who} needs 'to' and the stand pose to {a.action}")
                if a.action in ("stand_up", "sit_down") and (a.pose != "sit" or isinstance(kinds[a.who], Animal)):
                    raise ValueError(f"shot {s.id}: {a.who} needs the sit pose to {a.action}")
                if a.pose in ("in_bed", "sleep") and (s.set != "bedroom" or isinstance(kinds[a.who], Animal)):
                    raise ValueError(f"shot {s.id}: {a.who} can only be in bed as a person in the bedroom set")
            if sum(a.pose in ("in_bed", "sleep") for a in s.actors) > 1:
                raise ValueError(f"shot {s.id}: the bed has room for one")
            for p in s.props:
                _check_mark(s.id, p.at)
                if p.kind == "sign" and len(p.text) > 24:
                    raise ValueError(f"shot {s.id}: a sign has room for 24 letters")
            if s.camera.focus and s.camera.focus not in here:
                raise ValueError(f"shot {s.id}: the camera focuses on {s.camera.focus}, who is not in the shot")
            for n in s.lines:
                if n.speaker != "narrator" and n.speaker not in kinds:
                    raise ValueError(f"shot {s.id}: there is no speaker called {n.speaker}")
        lines = [n for s in self.shots for n in s.lines]
        timed = [n for n in lines if n.start is not None or n.end is not None]
        if self.voice and any(n.voice for n in lines):
            raise ValueError("use one recording for everything or one file per line, not both")
        if timed and (not self.voice or len(timed) < len(lines) or any(n.start is None or n.end is None or n.end <= n.start for n in timed)):
            raise ValueError("start and end belong to the single voice recording: give both, in order, for every line or for none")
        return self


def _check_mark(shot, spot):
    if isinstance(spot, str) and spot not in MARKS:
        raise ValueError(f"shot {shot}: unknown mark {spot}; use one of {', '.join(MARKS)} or [x, z]")
