"""Small, quick pictures: every choice in the storyboard must draw something, in every shape of picture."""
import typing

import numpy as np
import pytest

from script_to_video import places, sets, spec, stage
from tests.test_storyboard import EXAMPLE, board


def picture(characters, shot, size=(96, 160), at=.5, **more):
    sb = spec.Storyboard.model_validate(dict(title="t", characters=characters, shots=[dict(id="s", **shot)], **more))
    stage.cast(sb)
    tl = stage.plan(sb)
    img = stage.render_frame(sb, tl, 0, tl["shots"][0]["frames"]/24*at, *size)
    assert img.shape == (size[1], size[0], 3) and img.dtype == np.uint8 and img.std() > 8
    return img


def options(model, field):
    return typing.get_args(model.model_fields[field].annotation)


BO = dict(id="bo")


@pytest.mark.parametrize("field", ["body", "hair", "outfit", "bottom", "hat", "facial_hair"])
def test_every_look(field):
    for v in options(spec.Person, field):
        picture([{**BO, field: v}], dict(set="room", actors=[dict(who="bo")]), (64, 96))


@pytest.mark.parametrize("species", options(spec.Animal, "species"))
def test_every_animal(species):
    picture([dict(kind="animal", id="bo", species=species)], dict(set="field", actors=[dict(who="bo", action="run", at="left", to="right")], lines=[dict(speaker="bo", text="Hello!")]))


def test_every_action_and_feeling():
    for a in options(spec.Actor, "action"):
        picture([BO], dict(set="room", actors=[dict(who="bo", action=a, **({"to": "right"} if a in ("walk", "run") else {"pose": "sit"} if a in ("stand_up", "sit_down") else {}))]), (64, 96))
    for e in typing.get_args(spec.Emotion):
        picture([BO], dict(set="room", camera=dict(framing="close"), actors=[dict(who="bo", emotion=e)]), (64, 96))


@pytest.mark.parametrize("place", typing.get_args(spec.SetName))
def test_every_place_and_light(place):
    seen = [picture([BO], dict(set=place, light=k, actors=[dict(who="bo", pose="sit")]), (64, 96)).mean() for k in options(spec.Shot, "light")]
    assert seen[2] < seen[0]                                         # night is darker than day


def test_every_prop():
    for p in typing.get_args(spec.PropKind):
        own = p == "custom"
        picture([BO], dict(set="field", actors=[dict(who="bo", holding=p, **(dict(holding_object="cup") if own else {}))], props=[dict(kind=p, at="right", text="Hi", **(dict(object="cup") if own else {}))]), (64, 96),
                objects=[dict(id="cup", parts=[dict(shape="cylinder", size=(.1, .2, .1))])] if own else [])
    assert set(sets.PROPS) | set(places.THINGS) | {"custom"} == set(typing.get_args(spec.PropKind)) and set(sets.SETS) == set(typing.get_args(spec.SetName))


@pytest.mark.parametrize("pose", ["in_bed", "sleep"])
def test_bed(pose):
    picture([BO], dict(set="bedroom", light="night", actors=[dict(who="bo", pose=pose)]))


@pytest.mark.parametrize("size", [(160, 90), (90, 160), (100, 100), (108, 134), (240, 80), (80, 240)])
def test_everybody_is_in_the_picture(size):
    """the frame fits all three people, whatever its shape"""
    who = [dict(id=x) for x in ("ann", "ben", "cat")]
    for place in ("living", "field"):
        sb = spec.Storyboard.model_validate(dict(title="t", characters=who, shots=[dict(id="s", set=place, actors=[dict(who=x, at=m) for x, m in zip(("ann", "ben", "cat"), ("far_left", "center", "right"))])]))
        stage.cast(sb)
        s = stage.Scene(sb, stage.plan(sb), 0, 0.)
        cam = s.camera(size[0]/size[1])
        for p, eye, _ in s.where.values():
            x, y, _ = cam.project(np.array([[p[0], 0, p[2]], [p[0], eye, p[2]]], np.float32), *size)
            assert (x > 0).all() and (x < size[0]).all() and (y > 0).all() and (y < size[1]).all()
    picture([BO], dict(actors=[dict(who="bo")]), size)


def test_steady_feet():
    """a foot on the ground does not slide while the body walks over it"""
    from script_to_video import characters as ch
    ch.cast_person("bo")
    a, b, last, slid = np.zeros(3), np.array([1.5, 0, 0]), {}, 0.
    for t in np.arange(0, 2, 1/24):
        pos, w = ch.gait("bo", a, b, t, 0., 2., False, np.pi/2, np.pi/2, np.pi/2)
        for k in ("fl", "fr"):
            foot = pos + ch.rot("y", np.pi/2)@np.array(w[k])
            if k in last and foot[1] < .0415 and last[k][1] < .0415:
                slid = max(slid, float(np.hypot(*(foot - last[k])[[0, 2]])))
            last[k] = foot
    assert slid < .002


def test_words_on_the_board_come_from_the_script():
    sb = spec.Storyboard.model_validate(board())
    assert [n["text"] for s in stage.plan(sb)["shots"] for n in s["lines"]] == [n.text for s in sb.shots for n in s.lines]


def test_hands_are_on_the_desk_from_the_first_picture(monkeypatch):
    """they used to come up from the lap, through the wood"""
    sb, seen = spec.Storyboard.model_validate(dict(EXAMPLE, shots=[s for s in EXAMPLE["shots"] if s["id"] == "one_page"])), []
    stage.cast(sb)
    monkeypatch.setattr(stage.ch, "person", lambda *a, **k: seen.append((k["hl"][1], k["hr"][1])) or [])
    for t in (0., 1.5):
        s = stage.Scene(sb, stage.plan(sb), 0, t)
        s.person(s.shot.actors[0])
    assert np.allclose(seen[0], seen[1], atol=.03) and min(seen[0]) > .70
