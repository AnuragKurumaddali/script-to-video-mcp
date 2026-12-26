"""The storyboard is the only thing that comes from outside, so everything wrong in it must be refused."""
import json
from importlib.resources import files

import pytest
from pydantic import ValidationError

from script_to_video.spec import Storyboard

EXAMPLE = json.loads(files("script_to_video").joinpath("example.json").read_text())


def board(**change):
    b = json.loads(json.dumps(EXAMPLE))
    b.update(change)
    return b


def test_example_is_valid():
    assert len(Storyboard.model_validate(EXAMPLE).shots) == 4


@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080), (1080, 1350), (640, 360)])
def test_sizes(size):
    Storyboard.model_validate(board(width=size[0], height=size[1]))


@pytest.mark.parametrize("size", [(1081, 1920), (100, 100), (4000, 2000), (2560, 2560), (240, 1920)])
def test_bad_sizes(size):
    with pytest.raises(ValidationError):
        Storyboard.model_validate(board(width=size[0], height=size[1]))


def edit(path, value):
    b = board()
    at = b
    for k in path[:-1]:
        at = at[k]
    at[path[-1]] = value
    return b


@pytest.mark.parametrize("bad", [
    edit(["surprise"], 1), edit(["characters", 0, "skin"], "brown"), edit(["characters", 0, "id"], "../x"), edit(["characters", 1, "id"], "grandma"),
    edit(["shots", 0, "actors", 0, "who"], "nobody"), edit(["shots", 1, "actors", 0, "to"], "the moon"), edit(["shots", 1, "actors", 0, "to"], None),
    edit(["shots", 0, "camera", "focus"], "grandma"), edit(["shots", 0, "lines", 0, "speaker"], "ghost"), edit(["shots", 1, "id"], "refused"),
    edit(["shots", 1, "actors", 0, "pose"], "sleep"), edit(["shots", 0, "lines", 0, "start"], 1.), edit(["shots", 0, "seconds"], 1e9),
    edit(["shots", 0, "actors", 0, "at"], [99, 0]), edit(["shots"], []),
])
def test_mistakes_are_refused(bad):
    with pytest.raises(ValidationError):
        Storyboard.model_validate(bad)


def test_one_recording_or_one_per_line():
    b = edit(["shots", 0, "lines", 0, "voice"], "/a.wav")
    b["voice"] = "/b.wav"
    with pytest.raises(ValidationError):
        Storyboard.model_validate(b)
