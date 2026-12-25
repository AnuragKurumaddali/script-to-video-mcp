"""Voices made from plain tones: cutting, loudness and lips."""
import numpy as np
import pytest

from script_to_video import audio, stage
from script_to_video.spec import Storyboard
from tests.test_storyboard import board

SR = audio.SR


def tone(seconds, hz=180.):
    t = np.arange(int(seconds*SR))/SR
    return sum(np.sin(2*np.pi*hz*k*t)/k for k in range(1, 8))*.1*(.75 + .25*np.sin(2*np.pi*4*t))


def silence(seconds):
    return np.random.default_rng(1).normal(size=int(seconds*SR))*1e-4


def write(path, x):
    audio.save(path, np.stack([x, x]))
    return str(path)


TEXTS = ["One rainy day, Asha was walking home with her red umbrella.", "Oh no, little Momo. We are both so wet!", "Come under my umbrella. There is room for everyone!", "When we share, everyone feels warm."]


def test_cuts_at_the_right_pauses():
    """breaths inside the lines are pauses too, and must not be taken for the end of a line"""
    speech = [np.concatenate([tone(1.0), silence(.2), tone(2.9)]), np.concatenate([tone(1.2), silence(.3), tone(1.5)]), np.concatenate([tone(1.5), silence(.25), tone(1.8)]), np.concatenate([tone(1.), silence(.15), tone(1.4)])]
    x, at, starts = [silence(.3)], .3, []
    for s in speech:
        starts.append((at, at + len(s)/SR))
        x += [s, silence(.6)]
        at += len(s)/SR + .6
    cuts = audio.split(np.concatenate(x), TEXTS)
    assert np.allclose(cuts, starts, atol=.06)


def test_too_few_pauses_is_explained():
    with pytest.raises(audio.VoiceError, match="start and end"):
        audio.split(np.concatenate([silence(.2), tone(3), silence(.2)]), TEXTS)


def test_lips_follow_the_sound():
    x = np.concatenate([tone(.6), silence(.5), tone(.6)])
    m = audio.lips(x)
    assert m[10:50, 0].mean() > .35 and m[70:100, 0].max() < .05 and m[120:160, 0].mean() > .35
    assert m.min() >= -1.001 and m[:, 0].max() <= 1.001


def test_loudness_is_evened_out(tmp_path):
    a, b = [audio.load(write(tmp_path/f"{k}.wav", tone(1)*k)) for k in (.1, .9)]
    assert np.allclose(np.abs(a).max(), np.abs(b).max(), rtol=.05)


@pytest.mark.parametrize("name, content", [("a.txt", b"hello"), ("a.wav", b"not a sound"), ("a.mp3", b"#EXTM3U\nhttp://example.com/x.mp3\n"), ("a.m3u8", b"#EXTM3U\n")])
def test_only_real_recordings_are_read(tmp_path, name, content):
    (tmp_path/name).write_bytes(content)
    with pytest.raises(audio.VoiceError):
        audio.load(str(tmp_path/name))


@pytest.mark.parametrize("path", ["voice.wav", "http://example.com/a.wav", "/no/such/file.wav"])
def test_only_local_full_paths(path):
    with pytest.raises(audio.VoiceError):
        audio.load(path)


def test_timeline_from_one_recording(tmp_path):
    x = np.concatenate([np.concatenate([tone(d), silence(.7)]) for d in (3.9, 2.8, 3.3, 2.4)])
    sb = Storyboard.model_validate(board(voice=write(tmp_path/"v.wav", x)))
    tl = stage.plan(sb)
    assert np.allclose([s["lines"][0]["seconds"] for s in tl["shots"]], (3.9, 2.8, 3.3, 2.4), atol=.25) and not tl["notes"]
    sound = audio.mix(tl, sb)
    assert sound.shape == (2, round(tl["frames"]*SR/24)) and .2 < np.abs(sound).max() <= 1
    for s in tl["shots"]:                                            # nobody is cut off
        assert s["lines"][-1]["at"] + s["lines"][-1]["seconds"] < s["frames"]/24


def test_given_times_win(tmp_path):
    b = board(voice=write(tmp_path/"v.wav", tone(12)))
    for i, s in enumerate(b["shots"]):
        s["lines"][0].update(start=i*3., end=i*3. + 2)
    tl = stage.plan(Storyboard.model_validate(b))
    assert [s["lines"][0]["cut"][0] for s in tl["shots"]] == [0, 3, 6, 9]
