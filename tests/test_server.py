"""Talks to the server the way an MCP client does, over standard input and output, and makes a real little video."""
import json
import os
import subprocess
import sys

import anyio
import numpy as np
import pytest
from mcp import Client, StdioServerParameters

from script_to_video import audio
from tests.test_voice import tone

STORY = dict(title="Test", width=240, height=320, characters=[dict(id="bo")], shots=[
    dict(id="one", set="room", actors=[dict(who="bo", action="wave")], lines=[dict(speaker="bo", text="Hi!")]), dict(id="two", set="field", seconds=1)])


def text(r):
    return next(c.text for c in r.content if c.type == "text")


def session(tmp_path, work):
    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "script_to_video.server"], env={**os.environ, "SCRIPT_TO_VIDEO_DIR": str(tmp_path/"out")})
        async with Client(params) as c:
            with anyio.fail_after(240):
                await work(c)
    anyio.run(go)


def test_preview_and_video(tmp_path):
    x = tone(1.)
    audio.save(tmp_path/"hi.wav", np.stack([x, x]))
    story = json.loads(json.dumps(STORY))
    story["shots"][0]["lines"][0]["voice"] = str(tmp_path/"hi.wav")

    async def work(c):
        assert {t.name for t in (await c.list_tools()).tools} == {"guide", "preview", "render_video", "video_status", "cancel_video"}
        assert json.loads(text(await c.call_tool("guide", {})))["example"]["shots"]
        r = await c.call_tool("preview", dict(storyboard=story))
        assert not r.is_error and [x.type for x in r.content] == ["image", "text"]
        assert not list((tmp_path/"out").glob("*/"))                 # a preview leaves nothing behind
        job = json.loads(text(await c.call_tool("render_video", dict(storyboard=story))))["job_id"]
        assert (await c.call_tool("render_video", dict(storyboard=story))).is_error      # one at a time
        while (s := json.loads(text(await c.call_tool("video_status", dict(job_id=job)))))["state"] in ("starting", "rendering"):
            await anyio.sleep(.3)
        assert s["state"] == "finished", s
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", s["video"]], capture_output=True, check=True).stdout)["streams"]
        v, a = (next(q for q in info if q["codec_type"] == k) for k in ("video", "audio"))
        assert (v["width"], v["height"], int(v["nb_frames"])) == (240, 320, s["frames"]) and abs(float(a["duration"]) - s["frames"]/24) < .1
    session(tmp_path, work)


def test_mistakes_and_cancel(tmp_path):
    async def work(c):
        for name, args in [("preview", dict(storyboard={**STORY, "extra": 1})), ("preview", dict(storyboard=STORY, shot="nope")), ("preview", dict(storyboard=STORY, shot="--at")),
                           ("video_status", dict(job_id="../../etc")), ("video_status", dict(job_id="20260101-000000-abcdef"))]:
            assert (await c.call_tool(name, args)).is_error
        missing = json.loads(json.dumps(STORY))
        missing["shots"][0]["lines"][0]["voice"] = "/no/voice.wav"
        r = await c.call_tool("preview", dict(storyboard=missing))
        assert r.is_error and "no voice file" in text(r)
        long = {**STORY, "shots": [dict(id="long", seconds=60)]}
        job = json.loads(text(await c.call_tool("render_video", dict(storyboard=long))))["job_id"]
        await c.call_tool("cancel_video", dict(job_id=job))
        while (s := json.loads(text(await c.call_tool("video_status", dict(job_id=job)))))["state"] in ("starting", "rendering"):
            await anyio.sleep(.3)
        assert s["state"] == "cancelled" and not list((tmp_path/"out"/job).glob("*.mp4"))
    session(tmp_path, work)


@pytest.mark.parametrize("args", [["--help"]])
def test_command_line(args):
    assert subprocess.run([sys.executable, "-m", "script_to_video.worker", *args], capture_output=True).returncode == 0
