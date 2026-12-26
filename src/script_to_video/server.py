"""The MCP server. It speaks over standard input and output, opens no network port and runs no code it is given:
a storyboard is only data, and every value in it is checked."""
import fcntl
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from importlib.resources import files
from pathlib import Path

import anyio
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from .spec import FPS, MARKS, Storyboard

HOW = """You are the director. This server draws; it does not understand stories.
1. Read the person's script. Decide who it is for: unless they say it is for children, make it for grown-ups, with look = realistic, true-to-life places and calm colours.
   If they did not describe the characters, ask once for the age, skin colour, hair, clothes and colours (colour codes match best) of each, or offer to choose.
   Use every detail they give exactly, invent only the rest, then break it into short shots of 2 to 6 seconds, one action per person per shot.
2. Call guide once for the marks, the rules and a complete example.
3. Keep the person's words exactly as written in the lines, in the order of the voice recording. Ask for the voice file and for the picture size (1080x1920 upright, 1920x1080 wide, 1080x1080 square) if they did not say.
4. Call preview, look at the pictures, correct the storyboard, and show it to the person before the slow part.
5. Call render_video, then video_status now and then until it is finished. Give the person the path of the video."""
RULES = [
    "One action per character per shot; a new action is a new shot. Vary framing: wide to show a place, medium to talk, close for a feeling.",
    "Open with a strong moment, not with someone standing. Never use the same framing, angle and place in two shots in a row, and cut every 2 to 6 seconds.",
    "Someone walks or runs: framing wide, focus on them, move follow, and a way of 3 m or more. push_in for a growing feeling, pull_out for an ending.",
    "Dress people for their work, age and place in calm natural colours, and give everyone a different skin, hair and outfit. One person looks the same in every shot; "
    "for the same person younger or older, add a second character.",
    "body elder is an elderly woman; an elderly man is body man with grey hair. For children and teens, hair and clothes show whether it is a girl or a boy.",
    "The words of a line fit the face: set emotion for every speaker, look_at the person spoken to, and look_at camera only for a storyteller.",
    "A storyteller sits in the living set or the garden with holding = open_book, medium or close.",
    "Leave .45 m or more between people; marks do that for you. Up to 3 people fit well in an upright picture.",
    "sit: on the sofa in the living set, on an office chair in modern places, on a stool elsewhere. in_bed and sleep only in the bedroom set.",
    "To come in, start at offscreen_left or offscreen_right and walk to a mark; to leave, do the reverse.",
    "For a place that is not in the list, use 'room' or 'field' with wall_color, floor_color and props.",
    "Voice: either one recording with all lines in order (storyboard.voice), or one file per line (line.voice). One recording is cut at the pauses; the reply shows where. "
    "If a cut is wrong, give start and end for every line.",
    "Without a recording a line is silent, but the mouth still moves and the length is guessed from the text.",
    "Paths must be full paths on this computer: wav, mp3, m4a, aac, ogg, opus or flac.",
]

mcp = MCPServer("script-to-video", instructions=HOW)


def folder():
    """where the videos go: SCRIPT_TO_VIDEO_DIR, or script-to-video in the home folder"""
    return Path(os.environ.get("SCRIPT_TO_VIDEO_DIR") or Path.home()/"script-to-video").expanduser().resolve()


def job_folder(job_id):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", job_id):
        raise ToolError("that is not a job id from render_video")
    p = folder()/job_id
    if not (p/"storyboard.json").is_file():
        raise ToolError(f"there is no job {job_id}")
    return p


def new_folder(sb):
    if not shutil.which("ffmpeg"):
        raise ToolError("ffmpeg is not installed. On a Mac: brew install ffmpeg. On Ubuntu: sudo apt install ffmpeg")
    job = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    p = folder()/job
    p.mkdir(parents=True)
    (p/"storyboard.json").write_text(sb.model_dump_json(indent=1), encoding="utf-8")
    return job, p


def start(p, *args, keep=()):
    """the worker in its own process. Its output goes to a log, because our own output is the MCP connection"""
    with open(p/"log.txt", "wb") as log:
        return subprocess.Popen([sys.executable, "-m", "script_to_video.worker", str(p/"storyboard.json"), str(p), *args],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=keep)


def read(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def lock():
    """a lock that lives exactly as long as the worker that inherits it -> an open file, or None while a video is being made"""
    folder().mkdir(parents=True, exist_ok=True)
    f = open(folder()/"render.lock", "a+")  # noqa: SIM115
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


@mcp.tool()
def guide() -> dict:
    """How to write a storyboard: the steps, the rules, the marks where people stand, and a complete example. Read this first."""
    example = json.loads(files("script_to_video").joinpath("example.json").read_text(encoding="utf-8"))
    return dict(steps=HOW, rules=RULES, marks={k: "outside the picture" if abs(v[0]) > 5 else list(v) for k, v in MARKS.items()},
                frames_per_second=FPS, example=example)


@mcp.tool()
async def preview(storyboard: Storyboard, shot: str | None = None, at: float = .5) -> list:
    """Draws one small picture of every shot, or a larger one of a single shot, and works out the timing of every line.
    Takes seconds. Use it before render_video. at: which moment of the shot, 0 = start, 1 = end."""
    job, p = new_folder(storyboard)
    try:
        args = ["--preview", "--at", str(float(at))] + ([f"--shot={shot}"] if shot is not None else [])
        done = start(p, *args)
        try:
            with anyio.fail_after(300):
                while done.poll() is None:
                    await anyio.sleep(.1)
        except TimeoutError:
            raise ToolError("the preview took too long; try a single shot") from None
        finally:
            if done.poll() is None:
                os.killpg(done.pid, 9)                               # our own worker and its helpers
                done.wait()
        if done.returncode:
            raise ToolError(read(p/"progress.json").get("error") or "the preview failed")
        return [Image(data=(p/"preview.jpg").read_bytes(), format="jpeg"), json.dumps(read(p/"timeline.json"), ensure_ascii=False)]
    finally:
        shutil.rmtree(p, ignore_errors=True)


@mcp.tool()
def render_video(storyboard: Storyboard) -> dict:
    """Starts making the whole video in the background and returns a job id at once. This is slow: roughly 25 to 30 seconds of work for each
    second of a 1080x1920 video on a fast laptop. Then ask video_status."""
    busy = lock()
    if busy is None:
        raise ToolError("a video is already being made. Wait until it is finished, or stop it with cancel_video")
    with busy:
        job, p = new_folder(storyboard)
        start(p, keep=(busy.fileno(),))
    return dict(job_id=job, state="starting", folder=str(p))


@mcp.tool()
def video_status(job_id: str) -> dict:
    """How far a video is: starting, rendering, finished (with the path of the video), failed or cancelled."""
    p = job_folder(job_id)
    s = read(p/"progress.json")
    if s.get("state") in (None, "starting", "rendering"):
        free = lock()
        if free is not None:                                         # nobody is working any more
            free.close()
            s = read(p/"progress.json")
            if s.get("state") in (None, "starting", "rendering"):
                s = dict(state="failed", error="the work stopped before the video was finished", log=str(p/"log.txt"))
    return dict(job_id=job_id, **({"state": "starting"} | s), **({"timeline": read(p/"timeline.json")} if s.get("state") == "finished" else {}))


@mcp.tool()
def cancel_video(job_id: str) -> dict:
    """Stops a video that is being made. It stops within a few seconds."""
    p = job_folder(job_id)
    s = read(p/"progress.json").get("state", "starting")
    if s in ("starting", "rendering"):
        (p/"cancel").touch()
        s = "stopping"
    return dict(job_id=job_id, state=s)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
