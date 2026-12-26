"""Makes the pictures and the video. The server runs this in its own process; it also works by hand:
    python -m script_to_video.worker storyboard.json my_video            the whole video -> my_video/video.mp4
    python -m script_to_video.worker storyboard.json my_video --preview  one small picture of every shot -> my_video/preview.jpg"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"                                             # one thread per picture: the pictures are what runs side by side
import argparse
import json
import shutil
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from . import audio, stage
from .spec import FPS, Storyboard

_job = None


def _setup(sb, tl):
    global _job
    _job = sb, tl
    stage.cast(sb)


def _picture(job):
    index, t, size = job
    return stage.render_frame(*_job, index, t, *size)


def workers(pixels):
    """as many as the processor and the memory allow: a full HD picture needs up to 3 GB while it is drawn, and more at once are not faster"""
    memory = os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
    return max(1, min(os.cpu_count()*2//3, int(memory*.9/(.6e9 + pixels*1.2e3))))


def light_timeline(tl):
    """the timeline without the sound itself, which the picture makers do not need"""
    return {**tl, "shots": [{**s, "lines": [{**n, "clip": None} for n in s["lines"]]} for s in tl["shots"]]}


def timings(tl):
    """the timeline as plain data, to show and to correct"""
    out = []
    for s in tl["shots"]:
        out.append(dict(shot=s["id"], start=round(s["start"]/FPS, 2), seconds=round(s["frames"]/FPS, 2), lines=[
            dict(speaker=n["speaker"], text=n["text"], at=round(n["at"], 2), seconds=round(n["seconds"], 2),
                 **({"cut_from_recording": [round(float(x), 2) for x in n["cut"]]} if n["cut"] else {})) for n in s["lines"]]))
    return dict(seconds=round(tl["frames"]/FPS, 2), shots=out, notes=tl["notes"])


def preview(sb, out, shot=None, at=.5):
    """one picture of one shot, or a sheet with a small picture of every shot"""
    tl = stage.plan(sb)
    ids = [s.id for s in sb.shots]
    if shot is not None and shot not in ids:
        raise ValueError(f"there is no shot called {shot}; the shots are {', '.join(ids)}")
    short = 540 if shot else 300 if len(ids) <= 24 else 200
    k = short/min(sb.width, sb.height)
    size = tuple(max(2, round(x*k/2)*2) for x in (sb.width, sb.height))
    jobs = [(i, tl["shots"][i]["frames"]/FPS*min(at, .999), size) for i in ([ids.index(shot)] if shot else range(len(ids)))]
    if len(jobs) == 1:
        _setup(sb, tl)
        pics = [_picture(jobs[0])]
    else:
        with get_context("spawn").Pool(min(workers(size[0]*size[1]), len(jobs)), _setup, (sb, light_timeline(tl))) as pool:
            pics = pool.map(_picture, jobs, chunksize=1)
    from PIL import Image
    n = len(pics)
    cols = min(n, max(1, round((n*1.4*size[1]/size[0])**.5)))
    sheet = Image.new("RGB", (cols*size[0], -(-n//cols)*size[1]), "#fff8ec")
    for i, p in enumerate(pics):
        sheet.paste(Image.fromarray(p), (i % cols*size[0], i//cols*size[1]))
    sheet.save(out/"preview.jpg", quality=88)
    write(out/"timeline.json", timings(tl))


def write(path, data):
    """replaces a small JSON file in one step, so a reader never sees half of it"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def render(sb, out):
    """the whole video. Progress goes to progress.json; a file called cancel stops the work"""
    t0, state = time.time(), out/"progress.json"
    write(state, dict(state="starting", done=0, frames=0))
    tl = stage.plan(sb)
    write(out/"timeline.json", timings(tl))
    audio.save(out/"soundtrack.wav", audio.mix(tl, sb))
    jobs = [(i, f/FPS, (sb.width, sb.height)) for i, s in enumerate(tl["shots"]) for f in range(s["frames"])]
    unfinished, stopped = out/"unfinished.mp4", 0
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{sb.width}x{sb.height}", "-framerate", str(FPS), "-i", "-", "-i", str(out/"soundtrack.wav"),
                               "-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709",
                               "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(unfinished)], stdin=subprocess.PIPE)
    try:
        with get_context("spawn").Pool(workers(sb.width*sb.height), _setup, (sb, light_timeline(tl))) as pool:
            begun = time.time()
            for n, img in enumerate(pool.imap(_picture, jobs, chunksize=2), 1):
                ffmpeg.stdin.write(np.ascontiguousarray(img).tobytes())
                if n % 12 == 0 or n == len(jobs):
                    left = (time.time() - begun)/n*(len(jobs) - n)
                    write(state, dict(state="rendering", done=n, frames=len(jobs), seconds_left=round(left)))
                    if (out/"cancel").exists():
                        stopped = n
                        break
        if not stopped:
            ffmpeg.stdin.close()
            if ffmpeg.wait():
                raise RuntimeError("ffmpeg could not write the video")
            unfinished.replace(out/"video.mp4")
            write(state, dict(state="finished", done=len(jobs), frames=len(jobs), video=str(out/"video.mp4"), took_seconds=round(time.time() - t0)))
    finally:
        if ffmpeg.poll() is None:
            ffmpeg.kill()
            ffmpeg.wait()
        unfinished.unlink(missing_ok=True)
    if stopped:                                                      # said only now, when nothing half-made is left
        write(state, dict(state="cancelled", done=stopped, frames=len(jobs)))


def main():
    p = argparse.ArgumentParser(prog="script-to-video-render", description="Turns a storyboard file into a video.")
    p.add_argument("storyboard", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--preview", action="store_true", help="only a picture of every shot")
    p.add_argument("--shot", help="with --preview: only this shot")
    p.add_argument("--at", type=float, default=.5, help="with --shot: which moment, 0 = start, 1 = end")
    a = p.parse_args()
    a.folder = a.folder.expanduser().resolve()
    a.folder.mkdir(parents=True, exist_ok=True)
    try:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is not installed. On a Mac: brew install ffmpeg. On Ubuntu: sudo apt install ffmpeg")
        sb = Storyboard.model_validate_json(a.storyboard.read_text(encoding="utf-8"))
        if a.preview or a.shot:
            preview(sb, a.folder, a.shot, max(0., min(a.at, 1.)))
            print(a.folder/"preview.jpg")
        else:
            render(sb, a.folder)
            print(json.loads((a.folder/"progress.json").read_text())["state"], a.folder/"video.mp4")
    except (ValueError, RuntimeError, OSError) as e:                 # things the person can put right: say it plainly
        write(a.folder/"progress.json", dict(state="failed", error=str(e)))
        sys.exit(f"error: {e}")
    except BaseException as e:
        write(a.folder/"progress.json", dict(state="failed", error=f"{type(e).__name__}: {e}"))
        raise


if __name__ == "__main__":
    main()
