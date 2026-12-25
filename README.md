# script-to-video-mcp

Give it a **script** and a **voice recording**, get an **animated 3D storybook video**. Every picture is drawn by Python code with numpy and Pillow: no AI video, no downloaded 3D models, no stock pictures, no music files. It runs on your own computer.

[![CI](https://github.com/AnuragKurumaddali/script-to-video-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/AnuragKurumaddali/script-to-video-mcp/actions/workflows/ci.yml)

![Four shots of the example story](docs/example.jpg)

- **New characters for every script.** Age, build, skin, hair, clothes, hats, colours, glasses, beards; people and animals.
- **Your voice.** One recording of the whole script, or one file per line. The lips follow the sound, so any language works.
- **Any size.** 1080×1920 for Shorts and Reels, 1920×1080 for YouTube, square, or your own. The camera reframes every shot to fit.
- **Music and sound effects** are made by code too, and get quieter while someone talks.

![Characters made only from settings](docs/characters.jpg)

## Install

You need a Mac or Linux (on Windows use WSL), Python 3.10 or newer, [uv](https://docs.astral.sh/uv/) and ffmpeg:

```bash
brew install ffmpeg uv
```

Then add the server to your MCP app.

**Claude Code**

```bash
claude mcp add script-to-video -- uvx --from git+https://github.com/AnuragKurumaddali/script-to-video-mcp script-to-video-mcp
```

**Claude Desktop, Cursor and other MCP apps** (in their MCP settings file):

```json
{
  "mcpServers": {
    "script-to-video": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/AnuragKurumaddali/script-to-video-mcp", "script-to-video-mcp"]
    }
  }
}
```

If the app says it cannot find `uvx`, write its full path instead (`which uvx` shows it). If it cannot find ffmpeg, add `"env": {"PATH": "/opt/homebrew/bin:/usr/bin:/bin"}`.

## Use

Tell your assistant, in your own words:

> Make a 1080x1920 video from this script. My voice recording is /Users/me/story.mp3.
>
> *One rainy day, Asha was walking home with her red umbrella…*

The assistant turns the script into a storyboard, shows you a picture of every shot, makes the changes you ask for, and then makes the video. Videos are saved in `~/script-to-video/<job>/video.mp4`. To use another folder, set the environment variable `SCRIPT_TO_VIDEO_DIR`.

### Tips for the voice

- Read the lines in the same order as the script, and leave **half a second of silence between lines**. That is where the recording is cut.
- wav, mp3, m4a, aac, ogg, opus and flac work, up to 15 minutes.
- The preview shows where each line was cut. If one is wrong, tell the assistant the right start and end times.
- Only use a voice you have the right to use.

### How long it takes

About 12 seconds of work for each second of a 1080×1920 video on an Apple M-series laptop with 18 cores, so a 1-minute video takes about 12 minutes. Smaller pictures are faster. A preview takes a few seconds.

## Tools

| Tool | What it does |
|---|---|
| `guide` | The rules, the marks where people stand, and a complete example storyboard |
| `preview` | One small picture of every shot (or a larger one of a single shot) and the timing of every line |
| `render_video` | Starts the video in the background and returns a job id |
| `video_status` | How far it is, and where the finished video is |
| `cancel_video` | Stops it |

## How it works

```
script ──► your AI assistant ──► storyboard (checked data)
                                    │
voice ──► cut into lines, lips ─────┤
                                    ▼
          timeline ──► 3D scene ──► picture ──┐
              │                               ├──► ffmpeg ──► video.mp4
              └──► music, effects, voice ─────┘
```

**The server does not understand stories.** Your AI assistant reads the script and writes the storyboard; the server checks it and draws it. That is why the same storyboard always gives the same video.

| File in `src/script_to_video` | Job |
|---|---|
| `spec.py` | What a storyboard may contain. Anything else is refused |
| `stage.py` | Timeline, acting, camera |
| `characters.py` | Builds people and animals from their settings; walking and running |
| `sets.py` | Rooms, garden, props, light |
| `engine.py` | The 3D renderer: triangles, shadows, soft light, painted look |
| `audio.py` | Cuts the recording, reads the lips from the sound, makes music and effects |
| `worker.py` | Draws the frames on all processor cores and joins them with the sound |
| `server.py` | The MCP tools |

### What a storyboard can use

| | |
|---|---|
| **People** | bodies: small_child, child, woman, man, elder · hair: short, neat, bob, long, bun, high_bun, ponytail, pigtails, bald · outfits: tshirt, shirt, vest, hoodie, kurta, dress, robe, sari, wide_sari · hats: cap, straw_hat, turban, crown · beard, moustache, glasses, earrings, bangles, flowers, bindi |
| **Animals** | dog, cat, fox, rabbit, bear, lion. They can talk |
| **Places** | living, bedroom, kitchen, garden, and two empty ones to furnish yourself: room and field |
| **Light** | day, dusk, night, rain |
| **Actions** | walk, run, wave, point, cheer, jump, clap, think, nod, shake_head, bow, dance, sit, in_bed, sleep, and holding a prop |
| **Feelings** | neutral, happy, laughing, sad, crying, angry, surprised, worried, sleepy, proud |
| **Music** | happy, playful, warm, lullaby, sad, none |

A complete storyboard: [`example.json`](src/script_to_video/example.json).

## Without an AI assistant

Write the storyboard yourself and run:

```bash
uvx --from git+https://github.com/AnuragKurumaddali/script-to-video-mcp script-to-video-render story.json my_video --preview
```

```bash
uvx --from git+https://github.com/AnuragKurumaddali/script-to-video-mcp script-to-video-render story.json my_video
```

## Limits

- It draws what is in the table above. A script about a spaceship needs new code in `sets.py`.
- One action per character per shot. Characters do not touch each other (no hugs or handshakes yet).
- The rooms have a South Indian village style. Wall and floor colours can be changed.
- It does not make voices. Without a recording the lines are silent.
- No subtitles. Signs show the letters of the fonts on your computer; joined scripts such as Telugu or Arabic may look wrong on signs.
- One video at a time, at most 10 minutes long and 2560×1440.

## Privacy and safety

The server opens no network connection and no port, and it never runs code from a storyboard. It reads only the voice files you name and writes only to its own folder. Details and how to report a problem: [SECURITY.md](SECURITY.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache 2.0](LICENSE).
