# script-to-video-mcp

Give it a **script** and a **voice recording**, get an **animated 3D story video**. Every picture is drawn by Python code with numpy and Pillow: no AI video, no stock pictures, no music files. The human bodies are shaped from the public domain (CC0) [MakeHuman](https://github.com/makehumancommunity/makehuman) data that ships with the package. It runs on your own computer.

[![CI](https://github.com/AnuragKurumaddali/script-to-video-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/AnuragKurumaddali/script-to-video-mcp/actions/workflows/ci.yml)

![Four shots of the example story](docs/example.jpg)

- **New characters for every script.** Age, build, skin, hair, clothes, hats, colours, glasses, beards; people and animals. People have real human bodies, faces and movement; `"look": "storybook"` gives big-eyed painted dolls instead.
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
> *Arjun had failed the same interview three times…*

The assistant turns the script into a storyboard, shows you a picture of every shot, makes the changes you ask for, and then makes the video. Videos are saved in `~/script-to-video/<job>/video.mp4`. To use another folder, set the environment variable `SCRIPT_TO_VIDEO_DIR`.

### Describe your characters

The pictures match your idea only as well as you describe the people, so **give the colours and details of every character with your script**. Anything you leave out, the assistant chooses for you, and you see it in the preview before the video is made.

**Please always give these**

| Detail | What you can say |
|---|---|
| Name and part in the story | "Arjun, the main character" |
| Age | small child, child, teen, grown-up, elder |
| Man or woman, boy or girl | for children, hair and clothes show it; an elderly man is a man with grey hair |
| Skin colour | a colour code such as `#a8744e`, or words such as "warm medium brown" |
| Hair | short, neat, bob, long, bun, high bun, ponytail, pigtails or bald, and its colour |
| Clothes | t-shirt, shirt, knitted vest, hoodie, sweater, blazer, kurta, dress, robe, sari or wide sari |
| Colour of the clothes | the main colour, and the second colour (collar, border, blouse of a sari, shirt under a blazer) |
| Below | shorts, trousers or skirt, and their colour (not needed with a dress, robe or sari) |

**Give these too if they matter**

| Detail | What you can say |
|---|---|
| Height and build | a little shorter or taller than usual (85 % to 115 %); slim, average or plump |
| Eye colour, lip colour | a colour code or words |
| Face | clean shaven, moustache or beard |
| Extras | glasses, earrings, bangles, flowers in the hair, bindi, a tie with the blazer |
| Hat | cap, straw hat, turban or crown, and its colour |
| Shoes | sneakers, strap shoes, sandals or plain shoes, and their colour |
| Animals | dog, cat, fox, rabbit, bear or lion; size, fur, belly, ear and collar colours |

**For an exact match, use colour codes** like `#7a2f3c`; any colour picker shows them. With words, the assistant picks the nearest shade. Light and shadow in a scene make every colour a little lighter or darker.

Copy this, fill it in once for each character, and send it with the script:

```text
Name and part in the story:
Age, man or woman:
Height and build:
Skin colour:
Eye colour:
Hair style and colour:
Beard or moustache:
Clothes, main colour, second colour:
Trousers, skirt or shorts, and colour:
Shoes and colour:
Glasses, jewellery, hat:
```

For example:

```text
Name and part in the story: Grandma, who tells the story
Age, man or woman: elder, woman
Height and build: usual height, average
Skin colour: #b5805c
Eye colour: dark brown #3e2414
Hair style and colour: bun, grey #a9a5a0
Beard or moustache: none
Clothes, main colour, second colour: sari, maroon #8c2f3a, gold #c79a3c
Trousers, skirt or shorts, and colour: none
Shoes and colour: dark brown #4a2f1f
Glasses, jewellery, hat: glasses and bindi
```

**What it cannot do:** copy a face from a photo, or draw a certain cloth pattern, logo, tattoo or scar.

### Tips for the voice

- Read the lines in the same order as the script, and leave **half a second of silence between lines**. That is where the recording is cut.
- wav, mp3, m4a, aac, ogg, opus and flac work, up to 15 minutes.
- The preview shows where each line was cut. If one is wrong, tell the assistant the right start and end times.
- Only use a voice you have the right to use.

### How long it takes

About 25 to 30 seconds of work for each second of a 1080×1920 or 1920×1080 video on an Apple M-series laptop with 18 cores and 24 GB of memory, so a 1-minute video takes 25 to 30 minutes and a 5-minute video 2 to 2½ hours. The `storybook` look takes less. Smaller pictures are faster. A preview takes a few seconds.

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
| `human.py`, `body.py`, `face.py`, `adults.py` | Real human heads and bodies, hair, and the clothes on them |
| `sets.py`, `places.py` | Rooms, garden, office, street, props, light |
| `engine.py` | The 3D renderer: triangles, shadows, soft light, painted look |
| `audio.py` | Cuts the recording, reads the lips from the sound, makes music and effects |
| `worker.py` | Draws the frames on all processor cores and joins them with the sound |
| `server.py` | The MCP tools |

### What a storyboard can use

| | |
|---|---|
| **People** | bodies: small_child, child, teen, woman, man, elder · hair: short, neat, bob, long, bun, high_bun, ponytail, pigtails, bald · outfits: tshirt, shirt, vest, hoodie, kurta, dress, robe, sari, wide_sari, sweater, blazer · worn with shorts, trousers, skirt · hats: cap, straw_hat, turban, crown · beard, moustache, tie, glasses, earrings, bangles, flowers, bindi |
| **Animals** | dog, cat, fox, rabbit, bear, lion. They can talk |
| **Places** | living, bedroom, kitchen, room, garden, field, office, classroom, library, study, hall, street. Furnish `room` and `field` yourself |
| **Props** | ball, car, book, bowl, banana, apple, flower, gift, umbrella, bag, pot, plant, lamp, table, sofa, stool, tree, rock, box, heart, sign, desk, chair, laptop, monitor, phone, papers, open_book, certificate, poster, trophy, backpack, cup, briefcase, clock, whiteboard, bookshelf, podium, bench, door, custom. `custom` is anything you build from simple shapes |
| **Light** | day, dusk, night, rain |
| **Actions** | walk, run, wave, point, cheer, jump, clap, think, nod, shake_head, bow, stand_up, sit_down, dance, type, write, head_in_hands, in the poses stand, sit, in_bed, sleep, and holding a prop |
| **Feelings** | neutral, happy, laughing, sad, crying, angry, surprised, worried, sleepy, proud |
| **Music** | happy, playful, warm, lullaby, sad, hopeful, inspiring, tense, none |
| **Camera** | wide, medium, close · still, push_in, pull_out, pan_left, pan_right, follow |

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
- The home rooms and the garden have a South Indian village style; the office, classroom, library, study, hall and street are modern. Wall and floor colours can be changed.
- Animals are still painted, big-eyed characters, also next to realistic people.
- It does not make voices. Without a recording the lines are silent.
- No subtitles. Signs show the letters of the fonts on your computer; joined scripts such as Telugu or Arabic may look wrong on signs.
- One video at a time, at most 10 minutes long and 2560×1440.

## Privacy and safety

The server opens no network connection and no port, and it never runs code from a storyboard. It reads only the voice files you name and writes only to its own folder. Details and how to report a problem: [SECURITY.md](SECURITY.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Licensed under [Apache 2.0](LICENSE). The human body data in `src/script_to_video/data` comes from [MakeHuman](https://github.com/makehumancommunity/makehuman) and is in the public domain (CC0); `tools/pack_people.py` shows how it was packed.
