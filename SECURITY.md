# Security

## Reporting a problem

Please do **not** open a public issue. Use **Security → Report a vulnerability** on this repository; only the maintainer sees it. You will get an answer within 7 days.

Only the newest version on `main` gets fixes.

## What the server can and cannot do

- It talks over standard input and output only. It opens no port and makes no network connection.
- A storyboard is data. Every field is checked, unknown fields are refused, and nothing in it is run as code.
- Voice files must be full local paths with a known sound extension. The format is forced and ffmpeg may open local files only, so a disguised playlist cannot fetch anything.
- Programs are started with fixed argument lists, never through a shell.
- It writes only inside its own folder (`~/script-to-video` or `SCRIPT_TO_VIDEO_DIR`), under names it makes itself.
- Picture size, video length and the number of shots, people and props are limited, and only one video is made at a time.

It runs with your own user rights, so an assistant that uses it can name any sound file you can read. Look at what your assistant asks for before you allow it.
