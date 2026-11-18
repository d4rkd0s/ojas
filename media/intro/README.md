# Ojas intro clip (source)

Landscape draft 2, 29.5 s, 1920x1080, 30 fps. Rendered to `assets/ojas-intro.mp4`; the README shows
`assets/ojas-intro.webp`, a silent 12 fps preview that links to the mp4.

- `index.template.html`: every scene as a pure function of time `render(t)`. `__LOGO_D__` is replaced
  by the outlined ओजस् path from `logo_path.json` (Tiro Devanagari Sanskrit, via scripts/make_logo.py).
- `render.mjs`: headless Chromium (playwright-core) renders each frame into ffmpeg. Expects the built
  page at `../index.html` relative to itself; adjust the paths for your machine.
- `sound.py`: synthesized CC0 soundtrack (singing bowls and a drone in D, 60 BPM grid).
- `brag-plan.md`: storyboard and timings. `share-copy.txt`: post text.

Before release: swap the two illustrative terminal outputs for real `ojas` runs, add Logan's voiceover,
then make the vertical cut. Preview: `ffmpeg -i assets/ojas-intro.mp4 -vf fps=12,scale=880:-1 f%04d.png`
then `img2webp -loop 0 -kmin 1 -kmax 1 -lossy -q 80 -m 6 -d 83 f*.png -o assets/ojas-intro.webp`.
