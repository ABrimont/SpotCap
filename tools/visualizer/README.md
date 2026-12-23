# Point-by-point visualizer

Watches a `full_inference.py` run point by point: continuous video playback, spotted shots
auto-synced to the video's timeline, and the generated caption streamed in once the point ends.

```bash
python tools/visualizer/generate_data.py --results out/my_match/results.json \
    --video /path/to/my_match.mp4 --out_dir tools/visualizer
python -m http.server 8080 --bind 127.0.0.1 --directory tools/visualizer
# open http://127.0.0.1:8080/index.html
```

`generate_data.py` cuts one short clip per point into `clips/` (ffmpeg, re-encoded, no audio) and
writes `data.json`; `index.html` just reads those two over HTTP, nothing is hardcoded to a
specific match.

**Do not publish the clips.** The source video and anything cut from it is broadcast content, not
part of this repository, keep `clips/` and `data.json` local, and bind the http server to
`127.0.0.1` only (never `0.0.0.0` or a public host).
