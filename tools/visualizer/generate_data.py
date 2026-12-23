#!/usr/bin/env python3
"""Generic point-by-point visualizer for a `full_inference.py` run: cuts one short clip per
point from the source video and writes data.json for index.html (served locally, see README).

Usage:
  python tools/visualizer/generate_data.py --results out/my_match/results.json \
      --video /path/to/my_match.mp4 --out_dir tools/visualizer
  python -m http.server 8080 --bind 127.0.0.1 --directory tools/visualizer   # then open index.html

The source video and the clips cut from it are broadcast content: keep --out_dir and its clips/
off any public host, bind the http.server to 127.0.0.1 only.
"""
import argparse
import json
import os
import subprocess


def cut_clip(video, start_frame, end_frame, fps, pad_start, pad_end, out_path):
    t_start = max(0, start_frame - pad_start) / fps
    n_frames = (end_frame - start_frame) + pad_start + pad_end
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(t_start),
        "-i", video,
        "-frames:v", str(n_frames),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-an",
        "-movflags", "+faststart",
        "-loglevel", "error",
        out_path,
    ]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="results.json produced by full_inference.py")
    ap.add_argument("--video", required=True, help="source match video (same one full_inference.py ran on)")
    ap.add_argument("--out_dir", default=os.path.dirname(os.path.abspath(__file__)),
                     help="where to write clips/ and data.json (default: this tools/visualizer/ dir)")
    ap.add_argument("--title", default=None, help="page title override (default: built from match_meta)")
    ap.add_argument("--pad_start", type=int, default=10, help="extra frames kept before frame_start")
    ap.add_argument("--pad_end", type=int, default=40, help="extra frames kept after frame_end")
    a = ap.parse_args()

    d = json.load(open(a.results))
    fps = d["fps"]
    meta = d["match_meta"]
    pts = [p for p in d["points"] if p.get("frame_start") is not None and p.get("caption")]
    pts.sort(key=lambda p: p["frame_start"])

    clips_out = os.path.join(a.out_dir, "clips")
    os.makedirs(clips_out, exist_ok=True)
    out_clips = []
    for i, p in enumerate(pts):
        fs, fe = p["frame_start"], p["frame_end"]
        clip_name = f"point_{i:03d}_{fs}_{fe}"
        out_path = os.path.join(clips_out, clip_name + ".mp4")
        if not os.path.exists(out_path):
            cut_clip(a.video, fs, fe, fps, a.pad_start, a.pad_end, out_path)
        clip_local_start = fs - a.pad_start

        events = []
        for e in (p.get("pred_events") or []):
            events.append({"frame": e["frame"] - clip_local_start, "attrs": e.get("attrs") or []})
        events.sort(key=lambda e: e["frame"])

        sb = p.get("score_before_ocr") or {}
        out_clips.append({
            "video": clip_name,
            "video_url": f"clips/{clip_name}.mp4",
            "caption": p["caption"],
            "num_frames": (fe - fs) + a.pad_start + a.pad_end,
            "fps": fps,
            "near_name": p.get("near_name"),
            "far_name": p.get("far_name"),
            "events": events,
            "winner": p.get("winner_in_prompt"),
            "winner_source": p.get("winner_source"),
            "meta": {
                "tournament": meta.get("tournament"),
                "round": meta.get("round"),
                "surface": meta.get("surface"),
                "p1_name": meta.get("p1_name"),
                "p2_name": meta.get("p2_name"),
                "server": sb.get("server"),
                "sets": sb.get("sets"),
                "games": sb.get("games"),
                "points": sb.get("points"),
                "winner": p.get("winner_in_prompt"),
            },
        })
        if (i + 1) % 20 == 0:
            print(f"  {i + 1}/{len(pts)} clips")

    title = a.title or f"SpotCap, {meta.get('p1_name')} vs {meta.get('p2_name')} ({meta.get('tournament')}, {meta.get('round')})"
    data_out = os.path.join(a.out_dir, "data.json")
    json.dump({"title": title, "clips": out_clips}, open(data_out, "w"), indent=2, ensure_ascii=False)
    print(f"OK : {len(out_clips)} clips -> {data_out}")


if __name__ == "__main__":
    main()
