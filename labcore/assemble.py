"""Join the recorded acceptance session with the two live drill recordings."""

import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg


def combine():
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    v = Path("videos")
    original = v / "lab8.mp4"
    src = Path("runtime/defense/lab8.mp4")
    for n in range(1, 8):
        file = src.parent / f"lab{n}.mp4"
        if file.exists():
            shutil.copyfile(file, v / file.name)
    args = [ff, "-loglevel", "error", "-y"]
    for f in (src, v / "load_x20.mp4", v / "incidents_x10.mp4"):
        args += ["-i", str(f)]
    graph = ";".join(
        f"[{i}:v]scale=1440:810,setsar=1,setpts=(PTS-STARTPTS)/{s},fps=20[v{i}]"
        for i, s in enumerate((1.4, 1, 1))
    )
    graph += ";[v0][v1][v2]concat=n=3:v=1:a=0[out]"
    subprocess.run(
        [
            *args,
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-threads",
            "3",
            "-c:v",
            "libx264",
            "-crf",
            "21",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(original),
        ],
        check=True,
    )
    for file in sorted(v.glob("*.mp4")):
        subprocess.run(
            [
                ff,
                "-xerror",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(file),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )
        frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(file))
        print(file.name, frames, seconds, flush=True)
        if file.name.startswith("lab"):
            assert 180 <= seconds <= 300


if __name__ == "__main__":
    combine()
