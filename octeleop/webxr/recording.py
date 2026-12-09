"""Write the live simulation camera to a local H.264 MP4."""

import subprocess
from datetime import datetime

import imageio_ffmpeg


class Recorder:
    def __init__(self, folder, width, height, fps):
        self.folder = folder
        self.width, self.height, self.fps = width, height, fps
        self.process = None
        self.frames = 0

    @property
    def active(self):
        return self.process is not None

    def toggle(self):
        if self.active:
            self.close()
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            self.path = self.folder / f"aloha-stacking-{stamp}.mp4"
            self.partial = self.path.with_suffix(".part.mp4")
            self.process = subprocess.Popen(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-n",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{self.width}x{self.height}",
                    "-framerate",
                    str(self.fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.partial),
                ],
                stdin=subprocess.PIPE,
                start_new_session=True,
            )
        except (OSError, RuntimeError) as exc:
            print(f"Could not start MP4 recording. {exc}", flush=True)
        else:
            self.frames = 0
            print(f"Recording MP4\n{self.path}", flush=True)

    def write(self, image):
        if self.active:
            try:
                self.process.stdin.write(image.tobytes())
                self.frames += 1
            except OSError:
                self.close()

    def close(self):
        process, self.process = self.process, None
        if process is None:
            return
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        if not self.frames:
            self.partial.unlink(missing_ok=True)
        elif code == 0 and self.partial.exists():
            self.partial.rename(self.path)
            print(f"Saved MP4\n{self.path}", flush=True)
        else:
            print(f"Could not finish MP4. FFmpeg exited with code {code}. Partial file: {self.partial}", flush=True)
