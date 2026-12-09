"""Serve ALOHA teleoperation and a simulated tabletop camera to Quest."""

import argparse
import contextlib
import hmac
import io
import json
import os
import secrets
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import distribution
from pathlib import Path

from .control import State
from .transport import open_tunnel, open_usb


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, code, body=b"", mime="text/plain"):
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") == self.server.route:
            self.reply(200, self.server.page, "text/html; charset=utf-8")
        elif self.path == "/preview" and self.authorized():
            with self.server.state.lock:
                jpeg = self.server.state.picture
            self.reply(200 if jpeg else 204, jpeg, "image/jpeg")
        else:
            self.reply(404)

    def do_HEAD(self):
        self.reply(204 if self.path.rstrip("/") == self.server.route else 404)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("X-Session", "").encode(), self.server.token.encode())

    def do_POST(self):
        if self.path != "/step" or not self.authorized():
            return self.reply(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024:
                raise ValueError
            picture = self.server.state.submit(json.loads(self.rfile.read(length)))
        except (AttributeError, ValueError, KeyError, TypeError, OverflowError):
            return self.reply(400)
        self.reply(200 if picture else 204, picture, "image/jpeg")


def configure_macos_loader():
    if sys.platform != "darwin":
        return
    # Locate the installed wheel without importing its native extensions.
    dist = distribution("mujoco")
    dirs = {
        dist.locate_file(entry).resolve().parent
        for entry in dist.files or ()
        if entry.name.startswith("libmujoco.") and entry.suffix == ".dylib" and dist.locate_file(entry).is_file()
    }
    if len(dirs) != 1:
        raise SystemExit(f"MuJoCo {dist.version}: could not locate the MuJoCo dylib: {dirs}")
    directory = str(dirs.pop())
    search = os.environ.get("DYLD_LIBRARY_PATH", "")
    if search.split(os.pathsep)[0] == directory:
        return
    if os.environ.get("QUEST_MJLAB_LOADER_RETRY") == directory:
        raise SystemExit("Python stripped DYLD_LIBRARY_PATH. Use uv-managed Python.")
    env = os.environ.copy()
    env["QUEST_MJLAB_LOADER_RETRY"] = directory
    env["DYLD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (directory, search)))
    # dyld reads this setting when Python starts.
    os.execve(sys.executable, [sys.executable, "-m", "octeleop.webxr", *sys.argv[1:]], env)


def simulate(server, connect, stack, args):
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    from .aloha import Tabletop
    from .recording import Recorder

    print("Loading ALOHA and the OCBench cubes...", flush=True)
    scene = Tabletop()
    width, height, fps = 800, 600, 15
    renderer = mujoco.Renderer(scene.model, height=height, width=width)
    stack.callback(renderer.close)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    font = ImageFont.load_default(size=16)
    recorder = Recorder(args.record_dir, width, height, fps)
    stack.callback(recorder.close)
    connected = False
    tunnel = None
    next_image = 0.0
    reset_count = 0
    print("Left X or Y: reset. Right A: start or stop MP4 recording.", flush=True)

    while tunnel is None or tunnel.poll() is None:
        start = time.monotonic()
        hands, commands = server.state.sample()
        for command in commands:
            if command == "reset":
                scene.reset()
                reset_count += 1
            elif command == "record":
                recorder.toggle()
        scene.step(hands if "reset" not in commands else (None, None))

        if start >= next_image:
            renderer.update_scene(scene.data, camera="stacking", scene_option=options)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((18, 17, 305, 50), radius=9, fill="#10202a")
            draw.text((29, 25), "ALOHA  /  CUBE STACKING", font=font, fill="#ecf4f2")
            labels = []
            for side, hand in zip(("L", "R"), hands, strict=True):
                label = "--" if hand is None else f"{round(hand.trigger * 100)}%"
                labels.append(f"{side} {label}")
            draw.rounded_rectangle((18, height - 50, 305, height - 17), radius=9, fill="#10202a")
            draw.text((29, height - 42), "  |  ".join(labels) + f"  |  Reset {reset_count}", font=font, fill="#ecf4f2")
            if recorder.active:
                seconds = recorder.frames // fps
                draw.rounded_rectangle((width - 128, 17, width - 18, 50), radius=9, fill="#701b2d")
                draw.text((width - 119, 25), f"REC {seconds // 60:02}:{seconds % 60:02}", font=font, fill="#fff2ef")
            recorder.write(image)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=83)
            with server.state.lock:
                server.state.picture = buf.getvalue()
            if not connected:
                tunnel = connect()
                connected = True
                if args.record:
                    recorder.toggle()
                next_image = time.monotonic()
            else:
                next_image += 1 / fps
                if next_image < start:
                    next_image = start + 1 / fps
        time.sleep(max(0.0, 1 / scene.rate - (time.monotonic() - start)))

    raise SystemExit(f"Cloudflare tunnel exited with code {tunnel.returncode}.")


def main():
    parser = argparse.ArgumentParser(description="Stack cubes with the two ALOHA arms from Quest.")
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument("--usb", action="store_true", help="connect over USB using ADB")
    transport.add_argument("--local", action="store_true", help="preview in your Mac browser")
    parser.add_argument("--record", action="store_true", help="start MP4 recording after connecting")
    parser.add_argument("--record-dir", type=Path, default=Path.cwd() / "recordings", help="MP4 output directory")
    args = parser.parse_args()
    configure_macos_loader()
    if not args.local:
        cli = shutil.which("adb" if args.usb else "cloudflared")
        if not cli:
            raise SystemExit("brew install --cask android-platform-tools" if args.usb else "brew install cloudflared")
        open_connection = open_usb if args.usb else open_tunnel
    with contextlib.ExitStack() as stack:
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Handler))
        server.state = State()
        server.route = "/" + secrets.token_urlsafe(18)
        server.token = secrets.token_urlsafe(24)
        server.page = Path(__file__).with_name("quest.html").read_text().replace("__TOKEN__", server.token).encode()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        stack.callback(server.shutdown)

        def connect():
            if args.local:
                print(f"Mac preview\nhttp://127.0.0.1:{server.server_port}{server.route}\n", flush=True)
                return None
            return open_connection(server, cli, stack)

        simulate(server, connect, stack, args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
