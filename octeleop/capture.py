"""Capture the mjlab Viser scene in headless Chromium."""

import sys
from contextlib import contextmanager
from math import radians
from threading import Event

import numpy as np
import viser
from mjlab.viewer.viser.scene import MjlabViserScene
from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright
from viser.transforms import SO3

TARGET_COLOR = (0, 157, 141)
WIDTH, HEIGHT = 960, 540
INSET_SIZE = (288, 162)
# MuJoCo cameras look along -z with +y up; Viser looks along +z with +y down.
MJ_TO_VISER = np.diag((1, -1, -1))
HUD_FONT = ImageFont.load_default(size=21)


@contextmanager
def viser_capture(model):
    server = viser.ViserServer(host="127.0.0.1")
    try:
        scene = MjlabViserScene(server, model, num_envs=1)
        # Camera poses and the target marker are in world coordinates.
        scene.camera_tracking_enabled = False
        marker = server.scene.add_icosphere("/target", radius=0.008, color=TARGET_COLOR, cast_shadow=False)
        connected = Event()

        @server.on_client_connect
        def on_connect(_):
            connected.set()

        with sync_playwright() as playwright:
            args = (
                ["--enable-gpu", "--use-angle=metal"] if sys.platform == "darwin" else ["--enable-unsafe-swiftshader"]
            )
            browser = playwright.chromium.launch(args=args)
            try:
                page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT})
                page.goto(f"http://127.0.0.1:{server.get_port()}")
                page.locator("canvas").first.wait_for(state="visible", timeout=15_000)
                if not connected.wait(15):
                    raise RuntimeError("The mjlab Viser viewer did not connect")
                client = next(iter(server.get_clients().values()))

                def capture(camera, size=(WIDTH, HEIGHT)):
                    position, rotation, fov = camera
                    wxyz = SO3.from_matrix(rotation).wxyz
                    width, height = size
                    return Image.fromarray(client.get_render(height, width, position=position, wxyz=wxyz, fov=fov))

                yield scene, marker, capture
            finally:
                browser.close()
    finally:
        server.stop()


def mj_camera(data, camera, fov):
    rotation = data.cam_xmat[0, camera].numpy().reshape(3, 3) @ MJ_TO_VISER
    return data.cam_xpos[0, camera].numpy(), rotation, fov


def look_at(eye, target, fov):
    forward = np.asarray(target, dtype=float) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return eye, np.column_stack((right, down, forward)), radians(fov)


def compose(image, inset, label, status, *, inset_label=None):
    image.paste(inset, (WIDTH - inset.width - 20, 20))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.rectangle(
        (WIDTH - inset.width - 21, 19, WIDTH - 20, 20 + inset.height),
        outline=(70, 85, 94, 80),
    )
    if inset_label:
        x = WIDTH - inset.width - 10
        draw.rounded_rectangle((x, 30, x + 102, 54), radius=5, fill=(255, 255, 255, 215))
        draw.text((x + 8, 42), inset_label, fill="#192b35", anchor="lm")
    draw.rounded_rectangle(
        (20, 480, 940, 520),
        radius=10,
        fill=(255, 255, 255, 215),
        outline=(69, 89, 100, 64),
    )
    draw.ellipse((36, 494, 48, 506), fill=TARGET_COLOR)
    draw.text((58, 500), label, fill="#192b35", font=HUD_FONT, anchor="lm")
    draw.text((924, 500), status, fill="#192b35", font=HUD_FONT, anchor="rm")
    return image


def save_gif(path, images, frame_ms):
    palette = images[0].quantize(colors=127)
    palette.putpalette(palette.getpalette()[: 127 * 3] + list(TARGET_COLOR))
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    path.parent.mkdir(exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
