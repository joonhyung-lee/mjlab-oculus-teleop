"""Connect Quest Browser through Cloudflare HTTPS or USB ADB."""

import contextlib
import os
import re
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def open_tunnel(server, cli, stack):
    for attempt in range(1, 4):
        print(f"Opening the Quest HTTPS tunnel (attempt {attempt} of 3)...", flush=True)
        try:
            tunnel, url = _connect_tunnel(cli, server.server_port, server.route, stack)
        except RuntimeError as exc:
            print(f"HTTPS tunnel attempt {attempt} of 3 failed. {exc}", flush=True)
            if attempt < 3:
                time.sleep(5 * attempt)
        else:
            print(f"\nQuest Browser URL\n{url}\n", flush=True)
            launch_url = "https://www.oculus.com/open_url/?" + urlencode({"url": url})
            print(f"Send to Quest from your Mac or phone\n{launch_url}\n", flush=True)
            return tunnel
    raise SystemExit("Could not open the Quest HTTPS tunnel. For USB, run bash setup.sh --webxr --usb.")


def _connect_tunnel(cli, port, route, stack):
    origin = f"http://127.0.0.1:{port}"
    with contextlib.ExitStack() as cleanup:
        tunnel = subprocess.Popen(
            [cli, "tunnel", "--protocol", "http2", "--url", origin],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ready = threading.Event()
        url = None

        def read_logs():
            nonlocal url
            with tunnel.stdout:
                for line in tunnel.stdout:
                    match = re.search(r"\|\s*(https://[a-z0-9-]+\.trycloudflare\.com)\s*\|", line)
                    if match:
                        url = match.group(1) + route
                    elif "Registered tunnel connection" in line and url:
                        ready.set()
                    elif " INF " not in line or ("precheck " in line and "status=fail" in line):
                        print(line.rstrip(), flush=True)
            ready.set()

        reader = threading.Thread(target=read_logs, daemon=True)
        reader.start()

        def stop():
            if tunnel.poll() is None:
                tunnel.terminate()
                try:
                    tunnel.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    tunnel.kill()
                    tunnel.wait()
            reader.join(timeout=2)

        cleanup.callback(stop)
        registered = ready.wait(timeout=35) and url and tunnel.poll() is None
        # The new public hostname can take time to propagate through DNS caches.
        deadline = time.monotonic() + 120
        error = "Cloudflare connection timed out"
        if registered:
            print("Tunnel registered. Waiting for the public HTTPS URL...", flush=True)
        while registered and tunnel.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(Request(url, method="HEAD"), timeout=3) as response:
                    if response.status != 204:
                        raise URLError(f"HTTP {response.status}")
            except OSError as exc:
                error = str(exc)
                time.sleep(2)
            else:
                stack.callback(cleanup.pop_all().close)
                return tunnel, url
        if tunnel.poll() is not None:
            error = f"cloudflared exit code {tunnel.returncode}"
        raise RuntimeError(error)


def open_usb(server, adb, stack):
    selector = ["-s", os.environ["ANDROID_SERIAL"]] if os.getenv("ANDROID_SERIAL") else ["-d"]
    serial = subprocess.run(
        [adb, *selector, "get-serialno"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if serial.returncode:
        raise SystemExit(
            "Connect Quest with a USB data cable and allow USB debugging in the headset.\n" + serial.stderr.strip()
        )
    device = [adb, "-s", serial.stdout.strip()]
    mapping = subprocess.run(
        [*device, "reverse", "tcp:0", f"tcp:{server.server_port}"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if mapping.returncode:
        raise SystemExit(f"Quest USB port forwarding failed. {mapping.stderr.strip()}")
    port = int(mapping.stdout.strip())

    def remove_mapping():
        with contextlib.suppress(subprocess.TimeoutExpired):
            subprocess.run(
                [*device, "reverse", "--remove", f"tcp:{port}"],
                check=False,
                capture_output=True,
                timeout=5,
            )

    stack.callback(remove_mapping)
    print(f"\nQuest Browser URL\nhttp://localhost:{port}{server.route}\n", flush=True)
