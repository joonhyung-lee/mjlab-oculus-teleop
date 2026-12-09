#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:-live}
case "$mode" in
  --webxr)
    shift
    exec uv run --no-project --python 3.11 --with 'mujoco==3.11.0' --with 'pillow>=10.1' \
      --with imageio-ffmpeg python -m octeleop.webxr "$@"
    ;;
  --help|-h) echo 'Usage: bash setup.sh [--install-only | --smoke | --reader]
       bash setup.sh --webxr [--usb | --local] [--record] [--record-dir DIR]'; exit 0 ;;
  live|--install-only|--smoke|--reader) ;;
  *) echo "Unknown option: $mode" >&2; exit 2 ;;
esac
if [[ "$(uname -s)/$(uname -m)" != Linux/x86_64 ]]; then
  echo 'This installer targets Ubuntu x86_64.' >&2; exit 1
fi

cache="$PWD/.cache"
mkdir -p "$cache"
# Serialize installs and release the lock before entering the viewer loop.
exec 9>"$cache/setup.lock"
flock 9
missing=()
for cmd in curl git; do command -v "$cmd" >/dev/null || missing+=("$cmd"); done
if [[ "$mode" != --smoke ]] && ! command -v adb >/dev/null; then
  missing+=(adb android-sdk-platform-tools-common)
fi
if (( ${#missing[@]} )); then
  admin=()
  if (( EUID != 0 )); then admin=(sudo); fi
  "${admin[@]}" apt-get update
  "${admin[@]}" apt-get install -y "${missing[@]}"
fi

export PATH="$cache/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl --fail --silent --show-error --location https://astral.sh/uv/install.sh -o "$cache/install-uv.sh"
  UV_UNMANAGED_INSTALL="$cache/bin" sh "$cache/install-uv.sh"
fi
# Use mjlab's own lockfile, including its tested PyTorch and Warp indexes.
mjlab_rev=0fb8a681136be94ffc636a3dd423cabb97d91f10
src="$cache/mjlab-$mjlab_rev"
if [[ ! -d "$src" ]]; then
  stage=$(mktemp -d "$cache/mjlab.XXXXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  git -C "$stage" init -q
  git -C "$stage" fetch -q --depth 1 https://github.com/mujocolab/mjlab.git "$mjlab_rev"
  git -C "$stage" checkout -q --detach FETCH_HEAD
  mv -T -- "$stage" "$src"
  trap - EXIT
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$mjlab_rev" ]] || { echo 'Unexpected mjlab revision' >&2; exit 1; }
backend=cpu
if command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q GPU; then backend=cu128; fi
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
# --inexact keeps lerobot, which mjlab's lockfile does not list.
uv sync --project "$src" --python 3.11 --frozen --no-dev --extra "$backend" --inexact
py="$PWD/.venv/bin/python"
# ponytail: lerobot pins numpy<2.3, so each run re-syncs numpy and pip downgrades it again (seconds, cached).
uv pip install --python "$py" --quiet "lerobot==0.4.4" \
  "specialist-description @ git+https://github.com/specialist-ai/specialist_description@56985a8b32018929b07f337bb0a5602e9b8d6f7a"

if [[ "$mode" != --smoke ]]; then
  apk="$cache/teleop-debug.apk"
  checksum=ea9883294ae6465f09d581d6c50f2939fff00890e4b3ead8316caae83df26341
  reader_rev=2cf70ab489348f68a25a40e0ce0878de3f587c3a
  if ! echo "$checksum  $apk" | sha256sum --check --status 2>/dev/null; then
    curl --fail --show-error --location --retry 2 \
      "https://media.githubusercontent.com/media/rail-berkeley/oculus_reader/$reader_rev/oculus_reader/APK/teleop-debug.apk" -o "$apk.part"
    echo "$checksum  $apk.part" | sha256sum --check
    mv "$apk.part" "$apk"
  fi
fi
flock -u 9
exec 9>&-
case "$mode" in
  --install-only) echo 'Environment ready. Connect Quest 2 and run bash setup.sh.'; exit 0 ;;
  --smoke) exec "$py" teleop.py --robot "${ROBOT:-yam}" --smoke ;;
esac
echo 'Connect Quest 2 via USB, enable Developer Mode, and approve USB debugging inside the headset.'
adb start-server
if [[ -n "${ANDROID_SERIAL:-}" ]]; then selector=(-s "$ANDROID_SERIAL"); else selector=(-d); fi
if ! timeout 45 adb "${selector[@]}" wait-for-usb-device; then
  adb devices -l
  echo 'Check the data cable and headset prompt. For multiple USB devices, set ANDROID_SERIAL. Rerun bash setup.sh.' >&2
  exit 1
fi
serial=$(adb "${selector[@]}" get-serialno)
model=$(adb -s "$serial" shell getprop ro.product.model | tr -d '\r')
if [[ "$model" != *Quest* ]]; then echo "Expected a Quest headset. Found: $model ($serial)" >&2; exit 1; fi
pkg=com.rail.oculus.teleop
if ! adb -s "$serial" shell pm path "$pkg" | grep -q '^package:'; then
  adb -s "$serial" install -t "$apk"
fi
adb -s "$serial" shell am start -W -n "$pkg/$pkg.MainActivity"
if [[ "$mode" == --reader ]]; then exec "$py" teleop.py --serial "$serial" --reader; fi
exec "$py" teleop.py --robot "${ROBOT:-yam}" --serial "$serial"
