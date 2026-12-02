#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sudo apt update
sudo apt install -y python3-venv python3-picamera2 python3-tk python3-opencv libgl1 rpicam-apps
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[export]'
bovine-detector doctor
