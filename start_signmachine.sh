#!/bin/bash
cd "$HOME/hkjowf"

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export WAYLAND_DISPLAY=wayland-0
export DISPLAY=:0
export LANG=C.UTF-8

exec "$HOME/hkjowf/.venv313/bin/python" signmachine_gui.py
