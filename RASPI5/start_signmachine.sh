#!/bin/bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1

python_path=".venv313/bin/python"
if [[ ! -x "$python_path" ]]; then
    python_path="../.venv313/bin/python"
fi

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export WAYLAND_DISPLAY=wayland-0
export DISPLAY=:0
export LANG=C.UTF-8

exec "$python_path" signmachine_gui.py
