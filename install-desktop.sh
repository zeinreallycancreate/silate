#!/bin/sh
# Optional per-user launcher for desktop menus and Wayland portal identification.
set -eu
cd "$(dirname "$0")"
uv sync --frozen --no-dev --inexact
QT_QPA_PLATFORM=offscreen .venv/bin/python - <<'PY'
import os
from pathlib import Path
from PySide6.QtWidgets import QApplication
from silate.visual import logo
app=QApplication([])
root=Path.cwd()
directory=Path(os.environ.get("XDG_DATA_HOME") or Path.home()/".local/share")/"applications"
directory.mkdir(parents=True,exist_ok=True)
entry=directory/"app.silate.Silate.desktop"
icon=root/".venv"/"silate.png"
if not logo().pixmap(128,128).save(str(icon)):
    raise SystemExit("Could not save Silate icon.")
if entry.exists() and "X-Silate-Launcher=true" not in entry.read_text():
    raise SystemExit(f"Another launcher already exists at {entry}")
exe=str(root/".venv"/"bin"/"python").replace("%","%%")
for c in ('\\','"','`','$'):
    exe=exe.replace(c,'\\'+c)
entry.write_text(f"""[Desktop Entry]
Type=Application
Name=Silate
Comment=Local visual dictation
Exec="{exe}" -m silate
Path={root}
Icon={icon}
Terminal=false
Categories=Utility;Accessibility;
X-Silate-Launcher=true
""",encoding="utf8")
print(entry)
PY
