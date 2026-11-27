# -*- mode: python ; coding: utf-8 -*-
# Build: .venv\Scripts\pyinstaller herbert.spec --noconfirm
# Output: dist\Herbert.exe (onefile, sin consola). La UI (ui/) va embebida.

from pathlib import Path

UI_FILES = ["index.html", "styles.css", "app.js", "i18n.js", "markdown.js"]
# Herbert-only skills (read by job_advisor/skills_loader.py from the bundle).
# SEC-22: resolved from the spec's own folder, not the current directory.
SKILL_FILES = sorted((Path(SPECPATH) / "job_advisor" / "skills_runtime").glob("*.md"))
assert SKILL_FILES, "no skills found in job_advisor/skills_runtime"

a = Analysis(
    ["app_desktop.py"],
    pathex=[],
    binaries=[],
    datas=(
        [(str(Path(SPECPATH) / "ui" / name), "ui") for name in UI_FILES]
        + [(str(p), "job_advisor/skills_runtime") for p in SKILL_FILES]
    ),
    # anthropic / numpy are found by PyInstaller's import analysis; the anthropic wheel
    # carries no runtime data files (only .md / py.typed), so collect_data_files is not needed.
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "streamlit", "pytest"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="Herbert",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
