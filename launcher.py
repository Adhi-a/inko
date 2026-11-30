"""One-command launcher for the Inko Fine Art Studio.

Creates a virtual environment (if missing), installs all dependencies,
and starts the Gradio web server on http://127.0.0.1:7860.

Usage:
    python launcher.py                     # default: localhost:7860
    python launcher.py --port 8080         # custom port
    python launcher.py --share             # generate a public Gradio link
    python launcher.py --host 0.0.0.0      # listen on all interfaces
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"

# Platform-specific paths inside the venv.
if sys.platform == "win32":
    PYTHON = VENV / "Scripts" / "python.exe"
    PIP = VENV / "Scripts" / "pip.exe"
else:
    PYTHON = VENV / "bin" / "python"
    PIP = VENV / "bin" / "pip"

# Packages the web app needs beyond pyproject.toml core deps.
EXTRA_PACKAGES = ["gradio>=6.0", "numpy"]


def run(args: list[str], *, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    """Run a command, printing it first for visibility."""
    print(f"\n> {' '.join(str(a) for a in args)}")
    return subprocess.run(args, check=check, **kwargs)


def ensure_venv() -> None:
    """Create the virtual environment when it does not exist."""
    if PYTHON.exists():
        return
    print("Creating virtual environment ...")
    run([sys.executable, "-m", "venv", str(VENV)])


def install_dependencies() -> None:
    """Install core project packages and the extras needed by the web app."""
    print("Installing project dependencies ...")
    run([str(PIP), "install", "--quiet", "-e", str(ROOT)])

    print("Installing web-app extras ...")
    run([str(PIP), "install", "--quiet", *EXTRA_PACKAGES])


def packages_present() -> bool:
    """Quick check: can the venv import the key modules the app needs?"""
    probe = (
        "import gradio, numpy, torch, transformers, diffusers, PIL; "
        "from demo.generation import CANVASES; "
        "print('ok')"
    )
    result = run(
        [str(PYTHON), "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and "ok" in result.stdout


def launch(host: str, port: int, share: bool, inbrowser: bool = True) -> None:
    """Start the Gradio server as a child process and wait for it."""
    launch_code = (
        "from demo.app import launch; "
        f"launch(server_name={host!r}, server_port={port!r}, share={share!r}, inbrowser={inbrowser!r})"
    )
    run([str(PYTHON), "-u", "-c", launch_code], cwd=str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Inko Fine Art Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Server bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--reinstall", action="store_true", help="Force reinstall of all dependencies")
    args = parser.parse_args()

    ensure_venv()

    if args.reinstall or not packages_present():
        install_dependencies()
    else:
        print("All dependencies already installed.")

    print(f"\nStarting Inko Fine Art Studio on http://{args.host}:{args.port} ...")
    launch(args.host, args.port, args.share, inbrowser=not args.no_browser)


if __name__ == "__main__":
    main()
