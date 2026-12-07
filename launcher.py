"""One-command launcher for the Inko Fine Art Studio.

Creates a virtual environment (if missing), installs all dependencies,
starts the Gradio web server on http://127.0.0.1:7860, and opens the
website automatically in the default browser.

Usage:
    python launcher.py                     # default: localhost:7860
    python launcher.py --port 8080         # custom port
    python launcher.py --share             # generate a public Gradio link
    python launcher.py --host 0.0.0.0      # listen on all interfaces
"""

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
import webbrowser
from pathlib import Path

# Packages the web app needs beyond pyproject.toml core deps.
EXTRA_PACKAGES = ["gradio>=6.0", "numpy"]


def is_project_root(path: Path) -> bool:
    """Return True if path looks like the Inko repository root."""
    return (path / "demo" / "app.py").is_file() and (path / "pyproject.toml").is_file()


def resolve_root() -> Path:
    """Locate the Inko repository root for both script and frozen exe runs."""
    candidates: list[Path] = []
    if env_root := os.environ.get("INKO_ROOT"):
        candidates.append(Path(env_root))

    base = (
        Path(sys.executable).resolve().parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parent
    )
    candidates.extend([base, base.parent, Path.cwd(), Path.cwd().parent])

    for candidate in candidates:
        if is_project_root(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not locate the Inko project folder (expected demo/app.py and pyproject.toml).\n"
        "Run this launcher inside the Inko folder (or dist/), or set INKO_ROOT."
    )


def venv_paths(root: Path) -> tuple[Path, Path, Path]:
    """Return (venv_dir, python_exe, pip_exe) for the current platform."""
    venv = root / ".venv"
    if sys.platform == "win32":
        return venv, venv / "Scripts" / "python.exe", venv / "Scripts" / "pip.exe"
    return venv, venv / "bin" / "python", venv / "bin" / "pip"


def find_system_python() -> str:
    """Find a system Python executable when running inside a frozen bundle."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    for candidate in ("python", "python3", "py"):
        if found := shutil.which(candidate):
            return found
    raise RuntimeError("Python 3.12+ is required on PATH to create the virtual environment.")


def run(args: list[str], *, check: bool = True, **kwargs) -> subprocess.CompletedProcess:
    """Run a command, printing it first for visibility."""
    print(f"\n> {' '.join(str(a) for a in args)}")
    return subprocess.run(args, check=check, **kwargs)


def ensure_venv(venv: Path, python_exe: Path) -> None:
    """Create the virtual environment when it does not exist."""
    if python_exe.exists():
        return
    print("Creating virtual environment ...")
    base_python = find_system_python()
    cmd = [base_python, "-3", "-m", "venv", str(venv)] if Path(base_python).stem.lower() == "py" else [base_python, "-m", "venv", str(venv)]
    run(cmd)


def install_dependencies(root: Path, pip_exe: Path) -> None:
    """Install core project packages and the extras needed by the web app."""
    print("Installing project dependencies ...")
    run([str(pip_exe), "install", "--quiet", "-e", str(root)])

    print("Installing web-app extras ...")
    run([str(pip_exe), "install", "--quiet", *EXTRA_PACKAGES])


def packages_present(root: Path, python_exe: Path) -> bool:
    """Quick check: can the venv import the key modules the app needs?"""
    probe = (
        "import gradio, numpy, torch, transformers, diffusers, PIL; "
        "from demo.generation import CANVASES; "
        "print('ok')"
    )
    result = run(
        [str(python_exe), "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(root),
    )
    return result.returncode == 0 and "ok" in result.stdout


def server_already_running(host: str, port: int) -> str | None:
    """Return the local URL if Inko is already serving on host:port."""
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{connect_host}:{port}"
    try:
        with urllib.request.urlopen(url, timeout=1.5) as resp:
            body = resp.read(8192).decode("utf-8", errors="ignore")
            if resp.status == 200 and "Inko" in body:
                return url
    except Exception:
        return None
    return None


def launch(root: Path, python_exe: Path, host: str, port: int, share: bool, inbrowser: bool = True) -> None:
    """Start the Gradio server as a child process and wait for it."""
    launch_code = (
        "from demo.app import launch; "
        f"launch(server_name={host!r}, server_port={port!r}, share={share!r}, inbrowser={inbrowser!r})"
    )
    run([str(python_exe), "-u", "-c", launch_code], cwd=str(root))


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Inko Fine Art Studio")
    parser.add_argument("--host", default="127.0.0.1", help="Server bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    parser.add_argument("--reinstall", action="store_true", help="Force reinstall of all dependencies")
    args = parser.parse_args()

    root = resolve_root()
    venv, python_exe, pip_exe = venv_paths(root)

    if not args.share:
        if running_url := server_already_running(args.host, args.port):
            print(f"Inko Fine Art Studio is already running at {running_url}")
            if not args.no_browser:
                webbrowser.open(running_url)
            return

    ensure_venv(venv, python_exe)

    if args.reinstall or not packages_present(root, python_exe):
        install_dependencies(root, pip_exe)
    else:
        print("All dependencies already installed.")

    print(f"\nStarting Inko Fine Art Studio on http://{args.host}:{args.port} ...")
    launch(root, python_exe, args.host, args.port, args.share, inbrowser=not args.no_browser)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped Inko Fine Art Studio.")
    except Exception as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        if getattr(sys, "frozen", False):
            try:
                input("\nPress Enter to exit...")
            except EOFError:
                pass
        sys.exit(1)
