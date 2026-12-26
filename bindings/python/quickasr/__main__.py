"""The quickasr CLI that comes with the library in the wheel."""

import os
import subprocess
import sys


def main() -> None:
    windows = sys.platform == "win32"
    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quickasr.exe" if windows else "quickasr")
    if not os.path.isfile(exe):
        sys.exit("quickasr: this installation has no CLI (the wheels do)")
    args = ["quickasr", *sys.argv[1:]]
    if not windows:
        os.execv(exe, args)
    p = subprocess.Popen(args, executable=exe)
    while True:
        try:
            sys.exit(p.wait())
        except KeyboardInterrupt:
            pass  # the CLI got it too, and ends


if __name__ == "__main__":
    main()
