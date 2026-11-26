# -*- coding: utf-8 -*-
"""Entry point of the portable (PyInstaller) satocc release.

Running the executable **without arguments opens the GUI**; any CLI subcommand
(``version`` / ``doctor`` / ``fetch`` / ``band`` / ``passes`` / ``local``) works
exactly like ``python -m satocc <subcommand>``.
"""
import os
import sys


def _activate_package_dir() -> None:
    """Run from the directory the executable lives in.

    The package keeps its datasets in ``<app>/_internal/data`` and writes
    results to ``<app>/out``; chdir'ing makes the relative defaults behave the
    same no matter where the user starts the program from (desktop shortcut,
    Explorer double-click, cmd in another folder ...).
    """
    if getattr(sys, "frozen", False):
        base = os.path.dirname(os.path.abspath(sys.executable))
        try:
            os.chdir(base)
        except OSError:
            pass


def _setup_console() -> None:
    """Make the Windows console UTF-8 so °, ′, ″ and CJK all print.

    A Chinese Windows console defaults to CP936 (GBK), which cannot encode the
    prime/double-prime characters used in the reports; that raised
    ``UnicodeEncodeError`` when the exe printed a table.  Switching the console
    to UTF-8 and reconfiguring the streams (with ``errors="replace"`` as a
    safety net) keeps the CLI usable on any machine.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleOutputCP(65001)
        kernel32.SetConsoleCP(65001)
    except Exception:
        pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main() -> int:
    _activate_package_dir()
    _setup_console()
    argv = sys.argv[1:]
    if not argv:
        argv = ["gui"]
    from satocc.cli import main as cli_main

    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
