"""Standalone launcher for the local training dashboard."""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path

from ..dashboard.server import DashboardServer


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Serve the local DeiTNetraOCR training dashboard"
    )
    parser.add_argument(
        "--run-dir",
        required=True,
        help="Training run directory (contains logs/ and attention/)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Bind port (default 8765; 0 chooses a free port)",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the dashboard in the default web browser",
    )
    return parser.parse_args()


def main() -> int:
    """Start the dashboard and block until interrupted."""
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser()
    if not run_dir.is_dir():
        print(
            f"warning: run directory does not exist yet: {run_dir}",
            file=sys.stderr,
        )

    server = DashboardServer(run_dir, host=args.host, port=args.port)
    try:
        url = server.start(background=True)
    except OSError as exc:
        print(
            f"error: could not start dashboard on {args.host}:{args.port}: {exc}",
            file=sys.stderr,
        )
        return 1

    print(f"Dashboard: {url}")
    print("Press Ctrl-C to stop.")
    sys.stdout.flush()

    if args.open:
        try:
            webbrowser.open(url)
        except Exception as exc:  # best effort only
            print(f"warning: could not open browser: {exc}", file=sys.stderr)

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
