"""Lance l'interface web sur mesure Griot IA (local PC ou hébergement cloud)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from griot_ia.web_app import create_web_app


def _open_browser_soon(url: str) -> None:
    time.sleep(1.0)
    webbrowser.open(url)


def main() -> int:
    env_port = os.environ.get("PORT", "").strip()
    default_port = int(env_port) if env_port.isdigit() else 7860
    default_host = os.environ.get("HOST", "").strip() or ("0.0.0.0" if env_port else "127.0.0.1")

    parser = argparse.ArgumentParser(description="Lance l'interface web Griot IA.")
    parser.add_argument(
        "--host",
        default=default_host,
        help="Adresse d'écoute (127.0.0.1 en local ; 0.0.0.0 si $PORT est défini).",
    )
    parser.add_argument("--port", type=int, default=default_port, help="Port d'écoute (défaut : 7860 ou $PORT).")
    parser.add_argument("--no-browser", action="store_true", help="Ne pas ouvrir le navigateur automatiquement.")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser and not env_port:
        threading.Thread(target=_open_browser_soon, args=(url,), daemon=True).start()

    app = create_web_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
