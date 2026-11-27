"""Herbert desktop entry point (pywebview + WebView2).

Security notes
- js_api is a sealed placeholder (every getattr fails). The 24 API functions are registered with window.expose() as
  plain functions (see job_advisor.api.make_api_functions): pywebview's
  dotted-path getattr lookup on a js_api object does not filter "_" names and
  would expose private state to page JavaScript.
- ALLOW_FILE_URLS is disabled. The app pins its own origin on the first load;
  any later navigation away from it is reverted with load_url, and the backend
  refuses calls while the window shows a foreign origin.
- Residual risk: script running inside the app page itself (XSS in ui/) can
  call the public API; the UI must therefore never inject untrusted HTML.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import sys

import webview

from job_advisor.api import Backend, make_api_functions, make_js_api
from job_advisor.providers import scrub_provider_env


def resource_path(relative: str) -> str:
    """Resolve a bundled resource both from source and from a PyInstaller build."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative)


def install_navigation_guard(window, backend: Backend) -> None:
    """Pin the app URL at first load; revert navigations to other origins."""
    state: dict[str, str | None] = {"app_url": None}

    def on_loaded() -> None:
        try:
            url = window.get_current_url()
        except Exception:
            return
        if not isinstance(url, str) or not url:
            return
        if state["app_url"] is None:
            state["app_url"] = url
            backend._pin_origin(url)
        elif not backend._same_origin(url):
            window.load_url(state["app_url"])

    window.events.loaded += on_loaded


SDK_LOGGERS = ("anthropic", "openai", "httpx2", "httpcore2")


def configure_logging() -> None:
    """SEC-17: SDK loggers at WARNING (their DEBUG output carries request
    details) and a root configuration that replaces any handler/level set
    earlier (force=True)."""
    for name in SDK_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.basicConfig(
        level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s", force=True)


def main() -> None:
    # N-05: CV extraction runs in a child process (ProcessPoolExecutor, spawn).
    # In a PyInstaller build the child is this same executable; freeze_support()
    # makes it run the pool worker instead of opening a second window.
    multiprocessing.freeze_support()
    # SEC-01: provider SDKs read ANTHROPIC_* / OPENAI_* (base URL, custom headers,
    # proxies, telemetry) from the environment; Herbert ignores all of them.
    scrub_provider_env()
    configure_logging()
    webview.settings["ALLOW_FILE_URLS"] = False
    webview.settings["ALLOW_DOWNLOADS"] = False
    webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = False  # N-07
    backend = Backend()
    window = webview.create_window(
        "Herbert",
        url=resource_path(os.path.join("ui", "index.html")),
        js_api=make_js_api(),
        frameless=True,
        easy_drag=False,
        min_size=(900, 600),
        width=1280,
        height=800,
        background_color="#0f0f0f",
    )
    window.expose(*make_api_functions(backend))
    backend._set_window(window)
    window.events.maximized += backend._on_maximized
    window.events.restored += backend._on_restored
    install_navigation_guard(window, backend)
    webview.start(private_mode=True, debug=False)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
