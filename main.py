"""LR Detection App — HDR + Panorama detection GUI for Lightroom catalogs.

Double-click to launch: opens a browser window with the detection UI.
"""

import os
import sys
import threading
import webbrowser
import time


def start_flask():
    """Start Flask backend in a daemon thread."""
    from backend import app
    app.run(host="127.0.0.1", port=19384, debug=False, use_reloader=False)


def main():
    # Start Flask backend
    flask_thread = threading.Thread(target=start_flask, daemon=True)
    flask_thread.start()

    # Auto-open browser
    url = "http://127.0.0.1:19384"
    def open_browser():
        time.sleep(1.0)
        webbrowser.open(url)

    browser_thread = threading.Thread(target=open_browser, daemon=True)
    browser_thread.start()

    print(f"\n  LR 检测工具已启动")
    print(f"  浏览器打开: {url}")
    print(f"  按 Ctrl+C 退出\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n  已退出")


if __name__ == "__main__":
    main()
