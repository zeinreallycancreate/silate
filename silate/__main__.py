import os
import sys


def main():
    # The OpenCV Linux wheel specifies a Qt5 plugin path on import. Keep Qt6's own paths.
    keys = ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR")
    previous = {k: os.environ.get(k) for k in keys}
    from PySide6.QtCore import QCoreApplication

    from .instance import Instance

    if len(sys.argv) > 1 and sys.argv[1] in ("--toggle", "--cancel"):
        _core = QCoreApplication(sys.argv)
        if Instance().send(sys.argv[1][2:]):
            return 0
        print("Start Silate before sending shortcut commands.", file=sys.stderr)
        return 1
    if sys.platform == "win32":
        # Import torch before Qt widgets to avoid collisions between Windows runtime DLLs.
        import torch  # noqa: F401
    import cv2
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .app import App
    from .config import load

    for k, v in previous.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    app = QApplication(sys.argv)
    app.setApplicationName("Silate")
    app.setDesktopFileName("app.silate.Silate")
    app.setStyle("Fusion")
    app.setQuitOnLastWindowClosed(False)
    cv2.setNumThreads(2)
    try:
        cfg = load()
    except (OSError, ValueError, TypeError) as e:
        QMessageBox.critical(None, "Check settings.toml", str(e))
        return 1
    instance = Instance()
    if instance.send("show"):
        return 0
    window = App(cfg)
    if not instance.start(window):
        window.shutdown()
        return 0
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
