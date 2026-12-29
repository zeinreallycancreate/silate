"""Global press/release and paste adapters. No recording of general keystrokes."""

import asyncio
import ctypes
import os
import shutil
import subprocess
import sys
import threading
from uuid import uuid4

from PySide6.QtCore import QAbstractNativeEventFilter, QTimer
from PySide6.QtWidgets import QApplication

WAYLAND = bool(os.getenv("WAYLAND_DISPLAY"))


def copy_transcript(value):
    # Unfocused Wayland clients cannot reliably claim the clipboard via Qt.
    if WAYLAND and shutil.which("wl-copy"):
        try:
            subprocess.run(
                ["wl-copy", "--type", "text/plain;charset=utf-8"],
                input=value.encode("utf8"),
                check=True,
                timeout=2,
            )
            return
        except (OSError, subprocess.SubprocessError):
            pass
    QApplication.clipboard().setText(value)


def paste():
    """Send Ctrl+V after the application has put the transcript on the clipboard."""
    if sys.platform == "win32":
        send = ctypes.windll.user32.keybd_event
        for key, release in ((17, 0), (86, 0), (86, 2), (17, 2)):
            send(key, 0, release, 0)
    elif WAYLAND:
        if not shutil.which("wtype"):
            raise RuntimeError("Install wtype or paste manually")
        subprocess.run(["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"], timeout=1, check=True)
    else:
        from Xlib import XK, X, display
        from Xlib.ext.xtest import fake_input

        d = display.Display()
        ctrl, v = (d.keysym_to_keycode(XK.string_to_keysym(k)) for k in ("Control_L", "v"))
        for event, key in (
            (X.KeyPress, ctrl),
            (X.KeyPress, v),
            (X.KeyRelease, v),
            (X.KeyRelease, ctrl),
        ):
            fake_input(d, event, key)
        d.sync()
        d.close()


class WindowsShortcut(QAbstractNativeEventFilter):
    def __init__(self, key, emit):
        super().__init__()
        from ctypes.wintypes import MSG

        self.msg = MSG
        self.emit = emit
        self.vk = 111 + int(key[1:])
        self.api = ctypes.windll.user32
        self.timer = QTimer()
        self.timer.timeout.connect(self.poll)
        if not self.api.RegisterHotKey(None, 1, 0x4000, self.vk):
            raise RuntimeError(f"{key} is already in use")
        QApplication.instance().installNativeEventFilter(self)

    def nativeEventFilter(self, event_type, message):
        msg = self.msg.from_address(int(message))
        if msg.message == 0x0312 and msg.wParam == 1:
            self.emit("press")
            self.timer.start(12)
            return True, 0
        return False, 0

    def poll(self):
        if not self.api.GetAsyncKeyState(self.vk) & 0x8000:
            self.timer.stop()
            self.emit("release")

    def close(self):
        self.api.UnregisterHotKey(None, 1)
        QApplication.instance().removeNativeEventFilter(self)


class XShortcut:
    def __init__(self, key, emit):
        from Xlib import XK, X, display

        self.d = display.Display()
        self.emit = emit
        self.key = self.d.keysym_to_keycode(XK.string_to_keysym(key))
        errors = []
        for mask in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):
            self.d.screen().root.grab_key(
                self.key,
                mask,
                False,
                X.GrabModeAsync,
                X.GrabModeAsync,
                onerror=lambda e, r: errors.append(e) or True,
            )
        self.d.sync()
        if errors:
            self.d.close()
            raise RuntimeError(f"{key} is already in use")
        self.down = False
        self.timer = QTimer()
        self.timer.timeout.connect(self.poll)
        self.timer.start(15)

    def poll(self):
        from Xlib import X

        while self.d.pending_events():
            event = self.d.next_event()
            if event.type == X.KeyPress and event.detail == self.key and not self.down:
                self.down = True
                self.emit("press")
        # Sampling only the grabbed key ignores synthetic X11 autorepeat releases.
        if self.down and not self.d.query_keymap()[self.key // 8] & (1 << (self.key % 8)):
            self.down = False
            self.emit("release")

    def close(self):
        self.timer.stop()
        self.d.close()


class PortalShortcut:
    """Compositor-mediated shortcuts on Wayland. Never change system bindings."""

    def __init__(self, key, emit):
        self.key, self.emit = key, emit
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        try:
            self.loop.run_until_complete(self.listen())
        except Exception as e:
            self.emit(f"Shortcut unavailable · {e}")

    async def listen(self):
        from dbus_next import Variant
        from dbus_next.aio import MessageBus

        bus = await MessageBus().connect()
        desktop = "org.freedesktop.portal.Desktop"
        root = "/org/freedesktop/portal/desktop"
        sender = bus.unique_name[1:].replace(".", "_")
        node = await bus.introspect(desktop, root)
        portal = bus.get_proxy_object(desktop, root, node).get_interface(
            "org.freedesktop.portal.GlobalShortcuts"
        )

        async def request(method, *args, **opts):
            token = "silate" + uuid4().hex
            path = f"{root}/request/{sender}/{token}"
            # Subscribe before sending so even an immediate portal reply is seen.
            req = bus.get_proxy_object(
                desktop,
                path,
                '<node><interface name="org.freedesktop.portal.Request"><signal name="Response">'
                '<arg type="u"/><arg type="a{sv}"/></signal></interface></node>',
            ).get_interface("org.freedesktop.portal.Request")
            future = self.loop.create_future()

            def response(code, results):
                if not future.done():
                    future.set_result((code, results))

            req.on_response(response)
            await method(*args, {"handle_token": Variant("s", token), **opts})
            code, results = await asyncio.wait_for(future, 120)
            if code:
                raise RuntimeError("Permission declined")
            return results

        session = (
            await request(
                portal.call_create_session, session_handle_token=Variant("s", "silate" + uuid4().hex)
            )
        )["session_handle"].value

        def activated(handle, name, timestamp, options):
            if handle == session and name == "dictate":
                self.emit("press")

        def deactivated(handle, name, timestamp, options):
            if handle == session and name == "dictate":
                self.emit("release")

        portal.on_activated(activated)
        portal.on_deactivated(deactivated)
        result = await request(
            portal.call_bind_shortcuts,
            session,
            [
                [
                    "dictate",
                    {
                        "description": Variant("s", "Silate dictation"),
                        "preferred_trigger": Variant("s", self.key),
                    },
                ]
            ],
            "",
        )
        shortcuts = result["shortcuts"].value
        if not shortcuts:
            raise RuntimeError("Assign a shortcut in your desktop settings")
        trigger = shortcuts[0][1].get("trigger_description")
        self.emit("bound " + (trigger.value if trigger and trigger.value else "Desktop shortcut"))
        self.stop = asyncio.Event()
        await self.stop.wait()
        bus.disconnect()

    def close(self):
        if hasattr(self, "stop"):
            self.loop.call_soon_threadsafe(self.stop.set)


def register(key, emit):
    if key == "off":
        return None
    if sys.platform == "win32":
        return WindowsShortcut(key, emit)
    if WAYLAND:
        return PortalShortcut(key, emit)
    return XShortcut(key, emit)
