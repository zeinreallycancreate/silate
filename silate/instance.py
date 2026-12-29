"""Same-user desktop commands for shortcut managers and a second launch."""

import hashlib
import os
from pathlib import Path

from PySide6.QtNetwork import QLocalServer, QLocalSocket

COMMANDS = {"show": b"s", "toggle": b"t", "cancel": b"c"}


class Instance:
    def __init__(self):
        key = hashlib.sha256(os.fsencode(Path.home())).hexdigest()[:16]
        self.name = "silate-" + key
        self.server = QLocalServer()
        self.server.setSocketOptions(QLocalServer.UserAccessOption)

    def send(self, command):
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        if not socket.waitForConnected(400):
            return False
        payload = COMMANDS[command]
        if socket.write(payload) != len(payload) or not socket.waitForBytesWritten(500):
            socket.abort()
            return False
        socket.disconnectFromServer()
        return True

    def start(self, window):
        self.window = window
        self.server.newConnection.connect(self.accept)
        if not self.server.listen(self.name):
            if self.send("show"):
                return False
            QLocalServer.removeServer(self.name)
            if not self.server.listen(self.name):
                raise RuntimeError(self.server.errorString())
        return True

    def accept(self):
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            socket.readyRead.connect(lambda client=socket: self.read(client))
            socket.disconnected.connect(lambda client=socket: self.close(client))
            if not socket.bytesAvailable():
                socket.waitForReadyRead(500)
            if socket.bytesAvailable():
                self.read(socket)

    def close(self, socket):
        if socket.bytesAvailable():
            self.read(socket)
        socket.deleteLater()

    def read(self, socket):
        command = bytes(socket.read(1))
        socket.disconnectFromServer()
        if command == COMMANDS["show"]:
            self.window.reveal()
        elif command == COMMANDS["toggle"]:
            self.window.trigger("press")
            self.window.trigger("release")
        elif command == COMMANDS["cancel"]:
            self.window.abort()
