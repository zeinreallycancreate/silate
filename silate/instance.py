"""Same-user desktop commands for shortcut managers and a second launch."""

import hashlib
import os
from pathlib import Path

from PySide6.QtNetwork import QLocalServer, QLocalSocket


class Instance:
    def __init__(self):
        key = hashlib.sha256(os.fsencode(Path.home())).hexdigest()[:16]
        self.name = "silate-" + key
        self.server = QLocalServer()
        self.server.setSocketOptions(QLocalServer.UserAccessOption)
        self.pending = {}

    def send(self, command):
        socket = QLocalSocket()
        socket.connectToServer(self.name)
        if not socket.waitForConnected(400):
            return False
        socket.write(command.encode("ascii"))
        socket.waitForBytesWritten(500)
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
            if socket.bytesAvailable():
                self.read(socket)

    def close(self, socket):
        self.pending.pop(socket, None)
        socket.deleteLater()

    def read(self, socket):
        command = self.pending.get(socket, b"") + bytes(socket.readAll())
        commands = (b"show", b"toggle", b"cancel")
        if command not in commands:
            if any(candidate.startswith(command) for candidate in commands):
                self.pending[socket] = command
                return
            socket.disconnectFromServer()
            return
        self.pending.pop(socket, None)
        socket.disconnectFromServer()
        if command == b"show":
            self.window.reveal()
        elif command == b"toggle":
            self.window.trigger("press")
            self.window.trigger("release")
        elif command == b"cancel":
            self.window.abort()
