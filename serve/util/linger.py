"""(Lapilli, v0.14) The end of a connection whose request was answered before it was read whole: a wrong key, a body too large."""
import socket
import time


def linger(s: socket.socket) -> None:
    """End this side, then let what the other one still sends come, and drop it, for two seconds at most. A connection closed with something
    unread is reset, and on Windows the answer goes with it: of a hundred refusals, 6 to 18 were lost for bodies of 20 bytes to 400 KB, and 98
    for 4 MB. OSError: it was over already."""
    s.shutdown(socket.SHUT_WR)
    s.settimeout(0.5)
    end = time.monotonic() + 2
    while time.monotonic() < end and s.recv(1 << 16):
        pass
