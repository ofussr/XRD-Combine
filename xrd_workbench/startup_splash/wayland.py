"""Minimal Wayland client for two fixed-size non-interactive prototype windows.

Uses wl_compositor/wl_shm and xdg-shell, plus fractional scaling if announced.
The compositor controls placement; no seat or GPU is needed.
"""
from array import array
import os
from pathlib import Path
import select
import socket
import struct
import tempfile
import time


HEADER = struct.Struct("=II")


def u(*values):
    return struct.pack(f"={len(values)}I", *values)


def string(value):
    raw = value.encode("utf-8") + b"\x00"
    return u(len(raw)) + raw + b"\x00" * ((-len(raw)) % 4)


def read_string(packet, offset):
    size = struct.unpack_from("=I", packet, offset)[0]
    start = offset + 4
    end = start + size
    if not size or end > len(packet) or packet[end - 1] != 0:
        raise OSError("Invalid Wayland string")
    return packet[start:end - 1].decode("utf-8"), end + ((-size) % 4)


class Window:
    def __init__(self, desktop, art):
        self.d = desktop
        self.art = art
        self.painted = self.closed = False
        self.surface = self.d.object(self.on_surface)
        self.shell_surface = self.d.object(self.on_configure)
        self.toplevel = self.d.object(self.on_toplevel)
        self.frame = None
        self.buffer = None
        self.pixel_size = None
        self.view = self.fractional = None
        self.fractional_scale = None
        self.outputs = set()
        self.configured = False
        self.rendered_scale = None

    def scale(self):
        if self.fractional_scale is not None:
            return self.fractional_scale, 1
        if self.d.surface_version < 3:
            return 1, 1
        values = {self.d.outputs.get(output, 1) for output in self.outputs}
        if not values:
            # Before the first enter event, use the common scale if known.
            known = set(self.d.outputs.values())
            values = known if len(known) == 1 else {1}
        integer = max(values)
        return integer, integer

    def on_surface(self, opcode, data):
        if opcode not in (0, 1):
            return
        output = struct.unpack_from("=I", data)[0]
        if opcode == 0:
            self.outputs.add(output)
        else:
            self.outputs.discard(output)
        self.update_scale()

    def on_fractional_scale(self, opcode, data):
        if opcode == 0:
            units = struct.unpack_from("=I", data)[0]
            if 0 < units <= 960:
                self.fractional_scale = units / 120
                self.update_scale()

    def update_scale(self):
        if self.configured and not self.closed and self.scale() != self.rendered_scale:
            self.render()

    def on_configure(self, opcode, data):
        if opcode != 0 or self.closed:
            return
        self.d.send(self.shell_surface, 4, data[:4])  # ack_configure(serial)
        self.configured = True
        if self.scale() == self.rendered_scale:
            self.d.send(self.surface, 6)  # Apply the acknowledged configure.
            return
        self.render()

    def render(self):
        scale, buffer_scale = self.scale()
        image = self.art.render(scale)
        w, h = image.size
        pixels = image.tobytes("raw", "BGRX")
        pool = self.d.object()
        # The compositor receives its own FD; our copy can close after sendmsg.
        with tempfile.TemporaryFile() as backing:
            backing.write(pixels)
            backing.flush()
            self.d.send(self.d.shm, 0, u(pool, len(pixels)), fd=backing.fileno())
        # Announce the pool before allocating the buffer ID: the server rejects gaps.
        old_buffer = self.buffer
        self.buffer = self.d.object()
        self.d.send(pool, 0, u(self.buffer, 0, w, h, w * 4, 1))  # XRGB8888
        self.d.send(pool, 1)  # Buffer keeps the pool alive.
        if self.d.surface_version >= 3:
            self.d.send(self.surface, 8, u(buffer_scale))
        self.d.send(self.surface, 1, u(self.buffer, 0, 0))
        self.d.send(self.surface, 2, u(0, 0, *self.art.size))
        if not self.painted and self.frame is None:
            self.frame = self.d.object(self.on_frame)
            self.d.send(self.surface, 3, u(self.frame))
        self.d.send(self.surface, 6)
        if old_buffer is not None:
            self.d.send(old_buffer, 0)
        self.rendered_scale = scale, buffer_scale
        self.pixel_size = image.size

    def on_frame(self, opcode, _data):
        if opcode == 0 and not self.closed:
            self.painted = True

    def on_toplevel(self, opcode, _data):
        if opcode == 1:
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.d.send(self.toplevel, 0)
        self.d.send(self.shell_surface, 0)
        if self.fractional is not None:
            self.d.send(self.fractional, 0)
        if self.view is not None:
            self.d.send(self.view, 0)
        self.d.send(self.surface, 0)
        if self.buffer is not None:
            self.d.send(self.buffer, 0)


class Desktop:
    name = "wayland"

    def __init__(self):
        address = os.getenv("WAYLAND_DISPLAY") or "wayland-0"
        if not os.path.isabs(address):
            runtime = os.getenv("XDG_RUNTIME_DIR")
            if not runtime:
                raise OSError("Wayland needs XDG_RUNTIME_DIR or an absolute WAYLAND_DISPLAY")
            address = str(Path(runtime) / address)
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(3)
        self.incoming = bytearray()
        self.objects = {1: self.on_display}
        self.next_id = 2
        self.globals = {}
        self.output_globals = {}
        self.outputs = {}
        self.windows = []
        self.synced = False
        try:
            self.sock.connect(address)
            self.registry = self.object(self.on_registry)
            self.send(1, 1, u(self.registry))
            done = self.object(self.on_sync)
            self.send(1, 0, u(done))
            deadline = time.monotonic() + 3
            while not self.synced:
                if time.monotonic() >= deadline:
                    raise OSError("Wayland registry did not respond")
                self.read(wait=max(0.0, deadline - time.monotonic()))
            self.surface_version = min(3, self.globals.get("wl_compositor", (None, 1))[1])
            self.compositor = self.bind("wl_compositor", version=self.surface_version)
            self.shm = self.bind("wl_shm")
            self.shell = self.bind("xdg_wm_base", self.on_shell)
            self.view_manager = self.fractional_manager = None
            if "wp_viewporter" in self.globals and "wp_fractional_scale_manager_v1" in self.globals:
                self.view_manager = self.bind("wp_viewporter")
                self.fractional_manager = self.bind("wp_fractional_scale_manager_v1")
            for name, version in self.output_globals.items():
                self.bind_output(name, version)
        except (OSError, ValueError, struct.error):
            self.sock.close()
            raise

    def object(self, handler=None):
        obj = self.next_id
        self.next_id += 1
        self.objects[obj] = handler
        return obj

    def send(self, obj, opcode, payload=b"", *, fd=None):
        message = HEADER.pack(obj, ((HEADER.size + len(payload)) << 16) | opcode) + payload
        if fd is None:
            self.sock.sendall(message)
        else:
            sent = self.sock.sendmsg([message], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array("i", [fd]))])
            if sent <= 0:
                raise OSError("Could not share the Wayland buffer")
            if sent < len(message):
                self.sock.sendall(message[sent:])

    def read(self, *, wait=0.0):
        if not select.select([self.sock], [], [], wait)[0]:
            return False
        chunk = self.sock.recv(65536)
        if not chunk:
            raise OSError("The Wayland compositor disconnected")
        self.incoming.extend(chunk)
        while len(self.incoming) >= HEADER.size:
            obj, descriptor = HEADER.unpack_from(self.incoming)
            size, opcode = descriptor >> 16, descriptor & 0xFFFF
            if size < HEADER.size or size % 4:
                raise OSError("Invalid Wayland message length")
            if size > len(self.incoming):
                break
            data = bytes(self.incoming[HEADER.size:size])
            del self.incoming[:size]
            handler = self.objects.get(obj)
            if handler:
                handler(opcode, data)
        return True

    def on_display(self, opcode, data):
        if opcode == 0:
            obj, code = struct.unpack_from("=II", data)
            detail, _ = read_string(data, 8)
            raise OSError(f"Wayland protocol error on object {obj} ({code}): {detail}")
        if opcode == 1:
            self.objects.pop(struct.unpack_from("=I", data)[0], None)

    def on_registry(self, opcode, data):
        if opcode == 0:
            name = struct.unpack_from("=I", data)[0]
            interface, offset = read_string(data, 4)
            version = struct.unpack_from("=I", data, offset)[0]
            if interface == "wl_output" and version >= 2:
                self.output_globals[name] = version
                if self.synced:
                    self.bind_output(name, version)
            elif version >= 1:
                self.globals.setdefault(interface, (name, version))

    def on_sync(self, opcode, _data):
        if opcode == 0:
            self.synced = True

    def bind(self, interface, handler=None, *, version=1):
        item = self.globals.get(interface)
        if item is None:
            raise OSError(f"The Wayland compositor lacks {interface}")
        obj = self.object(handler)
        self.send(self.registry, 0, u(item[0]) + string(interface) + u(version, obj))
        return obj

    def bind_output(self, name, _version):
        def on_output(opcode, data):
            if opcode == 3:
                scale = struct.unpack_from("=I", data)[0]
                if 1 <= scale <= 8:
                    self.outputs[obj] = scale
                    for window in self.windows:
                        window.update_scale()

        obj = self.object(on_output)
        self.outputs[obj] = 1
        self.send(self.registry, 0, u(name) + string("wl_output") + u(2, obj))

    def on_shell(self, opcode, data):
        if opcode == 0:
            self.send(self.shell, 3, data[:4])  # pong

    def open(self, title, art, *, splash):
        window = Window(self, art)
        self.windows.append(window)
        self.send(self.compositor, 0, u(window.surface))
        self.send(self.shell, 2, u(window.shell_surface, window.surface))
        self.send(window.shell_surface, 1, u(window.toplevel))
        self.send(window.toplevel, 2, string(title))
        self.send(window.toplevel, 3, string("org.xrdcombine.SplashPrototype"))
        self.send(window.toplevel, 7, u(*art.size))  # max_size
        self.send(window.toplevel, 8, u(*art.size))  # min_size
        self.send(window.shell_surface, 3, u(0, 0, *art.size))  # window_geometry
        if self.view_manager is not None:
            window.view = self.object()
            self.send(self.view_manager, 1, u(window.view, window.surface))
            self.send(window.view, 2, u(*art.size))  # viewport destination stays logical
            window.fractional = self.object(window.on_fractional_scale)
            self.send(self.fractional_manager, 1, u(window.fractional, window.surface))
        self.send(window.surface, 6)  # Request the first configure before attaching pixels.
        return window

    def pump(self):
        for _ in range(256):
            if not self.read():
                break

    def close(self):
        try:
            for window in self.windows:
                window.close()
        except OSError:
            pass  # The compositor may already have disconnected.
        finally:
            self.sock.close()
