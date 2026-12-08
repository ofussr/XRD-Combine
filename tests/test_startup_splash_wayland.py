"""Exercise Wayland message boundaries and buffer handoff without a display."""
import os
import struct
import sys
import unittest
from unittest.mock import patch

from PIL import Image

from xrd_workbench.startup_splash import wayland as wl
from xrd_workbench.startup_splash.layout import WindowArt


def packet(obj, opcode, data=b''):
    return wl.HEADER.pack(obj, ((8 + len(data)) << 16) | opcode) + data


class Wire:
    def __init__(self, *, fractional=False, output=False):
        interfaces = [('wl_compositor', 3), ('wl_shm', 1), ('xdg_wm_base', 1)]
        if fractional:
            interfaces += [('wp_viewporter', 1), ('wp_fractional_scale_manager_v1', 1)]
        if output:
            interfaces += [('wl_output', 2)]
        hello = b''.join(packet(2, 0, wl.u(i) + wl.string(name) + wl.u(version))
                         for i, (name, version) in enumerate(interfaces, 20))
        hello += packet(3, 0, wl.u(0)) + packet(1, 1, wl.u(3))
        # Split the first packet inside its header, as on a real stream.
        self.incoming = [hello[:5], hello[5:]]
        self.sent = []
        self.images = []

    def settimeout(self, _):
        pass

    def connect(self, _):
        pass

    def close(self):
        pass

    def recv(self, _):
        return self.incoming.pop(0)

    def sendall(self, data):
        obj, header = wl.HEADER.unpack_from(data)
        assert header >> 16 == len(data)
        self.sent.append((obj, header & 0xFFFF, data[8:]))

    def sendmsg(self, data, ancillary):
        fd = ancillary[0][2][0]
        self.images.append(os.pread(fd, os.fstat(fd).st_size, 0))
        self.sendall(data[0])
        return len(data[0])


@unittest.skipUnless(sys.platform == 'linux', 'Wayland descriptor passing is specific to the Linux backend')
class WaylandTests(unittest.TestCase):
    def test_waits_for_configure_passes_pixels_and_submits_frame(self):
        wire = Wire()
        with (patch.dict(os.environ, {'WAYLAND_DISPLAY': '/tmp/example.sock'}),
              patch.object(wl.socket, 'socket', return_value=wire),
              patch.object(wl.select, 'select', side_effect=lambda r, *_: (r if wire.incoming else [], [], []))):
            desktop = wl.Desktop()
            art = WindowArt((2, 1), lambda size: Image.new('RGB', size, '#0a1422'))
            window = desktop.open('Prototype', art, splash=True)
            self.assertFalse(window.painted)
            self.assertEqual(wire.images, [])
            wire.incoming.append(packet(window.shell_surface, 0, wl.u(123)))
            desktop.pump()
            self.assertEqual(wire.images, [bytes.fromhex('22 14 0a 00 22 14 0a 00')])
            pool_request = next(body for obj, op, body in wire.sent if obj == desktop.shm and op == 0)
            pool, size = struct.unpack('=II', pool_request)
            self.assertEqual((pool, size), (window.toplevel + 1, 8))
            self.assertEqual(window.buffer, pool + 1)
            self.assertIn((window.shell_surface, 4, struct.pack('=I', 123)), wire.sent)
            self.assertIn((window.surface, 3, wl.u(window.frame)), wire.sent)
            self.assertFalse(window.painted)
            wire.incoming.append(packet(window.frame, 0, wl.u(200)))
            desktop.pump()
            self.assertTrue(window.painted)
            desktop.close()
            self.assertIn((window.surface, 0, b''), wire.sent)

    def test_scale_changes_pixels_without_changing_logical_geometry(self):
        for fractional, expected in ((False, (12, 8)), (True, (9, 6))):
            with self.subTest(fractional=fractional):
                wire = Wire(fractional=fractional, output=True)
                with (patch.dict(os.environ, {'WAYLAND_DISPLAY': '/tmp/example.sock'}),
                      patch.object(wl.socket, 'socket', return_value=wire),
                      patch.object(wl.select, 'select', side_effect=lambda r, *_: (r if wire.incoming else [], [], []))):
                    desktop = wl.Desktop()
                    art = WindowArt((6, 4), lambda size: Image.new('RGB', size))
                    window = desktop.open('Scaled', art, splash=True)
                    output, = desktop.outputs
                    wire.incoming.extend([
                        packet(output, 3, wl.u(2)),
                        packet(window.shell_surface, 0, wl.u(100)),
                        packet(window.surface, 0, wl.u(output)),
                    ])
                    desktop.pump()
                    self.assertEqual(window.pixel_size, (12, 8))
                    if fractional:
                        before = window.buffer
                        wire.incoming.append(packet(window.fractional, 0, wl.u(180)))
                        desktop.pump()
                        self.assertIn((window.view, 2, wl.u(6, 4)), wire.sent)
                        self.assertIn((before, 0, b''), wire.sent)
                    self.assertEqual(window.pixel_size, expected)
                    self.assertEqual(len(wire.images[-1]), expected[0] * expected[1] * 4)
                    scales = [body for obj, op, body in wire.sent if obj == window.surface and op == 8]
                    self.assertEqual(scales[-1], wl.u(1 if fractional else 2))
                    self.assertIn((window.shell_surface, 3, wl.u(0, 0, 6, 4)), wire.sent)
                    desktop.close()
