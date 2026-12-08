"""X11 windows, including XWayland if the session exposes DISPLAY."""
import ctypes as C
from functools import lru_cache
import re


Pointer, Int, UInt, Long, ULong = C.c_void_p, C.c_int, C.c_uint, C.c_long, C.c_ulong


class Header(C.Structure):
    _fields_ = [("type", Int), ("serial", ULong), ("send_event", Int),
                ("display", Pointer), ("window", ULong)]


class ClientMessage(C.Structure):
    _fields_ = Header._fields_ + [("message_type", ULong), ("format", Int), ("data", Long * 5)]


class Event(C.Union):
    _fields_ = [("any", Header), ("client", ClientMessage), ("buffer", Long * 24)]


class XImage(C.Structure):
    _fields_ = [("width", Int), ("height", Int), ("xoffset", Int), ("format", Int), ("data", Pointer),
                ("byte_order", Int), ("bitmap_unit", Int), ("bitmap_bit_order", Int), ("bitmap_pad", Int),
                ("depth", Int), ("stride", Int), ("bits_per_pixel", Int),
                ("red", ULong), ("green", ULong), ("blue", ULong)]


def bind(lib, name, result, *types):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, types
    return f


@lru_cache(maxsize=1)
def prepare_threads():
    x11 = C.CDLL("libX11.so.6")
    if not bind(x11, "XInitThreads", Int)():
        raise OSError("Could not initialize Xlib for a separate splash thread")
    return x11


class Window:
    def __init__(self, desktop, handle, image):
        self.desktop, self.handle, self.image = desktop, handle, image
        self.closed = self.painted = False

    @property
    def pixel_size(self):
        return self.image.size

    def close(self):
        if not self.closed:
            self.desktop.XDestroyWindow(self.desktop.display, self.handle)
            self.closed = True


class Desktop:
    name = "x11"

    def __init__(self):
        x11 = prepare_threads()
        libc = C.CDLL(None)
        self.malloc = bind(libc, "malloc", Pointer, C.c_size_t)
        self.free = bind(libc, "free", None, Pointer)
        for name, result, args in (
            ("XOpenDisplay", Pointer, (C.c_char_p,)),
            ("XCloseDisplay", Int, (Pointer,)),
            ("XDefaultScreen", Int, (Pointer,)),
            ("XRootWindow", ULong, (Pointer, Int)),
            ("XDisplayWidth", Int, (Pointer, Int)),
            ("XDisplayHeight", Int, (Pointer, Int)),
            ("XDefaultDepth", Int, (Pointer, Int)),
            ("XDefaultVisual", Pointer, (Pointer, Int)),
            ("XDefaultGC", Pointer, (Pointer, Int)),
            ("XResourceManagerString", C.c_char_p, (Pointer,)),
            ("XCreateSimpleWindow", ULong, (Pointer, ULong, Int, Int, UInt, UInt, UInt, ULong, ULong)),
            ("XDestroyWindow", Int, (Pointer, ULong)),
            ("XSelectInput", Int, (Pointer, ULong, Long)),
            ("XMapRaised", Int, (Pointer, ULong)),
            ("XPending", Int, (Pointer,)),
            ("XNextEvent", Int, (Pointer, C.POINTER(Event))),
            ("XStoreName", Int, (Pointer, ULong, C.c_char_p)),
            ("XInternAtom", ULong, (Pointer, C.c_char_p, Int)),
            ("XChangeProperty", Int, (Pointer, ULong, ULong, ULong, Int, Int, Pointer, Int)),
            ("XSetWMProtocols", Int, (Pointer, ULong, C.POINTER(ULong), Int)),
            ("XCreateImage", C.POINTER(XImage), (Pointer, Pointer, UInt, Int, Int, Pointer, UInt, UInt, Int, Int)),
            ("XDestroyImage", Int, (C.POINTER(XImage),)),
            ("XPutImage", Int, (Pointer, ULong, Pointer, C.POINTER(XImage), Int, Int, Int, Int, UInt, UInt)),
            ("XFlush", Int, (Pointer,)),
            ("XSync", Int, (Pointer, Int)),
        ):
            setattr(self, name, bind(x11, name, result, *args))
        self.display = self.XOpenDisplay(None)
        if not self.display:
            raise OSError("Could not connect to X11 (check DISPLAY)")
        self.screen = self.XDefaultScreen(self.display)
        resources = self.XResourceManagerString(self.display) or b""
        dpi = re.search(rb"(?im)^Xft\.dpi:[ \t]*(\d+(?:\.\d+)?)", resources)
        self.scale = min(4.0, max(0.5, float(dpi[1]) / 96)) if dpi else 1.0
        self.atom_protocols = self.atom(b"WM_PROTOCOLS")
        self.atom_delete = self.atom(b"WM_DELETE_WINDOW")
        self.windows = {}

    def atom(self, name):
        return self.XInternAtom(self.display, name, 0)

    def open(self, title, art, *, splash):
        image = art.render(self.scale)
        w, h = image.size
        d, s = self.display, self.screen
        x = max(0, (self.XDisplayWidth(d, s) - w) // 2)
        y = max(0, (self.XDisplayHeight(d, s) - h) // 2)
        handle = self.XCreateSimpleWindow(d, self.XRootWindow(d, s), x, y, w, h, 0, 0, 0xFFFFFF)
        if not handle:
            raise RuntimeError("X11 could not create a window")
        window = Window(self, handle, image)
        self.windows[handle] = window
        self.XStoreName(d, handle, title.encode("ascii", errors="replace"))
        value = C.create_string_buffer(title.encode("utf-8"))
        self.XChangeProperty(d, handle, self.atom(b"_NET_WM_NAME"), self.atom(b"UTF8_STRING"), 8,
                             0, value, len(value) - 1)
        delete = ULong(self.atom_delete)
        self.XSetWMProtocols(d, handle, C.byref(delete), 1)
        if splash:
            hint = self.atom(b"_MOTIF_WM_HINTS")
            self.XChangeProperty(d, handle, hint, hint, 32, 0, (ULong * 5)(2, 0, 0, 0, 0), 5)
            kind = ULong(self.atom(b"_NET_WM_WINDOW_TYPE_SPLASH"))
            self.XChangeProperty(d, handle, self.atom(b"_NET_WM_WINDOW_TYPE"), 4, 32, 0, C.byref(kind), 1)
        self.XSelectInput(d, handle, (1 << 15) | (1 << 17))  # ExposureMask | StructureNotifyMask
        self.XMapRaised(d, handle)
        self.XFlush(d)
        return window

    def _paint(self, window):
        d, s = self.display, self.screen
        pixels = window.image.tobytes("raw", "BGRX")
        buffer = self.malloc(len(pixels))
        if not buffer:
            raise MemoryError("Could not allocate the X11 image")
        C.memmove(buffer, pixels, len(pixels))
        w, h = window.image.size
        image = self.XCreateImage(d, self.XDefaultVisual(d, s), self.XDefaultDepth(d, s),
                                  2, 0, buffer, w, h, 32, w * 4)
        if not image:
            self.free(buffer)
            raise RuntimeError("X11 could not create an image")
        try:
            im = image.contents
            if (im.red, im.green, im.blue, im.bits_per_pixel, im.byte_order) != (0xFF0000, 0xFF00, 0xFF, 32, 0):
                raise RuntimeError("This prototype requires an X11 TrueColor display with 32-bit image rows")
            self.XPutImage(d, window.handle, self.XDefaultGC(d, s), image, 0, 0, 0, 0, w, h)
            self.XSync(d, 0)
            window.painted = True
        finally:
            self.XDestroyImage(image)

    def pump(self):
        event = Event()
        for _ in range(256):
            if not self.XPending(self.display):
                break
            self.XNextEvent(self.display, C.byref(event))
            window = self.windows.get(event.any.window)
            if window is None or window.closed:
                continue
            if event.any.type == 12:  # Expose
                self._paint(window)
            elif event.any.type == 17:  # DestroyNotify
                window.closed = True
            elif (event.any.type == 33 and event.client.message_type == self.atom_protocols
                  and event.client.data[0] == self.atom_delete):
                window.close()

    def close(self):
        for window in self.windows.values():
            window.close()
        self.XCloseDisplay(self.display)
