"""AppKit via the system Objective-C runtime, on the Python main thread."""
import ctypes as C
from ctypes.util import find_library
from functools import lru_cache
from io import BytesIO


Ptr = C.c_void_p
Integer = C.c_long
Bool = C.c_bool


class Rect(C.Structure):
    # NSRect is two pairs of CGFloat; x64 and arm64 both use 64-bit CGFloat.
    _fields_ = [("x", C.c_double), ("y", C.c_double), ("w", C.c_double), ("h", C.c_double)]


class Size(C.Structure):
    _fields_ = [("w", C.c_double), ("h", C.c_double)]


class Cocoa:
    def __init__(self):
        self.appkit = C.CDLL(find_library("AppKit") or "/System/Library/Frameworks/AppKit.framework/AppKit")
        self.foundation = C.CDLL(find_library("Foundation") or "/System/Library/Frameworks/Foundation.framework/Foundation")
        self.runtime = C.CDLL(find_library("objc") or "/usr/lib/libobjc.A.dylib")
        self.runtime.objc_getClass.argtypes = (C.c_char_p,)
        self.runtime.objc_getClass.restype = Ptr
        self.runtime.sel_registerName.argtypes = (C.c_char_p,)
        self.runtime.sel_registerName.restype = Ptr
        self.mode = Ptr.in_dll(self.foundation, "NSDefaultRunLoopMode")
        self.address = C.cast(self.runtime.objc_msgSend, Ptr).value

    def cls(self, name):
        result = self.runtime.objc_getClass(name.encode("ascii"))
        if not result:
            raise RuntimeError(f"Missing AppKit class: {name}")
        return result

    @lru_cache(maxsize=128)
    def selector(self, name):
        return self.runtime.sel_registerName(name.encode("ascii"))

    @lru_cache(maxsize=32)
    def signature(self, result, types):
        return C.CFUNCTYPE(result, Ptr, Ptr, *types)(self.address)

    def send(self, receiver, method, result=None, types=(), *args):
        return self.signature(result, types)(receiver, self.selector(method), *args)

    def alloc(self, name):
        return self.send(self.cls(name), "alloc", Ptr)

    def string(self, value):
        return self.send(self.cls("NSString"), "stringWithUTF8String:", Ptr, (C.c_char_p,), value.encode("utf-8"))

    def pool(self):
        return self.send(self.alloc("NSAutoreleasePool"), "init", Ptr)


class Window:
    def __init__(self, cocoa, handle):
        self.cocoa = cocoa
        self.handle = handle
        self.closed = self.painted = False

    def close(self):
        if not self.closed:
            self.cocoa.send(self.handle, "close")
            self.closed = True


class Desktop:
    name = "appkit"

    def __init__(self):
        self.cocoa = cocoa = Cocoa()
        self.pool = cocoa.pool()
        self.windows = []
        self.app = cocoa.send(cocoa.cls("NSApplication"), "sharedApplication", Ptr)
        # Qt has already initialized the shared NSApplication and owns its
        # event queue. Do not start a second event loop or change its policy.

    def open(self, title, art, *, splash):
        c = self.cocoa
        rect = Rect(0, 0, *art.size)
        style = 0 if splash else 7  # borderless or titled/closable/miniaturizable
        handle = c.send(c.alloc("NSWindow"), "initWithContentRect:styleMask:backing:defer:", Ptr,
                        (Rect, C.c_ulong, C.c_ulong, Bool), rect, style, 2, False)
        if not handle:
            raise RuntimeError("AppKit could not create a window")
        window = Window(c, handle)
        self.windows.append(window)
        c.send(handle, "setReleasedWhenClosed:", None, (Bool,), False)
        c.send(handle, "setTitle:", None, (Ptr,), c.string(title))
        c.send(handle, "center")
        screen = (c.send(handle, "screen", Ptr)
                  or c.send(c.cls("NSScreen"), "mainScreen", Ptr))
        scale = c.send(screen, "backingScaleFactor", C.c_double) if screen else 1.0
        image = art.render(scale or 1.0)
        window.pixel_size = image.size
        png = BytesIO()
        image.save(png, "PNG")
        pixels = png.getvalue()
        data = c.send(c.cls("NSData"), "dataWithBytes:length:", Ptr, (C.c_char_p, C.c_ulong), pixels, len(pixels))
        rep = c.send(c.alloc("NSBitmapImageRep"), "initWithData:", Ptr, (Ptr,), data)
        if not rep:
            raise RuntimeError("AppKit could not decode the window image")
        logical = Size(*art.size)
        c.send(rep, "setSize:", None, (Size,), logical)
        graphic = c.send(c.alloc("NSImage"), "initWithSize:", Ptr, (Size,), logical)
        c.send(graphic, "addRepresentation:", None, (Ptr,), rep)
        c.send(rep, "release")
        view = c.send(c.alloc("NSImageView"), "initWithFrame:", Ptr, (Rect,), rect)
        c.send(view, "setImage:", None, (Ptr,), graphic)
        c.send(handle, "setContentView:", None, (Ptr,), view)
        c.send(graphic, "release")
        c.send(view, "release")
        if splash:
            c.send(handle, "orderFrontRegardless")
        else:
            c.send(handle, "makeKeyAndOrderFront:", None, (Ptr,), None)
            c.send(self.app, "activateIgnoringOtherApps:", None, (Bool,), True)
        c.send(handle, "displayIfNeeded")
        window.painted = bool(c.send(handle, "isVisible", Bool))
        return window

    def pump(self):
        c = self.cocoa
        pool = c.pool()
        try:
            past = c.send(c.cls("NSDate"), "distantPast", Ptr)
            for _ in range(256):
                event = c.send(self.app, "nextEventMatchingMask:untilDate:inMode:dequeue:", Ptr,
                               (C.c_ulong, Ptr, Ptr, Bool), C.c_ulong(-1).value, past, c.mode, True)
                if not event:
                    break
                c.send(self.app, "sendEvent:", None, (Ptr,), event)
            c.send(self.app, "updateWindows")
            for window in self.windows:
                if not window.closed:
                    visible = c.send(window.handle, "isVisible", Bool)
                    minimized = c.send(window.handle, "isMiniaturized", Bool)
                    if visible and not window.painted:
                        c.send(window.handle, "displayIfNeeded")
                        window.painted = True
                    elif window.painted and not visible and not minimized:
                        window.closed = True
        finally:
            c.send(pool, "drain")

    def close(self):
        for window in self.windows:
            window.close()
            self.cocoa.send(window.handle, "release")
        self.cocoa.send(self.pool, "drain")
