"""Windows windows and painting, through USER32 and GDI32."""
import ctypes as C
from ctypes import wintypes as W
import os


WNDPROC = C.WINFUNCTYPE(C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)


class WindowClass(C.Structure):
    _fields_ = [("style", W.UINT), ("proc", WNDPROC), ("class_extra", C.c_int),
                ("window_extra", C.c_int), ("instance", W.HINSTANCE), ("icon", W.HICON),
                ("cursor", W.HANDLE), ("background", W.HBRUSH), ("menu", W.LPCWSTR),
                ("name", W.LPCWSTR)]


class Paint(C.Structure):
    _fields_ = [("dc", W.HDC), ("erase", W.BOOL), ("rectangle", W.RECT),
                ("restore", W.BOOL), ("inc_update", W.BOOL), ("reserved", C.c_byte * 32)]


class Bitmap(C.Structure):
    _fields_ = [("size", W.DWORD), ("width", W.LONG), ("height", W.LONG), ("planes", W.WORD),
                ("bits", W.WORD), ("compression", W.DWORD), ("image_size", W.DWORD),
                ("xppm", W.LONG), ("yppm", W.LONG), ("used", W.DWORD), ("important", W.DWORD)]


def bind(dll, name, result, *args):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, args
    return fn


class Window:
    def __init__(self, desktop, art, dpi):
        self.desktop = desktop
        self.art = art
        self.handle = None
        self.closed = self.painted = False
        self.render(dpi)

    @property
    def pixel_size(self):
        return self.width, self.height

    def render(self, dpi):
        image = self.art.render(dpi / 96)
        self.dpi = dpi
        self.width, self.height = image.size
        self.bitmap = Bitmap(C.sizeof(Bitmap), self.width, -self.height, 1, 32)
        self.pixels = C.create_string_buffer(image.tobytes("raw", "BGRX"))

    def close(self):
        if self.handle and not self.closed:
            self.desktop.destroy(self.handle)
            self.closed = True


class Desktop:
    name = "win32"

    def __init__(self):
        user = C.WinDLL("user32", use_last_error=True)
        gdi = C.WinDLL("gdi32", use_last_error=True)
        kernel = C.WinDLL("kernel32", use_last_error=True)
        self.set_dpi_context = bind(user, "SetThreadDpiAwarenessContext", C.c_void_p, C.c_void_p)
        self.system_dpi = bind(user, "GetDpiForSystem", W.UINT)
        self.window_dpi = bind(user, "GetDpiForWindow", W.UINT, W.HWND)
        self.position = bind(user, "SetWindowPos", W.BOOL, W.HWND, W.HWND, C.c_int, C.c_int,
                             C.c_int, C.c_int, W.UINT)
        self.windows = {}
        self.error = None
        self.proc = WNDPROC(self._window_proc)
        self.name_of_class = f"XrdSplashPrototype.{os.getpid()}"
        self.instance = bind(kernel, "GetModuleHandleW", W.HMODULE, W.LPCWSTR)(None)
        self.unregister = bind(user, "UnregisterClassW", W.BOOL, W.LPCWSTR, W.HINSTANCE)
        self.register = bind(user, "RegisterClassW", W.ATOM, C.POINTER(WindowClass))
        self.default = bind(user, "DefWindowProcW", C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)
        self.begin = bind(user, "BeginPaint", W.HDC, W.HWND, C.POINTER(Paint))
        self.end = bind(user, "EndPaint", W.BOOL, W.HWND, C.POINTER(Paint))
        self.rect = bind(user, "GetClientRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
        self.metric = bind(user, "GetSystemMetrics", C.c_int, C.c_int)
        self.adjust = bind(user, "AdjustWindowRectExForDpi", W.BOOL, C.POINTER(W.RECT), W.DWORD,
                           W.BOOL, W.DWORD, W.UINT)
        self.create = bind(user, "CreateWindowExW", W.HWND, W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
                           C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, W.LPVOID)
        self.destroy = bind(user, "DestroyWindow", W.BOOL, W.HWND)
        self.show = bind(user, "ShowWindow", W.BOOL, W.HWND, C.c_int)
        self.update = bind(user, "UpdateWindow", W.BOOL, W.HWND)
        self.peek = bind(user, "PeekMessageW", W.BOOL, C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT)
        self.translate = bind(user, "TranslateMessage", W.BOOL, C.POINTER(W.MSG))
        self.dispatch = bind(user, "DispatchMessageW", C.c_ssize_t, C.POINTER(W.MSG))
        self.blit = bind(gdi, "StretchDIBits", C.c_int, W.HDC, C.c_int, C.c_int, C.c_int, C.c_int,
                         C.c_int, C.c_int, C.c_int, C.c_int, C.c_void_p, C.POINTER(Bitmap), W.UINT, W.DWORD)
        cursor = bind(user, "LoadCursorW", W.HANDLE, W.HINSTANCE, C.c_void_p)(None, 32512)
        window_class = WindowClass(0, self.proc, 0, 0, self.instance, None, cursor, None, None, self.name_of_class)
        if not self.register(C.byref(window_class)):
            raise C.WinError(C.get_last_error())

    def _window_proc(self, handle, message, wparam, lparam):
        window = self.windows.get(handle)
        if window is not None:
            if message == 0x02E0:  # WM_DPICHANGED
                try:
                    dpi = wparam & 0xFFFF
                    if dpi and dpi != window.dpi:
                        window.render(dpi)
                    r = C.cast(lparam, C.POINTER(W.RECT)).contents
                    self.position(handle, None, r.left, r.top, r.right - r.left,
                                  r.bottom - r.top, 0x0014)  # Keep activation and Z order.
                except (OSError, ValueError, RuntimeError) as exc:
                    self.error = exc
                return 0
            if message == 0x000F:  # WM_PAINT
                p = Paint()
                dc = self.begin(handle, C.byref(p))
                if dc:
                    try:
                        rect = W.RECT()
                        if self.rect(handle, C.byref(rect)) and rect.right > 0 and rect.bottom > 0:
                            result = self.blit(dc, 0, 0, rect.right, rect.bottom, 0, 0, window.width,
                                               window.height, window.pixels, C.byref(window.bitmap), 0, 0x00CC0020)
                            if result == -1:
                                self.error = RuntimeError("GDI could not paint the prototype window")
                            elif result > 0:
                                window.painted = True
                    finally:
                        self.end(handle, C.byref(p))
                return 0
            if message == 0x0010:  # WM_CLOSE
                window.close()
                return 0
            if message == 0x0002:  # WM_DESTROY
                window.closed = True
                return 0
        return self.default(handle, message, wparam, lparam)

    def open(self, title, art, *, splash):
        # A window keeps the context in which it was created. Restore the
        # caller's setting afterwards so this code does not change Qt's setup.
        previous = self.set_dpi_context(C.c_void_p(-4))  # Per Monitor v2
        try:
            return self._open(title, art, splash=splash)
        finally:
            if previous:
                self.set_dpi_context(previous)

    def _open(self, title, art, *, splash):
        dpi = self.system_dpi() or 96
        window = Window(self, art, dpi)
        style, ex_style = (0x80000000, 0x00000080) if splash else (0x00CF0000, 0)
        r = W.RECT(0, 0, window.width, window.height)
        self.adjust(C.byref(r), style, False, ex_style, dpi)
        width, height = r.right - r.left, r.bottom - r.top
        x = max(0, (self.metric(0) - width) // 2)
        y = max(0, (self.metric(1) - height) // 2)
        hwnd = self.create(ex_style, self.name_of_class, title, style, x, y, width, height,
                           None, None, self.instance, None)
        if not hwnd:
            raise C.WinError(C.get_last_error())
        window.handle = hwnd
        self.windows[hwnd] = window
        actual_dpi = self.window_dpi(hwnd)
        if actual_dpi and actual_dpi != dpi:
            window.render(actual_dpi)
            r = W.RECT(0, 0, window.width, window.height)
            self.adjust(C.byref(r), style, False, ex_style, actual_dpi)
            self.position(hwnd, None, 0, 0, r.right - r.left, r.bottom - r.top,
                          0x0016)  # Resize without moving or activating.
        self.show(hwnd, 4 if splash else 5)  # SW_SHOWNOACTIVATE / SW_SHOW
        self.update(hwnd)
        return window

    def pump(self):
        msg = W.MSG()
        for _ in range(256):
            if not self.peek(C.byref(msg), None, 0, 0, 1):
                break
            self.translate(C.byref(msg))
            self.dispatch(C.byref(msg))
        if self.error is not None:
            raise self.error

    def close(self):
        for window in self.windows.values():
            window.close()
        self.unregister(self.name_of_class, self.instance)
