"""Encrypted local key storage: Windows DPAPI, or an externally supplied Fernet key."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path


def _dpapi(payload, decrypt=False):
    if os.name != "nt":
        raise RuntimeError("DPAPI is only available on Windows.")
    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]
    buffer = ctypes.create_string_buffer(payload)
    source = Blob(len(payload), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    output = Blob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    if decrypt:
        function = crypt32.CryptUnprotectData
        function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        args = (ctypes.byref(source), None, None, None, None, 1, ctypes.byref(output))
    else:
        function = crypt32.CryptProtectData
        function.argtypes = [ctypes.POINTER(Blob), wintypes.LPCWSTR, ctypes.c_void_p,
                             ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
        args = (ctypes.byref(source), "cancelable fingerprint research keys", None, None, None, 1, ctypes.byref(output))
    function.restype = wintypes.BOOL
    if not function(*args):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(output.data, output.size)
    finally:
        kernel32.LocalFree(ctypes.cast(output.data, ctypes.c_void_p))


class SecretStore:
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        if not self.path.exists():
            return {}
        payload = self.path.read_bytes()
        if payload.startswith(b"DPAPI1\0"):
            cleartext = _dpapi(payload[7:], decrypt=True)
        elif payload.startswith(b"FERNET1\0"):
            cleartext = self._fernet().decrypt(payload[8:])
        else:
            raise ValueError("Unsupported or unencrypted key store.")
        return json.loads(cleartext.decode("utf-8"))

    @staticmethod
    def _fernet():
        key = os.environ.get("CANCELABLE_SECRET_STORE_KEY")
        if not key:
            raise RuntimeError("Outside Windows, set CANCELABLE_SECRET_STORE_KEY to an external Fernet key; it must not be stored with the templates.")
        from cryptography.fernet import Fernet
        return Fernet(key.encode("ascii"))

    def save(self, values):
        cleartext = json.dumps(values, separators=(",", ":")).encode("utf-8")
        if os.name == "nt":
            payload = b"DPAPI1\0" + _dpapi(cleartext)
        else:
            payload = b"FERNET1\0" + self._fernet().encrypt(cleartext)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix+".tmp")
        temporary.write_bytes(payload)
        temporary.replace(self.path)
