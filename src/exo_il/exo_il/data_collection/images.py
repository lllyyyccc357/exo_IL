"""Decode recorded WebP images without requiring a GUI or Pillow."""
from __future__ import annotations

import ctypes
import ctypes.util
from pathlib import Path

import numpy as np


def decode_webp(path: Path) -> np.ndarray:
    """Return owned uint8 CHW RGB pixels, freeing the native decode buffer."""
    try:
        from PIL import Image
    except ImportError:
        pass
    else:
        with Image.open(path) as image:
            return np.array(image.convert('RGB')).transpose(2, 0, 1)
    library = ctypes.util.find_library('webp')
    if library is None:
        raise RuntimeError('WebP decoding requires Pillow or system libwebp')
    lib = ctypes.CDLL(library)
    lib.WebPDecodeRGB.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.POINTER(ctypes.c_int),
                                 ctypes.POINTER(ctypes.c_int)]
    lib.WebPDecodeRGB.restype = ctypes.POINTER(ctypes.c_uint8)
    lib.WebPFree.argtypes = [ctypes.c_void_p]
    lib.WebPFree.restype = None
    payload = path.read_bytes()
    buffer = ctypes.create_string_buffer(payload)
    width, height = ctypes.c_int(), ctypes.c_int()
    pixels = lib.WebPDecodeRGB(buffer, len(payload), ctypes.byref(width),
                              ctypes.byref(height))
    if not pixels:
        raise ValueError(f'invalid WebP image: {path}')
    try:
        return np.ctypeslib.as_array(pixels, shape=(height.value * width.value * 3,)).copy().reshape(
            height.value, width.value, 3,
        ).transpose(2, 0, 1)
    finally:
        lib.WebPFree(pixels)
