"""Image and EXR I/O helpers for the Blender data generation pipeline.

Reads images (EXR through OpenCV, others through imageio), saves float images as 8-bit PNG/JPG, and reads normal/position and depth EXR passes with OpenEXR. Sets OPENCV_IO_ENABLE_OPENEXR before cv2 is imported.
"""
import os
import numpy as np

import OpenEXR
import Imath
import imageio
import imageio.v3 as iio
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2


def read_img(img_file):
    """Read an image file (EXR via OpenCV with unchanged dtype, otherwise imageio); grayscale results get a trailing channel axis."""
    if img_file.endswith('.exr'):
        img = iio.imread(img_file, flags=cv2.IMREAD_UNCHANGED, plugin='opencv')
    else:
        img = iio.imread(img_file)
    if img.ndim == 2:
        img = img[..., None]
    return img

def save_image(fn, x : np.ndarray) -> np.ndarray:
    """Save a float array in [0, 1] as an 8-bit image (rounded, clipped); JPGs drop the alpha channel. Failures are printed as a warning, not raised."""
    try:
        if os.path.splitext(fn)[1] == ".png":
            imageio.imwrite(fn, np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8))
        elif os.path.splitext(fn)[1] == ".jpg":
            if x.ndim == 3 and x.shape[2] == 4:
                x = x[..., :3]
            imageio.imwrite(fn, np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8), quality=98)
        else:
            imageio.imwrite(fn, np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8))
    except Exception as e:
        print(f"WARNING: FAILED to save image {fn}: {e}")

def read_normal_exr(exr_file):
    """Read the X, Y, Z float channels of an EXR (used for normal or position passes) into an (H, W, 3) float32 array."""
    exr_file = OpenEXR.InputFile(exr_file)
    header = exr_file.header()
    data_window = header['dataWindow']
    width = data_window.max.x - data_window.min.x + 1
    height = data_window.max.y - data_window.min.y + 1

    FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)

    x_channel = np.frombuffer(exr_file.channel('X', FLOAT), dtype=np.float32).reshape(height, width)
    y_channel = np.frombuffer(exr_file.channel('Y', FLOAT), dtype=np.float32).reshape(height, width)
    z_channel = np.frombuffer(exr_file.channel('Z', FLOAT), dtype=np.float32).reshape(height, width)

    normals_or_positions = np.stack([x_channel, y_channel, z_channel], axis=-1)


    return normals_or_positions

def read_depth_exr(exr_file):
    """Read a depth EXR as an (H, W, 1) float32 array, using channel "V" if present, else "R"."""
    exr_data = OpenEXR.InputFile(exr_file)
    header = exr_data.header()
    data_window = header['dataWindow']
    width = data_window.max.x - data_window.min.x + 1
    height = data_window.max.y - data_window.min.y + 1

    FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)
    if 'V' in header['channels']:
        depth = np.frombuffer(exr_data.channel('V', FLOAT), dtype=np.float32).reshape(height, width)
    else:
        depth = np.frombuffer(exr_data.channel('R', FLOAT), dtype=np.float32).reshape(height, width)
    return depth[..., None]