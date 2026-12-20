"""Regenerate the four bundled Figure 8a images from the two S1200 hemispheres.

This optional step needs a C++17 compiler. Normal figure builds use the PNGs.
"""

import ctypes as ct
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nb
import numpy as np
from PIL import Image
from scipy import sparse

from src.config import PROJECT_ROOT, RESOURCES_ROOT

ROI = RESOURCES_ROOT / "rois"
OUTPUT = RESOURCES_ROOT / "paper_figures/assets/fig8"
# Posterior turn, elevation and clockwise roll for the left camera, in degrees.
CAMERAS = {"lateral": (5, -15, 19), "medial": (10, -50, 155)}
PIXELS_PER_MM, SUPERSAMPLE = 8, 4


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=-1, keepdims=True))


def basis(eye):
    z = unit(np.asarray(eye))
    x = unit(np.cross([0.0, 0.0, 1.0], z))
    return np.stack([x, np.cross(z, x), z], axis=1)


def renderer(directory):
    source = PROJECT_ROOT / "src/viz/paper_figures/roi_raster.cpp"
    lib = Path(directory) / "roi.so"
    flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-fPIC",
            flag,
            str(source),
            "-o",
            str(lib),
        ],
        check=True,
    )
    draw = ct.CDLL(str(lib)).raster
    draw.argtypes = [
        ct.c_void_p,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ct.c_void_p,
        ct.c_void_p,
        ct.c_void_p,
    ]
    draw.restype = None

    def project(vertices, faces, camera, scale, attrs=None):
        pos = np.ascontiguousarray(vertices @ camera, dtype=np.float64)
        pos[:, :2] *= [scale, -scale]
        pad = 4 if attrs is None else 4 * SUPERSAMPLE
        pos[:, :2] += pad - pos[:, :2].min(0)
        w, h = np.ceil(pos[:, :2].max(0) + pad + 1).astype(int)
        depth = np.empty((h, w), np.float32)
        pixels = None if attrs is None else np.zeros((h, w, 4), np.uint8)
        draw(
            pos.ctypes.data,
            faces.ctypes.data,
            len(faces),
            w,
            h,
            depth.ctypes.data,
            None if attrs is None else attrs.ctypes.data,
            None if pixels is None else pixels.ctypes.data,
        )
        if attrs is None:
            x, y = np.rint(pos[:, :2]).astype(int).T
            return depth[y, x] < pos[:, 2] + 0.68
        return Image.fromarray(pixels)

    return project


def lighting(vertices, faces, project):
    # Area-weighted normals and a one-ring smoothing pass on the mesh.
    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = np.zeros_like(vertices)
    for corner in faces.T:
        np.add.at(normals, corner, face_normals)
    a, b = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    neighbours = sparse.csr_matrix(
        (np.ones(len(a)), (a, b)), shape=(len(vertices),) * 2
    )
    neighbours = sparse.diags(1 / neighbours.sum(1).A.ravel()) @ neighbours
    normals = unit(normals)
    normals = unit(0.56 * normals + 0.44 * (neighbours @ normals))
    # Sample ambient illumination deterministically on a Fibonacci sphere.
    visible = np.zeros(len(vertices))
    total = np.zeros_like(visible)
    for j in range(100):
        z = (j + 0.5) * 2 / 100 - 1
        radius, angle = np.sqrt(1 - z * z), j * np.pi * (3 - np.sqrt(5))
        eye = [radius * np.cos(angle), radius * np.sin(angle), z]
        weights = np.maximum(normals @ eye, 0)
        visible += weights * project(vertices, faces, basis(eye), 2.7)
        total += weights
    ambient = visible / total
    return normals, 0.5 * (ambient + neighbours @ ambient)


def masks(side, count):
    # Use the actual CIFTI vertex indices, excluding the medial wall.
    atlas = nb.load(ROI / "EV_VS_DS_LS.dlabel.nii")
    name = "CIFTI_STRUCTURE_CORTEX_" + side.upper()
    _, sl, model = next(
        row for row in atlas.header.get_axis(1).iter_structures() if row[0] == name
    )
    fields = np.zeros((count, 2))
    for col, (key, code) in enumerate([("EV", 1), ("LS", 4)]):
        values = atlas.get_fdata()[0, sl] == code
        mask = nb.load(ROI / f"{key}.dtseries.nii")
        if mask.header.get_axis(1) != atlas.header.get_axis(1) or not np.array_equal(
            values, mask.get_fdata()[0, sl].astype(bool)
        ):
            raise ValueError(f"{side} {key} mask does not match the atlas")
        fields[model.vertex, col] = values
    return fields


def render(side, project, directory):
    hemi = side[0].upper()
    surf = nb.load(
        ROI / f"surfaces/S1200.{hemi}.midthickness_MSMAll.32k_fs_LR.surf.gii"
    )
    vertices = np.ascontiguousarray(surf.darrays[0].data, dtype=np.float64)
    faces = np.ascontiguousarray(surf.darrays[1].data, dtype=np.int32)
    if (
        vertices.shape[1:] != (3,)
        or faces.shape[1:] != (3,)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError(f"Invalid {side} triangle mesh")
    fields = masks(side, len(vertices))
    normals, ambient = lighting(vertices, faces, project)
    for view, angles in CAMERAS.items():
        a, b, roll = np.deg2rad(angles)
        sign = -1 if side == "left" else 1
        x = sign if view == "lateral" else -sign
        camera = basis([x * np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b), np.sin(b)])
        c, s = np.cos(roll), -sign * np.sin(roll)
        rotated = camera @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        attrs = np.ascontiguousarray(
            np.column_stack([normals @ camera, ambient, fields])
        )
        aa = SUPERSAMPLE
        im = project(vertices, faces, rotated, PIXELS_PER_MM * aa, attrs)
        left, top, right, bottom = im.getbbox()
        im = im.crop(
            (
                left - aa,
                top - aa,
                right + aa + (left - right) % aa,
                bottom + aa + (top - bottom) % aa,
            )
        )
        # Filter premultiplied alpha to avoid a dark fringe at the silhouette.
        im = (
            im.convert("RGBa")
            .resize((im.width // aa, im.height // aa), Image.Resampling.LANCZOS)
            .convert("RGBA")
        )
        im.save(directory / f"brain-{view}-{side}.png")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temp:
        project = renderer(temp)
        for side in ("left", "right"):
            render(side, project, Path(temp))
        for path in Path(temp).glob("*.png"):
            path.replace(OUTPUT / path.name)
