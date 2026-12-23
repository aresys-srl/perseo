# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Save KML/KMZ ground overlays with an image and corner coordinates.

The KML ``gx:LatLonQuad`` element expects four corners in counter-clockwise order
starting from the bottom-left corner: bottom-left, bottom-right, top-right, top-left.
Quick-look footprints are naturally expressed in clockwise order starting from the
top-left corner: top-left, top-right, bottom-right, bottom-left.
[`save_image_overlay`][perseo_core.imaging.geospatial.kml.save_image_overlay]
accepts that clockwise order and reorders the corners when writing the KML/KMZ file.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

__all__ = ["save_image_overlay"]

KMZ_FILE_EXTENSION = ".kmz"
KML_FILE_EXTENSION = ".kml"
IMAGE_SUPPORTED_EXTENSIONS = [".png", ".jpg", ".jpeg"]

# Corner indexes in the clockwise [top-left, top-right, bottom-right, bottom-left] input order.
_TOP_LEFT, _TOP_RIGHT, _BOTTOM_RIGHT, _BOTTOM_LEFT = 0, 1, 2, 3

KML_TEMPLATE = """
<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2" xmlns:gx="http://www.google.com/kml/ext/2.2">
    <Document id="1">
        <GroundOverlay id="2">
            <name>Image Overlay</name>
            <color>__COLOR__</color>
            <Icon id="3">
                <href>__IMAGE_HREF__</href>
            </Icon>
            <gx:LatLonQuad>
                <coordinates>__COORDINATES__</coordinates>
            </gx:LatLonQuad>
        </GroundOverlay>
    </Document>
</kml>
"""


def save_image_overlay(
    image_path: str | Path,
    output_path: str | Path,
    corners: npt.NDArray[np.floating],
    opacity: float = 1.0,
) -> None:
    """Save an image as a KML or KMZ ground overlay using a LatLonQuad node.

    Parameters
    ----------
    image_path : str | Path
        path to the image file on disk; supported extensions are ``.png``, ``.jpg``
        and ``.jpeg``
    output_path : str | Path
        output ``.kml`` or ``.kmz`` path
    corners : npt.NDArray[np.floating]
        image footprint corners as ``(lon, lat)`` pairs in degrees, with shape (4, 2)
        and clockwise order top-left, top-right, bottom-right, bottom-left. This is the
        corner order returned by ``compute_sar_data_model_footprint`` with
        ``to_llh=True``, after selecting longitude and latitude columns (``[:, [1, 0]]``).
        The corners are reordered internally to the counter-clockwise KML LatLonQuad
        order bottom-left, bottom-right, top-right, top-left
    opacity : float, optional
        image opacity, from 0.0 (transparent) to 1.0 (opaque), by default 1.0

    Raises
    ------
    ValueError
        if ``output_path`` does not end with ``.kml`` or ``.kmz``, if ``opacity`` is
        outside [0, 1], if ``image_path`` has an unsupported extension, or if
        ``corners`` is not a valid (4, 2) array of (lon, lat) pairs
    FileNotFoundError
        if ``image_path`` does not point to an existing file

    """
    image_path = Path(image_path).resolve()
    output_path = Path(output_path).resolve()
    output_suffix = output_path.suffix.lower()
    if output_suffix not in {KML_FILE_EXTENSION, KMZ_FILE_EXTENSION}:
        msg = f"output_path must end with {KML_FILE_EXTENSION} or {KMZ_FILE_EXTENSION}, got {output_path.name!r}."
        raise ValueError(msg)
    if not (np.isfinite(opacity) and 0.0 <= opacity <= 1.0):
        msg = f"opacity must be between 0.0 and 1.0, got {opacity}."
        raise ValueError(msg)
    if image_path.suffix.lower() not in IMAGE_SUPPORTED_EXTENSIONS:
        msg = f"image_path must point to a supported image file {IMAGE_SUPPORTED_EXTENSIONS}, got {image_path.name!r}."
        raise ValueError(msg)
    if not image_path.is_file():
        msg = f"image_path does not exist or is not a file: {image_path}."
        raise FileNotFoundError(msg)

    corner_array = _validate_lon_lat_corners(corners)
    # LatLonQuad expects counter-clockwise corners starting from bottom-left.
    quad_corners = corner_array[[_BOTTOM_LEFT, _BOTTOM_RIGHT, _TOP_RIGHT, _TOP_LEFT]]
    coordinates = " ".join(f"{lon},{lat}" for lon, lat in quad_corners)

    # KML color format: aabbggrr (alpha, blue, green, red).
    alpha = round(opacity * 255)
    color_tag = f"{alpha:02x}ffffff"

    is_kmz = output_suffix == KMZ_FILE_EXTENSION
    if is_kmz:
        image_href = f"files/{image_path.name}"
    else:
        image_href = Path(os.path.relpath(image_path, output_path.parent)).as_posix()

    kml_content = (
        KML_TEMPLATE.replace("__COLOR__", color_tag)
        .replace("__COORDINATES__", coordinates)
        .replace("__IMAGE_HREF__", image_href)
        .strip()
    )

    if is_kmz:
        save_kmz(kml_content=kml_content, image_path=image_path, output_path=output_path)
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(kml_content, encoding="utf-8")


def _validate_lon_lat_corners(corners: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Validate (lon, lat) corner coordinates and return them as a float array."""
    corner_array = np.asarray(corners, dtype=float)
    if corner_array.shape != (4, 2):
        msg = f"Corners must be a (4, 2) array of (lon, lat) pairs, got shape {corner_array.shape}."
        raise ValueError(msg)
    longitudes, latitudes = corner_array[:, 0], corner_array[:, 1]
    if not np.all((longitudes >= -180.0) & (longitudes <= 180.0)):
        msg = f"Longitudes must be within [-180, 180], got {longitudes}."
        raise ValueError(msg)
    if not np.all((latitudes >= -90.0) & (latitudes <= 90.0)):
        msg = f"Latitudes must be within [-90, 90], got {latitudes}."
        raise ValueError(msg)
    return corner_array


def save_kmz(kml_content: str, image_path: Path, output_path: Path) -> None:
    """Save a KMZ archive with the ``.kml`` file and the overlay image.

    Parameters
    ----------
    kml_content : str
        KML content to be saved as ``doc.kml``
    image_path : Path
        path to the image to include in the archive under ``files/``
    output_path : Path
        KMZ output path

    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as kmz:
        kmz.writestr("doc.kml", kml_content.strip())
        kmz.write(image_path, arcname=f"files/{image_path.name}")
