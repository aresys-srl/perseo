# SPDX-FileCopyrightText: Aresys S.r.l. <info@aresys.it>
# SPDX-License-Identifier: MIT

"""Tests for KML/KMZ image overlay export."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from typing import TYPE_CHECKING

import numpy as np
import pytest

from perseo_core.imaging.geospatial.kml import save_image_overlay

if TYPE_CHECKING:
    from pathlib import Path

_NAMESPACES = {
    "kml": "http://www.opengis.net/kml/2.2",
    "gx": "http://www.google.com/kml/ext/2.2",
}

# Clockwise corners (lon, lat), top-left, top-right, bottom-right, bottom-left.
_CLOCKWISE_CORNERS = np.array(
    [
        [3.0, 6.0],
        [5.0, 6.0],
        [5.0, 4.0],
        [3.0, 4.0],
    ]
)
# KML LatLonQuad counter-clockwise order: bottom-left, bottom-right, top-right, top-left.
_EXPECTED_COORDINATES = "3.0,4.0 5.0,4.0 5.0,6.0 3.0,6.0"


@pytest.fixture
def image_file(tmp_path: Path) -> Path:
    """Create a minimal image file on disk."""
    image_path = tmp_path / "images" / "quick.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(b"\x89PNG\r\n\x1a\nfake image payload")
    return image_path


def _find_text(root: ET.Element, path: str) -> str:
    element = root.find(path, _NAMESPACES)
    assert element is not None, f"Missing KML element {path}"
    return element.text or ""


class TestSaveImageOverlay:
    """Tests for save_image_overlay."""

    def test_save_kml_writes_ground_overlay(self, image_file: Path, tmp_path: Path) -> None:
        """A KML overlay embeds the image href, color and CCW LatLonQuad coordinates."""
        output_path = tmp_path / "exports" / "overlay.kml"
        save_image_overlay(image_file, output_path, _CLOCKWISE_CORNERS)

        assert output_path.is_file()
        content = output_path.read_text(encoding="utf-8")
        assert content.startswith("<?xml")
        root = ET.fromstring(content)  # noqa: S314
        assert _find_text(root, ".//kml:GroundOverlay/kml:name") == "Image Overlay"
        assert _find_text(root, ".//kml:GroundOverlay/kml:color") == "ffffffff"
        assert _find_text(root, ".//kml:GroundOverlay/kml:Icon/kml:href") == "../images/quick.png"
        assert _find_text(root, ".//gx:LatLonQuad/kml:coordinates") == _EXPECTED_COORDINATES

    @pytest.mark.parametrize(
        ("opacity", "expected_color"),
        [
            (0.0, "00ffffff"),
            (0.5, "80ffffff"),
            (1.0, "ffffffff"),
        ],
    )
    def test_opacity_is_converted_to_kml_alpha(
        self, image_file: Path, tmp_path: Path, opacity: float, expected_color: str
    ) -> None:
        """Opacity maps to the KML alpha byte in aabbggrr color format."""
        output_path = tmp_path / "overlay.kml"
        save_image_overlay(image_file, output_path, _CLOCKWISE_CORNERS, opacity=opacity)
        root = ET.fromstring(output_path.read_text(encoding="utf-8"))  # noqa: S314
        assert _find_text(root, ".//kml:GroundOverlay/kml:color") == expected_color

    def test_save_kmz_contains_kml_and_image(self, image_file: Path, tmp_path: Path) -> None:
        """A KMZ archive embeds doc.kml and the image under files/."""
        output_path = tmp_path / "overlays" / "overlay.kmz"
        save_image_overlay(image_file, output_path, _CLOCKWISE_CORNERS)

        assert output_path.is_file()
        with zipfile.ZipFile(output_path) as archive:
            assert set(archive.namelist()) == {"doc.kml", "files/quick.png"}
            kml_content = archive.read("doc.kml").decode("utf-8")
            root = ET.fromstring(kml_content)  # noqa: S314
            assert _find_text(root, ".//kml:GroundOverlay/kml:Icon/kml:href") == "files/quick.png"
            assert _find_text(root, ".//gx:LatLonQuad/kml:coordinates") == _EXPECTED_COORDINATES
            assert archive.read("files/quick.png") == image_file.read_bytes()

    def test_accepts_uppercase_extensions(self, tmp_path: Path) -> None:
        """Output and image extensions are matched case-insensitively."""
        image_path = tmp_path / "quick.PNG"
        image_path.write_bytes(b"fake image payload")
        output_path = tmp_path / "overlay.KML"
        save_image_overlay(image_path, output_path, _CLOCKWISE_CORNERS)
        assert output_path.is_file()

    def test_rejects_unsupported_output_extension(self, image_file: Path, tmp_path: Path) -> None:
        """Output paths must end with .kml or .kmz."""
        with pytest.raises(ValueError, match="must end with"):
            save_image_overlay(image_file, tmp_path / "overlay.txt", _CLOCKWISE_CORNERS)

    @pytest.mark.parametrize("opacity", [-0.1, 1.1, np.nan])
    def test_rejects_invalid_opacity(self, image_file: Path, tmp_path: Path, opacity: float) -> None:
        """Opacity must be within [0, 1]."""
        with pytest.raises(ValueError, match="opacity"):
            save_image_overlay(image_file, tmp_path / "overlay.kml", _CLOCKWISE_CORNERS, opacity=opacity)

    def test_rejects_unsupported_image_extension(self, tmp_path: Path) -> None:
        """Unsupported image extensions are rejected."""
        image_path = tmp_path / "image.bmp"
        image_path.write_bytes(b"fake image payload")
        with pytest.raises(ValueError, match="supported image file"):
            save_image_overlay(image_path, tmp_path / "overlay.kml", _CLOCKWISE_CORNERS)

    def test_rejects_missing_image(self, tmp_path: Path) -> None:
        """A missing image file is rejected."""
        with pytest.raises(FileNotFoundError, match="does not exist"):
            save_image_overlay(tmp_path / "missing.png", tmp_path / "overlay.kml", _CLOCKWISE_CORNERS)

    @pytest.mark.parametrize("shape", [(3, 2), (4, 3), (4,)])
    def test_rejects_invalid_corner_shape(self, image_file: Path, tmp_path: Path, shape: tuple[int, ...]) -> None:
        """Corners must be a (4, 2) array."""
        with pytest.raises(ValueError, match=r"\(4, 2\)"):
            save_image_overlay(image_file, tmp_path / "overlay.kml", np.zeros(shape))

    def test_rejects_out_of_range_longitudes(self, image_file: Path, tmp_path: Path) -> None:
        """Longitudes outside [-180, 180] are rejected."""
        corners = _CLOCKWISE_CORNERS.copy()
        corners[0, 0] = 181.0
        with pytest.raises(ValueError, match="Longitudes"):
            save_image_overlay(image_file, tmp_path / "overlay.kml", corners)

    def test_rejects_out_of_range_latitudes(self, image_file: Path, tmp_path: Path) -> None:
        """Latitudes outside [-90, 90] are rejected."""
        corners = _CLOCKWISE_CORNERS.copy()
        corners[0, 1] = -91.0
        with pytest.raises(ValueError, match="Latitudes"):
            save_image_overlay(image_file, tmp_path / "overlay.kml", corners)

    def test_rejects_non_finite_corners(self, image_file: Path, tmp_path: Path) -> None:
        """Non-finite corner coordinates are rejected."""
        corners = _CLOCKWISE_CORNERS.copy()
        corners[0, 0] = np.nan
        with pytest.raises(ValueError, match="Longitudes"):
            save_image_overlay(image_file, tmp_path / "overlay.kml", corners)
