"""Pillow-based image validation, orientation fix, resizing, and EXIF stripping."""

from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from nutrismart.errors import InvalidImageError

MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 1280
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_PIXELS = 50_000_000

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class ImageProcessor:
    """Validates and normalizes user-uploaded food images into clean EXIF-free JPEG bytes."""

    @staticmethod
    def process(image_or_bytes: Image.Image | bytes) -> bytes:
        """
        Validate, orient, resize, and re-encode an image to clean JPEG bytes.

        Strips all EXIF/GPS metadata. Raises InvalidImageError on unsupported,
        oversized, decompression-bomb, or corrupted inputs.
        """
        try:
            if isinstance(image_or_bytes, (bytes, bytearray)):
                raw = bytes(image_or_bytes)
                if not raw:
                    raise InvalidImageError("That image could not be read.")
                if len(raw) > MAX_BYTES:
                    raise InvalidImageError("Please upload a JPG, PNG or WEBP under 8 MB.")
                img = Image.open(BytesIO(raw))
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_FORMATS:
                    raise InvalidImageError("Please upload a JPG, PNG or WEBP under 8 MB.")
                img.load()
            elif isinstance(image_or_bytes, Image.Image):
                img = image_or_bytes
                if img.format is not None and img.format.upper() not in ALLOWED_FORMATS:
                    raise InvalidImageError("Please upload a JPG, PNG or WEBP under 8 MB.")
                img.load()
            else:
                raise InvalidImageError("That image could not be read.")

            width, height = img.size
            if width <= 0 or height <= 0:
                raise InvalidImageError("That image could not be read.")
            if width * height > MAX_PIXELS:
                raise InvalidImageError("Please upload a JPG, PNG or WEBP under 8 MB.")

            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")
            rgb.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=85)
            out_bytes = buf.getvalue()
            if len(out_bytes) > MAX_BYTES:
                raise InvalidImageError("Please upload a JPG, PNG or WEBP under 8 MB.")
            return out_bytes

        except InvalidImageError:
            raise
        except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
            raise InvalidImageError("That image could not be read.", detail=str(exc)) from exc
