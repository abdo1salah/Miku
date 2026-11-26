"""Image preprocessing and conversion tool for OCR processing."""

from __future__ import annotations

import base64
import io

from langchain_core.tools.convert import tool
from PIL import Image, ImageOps, UnidentifiedImageError

from personal_assistant.tools.utils import resolve_path

MAX_OCR_DIMENSION = 2048
SUPPORTED_IMAGE_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".jfif",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".gif",
    ".ppm",
    ".pgm",
}


def _flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent images onto white so OCR sees a solid background."""
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    if image.mode in ("CMYK", "L"):
        return image.convert("RGB")
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def prepare_image_for_ocr(
    image: Image.Image,
    max_dimension: int = MAX_OCR_DIMENSION,
) -> Image.Image:
    """Normalize orientation/color and downscale very large images."""
    image = ImageOps.exif_transpose(image)
    image = _flatten_alpha(image)
    if max_dimension and max(image.size) > max_dimension:
        image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    return image


def encode_image(
    image: Image.Image,
    max_dimension: int = MAX_OCR_DIMENSION,
) -> str:
    """Convert a PIL image to a base64 PNG string suitable for vision models."""
    prepared = prepare_image_for_ocr(image, max_dimension=max_dimension)
    buffered = io.BytesIO()
    prepared.save(buffered, format="PNG", optimize=True)
    return base64.b64encode(buffered.getvalue()).decode("ascii")


def image_to_base64(image: Image.Image) -> str:
    """Backwards-compatible alias used by the PDF pipeline."""
    return encode_image(image)


@tool
def image_to_ocr(image_path: str, max_dimension: int = MAX_OCR_DIMENSION):
    """Converts an image file to base64 for OCR extraction.

    ALWAYS use this tool when the user asks to read, parse, or extract text
    from an image file. Supports PNG, JPEG, WebP, BMP, TIFF, and GIF.

    Args:
        image_path: Path to the image file.
        max_dimension: Longest edge in pixels before downscaling (default: 2048).
    """
    try:
        resolved = resolve_path(image_path)
    except Exception as exc:
        return f"Error: Could not resolve image path '{image_path}': {exc}"

    if not resolved.exists():
        return f"Error: Image '{image_path}' does not exist (resolved: {resolved})."
    if not resolved.is_file():
        return f"Error: '{image_path}' is not a file."
    if resolved.suffix.lower() == ".pdf":
        return "Error: This is a PDF. Use the 'pdf_to_ocr' tool instead."
    if resolved.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        return (
            f"Error: Unsupported image type '{resolved.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_IMAGE_SUFFIXES))}."
        )

    try:
        with Image.open(str(resolved)) as image:
            image.load()
            return [encode_image(image, max_dimension=max_dimension)]
    except UnidentifiedImageError:
        return f"Error: '{resolved.name}' is not a valid image file."
    except Image.DecompressionBombError:
        return f"Error: '{resolved.name}' is too large to process safely."
    except PermissionError:
        return f"Error: Permission denied reading '{image_path}'."
    except Exception as exc:
        return f"Error reading image '{image_path}': {exc}"
