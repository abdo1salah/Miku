"""Direct image file conversion tool for OCR processing."""

import base64
from pathlib import Path
from PIL import Image
from langchain_core.tools.convert import tool
from tools.utils import resolve_path


def image_to_base64(image: Image.Image) -> str:
    """Convert a PIL image to base64 PNG string."""
    import io
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")


@tool
def image_to_ocr(image_path: str):
    """Converts an image file to base64 for OCR extraction.
    ALWAYS use this tool when the user asks to read, parse, or extract text from an image file.
    """
    resolved = resolve_path(image_path)
    img = Image.open(str(resolved))
    return [image_to_base64(img)]
