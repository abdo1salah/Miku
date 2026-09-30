from langchain_core.tools.convert import tool
import io
import pymupdf  # PyMuPDF
from PIL import Image
import base64
from agent.state import MessagesState

def image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

from pathlib import Path


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    return path


def convert_pdf_to_images(pdf_path: str, max_pages: int | None = None):
    """Render pages of a PDF into PIL Images."""
    resolved = _resolve_path(pdf_path)
    doc = pymupdf.open(str(resolved))
    images = []
    for i, page in enumerate(doc):
        if max_pages is not None and i >= max_pages:
            break
        pix = page.get_pixmap()
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append(img)
    return images


@tool
def pdf_to_ocr(pdf_path: str, max_pages: int | None = None):
    """Converts a PDF document to images for page-by-page OCR extraction.
    ALWAYS use this tool when the user asks to read, parse, or summarize a PDF document.
    """
    images = convert_pdf_to_images(pdf_path, max_pages=max_pages)
    byte_list = []
    for image in images:
        byte_list.append(image_to_base64(image))
    return byte_list



    