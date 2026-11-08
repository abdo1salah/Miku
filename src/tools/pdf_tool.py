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


def _pdf_text_extractable(pdf_path: str, max_pages: int | None = None) -> tuple[int, bool]:
    """Return (total_text_chars, image_heavy) for the PDF."""
    resolved = _resolve_path(pdf_path)
    doc = pymupdf.open(str(resolved))
    total = 0
    image_heavy = False
    for i, page in enumerate(doc):
        if max_pages is not None and i >= max_pages:
            break
        total += len((page.get_text() or "").strip())
        images = page.get_images(full=True)
        drawings = page.get_drawings()
        if len(images) >= 3 or len(drawings) >= 20:
            image_heavy = True
    doc.close()
    return total, image_heavy


@tool
def pdf_to_ocr(pdf_path: str, max_pages: int | None = None):
    """Reads a PDF document. Extracts embedded text directly when available;
    falls back to page-by-page OCR images for scanned/image-heavy PDFs.
    ALWAYS use this tool when the user asks to read, parse, or summarize a PDF document.
    """
    total_text, image_heavy = _pdf_text_extractable(pdf_path, max_pages=max_pages)
    if total_text >= 200 and not image_heavy:
        resolved = _resolve_path(pdf_path)
        doc = pymupdf.open(str(resolved))
        parts = []
        for i, page in enumerate(doc):
            if max_pages is not None and i >= max_pages:
                break
            parts.append(f"--- Page {i + 1} ---\n{page.get_text()}")
        doc.close()
        return "\n\n".join(parts)

    images = convert_pdf_to_images(pdf_path, max_pages=max_pages)
    byte_list = []
    for image in images:
        byte_list.append(image_to_base64(image))
    return byte_list



    