"""Image pipeline tests: formats, orientation, scaling, OCR routing, and graph."""

from __future__ import annotations

import base64
import io
import os
import shutil
import uuid
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from PIL import Image, ImageDraw, ImageFont

import personal_assistant.tools.tool_node as tool_node_module
from personal_assistant.agent.graph import agent_graph
from personal_assistant.agent.state import MessagesState
from personal_assistant.tools.image_tool import MAX_OCR_DIMENSION, image_to_ocr
from personal_assistant.tools.ocr_node import clean_ocr_text, ocr_node
from personal_assistant.tools.tool_node import tool_node


def _font(size: int = 40) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _text_image(size: tuple[int, int] = (900, 300), mode: str = "RGB") -> Image.Image:
    if mode == "L":
        color: object = 255
        text_color: object = 0
    elif mode == "LA":
        color = (255, 255)
        text_color = (0, 255)
    elif mode == "RGBA":
        color = (255, 255, 255, 255)
        text_color = (0, 0, 0, 255)
    elif mode == "P":
        color = (255, 255, 255)
        text_color = (0, 0, 0)
    else:
        color = (255, 255, 255)
        text_color = "black"
    image = Image.new(mode, size, color)
    draw = ImageDraw.Draw(image)
    draw.text((30, 50), "Miku image OCR test", fill=text_color, font=_font(42))
    draw.text((30, 140), "Invoice 12345 total $99.50", fill=text_color, font=_font(36))
    return image


def _decode_png(encoded: str) -> Image.Image:
    raw = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(raw))
    image.load()
    return image


def _save(image: Image.Image, path: Path, fmt: str, **kwargs) -> Path:
    image.save(path, format=fmt, **kwargs)
    return path


@pytest.mark.parametrize(
    ("fmt", "suffix", "mode", "save_kwargs"),
    [
        ("PNG", ".png", "RGB", {}),
        ("JPEG", ".jpg", "RGB", {"quality": 90}),
        ("WEBP", ".webp", "RGB", {"quality": 90}),
        ("BMP", ".bmp", "RGB", {}),
        ("TIFF", ".tiff", "RGB", {}),
        ("GIF", ".gif", "RGB", {}),
        ("PNG", ".png", "L", {}),
        ("PNG", ".png", "LA", {}),
        ("PNG", ".png", "RGBA", {}),
        ("PNG", ".png", "P", {}),
        ("JPEG", ".jpg", "CMYK", {"quality": 90}),
    ],
)
def test_image_formats_are_normalized(
    tmp_path: Path, fmt: str, suffix: str, mode: str, save_kwargs: dict
) -> None:
    image = _text_image(mode=mode)
    path = _save(image, tmp_path / f"sample{suffix}", fmt, **save_kwargs)

    result = image_to_ocr.invoke({"image_path": str(path)})

    assert isinstance(result, list)
    assert len(result) == 1
    decoded = _decode_png(result[0])
    assert decoded.format == "PNG"
    assert decoded.mode == "RGB"
    assert max(decoded.size) <= MAX_OCR_DIMENSION
    assert decoded.size[0] > 0 and decoded.size[1] > 0


def test_large_image_is_downscaled(tmp_path: Path) -> None:
    path = _save(_text_image((3200, 1200)), tmp_path / "large.png", "PNG")

    result = image_to_ocr.invoke({"image_path": str(path)})
    decoded = _decode_png(result[0])

    assert max(decoded.size) == MAX_OCR_DIMENSION
    assert decoded.size[1] < decoded.size[0]


def test_custom_max_dimension(tmp_path: Path) -> None:
    path = _save(_text_image((1600, 800)), tmp_path / "medium.png", "PNG")

    result = image_to_ocr.invoke(
        {"image_path": str(path), "max_dimension": 800}
    )
    decoded = _decode_png(result[0])

    assert max(decoded.size) == 800


def test_exif_orientation_is_applied(tmp_path: Path) -> None:
    image = _text_image((120, 240))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees
    path = tmp_path / "rotated.jpg"
    image.save(path, format="JPEG", exif=exif)

    result = image_to_ocr.invoke({"image_path": str(path)})
    decoded = _decode_png(result[0])

    assert decoded.size == (240, 120)


def test_transparent_background_is_flattened(tmp_path: Path) -> None:
    image = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.text((20, 40), "Transparent text", fill=(0, 0, 0, 255), font=_font(32))
    path = tmp_path / "transparent.png"
    image.save(path, format="PNG")

    result = image_to_ocr.invoke({"image_path": str(path)})
    decoded = _decode_png(result[0])

    assert decoded.mode == "RGB"
    corner = decoded.getpixel((0, 0))
    assert all(channel >= 250 for channel in corner)


def test_palette_transparency_is_flattened(tmp_path: Path) -> None:
    image = Image.new("P", (400, 200), 0)
    image.putpalette([255, 255, 255, 0, 0, 0] + [0, 0, 0] * 254)
    image.info["transparency"] = 0
    draw = ImageDraw.Draw(image)
    draw.text((20, 40), "Palette text", fill=1, font=_font(32))
    path = tmp_path / "palette.png"
    image.save(path, format="PNG", transparency=0)

    result = image_to_ocr.invoke({"image_path": str(path)})
    decoded = _decode_png(result[0])

    assert decoded.mode == "RGB"


def test_animated_gif_uses_first_frame(tmp_path: Path) -> None:
    frames = [_text_image((300, 100)), _text_image((300, 100))]
    path = tmp_path / "animated.gif"
    frames[0].save(path, format="GIF", save_all=True, append_images=frames[1:], duration=100)

    result = image_to_ocr.invoke({"image_path": str(path)})
    decoded = _decode_png(result[0])

    assert decoded.size == (300, 100)


def test_tiny_image_does_not_crash(tmp_path: Path) -> None:
    path = tmp_path / "tiny.png"
    Image.new("RGB", (1, 1), "white").save(path, format="PNG")

    result = image_to_ocr.invoke({"image_path": str(path)})
    decoded = _decode_png(result[0])

    assert decoded.size == (1, 1)


def test_missing_file_returns_error(tmp_path: Path) -> None:
    result = image_to_ocr.invoke({"image_path": str(tmp_path / "missing.png")})
    assert isinstance(result, str)
    assert result.startswith("Error:")


def test_unsupported_extension_returns_error(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not an image", encoding="utf-8")
    result = image_to_ocr.invoke({"image_path": str(path)})
    assert isinstance(result, str)
    assert "Unsupported image type" in result


def test_pdf_path_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "document.pdf"
    path.write_bytes(b"%PDF-1.4 fake")
    result = image_to_ocr.invoke({"image_path": str(path)})
    assert isinstance(result, str)
    assert "pdf_to_ocr" in result


def test_invalid_image_content_returns_error(tmp_path: Path) -> None:
    path = tmp_path / "fake.png"
    path.write_bytes(b"this is not a png")
    result = image_to_ocr.invoke({"image_path": str(path)})
    assert isinstance(result, str)
    assert result.startswith("Error:")


def test_clean_ocr_text_removes_artifacts() -> None:
    raw = "Hello world\n---\n----\n\n\n\nSecond line\n---"
    cleaned = clean_ocr_text(raw)
    assert cleaned == "Hello world\n\nSecond line"


class _FakeOCRModel:
    def __init__(self, replies: list[str] | Exception):
        self.replies = replies
        self.calls = 0

    def invoke(self, messages):
        if isinstance(self.replies, Exception):
            raise self.replies
        index = min(self.calls, len(self.replies) - 1)
        self.calls += 1
        return AIMessage(content=self.replies[index])


def test_ocr_node_single_page(monkeypatch) -> None:
    monkeypatch.setattr(
        "personal_assistant.tools.ocr_node._llm", _FakeOCRModel(["Hello\n---\n---\n\n\nWorld\n---"])
    )
    state = MessagesState(pdf_pages=["ZmFrZQ=="], current_page_idx=0)

    result = ocr_node(state)

    assert result["pdf_pages"] is None
    assert result["ocr_results"] is None
    content = result["messages"][0].content
    assert "Hello" in content
    assert "World" in content
    assert "\n---\n" not in content


def test_ocr_node_multi_page(monkeypatch) -> None:
    monkeypatch.setattr("personal_assistant.tools.ocr_node._llm", _FakeOCRModel(["Page one", "Page two"]))
    state = MessagesState(
        pdf_pages=["a", "b"],
        current_page_idx=0,
        ocr_results=[],
    )

    first = ocr_node(state)
    assert first["current_page_idx"] == 1
    assert len(first["ocr_results"]) == 1

    state = state.model_copy(update=first)
    second = ocr_node(state)

    assert second["pdf_pages"] is None
    content = second["messages"][0].content
    assert "Page one" in content
    assert "Page two" in content


def test_ocr_node_handles_model_failure(monkeypatch) -> None:
    monkeypatch.setattr(
        "personal_assistant.tools.ocr_node._llm", _FakeOCRModel(RuntimeError("model offline"))
    )
    state = MessagesState(pdf_pages=["a"], current_page_idx=0)

    result = ocr_node(state)

    content = result["messages"][0].content
    assert "OCR error" in content
    assert "model offline" in content


def test_tool_node_routes_image_to_ocr(monkeypatch) -> None:
    class _FakeTool:
        def invoke(self, args):
            return ["ZmFrZV9pbWFnZQ=="]

    monkeypatch.setitem(
        tool_node_module.tools_by_name,
        "image_to_ocr",
        _FakeTool(),
    )
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "image_to_ocr",
                "args": {"image_path": "sample.png"},
                "id": "call_1",
            }
        ],
    )
    state = MessagesState(messages=[message])

    result = tool_node(state)

    assert result["pdf_pages"] is None
    assert result["current_page_idx"] == 0
    assert len(result["ocr_pages"]) == 1
    page = Path(result["ocr_pages"][0])
    assert page.is_file()
    assert page.read_bytes() == b"fake_image"
    shutil.rmtree(result["ocr_temp_dir"], ignore_errors=True)


def test_graph_image_end_to_end(tmp_path: Path, monkeypatch) -> None:
    image_path = _save(_text_image(), tmp_path / "graph.png", "PNG")

    class _FakeChatModel:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "image_to_ocr",
                            "args": {"image_path": str(image_path)},
                            "id": "call_image",
                        }
                    ],
                )
            return AIMessage(content="The image says hello.")

    monkeypatch.setattr("personal_assistant.agent.model_node._llm", _FakeChatModel())
    monkeypatch.setattr(
        "personal_assistant.tools.ocr_node._llm",
        _FakeOCRModel(["Miku image OCR test\nInvoice 12345 total $99.50"]),
    )

    state = MessagesState(
        messages=[HumanMessage(content=f"Read the image at {image_path}")]
    )
    config = {"configurable": {"thread_id": f"test-image-{uuid.uuid4()}"}}

    final = agent_graph.invoke(state, config=config)

    contents = [str(message.content) for message in final["messages"]]
    assert any("Miku image OCR test" in content for content in contents)
    assert contents[-1] == "The image says hello."


@pytest.mark.integration
def test_real_vision_ocr(tmp_path: Path) -> None:
    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key:
        pytest.skip("NVIDIA_API_KEY is not set")

    from langchain_core.messages import HumanMessage as VisionMessage

    from personal_assistant.agent.llm import get_ocr_model
    from personal_assistant.config import Settings

    image_path = _save(_text_image(), tmp_path / "real.png", "PNG")
    encoded = image_to_ocr.invoke({"image_path": str(image_path)})
    settings = Settings(
        model_provider="nvidia",
        ocr_provider="nvidia",
        ocr_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
        nvidia_api_key=api_key,
    )
    model = get_ocr_model(settings)
    message = VisionMessage(
        content=[
            {"type": "text", "text": "Extract all text from this image accurately."},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded[0]}"},
            },
        ]
    )

    response = model.invoke([message])
    text = clean_ocr_text(str(response.content))

    assert "Miku" in text
    assert "Invoice" in text or "12345" in text
