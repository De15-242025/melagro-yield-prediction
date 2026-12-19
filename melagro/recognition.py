from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any


MAX_TEXT_CHARS = 30_000
MAX_TEXT_PDF_PAGES = 50
MAX_OCR_PDF_PAGES = 2
MAX_OCR_IMAGE_SIDE = 1_600
PDF_OCR_RENDER_SCALE = 1.5


@dataclass(slots=True)
class RecognitionResult:
    text: str = ""
    method: str = "Метаданные файла"
    confidence: float | None = None
    page_count: int | None = None
    pages_processed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tables: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    default_category: str = "document_other"


def _clean_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in str(text).splitlines()]
    compact = "\n".join(line for line in lines if line).strip()
    return compact[:MAX_TEXT_CHARS]


@lru_cache(maxsize=4)
def _ocr_engine(model_root: str):
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    root = Path(model_root)
    root.mkdir(parents=True, exist_ok=True)
    return RapidOCR(
        params={
            "Global.model_root_dir": str(root),
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.CYRILLIC,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
        }
    )


def _prepare_image(image):
    from PIL import ImageOps

    prepared = ImageOps.exif_transpose(image).convert("RGB")
    if max(prepared.size) > MAX_OCR_IMAGE_SIDE:
        prepared.thumbnail((MAX_OCR_IMAGE_SIDE, MAX_OCR_IMAGE_SIDE))
    return prepared


def _ocr_pil_image(image, model_root: Path) -> tuple[str, float | None]:
    import numpy as np

    prepared = _prepare_image(image)
    try:
        result = _ocr_engine(str(model_root.resolve()))(np.asarray(prepared))
    finally:
        prepared.close()
    texts = list(result.txts or [])
    scores = [float(value) for value in (result.scores or [])]
    confidence = sum(scores) / len(scores) if scores else None
    return _clean_text("\n".join(texts)), confidence


def recognize_docx(data: bytes) -> RecognitionResult:
    from docx import Document

    document = Document(BytesIO(data))
    text_parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    tables: list[dict[str, Any]] = []
    for index, table in enumerate(document.tables, start=1):
        rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
        if not rows:
            continue
        width = max(len(row) for row in rows)
        columns = [f"Столбец {number}" for number in range(1, width + 1)]
        preview = [
            {columns[column]: row[column] if column < len(row) else "" for column in range(width)}
            for row in rows[:8]
        ]
        tables.append(
            {
                "name": f"Таблица {index}",
                "preview": preview,
                "preview_rows": len(rows),
                "preview_columns": width,
            }
        )
        text_parts.extend(" | ".join(value for value in row if value) for row in rows)

    text = _clean_text("\n".join(text_parts))
    warnings: list[str] = []
    if not text:
        warnings.append("В Word-документе не найден текст для распознавания.")
    return RecognitionResult(
        text=text,
        method="Word: текст и таблицы",
        metadata={"paragraphs": len(document.paragraphs), "tables": len(document.tables)},
        tables=tables,
        warnings=warnings,
    )


def _extract_pdf_text(data: bytes) -> tuple[str, int, int, list[str]]:
    from pypdf import PdfReader

    warnings: list[str] = []
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("PDF защищён паролем и не может быть прочитан.") from exc
    page_count = len(reader.pages)
    processed = min(page_count, MAX_TEXT_PDF_PAGES)
    parts: list[str] = []
    for page in reader.pages[:processed]:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    if page_count > processed:
        warnings.append(f"Текст извлечён из первых {processed} страниц из {page_count}.")
    return _clean_text("\n".join(parts)), page_count, processed, warnings


def _ocr_pdf_pages(data: bytes, model_root: Path, page_limit: int) -> tuple[str, float | None, int]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    processed = min(len(pdf), page_limit)
    texts: list[str] = []
    scores: list[float] = []
    try:
        for index in range(processed):
            page = pdf[index]
            bitmap = None
            image = None
            try:
                bitmap = page.render(scale=PDF_OCR_RENDER_SCALE)
                image = bitmap.to_pil()
                page_text, confidence = _ocr_pil_image(image, model_root)
                if page_text:
                    texts.append(f"Страница {index + 1}\n{page_text}")
                if confidence is not None:
                    scores.append(confidence)
            finally:
                if image is not None:
                    image.close()
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
                if hasattr(page, "close"):
                    page.close()
    finally:
        pdf.close()
    confidence = sum(scores) / len(scores) if scores else None
    return _clean_text("\n".join(texts)), confidence, processed


def recognize_pdf(data: bytes, model_root: Path) -> RecognitionResult:
    warnings: list[str] = []
    try:
        text, page_count, processed, text_warnings = _extract_pdf_text(data)
        warnings.extend(text_warnings)
    except Exception as exc:
        text = ""
        page_count = 0
        processed = 0
        warnings.append(f"Текстовый слой PDF не прочитан: {exc}")

    if len(text.replace("\n", " ").strip()) >= 80:
        return RecognitionResult(
            text=text,
            method="PDF: текстовый слой",
            page_count=page_count,
            pages_processed=processed,
            warnings=warnings,
        )

    warnings.append("Текстовый слой отсутствует или почти пуст — применено OCR.")
    try:
        ocr_text, confidence, ocr_processed = _ocr_pdf_pages(data, model_root, MAX_OCR_PDF_PAGES)
        if page_count == 0:
            import pypdfium2 as pdfium

            probe = pdfium.PdfDocument(data)
            try:
                page_count = len(probe)
            finally:
                probe.close()
        if page_count > ocr_processed:
            warnings.append(
                f"OCR выполнено для первых {ocr_processed} страниц из {page_count}; "
                "длинный документ требует дополнительной проверки."
            )
        if not ocr_text:
            warnings.append("OCR не обнаружило читаемый текст.")
        return RecognitionResult(
            text=ocr_text,
            method="PDF: локальное OCR",
            confidence=confidence,
            page_count=page_count,
            pages_processed=ocr_processed,
            warnings=warnings,
        )
    except Exception as exc:
        warnings.append(f"OCR PDF не выполнено: {exc}")
        return RecognitionResult(
            text=text,
            method="PDF: без распознанного текста",
            page_count=page_count,
            pages_processed=processed,
            warnings=warnings,
        )


def recognize_image(data: bytes, suffix: str, model_root: Path) -> RecognitionResult:
    from PIL import Image

    image = Image.open(BytesIO(data))
    metadata: dict[str, Any] = {
        "format": image.format,
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "frames": int(getattr(image, "n_frames", 1)),
    }
    warnings: list[str] = []
    default_category = "field_image"

    if suffix in {".tif", ".tiff"}:
        tags = getattr(image, "tag_v2", {})
        geotiff_tag_ids = {33550, 33922, 34264, 34735, 34736, 34737}
        metadata["has_geotiff_tags"] = any(tag in tags for tag in geotiff_tag_ids)
        numeric_modes = {"1", "I", "F", "I;16", "I;16B", "I;16L"}
        if image.mode in numeric_modes and len(image.getbands()) == 1:
            image.close()
            warnings.append(
                "Обнаружен одноканальный TIFF. Числовые значения нужно подтвердить перед включением в признаки."
            )
            return RecognitionResult(
                method="TIFF: числовой растр",
                metadata=metadata,
                warnings=warnings,
                default_category="raster_numeric",
            )
        default_category = "raster_map"

    try:
        text, confidence = _ocr_pil_image(image, model_root)
        method = "Изображение: локальное OCR"
        if not text:
            warnings.append("На изображении не обнаружен читаемый текст.")
    except Exception as exc:
        text = ""
        confidence = None
        method = "Изображение: метаданные без OCR"
        warnings.append(f"OCR изображения не выполнено: {exc}")
    finally:
        image.close()

    return RecognitionResult(
        text=text,
        method=method,
        confidence=confidence,
        metadata=metadata,
        warnings=warnings,
        default_category=default_category,
    )


def recognize_document(name: str, data: bytes, model_root: Path) -> RecognitionResult:
    suffix = Path(name).suffix.lower()
    if suffix == ".docx":
        return recognize_docx(data)
    if suffix == ".pdf":
        return recognize_pdf(data, model_root)
    if suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        return recognize_image(data, suffix, model_root)
    raise ValueError(f"Распознавание формата {suffix or 'без расширения'} не поддерживается.")
