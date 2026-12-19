from io import BytesIO
import subprocess

from docx import Document
import pandas as pd
from PIL import Image

from melagro.feature_catalog import FEATURE_LABELS
from melagro.ingestion import inspect_file, inspect_file_with_timeout, safe_filename


def test_safe_filename_removes_paths_and_symbols():
    result = safe_filename("../анализ почвы 10?.xlsx")
    assert "/" not in result
    assert "?" not in result
    assert result.endswith(".xlsx")


def test_soil_features_are_extracted_for_confirmation():
    stream = BytesIO()
    frame = pd.DataFrame(
        [
            ["Агрохимический анализ", ""],
            ["Кислотность почвы pH", 5.6],
            ["Гумус, %", 2.1],
            ["Фосфор, мг/кг", 185],
            ["Калий, мг/кг", 220],
        ]
    )
    with pd.ExcelWriter(stream, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, header=False)

    inspection = inspect_file("почва.xlsx", stream.getvalue())

    assert inspection.category == "soil"
    assert inspection.model_features["soil_ph"] == 5.6
    assert inspection.model_features["soil_humus_pct"] == 2.1
    assert "soil_ph" in FEATURE_LABELS


def test_docx_text_and_tables_are_recognized(tmp_path):
    document = Document()
    document.add_heading("АКТ СБОРА УРОЖАЯ КАРТОФЕЛЯ", level=1)
    document.add_paragraph("Сезон 2025 года")
    table = document.add_table(rows=2, cols=3)
    table.rows[0].cells[0].text = "Поле"
    table.rows[0].cells[1].text = "Валовой сбор"
    table.rows[0].cells[2].text = "Урожайность"
    table.rows[1].cells[0].text = "10"
    table.rows[1].cells[1].text = "1450 т"
    table.rows[1].cells[2].text = "27,8 т/га"
    payload = BytesIO()
    document.save(payload)

    inspection = inspect_file("акт урожая 2025.docx", payload.getvalue(), tmp_path)

    assert inspection.category == "actual_yield"
    assert inspection.extraction_method == "Word: текст и таблицы"
    assert "Валовой сбор" in inspection.extracted_text
    assert inspection.detected_years == [2025]
    assert inspection.sheets[0]["preview_rows"] == 2


def test_docx_agronomic_value_is_suggested_for_confirmation(tmp_path):
    document = Document()
    document.add_heading("Технологический бюллетень", level=1)
    document.add_paragraph("Глубина посадки картофеля 7,5 см")
    payload = BytesIO()
    document.save(payload)

    inspection = inspect_file("глубина посадки.docx", payload.getvalue(), tmp_path)

    assert inspection.category == "agronomy_guidance"
    assert inspection.model_features["planting_depth_cm"] == 7.5


def test_image_ocr_text_is_classified(monkeypatch, tmp_path):
    image = Image.new("RGB", (320, 160), "white")
    payload = BytesIO()
    image.save(payload, format="PNG")
    monkeypatch.setattr(
        "melagro.recognition._ocr_pil_image",
        lambda _image, _root: ("ТЕХНОЛОГИЧЕСКИЙ БЮЛЛЕТЕНЬ\nВлажность почвы перед посадкой", 0.94),
    )

    inspection = inspect_file("бюллетень.png", payload.getvalue(), tmp_path)

    assert inspection.category == "agronomy_guidance"
    assert inspection.confidence == 0.94
    assert "Влажность почвы" in inspection.extracted_text


def test_single_band_tiff_is_marked_as_numeric_raster(tmp_path):
    image = Image.new("I;16", (32, 32), 1200)
    payload = BytesIO()
    image.save(payload, format="TIFF")

    inspection = inspect_file("relief.tiff", payload.getvalue(), tmp_path)

    assert inspection.category == "raster_numeric"
    assert inspection.extraction_method == "TIFF: числовой растр"


def test_slow_pdf_ocr_is_stopped_with_clear_warning(monkeypatch, tmp_path):
    def timeout(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="ocr", timeout=12)

    monkeypatch.setattr("melagro.ingestion.subprocess.run", timeout)

    inspection = inspect_file_with_timeout(
        "технологический бюллетень.pdf",
        b"not-a-real-pdf",
        tmp_path,
        timeout_seconds=12,
    )

    assert inspection.category == "agronomy_guidance"
    assert inspection.extraction_method == "Проверка без завершённого OCR"
    assert any("остановлено через 12 секунд" in warning for warning in inspection.warnings)
