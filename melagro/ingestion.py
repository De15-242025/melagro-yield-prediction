from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

from .recognition import recognize_document


CATEGORY_LABELS = {
    "soil": "Анализ почвы",
    "field_registry": "Паспорт и параметры полей",
    "weather": "Погодные данные",
    "applications": "Удобрения и средства защиты",
    "emergence": "Динамика всходов",
    "actual_yield": "Фактическая урожайность",
    "crop_quality": "Качество урожая и переработки",
    "agronomy_guidance": "Технологический документ",
    "raster_numeric": "Числовой TIFF-растр",
    "raster_map": "Карта или оформленный TIFF",
    "field_image": "Фотография или изображение",
    "reference_document": "Справочный документ",
    "table_other": "Таблица нераспознанного типа",
    "document_other": "Документ нераспознанного типа",
}


@dataclass(slots=True)
class FileInspection:
    name: str
    category: str
    summary: str
    sheets: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    extracted_text: str = ""
    extraction_method: str = ""
    confidence: float | None = None
    page_count: int | None = None
    pages_processed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    detected_fields: list[str] = field(default_factory=list)
    detected_years: list[int] = field(default_factory=list)
    detected_dates: list[str] = field(default_factory=list)
    model_features: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def safe_filename(name: str) -> str:
    base = Path(name).name.strip().replace(" ", "_")
    cleaned = re.sub(r"[^\w.()\-]+", "_", base, flags=re.UNICODE)
    return cleaned[:140] or "upload.bin"


def _classify(
    text: str,
    filename: str,
    default_category: str = "table_other",
) -> tuple[str, str, list[str]]:
    haystack = f"{filename} {text}".lower()
    warnings: list[str] = []
    if (
        "агрохимическ" in haystack
        or ("кислотность почвы" in haystack and "органическое вещество" in haystack)
    ):
        return "soil", "Анализ почвы", warnings
    if (
        "акт сбора урожая" in haystack
        or ("валовой сбор" in haystack and "урожайность" in haystack)
    ):
        warnings.append("Фактические значения нужно подтвердить перед использованием для обучения.")
        return "actual_yield", "Фактическая урожайность", warnings
    if "номер поля" in haystack and "дата посева" in haystack:
        return "field_registry", "Паспорт и параметры полей", warnings
    if "отчет о погоде" in haystack or "среднесуточная температура" in haystack:
        warnings.append("Перед использованием нужно сопоставить погодные станции с полями.")
        return "weather", "Погодные данные", warnings
    if "фгис" in haystack and ("пестицид" in haystack or "пат" in haystack):
        warnings.append("В агрегированной выписке могут отсутствовать даты отдельных внесений.")
        return "applications", "Удобрения и средства защиты", warnings
    if "динамика по всходам" in haystack and "урожайность" in haystack:
        warnings.append("Уточните статус урожайности: план, прогноз или подтверждённый факт.")
        return "emergence", "Динамика всходов", warnings
    if "gross solids" in haystack or "raw potato defects" in haystack:
        warnings.append("Это данные качества после уборки, а не целевая урожайность поля.")
        return "crop_quality", "Качество урожая и переработки", warnings
    agronomy_terms = (
        "технологический бюллетень",
        "влажность почвы",
        "глубина посадки",
        "главное направление поля",
        "высота закладки",
        "высота насыпи",
        "высота падения",
        "загрузка картофеля",
        "технологическое задание",
    )
    if any(term in haystack for term in agronomy_terms):
        return "agronomy_guidance", "Технологический документ", warnings
    return default_category, CATEGORY_LABELS[default_category], [
        "Нужна ручная проверка назначения документа."
    ]


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _detect_entities(text: str, filename: str) -> tuple[list[str], list[int], list[str]]:
    searchable = f"{filename}\n{text}"
    field_matches = re.findall(
        r"(?:поле|участок|уч\.|№)\s*[:№-]?\s*(\d{1,3}(?:/\d{1,2})?)",
        searchable,
        flags=re.IGNORECASE,
    )
    years = sorted({int(value) for value in re.findall(r"\b20[2-3]\d\b", searchable)})
    dates = _unique(
        re.findall(
            r"\b(?:0?[1-9]|[12]\d|3[01])[./-](?:0?[1-9]|1[0-2])[./-]20\d{2}\b",
            searchable,
        )
    )
    return _unique(field_matches), years, dates


def _build_inspection(
    *,
    name: str,
    text: str,
    method: str,
    default_category: str,
    sheets: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    confidence: float | None = None,
    page_count: int | None = None,
    pages_processed: int | None = None,
    metadata: dict[str, Any] | None = None,
    model_features: dict[str, float] | None = None,
) -> FileInspection:
    category, summary, classification_warnings = _classify(text, name, default_category)
    detected_fields, detected_years, detected_dates = _detect_entities(text, name)
    combined_warnings = list(warnings or []) + classification_warnings
    return FileInspection(
        name=name,
        category=category,
        summary=summary,
        sheets=list(sheets or []),
        warnings=_unique(combined_warnings),
        extracted_text=text[:30_000],
        extraction_method=method,
        confidence=round(confidence, 4) if confidence is not None else None,
        page_count=page_count,
        pages_processed=pages_processed,
        metadata=dict(metadata or {}),
        detected_fields=detected_fields,
        detected_years=detected_years,
        detected_dates=detected_dates,
        model_features=dict(model_features or {}),
    )


def _number(value: Any) -> float | None:
    """Convert a spreadsheet cell to a finite number without guessing units."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        match = re.search(r"[-+]?\d+(?:[\s\u00a0]\d{3})*(?:[.,]\d+)?", str(value))
        if not match:
            return None
        number = float(match.group(0).replace("\u00a0", "").replace(" ", "").replace(",", "."))
    return number if math.isfinite(number) else None


def _normal_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip().lower().replace("ё", "е"))


def _extract_soil_features(frames: list[pd.DataFrame]) -> dict[str, float]:
    aliases = {
        "soil_ph": ("кислотность", "ph"),
        "soil_humus_pct": ("гумус", "органическое вещество"),
        "soil_phosphorus_mg_kg": ("фосфор", "p2o5"),
        "soil_potassium_mg_kg": ("калий", "k2o"),
        "soil_calcium": ("кальций",),
        "soil_magnesium": ("магний",),
        "soil_sulfur": ("сера", "сера общая"),
    }
    result: dict[str, float] = {}
    for frame in frames:
        rows = frame.fillna("").astype(str).values.tolist()
        for row_index, row in enumerate(rows):
            for column_index, cell in enumerate(row):
                label = _normal_text(cell)
                for feature_name, terms in aliases.items():
                    if feature_name in result or not any(term in label for term in terms):
                        continue
                    candidates = row[column_index + 1 : column_index + 4]
                    for following in rows[row_index + 1 : row_index + 4]:
                        if column_index < len(following):
                            candidates.append(following[column_index])
                    value = next((_number(item) for item in candidates if _number(item) is not None), None)
                    if value is not None:
                        result[feature_name] = value
    return result


def _extract_weather_features(frames: list[pd.DataFrame]) -> dict[str, float]:
    result: dict[str, float] = {}
    for frame in frames:
        if frame.empty:
            continue
        header_rows = min(5, len(frame))
        column_labels: dict[Any, str] = {}
        for column in frame.columns:
            parts = [_normal_text(frame.at[index, column]) for index in frame.index[:header_rows]]
            column_labels[column] = " ".join(part for part in parts if part)
        body = frame.iloc[header_rows:].copy()
        for column, label in column_labels.items():
            values = pd.to_numeric(
                body[column].astype(str).str.replace(" ", "", regex=False).str.replace(",", ".", regex=False),
                errors="coerce",
            ).dropna()
            if values.empty:
                continue
            if "температур" in label and "почв" not in label:
                result.setdefault("weather_temperature_mean_c", float(values.mean()))
            elif "осад" in label:
                result.setdefault("weather_precipitation_mm", float(values.sum()))
            elif "влажност" in label and "почв" not in label:
                result.setdefault("weather_humidity_mean_pct", float(values.mean()))
        if result:
            break
    return result


def _extract_application_features(frames: list[pd.DataFrame]) -> dict[str, float]:
    doses_kg: list[float] = []
    doses_l: list[float] = []
    products: set[str] = set()
    dose_pattern = re.compile(r"(\d+(?:[.,]\d+)?)\s*(кг|л)\s*/\s*га", re.IGNORECASE)
    for frame in frames:
        for row in frame.fillna("").astype(str).values.tolist():
            row_text = " | ".join(row)
            matches = dose_pattern.findall(row_text)
            if matches:
                product = next((cell.strip() for cell in row if cell.strip() and not dose_pattern.search(cell)), "")
                if product:
                    products.add(product)
            for raw_value, unit in matches:
                value = float(raw_value.replace(",", "."))
                (doses_kg if unit.lower() == "кг" else doses_l).append(value)
    result: dict[str, float] = {}
    if products:
        result["applications_count"] = float(len(products))
    elif doses_kg or doses_l:
        result["applications_count"] = float(len(doses_kg) + len(doses_l))
    if doses_kg:
        result["fertilizer_dose_kg_ha"] = float(sum(doses_kg))
    if doses_l:
        result["liquid_products_dose_l_ha"] = float(sum(doses_l))
    return result


def _extract_model_features(frames: list[pd.DataFrame], category: str) -> dict[str, float]:
    if category == "soil":
        return _extract_soil_features(frames)
    if category == "weather":
        return _extract_weather_features(frames)
    if category == "applications":
        return _extract_application_features(frames)
    return {}


def _extract_text_features(text: str) -> dict[str, float]:
    """Suggest agronomic values from recognized text; the employee still confirms them."""
    normalized = re.sub(r"\s+", " ", text.lower().replace("ё", "е"))
    patterns = {
        "soil_moisture_pct": r"влажност(?:ь|и)?\s+почв[^\d]{0,40}(\d+(?:[.,]\d+)?)\s*%",
        "soil_temperature_c": r"температур(?:а|ы)?\s+почв[^\d-]{0,40}(-?\d+(?:[.,]\d+)?)\s*(?:°\s*)?[cс]",
        "irrigation_mm": r"(?:полив|орошени)[^\d]{0,50}(\d+(?:[.,]\d+)?)\s*мм",
        "emergence_actual_pct": r"(?:фактическ[^\d]{0,20})?всход[^\d]{0,40}(\d+(?:[.,]\d+)?)\s*%",
    }
    result: dict[str, float] = {}
    for feature_name, pattern in patterns.items():
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            result[feature_name] = float(match.group(1).replace(",", "."))
    depth = re.search(
        r"глубин(?:а|ы)?\s+посадк[^\d]{0,40}(\d+(?:[.,]\d+)?)\s*(мм|см)",
        normalized,
        flags=re.IGNORECASE,
    )
    if depth:
        value = float(depth.group(1).replace(",", "."))
        result["planting_depth_cm"] = value / 10 if depth.group(2) == "мм" else value
    return result


def inspect_file(name: str, data: bytes, ocr_model_dir: Path | None = None) -> FileInspection:
    suffix = Path(name).suffix.lower()
    if suffix == ".xlsx":
        excel = pd.ExcelFile(BytesIO(data), engine="openpyxl")
        sheets: list[dict[str, Any]] = []
        searchable: list[str] = []
        frames: list[pd.DataFrame] = []
        for sheet_name in excel.sheet_names:
            frame = pd.read_excel(excel, sheet_name=sheet_name, header=None, nrows=500)
            frame = frame.dropna(how="all").dropna(axis=1, how="all")
            frames.append(frame)
            preview = frame.head(15)
            searchable.append(" ".join(frame.head(30).fillna("").astype(str).values.ravel()))
            sheets.append(
                {
                    "name": sheet_name,
                    "preview": preview.head(8).fillna("").astype(str).to_dict(orient="records"),
                    "preview_rows": int(len(preview)),
                    "preview_columns": int(len(preview.columns)),
                }
            )
        text = " ".join(searchable)
        inspection = _build_inspection(
            name=name,
            text=text,
            method="Excel: первые строки и листы",
            default_category="table_other",
            sheets=sheets,
        )
        inspection.model_features = _extract_model_features(frames, inspection.category)
        return inspection

    if suffix == ".csv":
        frame = pd.read_csv(BytesIO(data), sep=None, engine="python", nrows=500)
        text = " ".join(frame.fillna("").astype(str).values.ravel()) + " " + " ".join(map(str, frame.columns))
        inspection = _build_inspection(
            name=name,
            text=text,
            method="CSV: заголовки и первые строки",
            default_category="table_other",
            sheets=[
                {
                    "name": "CSV",
                    "preview": frame.head(8).fillna("").astype(str).to_dict(orient="records"),
                    "preview_rows": int(len(frame)),
                    "preview_columns": int(len(frame.columns)),
                }
            ],
        )
        inspection.model_features = _extract_model_features([frame], inspection.category)
        return inspection

    if suffix in {".pdf", ".docx", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        model_dir = ocr_model_dir or Path("storage") / "ocr_models"
        recognition = recognize_document(name, data, model_dir)
        inspection = _build_inspection(
            name=name,
            text=recognition.text,
            method=recognition.method,
            default_category=recognition.default_category,
            sheets=recognition.tables,
            warnings=recognition.warnings,
            confidence=recognition.confidence,
            page_count=recognition.page_count,
            pages_processed=recognition.pages_processed,
            metadata=recognition.metadata,
        )
        inspection.model_features = _extract_text_features(recognition.text)
        return inspection

    raise ValueError(f"Формат {suffix or 'без расширения'} пока не поддерживается.")


def _inspection_without_ocr(name: str, data: bytes, warning: str, timeout_seconds: int) -> FileInspection:
    suffix = Path(name).suffix.lower()
    if suffix in {".tif", ".tiff"}:
        default_category = "raster_map"
    elif suffix in {".jpg", ".jpeg", ".png"}:
        default_category = "field_image"
    else:
        default_category = "document_other"
    category, summary, classification_warnings = _classify("", name, default_category)
    detected_fields, detected_years, detected_dates = _detect_entities("", name)
    return FileInspection(
        name=name,
        category=category,
        summary=summary,
        warnings=_unique([warning, *classification_warnings]),
        extraction_method="Проверка без завершённого OCR",
        metadata={"byte_size": len(data), "ocr_timeout_seconds": timeout_seconds},
        detected_fields=detected_fields,
        detected_years=detected_years,
        detected_dates=detected_dates,
    )


def inspect_file_with_timeout(
    name: str,
    data: bytes,
    ocr_model_dir: Path | None = None,
    timeout_seconds: int = 60,
) -> FileInspection:
    """Inspect OCR-heavy formats in a child process that can be stopped safely."""
    suffix = Path(name).suffix.lower()
    ocr_suffixes = {".pdf", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    if suffix not in ocr_suffixes:
        return inspect_file(name, data, ocr_model_dir)

    timeout_seconds = max(10, int(timeout_seconds))
    model_dir = (ocr_model_dir or Path("storage") / "ocr_models").resolve()
    project_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="melagro_ocr_") as temporary:
        input_path = Path(temporary) / "input.bin"
        output_path = Path(temporary) / "result.json"
        input_path.write_bytes(data)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            value
            for value in (str(project_root), environment.get("PYTHONPATH", ""))
            if value
        )
        command = [
            sys.executable,
            "-m",
            "melagro.inspection_worker",
            str(input_path),
            str(output_path),
            name,
            str(model_dir),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=project_root,
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            return _inspection_without_ocr(
                name,
                data,
                (
                    f"Распознавание остановлено через {timeout_seconds} секунд. "
                    "Исходный файл можно сохранить, а для полного текста загрузите отдельный PDF из 1–2 страниц."
                ),
                timeout_seconds,
            )

        if completed.returncode != 0 or not output_path.exists():
            details = (completed.stderr or completed.stdout or "неизвестная ошибка").strip().splitlines()
            short_details = details[-1] if details else "неизвестная ошибка"
            return _inspection_without_ocr(
                name,
                data,
                f"Распознавание не завершено: {short_details[:240]}",
                timeout_seconds,
            )
        try:
            result = json.loads(output_path.read_text(encoding="utf-8"))
            return FileInspection(**result)
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            return _inspection_without_ocr(
                name,
                data,
                f"Результат распознавания не прочитан: {exc}",
                timeout_seconds,
            )


def store_attachment(name: str, data: bytes, storage_root: Path) -> Path:
    storage_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = storage_root / f"{stamp}_{uuid.uuid4().hex[:8]}_{safe_filename(name)}"
    target.write_bytes(data)
    return target
