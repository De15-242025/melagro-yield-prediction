from __future__ import annotations

import hmac
import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from melagro.feature_catalog import FEATURE_LABELS, LABEL_TO_FEATURE, feature_label
from melagro.forecasting import build_preliminary_forecast
from melagro.ingestion import CATEGORY_LABELS, inspect_file_with_timeout, store_attachment
from melagro.models import ForecastResult, NdviObservation
from melagro.ndvi import NdviError, analyze_ndvi_upload
from melagro.storage import Repository
from melagro.training import (
    build_feature_row,
    build_training_records,
    dataset_overview,
    predict_saved_model,
    train_candidate,
    training_readiness,
)
from melagro.yield_import import parse_actual_yields, template_csv


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RUNTIME_DIR = Path(os.getenv("APP_DATA_DIR", BASE_DIR / "storage"))
OCR_MODEL_DIR = BASE_DIR / "ocr_models"

st.set_page_config(
    page_title="МЕЛАГРО — Урожайность",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.7rem; padding-bottom: 3rem;}
      [data-testid="stMetricValue"] {color: #205b3a;}
      .melagro-note {background:#f1f7f2;border-left:4px solid #397c50;padding:12px 16px;border-radius:6px;}
      .melagro-warning {background:#fff7e5;border-left:4px solid #d39a20;padding:12px 16px;border-radius:6px;}
      .melagro-result {background:#edf6ee;border:1px solid #bad8bf;padding:18px;border-radius:10px;}
      [data-testid="stSkillsNudgeAnchor"],
      [data-testid="stAppDeployButton"],
      [data-testid="stMainMenu"] {display:none !important;}
      [data-testid="stFileUploaderDropzone"] button p {font-size:0 !important;}
      [data-testid="stFileUploaderDropzone"] button p::after {
        content:"Выбрать файл";
        font-size:0.875rem;
      }
      footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def repository() -> Repository:
    return Repository(RUNTIME_DIR / "melagro.db", DATA_DIR)


def require_password() -> None:
    expected = os.getenv("APP_PASSWORD", "").strip()
    if not expected or st.session_state.get("authenticated"):
        return
    st.title("МЕЛАГРО — вход")
    with st.form("login"):
        supplied = st.text_input("Пароль", type="password")
        submitted = st.form_submit_button("Войти", type="primary")
    if submitted:
        if hmac.compare_digest(supplied, expected):
            st.session_state["authenticated"] = True
            st.rerun()
        st.error("Неверный пароль.")
    st.stop()


def field_options(repo: Repository) -> tuple[list[dict], dict[str, dict]]:
    fields = repo.fields()
    by_label = {f"{item['display_name']} — {item['variety']}": item for item in fields}
    return fields, by_label


def human_file_size(byte_size: int) -> str:
    value = float(byte_size)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if value < 1024 or unit == "ГБ":
            return f"{value:.0f} {unit}" if unit == "Б" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{byte_size} Б"


def show_field_card(field: dict, soil: dict | None) -> None:
    cols = st.columns(4)
    cols[0].metric("Посевная площадь", f"{field['planted_area_ha']:.1f} га")
    cols[1].metric("Контур NDVI", f"{field['ndvi_area_ha']:.2f} га")
    cols[2].metric("Сорт", field["variety"])
    cols[3].metric("Дата посадки", date.fromisoformat(field["planting_date"]).strftime("%d.%m.%Y"))
    with st.expander("Паспорт поля"):
        st.write(
            {
                "Населённый пункт": field["settlement"],
                "Культура": field["crop"],
                "Происхождение семян": field["seed_origin"],
                "Норма посадки, кг/га": field["seeding_rate_kg_ha"],
                "Полив": field["irrigation_summary"],
                "Предшественник 2025": field["previous_2025"],
                "Анализ почвы": "есть" if soil else "нет или не подтверждён",
            }
        )


def dashboard_page(repo: Repository) -> None:
    st.title("Сводка по полям")
    st.caption("Сезон 2026 · Картофель · поля 10, 21/2, 27/1 и 211/1")
    fields = repo.fields()
    observations = repo.ndvi()
    actuals = repo.actual_yields()

    columns = st.columns(3)
    columns[0].metric("Полей", len(fields))
    columns[1].metric("Наблюдений NDVI", len(observations))
    columns[2].metric("Подтверждённых урожаев", len(actuals))

    latest: list[dict] = []
    display_names = {item["field_id"]: item["display_name"] for item in fields}
    for field in fields:
        rows = [row for row in observations if row["field_id"] == field["field_id"]]
        if rows:
            row = rows[-1]
            latest.append(
                {
                    "Поле": display_names[row["field_id"]],
                    "Последний NDVI": row["mean_ndvi"],
                    "Дата": row["observed_on"],
                    "Наблюдений": len(rows),
                    "Площадь контура, га": row["field_area_ha"],
                }
            )
    st.subheader("Последнее состояние полей")
    st.dataframe(pd.DataFrame(latest), use_container_width=True, hide_index=True)

    map_frame = pd.DataFrame(
        [
            {
                "lat": item["latitude"],
                "lon": item["longitude"],
                "field": item["display_name"],
                "settlement": item["settlement"],
            }
            for item in fields
        ]
    )
    st.subheader("Схема расположения полей")
    st.caption("На схеме показаны только рабочие поля. Фоновые географические подписи скрыты.")
    field_layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_frame,
        get_position="[lon, lat]",
        get_fill_color=[57, 124, 80, 220],
        get_line_color=[255, 255, 255, 230],
        get_radius=420,
        radius_min_pixels=8,
        radius_max_pixels=16,
        line_width_min_pixels=2,
        stroked=True,
        filled=True,
        pickable=True,
        auto_highlight=True,
    )
    label_layer = pdk.Layer(
        "TextLayer",
        data=map_frame,
        get_position="[lon, lat]",
        get_text="field",
        get_size=17,
        get_color=[32, 91, 58, 255],
        get_pixel_offset=[0, -24],
        get_text_anchor="middle",
        get_alignment_baseline="bottom",
        pickable=False,
    )
    map_view = pdk.ViewState(
        latitude=float(map_frame["lat"].mean()),
        longitude=float(map_frame["lon"].mean()),
        zoom=8,
        pitch=0,
        bearing=0,
    )
    field_map = pdk.Deck(
        layers=[field_layer, label_layer],
        initial_view_state=map_view,
        map_style="light_no_labels",
        map_provider="carto",
        tooltip={
            "html": "<b>{field}</b><br>{settlement}",
            "style": {"color": "white"},
        },
    )
    st.pydeck_chart(field_map, use_container_width=True)


def _show_ndvi_analysis(observation: NdviObservation) -> None:
    cols = st.columns(4)
    cols[0].metric("Средний NDVI", f"{observation.mean_ndvi:.4f}")
    cols[1].metric("Площадь", f"{observation.field_area_ha:.2f} га")
    cols[2].metric("Слабые зоны 1–2", f"{observation.low_zone_share * 100:.1f}%")
    cols[3].metric("Объектов", observation.record_count)
    zone_frame = pd.DataFrame(observation.zones).rename(
        columns={
            "zone": "Зона",
            "cumulative_area_ha": "Накопленная площадь, га",
            "effective_area_ha": "Фактическая площадь, га",
            "ndvi": "NDVI",
            "feature_count": "Полигонов",
        }
    )
    st.dataframe(zone_frame, use_container_width=True, hide_index=True)
    for warning in observation.warnings:
        st.warning(warning)


def forecast_page(repo: Repository) -> None:
    st.title("Новый прогноз")
    _fields, by_label = field_options(repo)
    selected_label = st.selectbox("Поле", list(by_label))
    field = by_label[selected_label]
    soil = repo.soil(field["field_id"])
    show_field_card(field, soil)

    mode = st.radio(
        "Источник NDVI",
        ("Последнее сохранённое наблюдение", "Загрузить новый Shapefile / ZIP"),
        horizontal=True,
    )
    selected_ndvi: dict | NdviObservation | None = None
    observed_on: date | None = None

    if mode.startswith("Последнее"):
        observations = repo.ndvi(field["field_id"])
        if observations:
            selected_ndvi = observations[-1]
            observed_on = date.fromisoformat(selected_ndvi["observed_on"])
            st.info(
                "Для расчёта автоматически используется последнее наблюдение: "
                f"{observed_on.strftime('%d.%m.%Y')} · NDVI {float(selected_ndvi['mean_ndvi']):.4f}."
            )

            history = pd.DataFrame(reversed(observations))
            history["Дата"] = pd.to_datetime(history["observed_on"]).dt.strftime("%d.%m.%Y")
            history["Средний NDVI"] = history["mean_ndvi"].astype(float).round(4)
            history["Площадь контура, га"] = history["field_area_ha"].astype(float).round(2)
            st.markdown("**История наблюдений NDVI**")
            st.dataframe(
                history[["Дата", "Средний NDVI", "Площадь контура, га"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Для поля пока нет наблюдений NDVI.")
    else:
        upload_date = st.date_input("Дата снимка", value=date.today(), max_value=date.today())
        uploads = st.file_uploader(
            "ZIP или четыре файла `.shp`, `.shx`, `.dbf`, `.prj`",
            type=["zip", "shp", "shx", "dbf", "prj"],
            accept_multiple_files=True,
            help="Загружайте один комплект и одну дату за раз.",
        )
        if st.button("Проверить и рассчитать NDVI", type="primary"):
            try:
                analysis = analyze_ndvi_upload(
                    uploads,
                    field_id=field["field_id"],
                    observed_on=upload_date,
                    expected_area_ha=field["ndvi_area_ha"],
                )
                st.session_state["ndvi_analysis"] = analysis
            except NdviError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.exception(exc)

        analysis = st.session_state.get("ndvi_analysis")
        if isinstance(analysis, NdviObservation) and analysis.field_id == field["field_id"]:
            _show_ndvi_analysis(analysis)
            selected_ndvi = analysis
            observed_on = analysis.observed_on
            if st.button("Сохранить наблюдение в историю"):
                repo.save_ndvi(analysis)
                st.success("Наблюдение сохранено.")

    st.divider()
    st.subheader("Сценарная оценка")
    default_baseline = float(field["reference_yield_t_ha"] or 0.0)
    baseline = st.number_input(
        "Базовая ожидаемая урожайность, т/га",
        min_value=0.0,
        max_value=80.0,
        value=default_baseline,
        step=0.5,
        help="Это плановое или экспертное значение, от которого считается прозрачная поправка по NDVI.",
    )
    if field["reference_yield_status"]:
        st.warning(field["reference_yield_status"])
    acknowledged = st.checkbox(
        "Понимаю, что это предварительный сценарий без статистической валидации",
        value=False,
    )

    if st.button("Рассчитать", type="primary", disabled=not acknowledged):
        if selected_ndvi is None or observed_on is None:
            st.error("Сначала выберите или загрузите наблюдение NDVI.")
        elif baseline < 5:
            st.error("Введите базовую ожидаемую урожайность не менее 5 т/га.")
        else:
            ndvi_value = (
                selected_ndvi.mean_ndvi
                if isinstance(selected_ndvi, NdviObservation)
                else float(selected_ndvi["mean_ndvi"])
            )
            result = build_preliminary_forecast(
                baseline_yield_t_ha=baseline,
                observed_ndvi=ndvi_value,
                planting_date=date.fromisoformat(field["planting_date"]),
                observed_on=observed_on,
                observation_count=len(repo.ndvi(field["field_id"])),
                has_soil=soil is not None,
                has_weather=False,
            )
            repo.save_forecast(field["field_id"], observed_on, result)
            st.session_state["forecast_result"] = (field["field_id"], observed_on, result)
            active_model = repo.active_model()
            if active_model:
                try:
                    feature_row = build_feature_row(repo, field["field_id"], observed_on.year)
                    trained_estimate = predict_saved_model(active_model["artifact_path"], feature_row)
                    st.session_state["trained_forecast_result"] = (
                        field["field_id"],
                        observed_on,
                        trained_estimate,
                        active_model,
                    )
                except Exception as exc:
                    st.warning(f"Сценарная оценка рассчитана, но рабочая модель не смогла выполнить расчёт: {exc}")

    stored = st.session_state.get("forecast_result")
    if stored and stored[0] == field["field_id"]:
        result: ForecastResult = stored[2]
        st.markdown(
            f'<div class="melagro-result"><h2>{result.estimate_t_ha:.1f} т/га</h2>'
            f"<p>Широкий сценарный диапазон: <b>{result.lower_t_ha:.1f}–{result.upper_t_ha:.1f} т/га</b></p>"
            f"<p>Полнота данных: {result.data_quality_label} ({result.data_quality_score}/100)</p></div>",
            unsafe_allow_html=True,
        )
        st.caption("Это не доверительный интервал обученной модели.")
        for factor in result.factors:
            st.write(f"• {factor}")

    trained = st.session_state.get("trained_forecast_result")
    current_active_model = repo.active_model()
    if (
        trained
        and trained[0] == field["field_id"]
        and current_active_model
        and trained[3]["id"] == current_active_model["id"]
    ):
        estimate = float(trained[2])
        model = trained[3]
        error = float(model["metrics"].get("best_mae_t_ha", 0))
        st.subheader("Прогноз рабочей модели")
        st.markdown(
            f'<div class="melagro-result"><h2>{estimate:.1f} т/га</h2>'
            f"<p>Ориентир по средней ошибке проверки: <b>±{error:.1f} т/га</b></p>"
            f"<p>Версия: {model['version_name']} · {model['algorithm']}</p></div>",
            unsafe_allow_html=True,
        )


def ndvi_page(repo: Repository) -> None:
    st.title("Динамика NDVI")
    fields, by_label = field_options(repo)
    selected = st.multiselect("Поля", list(by_label), default=list(by_label))
    ids = {by_label[label]["field_id"] for label in selected}
    rows = [row for row in repo.ndvi() if row["field_id"] in ids]
    if not rows:
        st.info("Нет данных для выбранных полей.")
        return
    frame = pd.DataFrame(rows)
    names = {item["field_id"]: item["display_name"] for item in fields}
    frame["Поле"] = frame["field_id"].map(names)
    frame["Дата"] = pd.to_datetime(frame["observed_on"])
    chart = frame.pivot_table(index="Дата", columns="Поле", values="mean_ndvi", aggfunc="last")
    st.line_chart(chart, use_container_width=True)
    table = frame[["Поле", "observed_on", "mean_ndvi", "field_area_ha", "source"]].rename(
        columns={
            "observed_on": "Дата",
            "mean_ndvi": "Средний NDVI",
            "field_area_ha": "Площадь, га",
            "source": "Источник",
        }
    )
    table["Источник"] = table["Источник"].replace(
        {
            "initial_audit": "Исходные данные",
            "upload": "Загружено сотрудником",
        }
    )
    st.dataframe(table.sort_values(["Поле", "Дата"]), use_container_width=True, hide_index=True)


def uploads_page(repo: Repository) -> None:
    st.title("Загрузка документов")
    st.write(
        "Excel, Word и текстовые PDF читаются напрямую. Для сканов, изображений и оформленных TIFF "
        "используется локальное распознавание русского текста."
    )
    fields, by_label = field_options(repo)
    scope = st.selectbox("Привязка", ["Без поля"] + list(by_label))
    field_id = None if scope == "Без поля" else by_label[scope]["field_id"]
    season = st.number_input("Сезон", min_value=2020, max_value=2035, value=date.today().year, step=1)
    uploaded = st.file_uploader(
        "Файл",
        type=["xlsx", "csv", "pdf", "docx", "jpg", "jpeg", "png", "tif", "tiff"],
        accept_multiple_files=False,
    )

    if st.button("Проверить файл", type="primary"):
        if uploaded is None:
            st.error("Выберите файл.")
        else:
            try:
                data = bytes(uploaded.getvalue())
                with st.spinner("Документ распознаётся. Сканированный PDF обрабатывается не дольше одной минуты..."):
                    inspection = inspect_file_with_timeout(
                        uploaded.name,
                        data,
                        OCR_MODEL_DIR if OCR_MODEL_DIR.exists() else RUNTIME_DIR / "ocr_models",
                        timeout_seconds=60,
                    )
                st.session_state["file_inspection"] = (inspection, data)
            except Exception as exc:
                st.error(f"Не удалось прочитать файл: {exc}")

    stored = st.session_state.get("file_inspection")
    if stored:
        inspection, data = stored
        st.success(f"Распознано: {inspection.summary}")
        details = st.columns(3)
        details[0].metric("Способ обработки", inspection.extraction_method or "Проверка структуры")
        details[1].metric("Извлечено текста", f"{len(inspection.extracted_text):,} символов".replace(",", " "))
        details[2].metric(
            "Уверенность OCR",
            f"{inspection.confidence * 100:.0f}%" if inspection.confidence is not None else "не применяется",
        )

        detected_parts: list[str] = []
        if inspection.detected_fields:
            detected_parts.append(f"поля: {', '.join(inspection.detected_fields)}")
        if inspection.detected_years:
            detected_parts.append(f"годы: {', '.join(map(str, inspection.detected_years))}")
        if inspection.detected_dates:
            detected_parts.append(f"даты: {', '.join(inspection.detected_dates[:8])}")
        if detected_parts:
            st.info("Автоматически обнаружено: " + "; ".join(detected_parts) + ". Проверьте эти значения.")

        for warning in inspection.warnings:
            st.warning(warning)

        if inspection.extracted_text:
            st.text_area(
                "Распознанный текст",
                value=inspection.extracted_text,
                height=260,
                disabled=True,
                help="Текст сохраняется вместе с результатом проверки, но не используется без подтверждения.",
            )
        for sheet in inspection.sheets:
            with st.expander(f"Лист: {sheet['name']}"):
                st.dataframe(pd.DataFrame(sheet["preview"]), use_container_width=True, hide_index=True)

        if inspection.metadata:
            with st.expander("Технические свойства файла"):
                st.json(inspection.metadata)

        category_keys = list(CATEGORY_LABELS)
        selected_category = st.selectbox(
            "Подтверждённая категория",
            category_keys,
            index=category_keys.index(inspection.category),
            format_func=lambda value: CATEGORY_LABELS[value],
            help="Если автоматическое распознавание ошиблось, выберите правильную категорию вручную.",
        )

        st.subheader("Показатели для модели")
        st.caption(
            "Проверьте распознанные значения. Можно исправить их или добавить показатель вручную. "
            "В модель попадут только строки из этой таблицы после регистрации загрузки."
        )
        initial_features = pd.DataFrame(
            [
                {"Показатель": feature_label(name), "Значение": value}
                for name, value in inspection.model_features.items()
            ],
            columns=["Показатель", "Значение"],
        )
        edited_features = st.data_editor(
            initial_features,
            num_rows="dynamic",
            hide_index=True,
            use_container_width=True,
            column_config={
                "Показатель": st.column_config.SelectboxColumn(
                    "Показатель",
                    options=list(FEATURE_LABELS.values()),
                    required=True,
                ),
                "Значение": st.column_config.NumberColumn("Значение", format="%.3f", required=True),
            },
            key=f"features_{inspection.name}_{len(data)}",
        )
        if field_id is None and not edited_features.empty:
            st.warning("Чтобы сохранить показатели для обучения, выберите конкретное поле в блоке «Привязка».")

        keep_raw = st.checkbox("Сохранить исходный файл на сервере", value=True)
        confirmed = st.checkbox(
            "Проверены категория, выбранное поле, сезон и распознанный текст",
            value=False,
            key=f"confirm_{inspection.name}_{len(data)}",
        )
        if st.button("Зарегистрировать загрузку", disabled=not confirmed):
            path = None
            if keep_raw:
                path = store_attachment(inspection.name, data, RUNTIME_DIR / "attachments")
            summary = inspection.as_dict()
            summary["confirmed_category"] = selected_category
            summary["confirmed_field_id"] = field_id
            summary["confirmed_season"] = int(season)
            upload_id = repo.log_upload(
                field_id=field_id,
                season=int(season),
                original_name=inspection.name,
                category=selected_category,
                byte_size=len(data),
                stored_path=str(path) if path else None,
                summary=summary,
            )
            confirmed_features: dict[str, float] = {}
            for _, row in edited_features.dropna(how="any").iterrows():
                label = str(row["Показатель"])
                if label in LABEL_TO_FEATURE:
                    confirmed_features[LABEL_TO_FEATURE[label]] = float(row["Значение"])
            if confirmed_features and field_id is not None:
                repo.save_model_features(
                    field_id=field_id,
                    season=int(season),
                    features=confirmed_features,
                    source_category=selected_category,
                    source_upload_id=upload_id,
                )
            st.success(
                f"Загрузка зарегистрирована. Сохранено показателей для модели: {len(confirmed_features) if field_id else 0}."
            )

    history = repo.uploads()
    if history:
        st.subheader("Последние загрузки")
        frame = pd.DataFrame(history)
        field_names = {item["field_id"]: item["display_name"] for item in fields}
        frame["Дата загрузки"] = (
            pd.to_datetime(frame["created_at"], utc=True)
            .dt.tz_convert("Europe/Moscow")
            .dt.strftime("%d.%m.%Y %H:%M")
        )
        frame["Поле"] = frame["field_id"].map(field_names).fillna("Без поля")
        frame["Сезон"] = frame["season"]
        frame["Файл"] = frame["original_name"]
        frame["Категория"] = frame["category"].map(CATEGORY_LABELS).fillna(frame["category"])
        frame["Размер"] = frame["byte_size"].map(human_file_size)
        st.dataframe(
            frame[["Дата загрузки", "Поле", "Сезон", "Файл", "Категория", "Размер"]],
            use_container_width=True,
            hide_index=True,
        )


def model_data_page(repo: Repository) -> None:
    st.title("Данные для модели")
    st.write(
        "Здесь документы, NDVI и фактическая урожайность собираются в строки «поле × сезон». "
        "Одна такая строка становится примером для обучения только после внесения фактической урожайности."
    )
    overview = dataset_overview(repo)
    records = build_training_records(repo)
    readiness = training_readiness(records)
    columns = st.columns(4)
    columns[0].metric("Строк поле × сезон", len(overview))
    columns[1].metric("С фактическим урожаем", readiness["sample_count"])
    columns[2].metric("Полей в обучении", readiness["field_count"])
    columns[3].metric("Сезонов в обучении", readiness["season_count"])
    st.info(readiness["message"])

    if overview:
        frame = pd.DataFrame(overview).rename(
            columns={
                "field_name": "Поле",
                "season": "Сезон",
                "ndvi_count": "Наблюдений NDVI",
                "upload_count": "Документов",
                "feature_count": "Подтверждённых показателей",
                "actual_yield_t_ha": "Факт, т/га",
                "ready_for_training": "В обучающей выборке",
            }
        )
        frame["В обучающей выборке"] = frame["В обучающей выборке"].map({True: "Да", False: "Нет"})
        st.dataframe(
            frame[
                [
                    "Поле",
                    "Сезон",
                    "Наблюдений NDVI",
                    "Документов",
                    "Подтверждённых показателей",
                    "Факт, т/га",
                    "В обучающей выборке",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Пока нет строк для модели. Начните с загрузки документов или NDVI.")

    features = repo.model_features()
    if features:
        with st.expander("Все подтверждённые числовые показатели"):
            table = pd.DataFrame(features)
            names = {item["field_id"]: item["display_name"] for item in repo.fields()}
            table["Поле"] = table["field_id"].map(names)
            table["Сезон"] = table["season"]
            table["Показатель"] = table["feature_name"].map(feature_label)
            table["Значение"] = table["feature_value"]
            table["Источник"] = table["source_category"].map(CATEGORY_LABELS)
            st.dataframe(
                table[["Поле", "Сезон", "Показатель", "Значение", "Источник"]],
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("Замечания к исходным файлам"):
        issues = pd.read_csv(DATA_DIR / "issues.csv")
        st.dataframe(issues, use_container_width=True, hide_index=True)


def actual_yield_page(repo: Repository) -> None:
    st.title("Фактическая урожайность")
    st.write("Вносите только подтверждённые результаты после уборки — это правильные ответы для обучения модели.")
    fields, by_label = field_options(repo)
    manual_tab, bulk_tab = st.tabs(["Внести один результат", "Загрузить таблицу"])

    with manual_tab:
        selected = st.selectbox("Поле", list(by_label))
        field = by_label[selected]
        with st.form("actual_yield"):
            season = st.number_input("Сезон", min_value=2020, max_value=2035, value=date.today().year, step=1)
            variety = st.text_input("Сорт", value=field["variety"])
            area = st.number_input("Фактически убрано, га", min_value=0.1, value=float(field["planted_area_ha"]), step=0.1)
            gross = st.number_input("Валовой сбор, тонн", min_value=0.0, value=0.0, step=1.0)
            entered_yield = st.number_input("Урожайность, т/га (0 = рассчитать)", min_value=0.0, value=0.0, step=0.1)
            start = st.date_input("Начало уборки", value=date.today())
            end = st.date_input("Окончание уборки", value=date.today())
            note = st.text_area("Примечание")
            submitted = st.form_submit_button("Сохранить подтверждённый результат", type="primary")
        if submitted:
            if gross <= 0 and entered_yield <= 0:
                st.error("Введите валовой сбор или урожайность.")
            elif end < start:
                st.error("Окончание уборки не может быть раньше начала.")
            else:
                yield_value = entered_yield if entered_yield > 0 else gross / area
                gross_value = gross if gross > 0 else yield_value * area
                repo.add_actual_yield(
                    field_id=field["field_id"],
                    season=int(season),
                    variety=variety,
                    harvested_area_ha=area,
                    gross_tonnes=gross_value,
                    yield_t_ha=yield_value,
                    harvest_start=start,
                    harvest_end=end,
                    note=note,
                )
                st.success(f"Сохранено: {yield_value:.2f} т/га.")

    with bulk_tab:
        st.download_button(
            "Скачать шаблон CSV",
            data=template_csv(),
            file_name="шаблон_фактической_урожайности.csv",
            mime="text/csv",
        )
        bulk_file = st.file_uploader("Заполненная таблица CSV или XLSX", type=["csv", "xlsx"], key="actual_bulk")
        if st.button("Проверить таблицу", disabled=bulk_file is None):
            try:
                records, errors = parse_actual_yields(
                    bulk_file.name,
                    bytes(bulk_file.getvalue()),
                    {str(item["field_id"]) for item in fields},
                )
                st.session_state["actual_bulk_preview"] = (bulk_file.name, records, errors)
            except Exception as exc:
                st.error(f"Не удалось прочитать таблицу: {exc}")
        preview = st.session_state.get("actual_bulk_preview")
        if preview:
            _name, records, errors = preview
            if records:
                st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
            for error in errors[:20]:
                st.warning(error)
            confirmed = st.checkbox("Проверены поля, сезоны, площадь, валовой сбор и урожайность", key="confirm_actual_bulk")
            if st.button("Сохранить все корректные строки", type="primary", disabled=not confirmed or not records):
                for record in records:
                    if not record["variety"]:
                        record["variety"] = repo.field(record["field_id"])["variety"]
                    repo.add_actual_yield(
                        **record,
                        harvest_start=None,
                        harvest_end=None,
                        note=f"Массовая загрузка: {_name}",
                    )
                st.success(f"Сохранено строк: {len(records)}.")
                del st.session_state["actual_bulk_preview"]

    rows = repo.actual_yields()
    if rows:
        st.subheader("Подтверждённые результаты")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Подтверждённых результатов пока нет.")


def training_page(repo: Repository) -> None:
    st.title("Обучение модели")
    st.write(
        "Обучение запускается вручную по подтверждённым данным. Система разделяет проверку по сезонам, "
        "сравнивает алгоритмы и не активирует слабую экспериментальную версию."
    )
    records = build_training_records(repo)
    readiness = training_readiness(records)
    columns = st.columns(4)
    columns[0].metric("Примеров", readiness["sample_count"])
    columns[1].metric("Полей", readiness["field_count"])
    columns[2].metric("Сезонов", readiness["season_count"])
    columns[3].metric("Можно начать тест", "Да" if readiness["experimental_ready"] else "Нет")
    st.info(readiness["message"])
    st.caption(
        "Для активации требуется не менее 30 примеров, 4 полей и 3 сезонов, а ошибка модели должна быть ниже ошибки простого среднего прогноза."
    )

    if st.button("Обучить новую экспериментальную версию", type="primary", disabled=not readiness["experimental_ready"]):
        try:
            with st.spinner("Модели обучаются и проверяются по сезонам..."):
                result = train_candidate(records, RUNTIME_DIR / "models")
                model_id = repo.add_model_version(**result)
            st.session_state["trained_model_id"] = model_id
            st.success(
                f"Версия {result['version_name']} обучена. Средняя ошибка: "
                f"{result['metrics']['best_mae_t_ha']:.2f} т/га."
            )
            if not result["validated"]:
                st.warning(result["note"])
        except Exception as exc:
            st.error(f"Обучение не завершено: {exc}")

    versions = repo.model_versions()
    if versions:
        st.subheader("Версии модели")
        table = pd.DataFrame(
            [
                {
                    "id": item["id"],
                    "Версия": item["version_name"],
                    "Статус": item["status"],
                    "Алгоритм": item["algorithm"],
                    "Примеров": item["sample_count"],
                    "Полей": item["field_count"],
                    "Сезонов": item["season_count"],
                    "Ошибка, т/га": round(item["metrics"].get("best_mae_t_ha", 0), 3),
                    "Базовая ошибка, т/га": round(item["metrics"].get("baseline_mae_t_ha", 0), 3),
                    "Проверена": "Да" if item["validated"] else "Нет",
                }
                for item in versions
            ]
        )
        st.dataframe(table.drop(columns=["id"]), use_container_width=True, hide_index=True)
        validated = [item for item in versions if item["validated"] and item["status"] != "active"]
        if validated:
            choices = {item["version_name"]: item for item in validated}
            selected_version = st.selectbox("Проверенная версия для активации", list(choices))
            if st.button("Сделать выбранную версию рабочей"):
                repo.activate_model(choices[selected_version]["id"])
                st.success("Рабочая модель изменена. Новые прогнозы будут использовать эту версию.")
        active = repo.active_model()
        if active:
            st.success(f"Рабочая версия: {active['version_name']} · {active['algorithm']}.")
    else:
        st.info("Обученных версий пока нет.")


def help_page() -> None:
    st.title("Инструкция по работе")
    st.caption("Руководство для сотрудников, работающих с приложением на одном компьютере.")
    st.info(
        "Все сотрудники работают с общей базой на этом компьютере. Не удаляйте папку storage: "
        "в ней находятся документы, показатели, урожайность и обученные модели."
    )

    start_tab, sections_tab, season_tab, training_tab, safety_tab = st.tabs(
        ["Запуск", "Разделы", "Работа в сезоне", "Обучение", "Сохранность данных"]
    )

    with start_tab:
        st.subheader("Как открыть приложение")
        st.markdown(
            """
            1. Откройте распакованную папку приложения.
            2. Дважды нажмите `start_windows.bat`.
            3. Дождитесь открытия браузера с адресом `http://localhost:8501`.
            4. Не закрывайте окно запуска, пока сотрудники работают с приложением.
            5. Для завершения работы нажмите `Ctrl+C` в окне запуска и закройте его.

            При первом запуске потребуется интернет для установки библиотек. Сам архив нельзя запускать без распаковки.
            """
        )
        st.subheader("Если сайт не открылся")
        st.markdown(
            """
            - Проверьте, что окно запуска остаётся открытым.
            - Обновите страницу `http://localhost:8501`.
            - Если в окне запуска появилась ошибка, сфотографируйте её целиком.
            - Убедитесь, что приложение извлечено из ZIP-архива в обычную папку.
            """
        )

    with sections_tab:
        st.subheader("Что делает каждый раздел")
        with st.expander("1. Сводка по полям", expanded=True):
            st.write(
                "Показывает рабочие поля, количество наблюдений NDVI, подтверждённые урожаи, "
                "последнее состояние полей и схему их расположения. Это обзорный раздел — данные здесь не редактируются."
            )
        with st.expander("2. Новый прогноз"):
            st.write(
                "Использует последнее сохранённое наблюдение NDVI или новый загруженный Shapefile. "
                "Сотрудник выбирает поле, проверяет NDVI и выполняет расчёт. Пока нет активной проверенной модели, "
                "показывается сценарная оценка. После активации модели появится отдельный модельный прогноз."
            )
        with st.expander("3. Динамика NDVI"):
            st.write(
                "Показывает изменение NDVI во времени по выбранным полям. В таблице видны дата, средний NDVI, "
                "площадь контура и источник наблюдения. Раздел помогает заметить рост, снижение и пропуски снимков."
            )
        with st.expander("4. Загрузка документов"):
            st.write(
                "Распознаёт Excel, CSV, Word, PDF, фотографии и TIFF. Перед проверкой обязательно выберите поле и сезон. "
                "После распознавания проверьте категорию документа и предложенные числовые показатели. "
                "Только подтверждённые значения сохраняются для модели."
            )
            st.warning(
                "Если поле, сезон или показатель определены неверно, не регистрируйте загрузку до исправления."
            )
        with st.expander("5. Данные для модели"):
            st.write(
                "Собирает сведения в строки «одно поле × один сезон». Показывает количество NDVI, документов, "
                "подтверждённых показателей и наличие фактической урожайности. Строка входит в обучение только тогда, "
                "когда есть фактическая урожайность и признаки сезона."
            )
        with st.expander("6. Фактическая урожайность"):
            st.write(
                "Заполняется после уборки. Результат можно внести вручную или загрузить таблицей CSV/XLSX. "
                "Нужно указать поле, сезон, убранную площадь и валовой сбор либо урожайность. "
                "Эти значения являются правильными ответами для обучения модели."
            )
        with st.expander("7. Обучение модели"):
            st.write(
                "Обучает новую экспериментальную версию, сравнивает её с простым базовым прогнозом и сохраняет историю. "
                "Слабая или недостаточно проверенная модель не становится рабочей автоматически. "
                "Активировать проверенную версию должен только ответственный сотрудник."
            )
        with st.expander("8. Инструкция по работе"):
            st.write("Содержит порядок запуска, описание разделов, сезонный процесс, правила обучения и резервного копирования.")

    with season_tab:
        st.subheader("Правильный порядок работы")
        st.markdown(
            """
            **В начале сезона**

            1. Проверьте паспорта полей и выбранный сезон.
            2. Загрузите анализы почвы и другие исходные документы.
            3. Проверьте извлечённые показатели перед регистрацией.

            **В течение сезона**

            1. Добавляйте новые наблюдения NDVI с правильной датой.
            2. Загружайте погоду, журналы применений, полив и агротехнические документы.
            3. Контролируйте полноту в разделе «Данные для модели».
            4. При необходимости выполняйте новый прогноз.

            **После уборки**

            1. Внесите фактическую убранную площадь.
            2. Внесите валовой сбор или итоговую урожайность.
            3. Ещё раз проверьте строку поля и сезона в «Данных для модели».
            4. Только после проверки всех результатов запускайте обучение.
            """
        )
        st.subheader("Поддерживаемые файлы")
        st.markdown(
            """
            - NDVI: ZIP или комплект `.shp`, `.shx`, `.dbf`, `.prj`.
            - Таблицы: `.xlsx`, `.csv`.
            - Документы: `.docx`, `.pdf`.
            - Изображения и карты: `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`.

            У сканированного PDF распознаются первые две страницы. Тяжёлое распознавание автоматически прекращается через 60 секунд.
            """
        )

    with training_tab:
        st.subheader("Когда можно обучать модель")
        st.markdown(
            """
            Экспериментальное обучение доступно, когда накоплено не менее:

            - 8 подтверждённых примеров;
            - 2 разных полей;
            - 2 разных сезонов.

            Для возможной активации рабочей версии требуется:

            - не менее 30 подтверждённых примеров;
            - все 4 рабочих поля;
            - не менее 3 сезонов;
            - ошибка модели ниже ошибки базового прогноза.
            """
        )
        st.warning(
            "Не запускайте обучение после каждой отдельной загрузки. Сначала завершите проверку данных по всем полям, "
            "затем создайте одну новую экспериментальную версию."
        )
        st.write(
            "Экспериментальная модель хранится отдельно и не меняет прогнозы. Рабочей становится только проверенная версия, "
            "которую ответственный сотрудник активировал вручную."
        )

    with safety_tab:
        st.subheader("Резервная копия")
        st.markdown(
            """
            1. Завершите приложение сочетанием `Ctrl+C`.
            2. Скопируйте всю папку `storage` на другой диск или флешку.
            3. Подпишите копию датой, например `storage_2026-07-16`.
            4. После копирования приложение можно снова запустить.

            Делайте копию после массовой загрузки документов, после внесения урожайности и после обучения модели.
            """
        )
        st.error(
            "Нельзя удалять или заменять папку storage пустой папкой. При обновлении приложения сохраните существующую storage."
        )
        st.subheader("Что находится в storage")
        st.markdown(
            """
            - общая база приложения;
            - зарегистрированные документы;
            - подтверждённые показатели;
            - фактическая урожайность;
            - история прогнозов;
            - обученные версии модели.
            """
        )


def main() -> None:
    require_password()
    repo = repository()
    st.sidebar.title("МЕЛАГРО")
    st.sidebar.caption("Урожайность · версия 0.4.2")
    st.sidebar.subheader("Разделы")
    page = st.sidebar.radio(
        "Выберите раздел",
        (
            "Сводка по полям",
            "Новый прогноз",
            "Динамика NDVI",
            "Загрузка документов",
            "Данные для модели",
            "Фактическая урожайность",
            "Обучение модели",
            "Инструкция по работе",
        ),
        label_visibility="collapsed",
    )
    routes = {
        "Сводка по полям": dashboard_page,
        "Новый прогноз": forecast_page,
        "Динамика NDVI": ndvi_page,
        "Загрузка документов": uploads_page,
        "Данные для модели": model_data_page,
        "Фактическая урожайность": actual_yield_page,
        "Обучение модели": training_page,
        "Инструкция по работе": lambda _repo: help_page(),
    }
    routes[page](repo)


if __name__ == "__main__":
    main()
