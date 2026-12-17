import math
import re
from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd
import uvicorn
from catboost import CatBoostRegressor
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
HTML_FILE = BASE_DIR / "index.html"

W_RF = 0.7
W_CAT = 0.3

EXCLUDED_STREETS = {"строящееся здание", "не указано"}

# Регулярные выражения и шаблоны для защиты от инъекций и мусорного ввода
FORBIDDEN_CHARS_RE = re.compile(r'[<>{}$;\'"\\/]|--')
SQL_KEYWORDS_RE = re.compile(
    r"\b(select|insert|update|delete|drop|alter|create|union|exec|execute|xp_cmdshell)\b",
    re.IGNORECASE,
)
ALLOWED_STREET_RE = re.compile(r"^[А-Яа-яЁё0-9\s.\-«»—–]+$")
HOUSE_NUM_RE = re.compile(r"^[0-9]{1,4}[а-яА-Яa-zA-Z0-9/-]{0,6}$")
ALLOWED_HOUSING_CLASSES = {"Не указано", "Эконом", "Стандарт", "Комфорт", "Бизнес"}

app = FastAPI(title="Хабаровск — Оценка недвижимости")


# SEC: Middleware для добавления базовых HTTP-заголовков безопасности
@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    return response


# SEC: Скрытие внутренних трейсбеков и технических деталей ошибок сервера
@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": "Внутренняя ошибка сервера при обработке запроса"},
    )


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model_cat = CatBoostRegressor()
model_cat.load_model(str(MODELS_DIR / "catboost_v1.cbm"))

rf_bundle = joblib.load(MODELS_DIR / "random_forest_v1.joblib")
model_rf = rf_bundle["model"]
rf_columns = rf_bundle["rf_columns"]
cat_cols = rf_bundle["cat_cols"]

geo_stats = joblib.load(MODELS_DIR / "geo_stats.joblib")


def sanitize_plain_text(value: str) -> str:
    """SEC: Удаление опасных спецсимволов и SQL-конструкций из строкового ввода."""
    cleaned = FORBIDDEN_CHARS_RE.sub("", str(value or ""))
    cleaned = SQL_KEYWORDS_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_street_name(name: str) -> str:
    if name is None:
        return "Не указано"
    n = sanitize_plain_text(name)
    if not n:
        return "Не указано"
    n = re.sub(r"^(ул\.?|улица)\s+", "", n, flags=re.IGNORECASE)
    n = re.sub(r"\s+(улица|ул\.?)$", "", n, flags=re.IGNORECASE)
    n = re.sub(r"\s+", " ", n).strip()
    if not n:
        return "Не указано"
    return n[0].upper() + n[1:]


def is_excluded_street(name: str) -> bool:
    return normalize_street_name(name).lower() in EXCLUDED_STREETS


def resolve_street(raw_name: str) -> str:
    raw = sanitize_plain_text(raw_name)
    if not raw:
        return "Не указано"
    known_keys = list(geo_stats.get("street_mean_area", {}).keys())
    if raw in known_keys:
        return raw
    lower_map = {str(k).lower(): k for k in known_keys}
    if raw.lower() in lower_map:
        return lower_map[raw.lower()]
    norm = normalize_street_name(raw)
    if norm.lower() in lower_map:
        return lower_map[norm.lower()]
    return norm


@app.get("/")
def serve_frontend():
    if HTML_FILE.exists():
        return FileResponse(HTML_FILE)
    return {"status": "ok", "message": "API работает. Положите index.html рядом с main.py"}


@app.get("/streets")
def get_streets():
    streets = []
    street_median_ppm = geo_stats.get("street_median_ppm", {})
    global_area = float(geo_stats.get("global_mean_area", 0) or 0)
    global_floors = float(geo_stats.get("global_mean_floors", 0) or 0)
    global_median_ppm = int(geo_stats.get("global_median_ppm", 0) or 0)

    for name, mean_area in geo_stats.get("street_mean_area", {}).items():
        if is_excluded_street(name):
            continue
        streets.append({
            "name": str(name),
            "mean_area": round(float(mean_area if mean_area is not None else global_area), 2),
            "mean_floors": round(float(geo_stats.get("street_mean_floors", {}).get(name, global_floors) or 0), 2),
            "median_ppm": int(street_median_ppm.get(name, global_median_ppm) or 0),
        })

    streets.sort(key=lambda x: x["name"])
    return {
        "streets": streets,
        "top_10_streets": geo_stats.get("top_10_streets", []),
        "global_mean_area": round(global_area, 2),
        "global_mean_floors": round(global_floors, 2),
        "global_median_ppm": global_median_ppm,
    }


class FlatRequest(BaseModel):
    # SEC: Строгая валидация улицы, номера дома и реалистичных диапазонов параметров
    street: str = Field(..., min_length=2, max_length=100)
    house_num: Union[int, str] = Field(default=-1)
    area: float = Field(..., gt=5.0, le=500.0)
    floor: int = Field(..., ge=1, le=120)
    totalFloors: int = Field(..., ge=1, le=120)
    buildYear: int = Field(..., ge=1900, le=2035)
    housingClass: str = Field(default="Не указано", max_length=32)
    isAgent: int = Field(default=0, ge=0, le=1)

    @field_validator("street")
    @classmethod
    def validate_street(cls, v: str) -> str:
        raw = str(v or "").strip()
        if FORBIDDEN_CHARS_RE.search(raw) or SQL_KEYWORDS_RE.search(raw):
            raise ValueError("Название улицы содержит недопустимые символы или конструкции")
        cleaned = normalize_street_name(raw)
        if len(cleaned) < 2 or len(cleaned) > 100:
            raise ValueError("Длина названия улицы должна быть от 2 до 100 символов")
        if not ALLOWED_STREET_RE.match(cleaned):
            raise ValueError("Название улицы содержит запрещённые символы")

        # Проверка против белого списка известных улиц (если он загружен) или безопасная очистка
        known_keys = list(geo_stats.get("street_mean_area", {}).keys())
        if known_keys:
            matched = resolve_street(cleaned)
            if matched in known_keys:
                return matched
        return cleaned

    @field_validator("house_num")
    @classmethod
    def validate_house_num(cls, v: Union[int, str]) -> Union[int, str]:
        if isinstance(v, bool):
            raise ValueError("Некорректный номер дома")
        if isinstance(v, int):
            if v == -1:
                return -1
            if v < 1 or v > 9999:
                raise ValueError("Некорректный номер дома")
            s = str(v)
        else:
            s = str(v or "").strip()
            if s == "-1":
                return -1
            if len(s) == 0 or len(s) > 10:
                raise ValueError("Длина номера дома не должна превышать 10 символов")
            if FORBIDDEN_CHARS_RE.search(s) or SQL_KEYWORDS_RE.search(s):
                raise ValueError("Номер дома содержит недопустимые символы")

        if not HOUSE_NUM_RE.match(s):
            raise ValueError("Недопустимый формат номера дома")

        if s.isdigit():
            return int(s)
        return s

    @field_validator("area")
    @classmethod
    def validate_area(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Площадь должна быть конечным числом")
        return float(v)

    @field_validator("housingClass")
    @classmethod
    def validate_housing_class(cls, v: str) -> str:
        cleaned = sanitize_plain_text(v) or "Не указано"
        if cleaned not in ALLOWED_HOUSING_CLASSES:
            raise ValueError("Недопустимый класс жилья")
        return cleaned


@app.post("/predict")
def predict_price(data: FlatRequest):
    if is_excluded_street(data.street):
        raise HTTPException(
            status_code=400,
            detail="Улица 'Строящееся здание' не поддерживается",
        )
    if data.floor > data.totalFloors:
        raise HTTPException(
            status_code=400,
            detail="Этаж не может быть больше этажности дома",
        )

    street = resolve_street(data.street)
    house_num = data.house_num
    housing_class = (data.housingClass or "").strip() or "Не указано"

    if housing_class == "Комфорт":
        housing_class = "Стандарт"
    elif housing_class == "Стандарт":
        housing_class = "Комфорт"

    area = float(data.area)
    floor = int(data.floor)
    total_floors = int(data.totalFloors)
    build_year = int(data.buildYear)
    is_agent = int(data.isAgent)

    global_mean_area = float(geo_stats["global_mean_area"])
    global_mean_floors = float(geo_stats["global_mean_floors"])

    street_mean_area = float(geo_stats["street_mean_area"].get(street, global_mean_area))
    street_mean_floors = float(geo_stats["street_mean_floors"].get(street, global_mean_floors))
    if street_mean_area <= 0:
        street_mean_area = global_mean_area if global_mean_area > 0 else 1.0

    full_addr = f"{street}_{house_num}"
    house_ads_count = int(geo_stats["house_ads_count"].get(full_addr, 1))

    new_flat = pd.DataFrame([{
        "area": area,
        "floor": floor,
        "buildYear": build_year,
        "newBuilding/housingClass": housing_class,
        "seller/isAgent": is_agent,
        "totalFloors": total_floors,
        "street": street,
        "house_num": house_num,
        "floor_ratio": floor / total_floors if total_floors > 0 else 0.0,
        "full_address": full_addr,
        "house_ads_count": house_ads_count,
        "street_mean_area": street_mean_area,
        "street_mean_floors": street_mean_floors,
        "area_to_street_ratio": area / street_mean_area,
        "is_first_floor": int(floor == 1),
        "is_last_floor": int(floor == total_floors),
        "last_floor_no_lift": int((floor == total_floors) and (total_floors <= 5)),
        "is_5_floors": int(total_floors == 5),
        "is_modern_highrise": int(total_floors >= 14),
    }])

    # Подготовка данных для CatBoost
    new_flat_cat = new_flat.copy()
    for col in cat_cols:
        if col in new_flat_cat.columns:
            new_flat_cat[col] = new_flat_cat[col].astype(str)
    if getattr(model_cat, "feature_names_", None):
        for col in model_cat.feature_names_:
            if col not in new_flat_cat.columns:
                new_flat_cat[col] = "Не указано" if col in cat_cols else 0
        new_flat_cat = new_flat_cat[model_cat.feature_names_]

    cat_sqm = float(np.expm1(model_cat.predict(new_flat_cat)[0]))

    # Подготовка данных для Random Forest (если категориальные признаки при обучении были строками, приводим их так же)
    new_flat_rf_raw = new_flat.copy()
    for col in cat_cols:
        if col in new_flat_rf_raw.columns:
            new_flat_rf_raw[col] = new_flat_rf_raw[col].astype(str)

    new_flat_rf = pd.get_dummies(new_flat_rf_raw, columns=cat_cols, drop_first=True).reindex(
        columns=rf_columns, fill_value=0
    )
    rf_sqm = float(model_rf.predict(new_flat_rf)[0])

    final_sqm = W_RF * rf_sqm + W_CAT * cat_sqm
    total_price = round(float(final_sqm * area))

    return {
        "price": total_price,
        "price_per_sqm": round(final_sqm),
        "cat_sqm": round(cat_sqm),
        "rf_sqm": round(rf_sqm),
        "price_min": round(total_price * 0.93),
        "price_max": round(total_price * 1.07),
        "resolved_street": street,
        "house_ads_count": house_ads_count,
        "street_mean_area": round(street_mean_area, 2),
        "street_mean_floors": round(street_mean_floors, 2),
    }


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
