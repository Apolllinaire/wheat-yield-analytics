# ER-диаграмма

Схема создаётся скриптом `src/build_database.py`. Таблицы под пометкой «следующий этап» пока пустые.

```mermaid
erDiagram
    regions ||--o{ raw_yield : "region_id"
    regions ||--o{ clean_yield : "region_id"
    regions ||--o{ raw_weather_daily : "region_id"
    regions ||--o{ season_features : "region_id"
    regions ||--o{ forecasts : "region_id"
    regions ||--o{ risk_flags : "region_id"
    sources ||--o{ raw_yield : "source_id"
    sources ||--o{ clean_yield : "source_id"
    sources ||--o{ reference_yield_national : "source_id"
    sources ||--o{ raw_weather_daily : "source_id"
    sources ||--o{ season_features : "source_id"

    regions {
        TEXT region_id PK
        TEXT region_name
        TEXT federal_district
        REAL lat
        REAL lon
    }
    sources {
        INTEGER source_id PK
        TEXT source_name
        TEXT source_url
        TEXT retrieved_at
        TEXT note
    }
    raw_yield {
        INTEGER raw_id PK
        TEXT region_id FK
        INTEGER source_id FK
        INTEGER year
        TEXT crop
        REAL yield_c_ha
        TEXT unit
        TEXT scope
        TEXT source_url
    }
    clean_yield {
        INTEGER clean_id PK
        TEXT region_id FK
        INTEGER source_id FK
        INTEGER year
        REAL yield_c_ha
        TEXT quality_flag
        TEXT quality_note
    }
    reference_yield_national {
        INTEGER ref_id PK
        INTEGER source_id FK
        INTEGER year
        TEXT area
        TEXT crop
        REAL yield_c_ha
        INTEGER is_estimated
    }
    raw_weather_daily {
        INTEGER weather_id PK
        TEXT region_id FK
        INTEGER source_id FK
        TEXT date
        REAL tmean
        REAL tmin
        REAL tmax
        REAL precip_mm
    }
    season_features {
        INTEGER feature_id PK
        TEXT region_id FK
        INTEGER source_id FK
        INTEGER year
        REAL precip_may_jun
        REAL tmean_season
        INTEGER hot_days
        INTEGER frost_days
        REAL gtk
    }
    forecasts {
        INTEGER forecast_id PK
        TEXT region_id FK
        INTEGER year
        TEXT model_name
        REAL forecast_yield_c_ha
        TEXT calculated_at
    }
    risk_flags {
        INTEGER risk_id PK
        TEXT region_id FK
        INTEGER year
        TEXT risk_type
        REAL indicator_value
        REAL threshold
    }
```

**Логика:** `raw_yield` хранит значения как в источнике, `clean_yield` — прошедшие проверку (с флагом качества). `reference_yield_national` — национальные ряды (Росстат по РФ и FAOSTAT) для сверки, не для обучения. Ключ наблюдения — (регион, год, источник).
