import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
OFFICIAL_POP_PATH = APP_DIR / "official_district_population_2024.csv"
OFFICIAL_FACTS_PATH = APP_DIR / "official_facts.json"

st.set_page_config(
    page_title="منصة ذكاء المياه الأردنية",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

GOV_COORDS = {
    "Amman": (31.9539, 35.9106),
    "Balqa": (32.0392, 35.7272),
    "Zarqa": (32.0728, 36.0880),
    "Madaba": (31.7196, 35.7939),
    "Irbid": (32.5569, 35.8479),
    "Mafraq": (32.3429, 36.2080),
    "Jarash": (32.2808, 35.8993),
    "Ajlun": (32.3333, 35.7528),
    "Karak": (31.1854, 35.7048),
    "Tafiela": (30.8375, 35.6044),
    "Ma'an": (30.1927, 35.7341),
    "Aqaba": (29.5321, 35.0063),
}

GOV_AR = {
    "Amman": "عمان",
    "Balqa": "البلقاء",
    "Zarqa": "الزرقاء",
    "Madaba": "مادبا",
    "Irbid": "إربد",
    "Mafraq": "المفرق",
    "Jarash": "جرش",
    "Ajlun": "عجلون",
    "Karak": "الكرك",
    "Tafiela": "الطفيلة",
    "Ma'an": "معان",
    "Aqaba": "العقبة",
}

SEASON_TEMP = {
    "Winter": 12.0,
    "Spring": 21.0,
    "Summer": 35.0,
    "Autumn": 24.0,
}

SEASON_AR = {
    "Winter": "شتاء",
    "Spring": "ربيع",
    "Summer": "صيف",
    "Autumn": "خريف",
}

COMPLAINT_PATTERNS = {
    "انقطاع المياه": ["ما في مي", "لا يوجد ماء", "مقطوعة", "no water", "outage", "dry taps"],
    "ضغط منخفض": ["ضغط ضعيف", "الضغط ضعيف", "low pressure", "weak pressure"],
    "جودة المياه": ["لون المياه", "رائحة", "طعم", "dirty", "brown", "smell"],
    "تسربات": ["تسرب", "انفجار", "pipe burst", "leak", "broken pipe"],
    "عدادات وفواتير": ["عداد", "فاتورة", "meter", "bill", "illegal connection"],
}

REQUIRED_UPLOAD_COLUMNS = [
    "governorate",
    "district_name",
    "population",
    "area_size_km2",
    "season",
    "temperature_c",
    "weekly_delivery_days",
    "supply_hours",
    "water_supplied_m3",
    "water_consumed_m3",
    "pressure_bar",
    "complaints_count",
    "leakage_history",
    "illegal_connections",
    "tank_dependency_ratio",
    "liters_per_capita_day",
    "complaints_text",
]

st.markdown(
    """
    <style>
    .stApp {direction: rtl;}
    .block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1400px;}
    h1, h2, h3, h4, h5, h6, p, span, label, div {text-align: right;}
    .hero {
        background: linear-gradient(135deg, #062b36 0%, #0b5b6b 45%, #0ea5a8 100%);
        color: white;
        padding: 24px 26px;
        border-radius: 22px;
        box-shadow: 0 12px 34px rgba(2, 22, 30, 0.18);
        border: 1px solid rgba(255,255,255,0.12);
        margin-bottom: 16px;
    }
    .hero-title {font-size: 2rem; font-weight: 900; margin-bottom: 6px;}
    .hero-sub {font-size: 1rem; opacity: 0.95; line-height: 1.8;}
    .pitch-card {
        background: #f8fafc;
        border: 1px solid #dbeafe;
        border-right: 6px solid #0ea5a8;
        padding: 18px;
        border-radius: 18px;
        min-height: 170px;
    }
    .metric-card {
        background: linear-gradient(135deg, #0f766e 0%, #115e59 100%);
        padding: 16px;
        border-radius: 16px;
        color: white;
        min-height: 120px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    }
    .source-box {
        background:#ffffff;
        border:1px solid #dbeafe;
        border-right: 5px solid #2563eb;
        padding: 12px 16px;
        border-radius: 12px;
        margin-bottom: 10px;
    }
    .section-badge {
        display:inline-block;
        background:#e0f2fe;
        color:#0c4a6e;
        padding:5px 10px;
        border-radius:999px;
        font-size:0.85rem;
        font-weight:700;
        margin-bottom:6px;
    }
    .small-note {font-size: 0.9rem; color: #475569;}
    .run-box {
        background: linear-gradient(135deg, #eff6ff 0%, #ecfeff 100%);
        border: 1px solid #bfdbfe;
        border-right: 6px solid #0284c7;
        border-radius: 18px;
        padding: 18px;
        margin: 10px 0 18px 0;
    }
    .info-chip {
        display:inline-block;
        background:#dcfce7;
        color:#166534;
        padding:6px 10px;
        border-radius:999px;
        font-size:0.82rem;
        margin-left:6px;
        margin-bottom:6px;
        font-weight:700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_official_population() -> pd.DataFrame:
    df = pd.read_csv(OFFICIAL_POP_PATH)
    if "governorate_ar" not in df.columns:
        df["governorate_ar"] = df["governorate"].map(GOV_AR).fillna(df["governorate"])
    return df


@st.cache_data
def load_official_facts() -> List[Dict]:
    with open(OFFICIAL_FACTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def assign_geo(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lats, lons = [], []
    for idx, row in out.iterrows():
        base_lat, base_lon = GOV_COORDS.get(row["governorate"], (31.5, 36.0))
        jitter = (idx % 7) * 0.012
        lats.append(base_lat + ((idx % 3) - 1) * jitter)
        lons.append(base_lon + (((idx + 1) % 3) - 1) * jitter)
    out["lat"] = lats
    out["lon"] = lons
    return out


@st.cache_data
def generate_demo_dataset(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = load_official_population().copy()
    base = base.sort_values(["governorate", "population_2024"], ascending=[True, False]).reset_index(drop=True)
    base = assign_geo(base)

    seasons = np.array(["Winter", "Spring", "Summer", "Autumn"])
    rows = []

    for _, row in base.iterrows():
        pop = int(row["population_2024"])
        season = rng.choice(seasons, p=[0.2, 0.25, 0.35, 0.2])
        temp = max(8, float(SEASON_TEMP[season] + rng.normal(0, 2.6)))
        area_size = round(max(3.5, pop / rng.uniform(18000, 90000)), 2)
        supply_hours = int(np.clip(rng.normal(10 if season == "Summer" else 13, 3), 4, 20))
        weekly_delivery = max(1, int(round(rng.normal(1.0, 0.25))))
        illegal_connections = int(rng.random() < (0.24 if pop > 200000 else 0.14))
        leakage_history = int(rng.integers(0, 8))
        complaints_count = int(max(4, rng.normal(pop / 18000, 7)))
        pressure = float(np.clip(rng.normal(3.0 - leakage_history * 0.08, 0.6), 1.0, 5.5))
        liters_per_capita_day = float(np.clip(rng.normal(58, 16), 28, 105))
        tank_dependency = float(np.clip(rng.normal(0.38 if weekly_delivery == 1 else 0.2, 0.15), 0.02, 0.95))
        water_consumed = round((pop * liters_per_capita_day * 7) / 1000, 1)
        expected_loss_ratio = np.clip(
            0.22 + (0.08 if season == "Summer" else 0)
            + (0.14 if illegal_connections else 0)
            + leakage_history * 0.02
            + max(0, 2.8 - pressure) * 0.06
            + rng.normal(0, 0.04),
            0.12,
            0.72,
        )
        water_supplied = round(water_consumed / max(0.2, 1 - expected_loss_ratio), 1)
        water_loss = round(max(0.0, water_supplied - water_consumed), 1)
        water_loss_pct = round((water_loss / water_supplied) * 100, 1)

        shortage = int(
            (liters_per_capita_day < 40)
            or (season == "Summer" and liters_per_capita_day < 55)
            or (complaints_count > pop / 12000 and supply_hours < 9)
            or (pressure < 2.0 and weekly_delivery <= 1)
        )
        leakage = int(
            (water_loss_pct > 42)
            or (illegal_connections == 1 and water_loss_pct > 34)
            or (pressure < 2.2 and complaints_count > pop / 15000)
        )

        complaint_samples = [
            "ما في مي في الحي",
            "ضغط ضعيف في الطابق الثالث",
            "لون المياه غير طبيعي",
            "يوجد تسرب قرب الشارع الرئيسي",
            "عداد المياه يحتاج فحص",
            "No water during the scheduled day",
            "Weak pressure after midnight",
            "Possible illegal connection near service line",
        ]
        chosen = rng.choice(complaint_samples, size=int(np.clip(complaints_count // 6, 3, 10)), replace=True)
        complaints_text = " | ".join(chosen.tolist())

        rows.append(
            {
                "governorate": row["governorate"],
                "governorate_ar": GOV_AR.get(row["governorate"], row["governorate"]),
                "district_name": row["district"],
                "population": pop,
                "area_size_km2": area_size,
                "season": season,
                "season_ar": SEASON_AR[season],
                "temperature_c": round(temp, 1),
                "weekly_delivery_days": int(weekly_delivery),
                "supply_hours": supply_hours,
                "water_supplied_m3": water_supplied,
                "water_consumed_m3": water_consumed,
                "pressure_bar": round(pressure, 2),
                "complaints_count": complaints_count,
                "leakage_history": leakage_history,
                "illegal_connections": illegal_connections,
                "tank_dependency_ratio": round(tank_dependency, 2),
                "liters_per_capita_day": round(liters_per_capita_day, 1),
                "complaints_text": complaints_text,
                "shortage": shortage,
                "leakage": leakage,
                "lat": row["lat"],
                "lon": row["lon"],
            }
        )

    return engineer_features(pd.DataFrame(rows))


def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "governorate_ar" not in out.columns and "governorate" in out.columns:
        out["governorate_ar"] = out["governorate"].map(GOV_AR).fillna(out["governorate"])
    if "season_ar" not in out.columns and "season" in out.columns:
        out["season_ar"] = out["season"].map(SEASON_AR).fillna(out["season"])

    if "lat" not in out.columns or "lon" not in out.columns:
        helper = out[["governorate"]].copy() if "governorate" in out.columns else pd.DataFrame({"governorate": ["Amman"] * len(out)})
        helper = assign_geo(helper)
        out["lat"] = helper["lat"]
        out["lon"] = helper["lon"]

    for col in REQUIRED_UPLOAD_COLUMNS:
        if col not in out.columns:
            defaults = {
                "governorate": "Amman",
                "district_name": "حي غير مسمى",
                "population": 50000,
                "area_size_km2": 12.0,
                "season": "Summer",
                "temperature_c": 30.0,
                "weekly_delivery_days": 1,
                "supply_hours": 12,
                "water_supplied_m3": 10000.0,
                "water_consumed_m3": 7000.0,
                "pressure_bar": 3.0,
                "complaints_count": 10,
                "leakage_history": 1,
                "illegal_connections": 0,
                "tank_dependency_ratio": 0.3,
                "liters_per_capita_day": 55.0,
                "complaints_text": "",
            }
            out[col] = defaults[col]

    if "shortage" not in out.columns:
        out["shortage"] = ((out["liters_per_capita_day"] < 40) | (out["pressure_bar"] < 2.1)).astype(int)
    if "leakage" not in out.columns:
        water_loss_pct = ((out["water_supplied_m3"] - out["water_consumed_m3"]).clip(lower=0) / out["water_supplied_m3"] * 100).fillna(0)
        out["leakage"] = ((water_loss_pct > 40) | (out["illegal_connections"] == 1)).astype(int)

    return out


def parse_complaints(text: str) -> Dict[str, int]:
    text_l = (text or "").lower()
    counts = {}
    for label, terms in COMPLAINT_PATTERNS.items():
        counts[label] = sum(1 for term in terms if term.lower() in text_l)
    return counts


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = ensure_required_columns(df)
    out["water_loss_m3"] = (out["water_supplied_m3"] - out["water_consumed_m3"]).clip(lower=0)
    out["water_loss_pct"] = (
        (out["water_loss_m3"] / out["water_supplied_m3"] * 100)
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
        .round(1)
    )
    out["supply_gap_m3"] = (out["population"] * 40 * 7 / 1000 - out["water_consumed_m3"]).round(1)
    out["fair_share_lpcd_gap"] = (out["liters_per_capita_day"] - 40).round(1)
    out["weather_stress"] = ((out["temperature_c"] - 22).clip(lower=0) * 1.8).round(1)
    out["risk_score_base"] = (
        out["water_loss_pct"] * 0.35
        + (np.maximum(0, 40 - out["liters_per_capita_day"]) * 1.2)
        + (np.maximum(0, 2.6 - out["pressure_bar"]) * 18)
        + out["complaints_count"] * 0.35
        + out["illegal_connections"] * 12
        + out["leakage_history"] * 2.8
        + out["weather_stress"] * 0.8
    )
    out["risk_score"] = out["risk_score_base"].clip(0, 100).round(1)
    out["loss_band"] = pd.cut(out["water_loss_pct"], bins=[-1, 25, 40, 100], labels=["أخضر", "أصفر", "أحمر"])
    return out


@st.cache_resource
def train_models(df: pd.DataFrame):
    model_df = df.copy()
    le = LabelEncoder()
    model_df["season_code"] = le.fit_transform(model_df["season"])
    features = [
        "population",
        "area_size_km2",
        "temperature_c",
        "weekly_delivery_days",
        "supply_hours",
        "water_supplied_m3",
        "water_consumed_m3",
        "pressure_bar",
        "complaints_count",
        "leakage_history",
        "illegal_connections",
        "tank_dependency_ratio",
        "liters_per_capita_day",
        "water_loss_pct",
        "weather_stress",
        "season_code",
    ]
    X = model_df[features]

    shortage_model = RandomForestClassifier(n_estimators=220, max_depth=8, random_state=42)
    shortage_model.fit(X, model_df["shortage"])

    leakage_model = RandomForestClassifier(n_estimators=220, max_depth=8, random_state=7)
    leakage_model.fit(X, model_df["leakage"])

    demand_model = RandomForestRegressor(n_estimators=260, max_depth=10, random_state=21)
    demand_model.fit(X, model_df["water_consumed_m3"])

    isolation_model = IsolationForest(contamination=0.18, random_state=17)
    isolation_model.fit(X)

    return {
        "features": features,
        "season_encoder": le,
        "shortage_model": shortage_model,
        "leakage_model": leakage_model,
        "demand_model": demand_model,
        "anomaly_model": isolation_model,
    }


def safe_predict_positive_proba(model, X) -> np.ndarray:
    probs = model.predict_proba(X)
    if probs.ndim == 1:
        return probs.astype(float)
    classes = getattr(model, "classes_", None)
    if classes is not None and 1 in list(classes):
        pos_idx = list(classes).index(1)
        return probs[:, pos_idx].astype(float)
    if probs.shape[1] > 1:
        return probs[:, 1].astype(float)
    return np.zeros(len(X), dtype=float)


def recommend_action(row: pd.Series) -> str:
    actions = []
    if row["water_loss_pct"] >= 40 or row["leakage_prob"] >= 0.6:
        actions.append("فحص التسربات والاعتداءات على الشبكة")
    if row["pressure_bar"] < 2.2:
        actions.append("تثبيت الضغط وفحص الصمامات")
    if row["liters_per_capita_day"] < 40 or row["shortage_prob"] >= 0.6:
        actions.append("زيادة حصة التزويد في الدورة القادمة")
    if row["complaints_count"] > 35:
        actions.append("تشغيل خلية استجابة سريعة للشكاوى")
    if row["tank_dependency_ratio"] > 0.5:
        actions.append("تجهيز دعم بالصهاريج كخطة طوارئ")
    if not actions:
        actions.append("مراقبة الحي والاستمرار بالجدول الاعتيادي")
    return " | ".join(actions)


def explain_row(row: pd.Series) -> str:
    reasons = []
    if row["water_loss_pct"] > 40:
        reasons.append(f"ارتفاع الفاقد المائي إلى {row['water_loss_pct']}%")
    if row["liters_per_capita_day"] < 40:
        reasons.append(f"انخفاض حصة الفرد إلى {row['liters_per_capita_day']} لتر/يوم")
    if row["pressure_bar"] < 2.2:
        reasons.append(f"انخفاض الضغط إلى {row['pressure_bar']} بار")
    if row["illegal_connections"] == 1:
        reasons.append("إشارة لاحتمال وجود وصلات غير قانونية")
    if row["complaints_count"] > 30:
        reasons.append(f"ارتفاع عدد الشكاوى إلى {int(row['complaints_count'])}")
    if row["temperature_c"] > 32:
        reasons.append(f"إجهاد حراري بسبب ارتفاع الحرارة إلى {row['temperature_c']}°م")
    if not reasons:
        reasons.append("مؤشرات الحي مستقرة ضمن الحدود المقبولة")
    return "اتخذ الذكاء الاصطناعي هذا القرار بسبب: " + "، ".join(reasons) + "."


def predict_all(df: pd.DataFrame) -> pd.DataFrame:
    out = engineer_features(df.copy())
    models = train_models(out)
    out["season_code"] = models["season_encoder"].transform(out["season"])
    X = out[models["features"]]

    out["shortage_prob"] = safe_predict_positive_proba(models["shortage_model"], X)
    out["leakage_prob"] = safe_predict_positive_proba(models["leakage_model"], X)
    out["predicted_next_week_demand_m3"] = models["demand_model"].predict(X) * (
        1 + (out["temperature_c"] - 24).clip(lower=0) * 0.007 + (out["complaints_count"] / 1000)
    )
    out["anomaly_flag"] = (models["anomaly_model"].predict(X) == -1).astype(int)
    out["tankers_needed"] = np.ceil(
        (np.maximum(0, 40 - out["liters_per_capita_day"]) * out["population"] * 7 / 1000) / 20
    ).astype(int)
    out["maintenance_priority_score"] = (
        out["risk_score"] * 0.4
        + out["leakage_prob"] * 100 * 0.35
        + out["shortage_prob"] * 100 * 0.15
        + out["anomaly_flag"] * 10
        + out["leakage_history"] * 2
    ).round(1)
    out["maintenance_priority_rank"] = out["maintenance_priority_score"].rank(ascending=False, method="dense").astype(int)
    out["recommended_action"] = out.apply(recommend_action, axis=1)
    out["explanation"] = out.apply(explain_row, axis=1)
    return out


def risk_label(score: float) -> str:
    if score >= 70:
        return "مرتفع"
    if score >= 45:
        return "متوسط"
    return "منخفض"


def fairness_index(df: pd.DataFrame) -> float:
    x = df["liters_per_capita_day"].sort_values().values
    if len(x) == 0 or x.sum() == 0:
        return 1.0
    n = len(x)
    cum = np.cumsum(x)
    gini = (n + 1 - 2 * (cum.sum() / cum[-1])) / n
    return round(1 - gini, 3)


def weekly_schedule_plan(df: pd.DataFrame) -> pd.DataFrame:
    schedule = df[
        [
            "district_name",
            "governorate_ar",
            "shortage_prob",
            "predicted_next_week_demand_m3",
            "supply_hours",
            "liters_per_capita_day",
        ]
    ].copy()
    schedule["priority_group"] = np.where(
        schedule["shortage_prob"] >= 0.7,
        "عاجل",
        np.where(schedule["shortage_prob"] >= 0.45, "أولوية", "اعتيادي"),
    )
    schedule["recommended_supply_hours_next_week"] = np.where(
        schedule["priority_group"] == "عاجل",
        schedule["supply_hours"] + 4,
        np.where(schedule["priority_group"] == "أولوية", schedule["supply_hours"] + 2, schedule["supply_hours"]),
    )
    schedule["recommended_supply_hours_next_week"] = schedule["recommended_supply_hours_next_week"].clip(upper=24)
    return schedule.sort_values(["priority_group", "predicted_next_week_demand_m3"], ascending=[True, False])


def build_action_plan(df: pd.DataFrame) -> List[str]:
    high_leak = df.sort_values("leakage_prob", ascending=False).head(5)["district_name"].tolist()
    high_shortage = df.sort_values("shortage_prob", ascending=False).head(5)["district_name"].tolist()
    tanker = df.sort_values("tankers_needed", ascending=False).head(5)["district_name"].tolist()
    return [
        "1) إرسال فرق فحص التسربات أولًا إلى: " + ", ".join(high_leak),
        "2) زيادة ساعات التزويد وموازنة الضغط في: " + ", ".join(high_shortage),
        "3) تجهيز دعم بالصهاريج للمناطق الأكثر حاجة: " + ", ".join(tanker),
        "4) تدقيق العدادات ومراجعة احتمالات الوصلات غير القانونية في الأحياء الحمراء.",
        "5) نشر جدول تزويد أسبوعي أكثر عدالة مع نافذة شكاوى فعالة يوم الضخ.",
    ]


def assistant_reply(question: str, df: pd.DataFrame) -> str:
    q = question.lower().strip()
    worst_risk = df.sort_values("risk_score", ascending=False).iloc[0]
    worst_leak = df.sort_values("leakage_prob", ascending=False).iloc[0]
    worst_short = df.sort_values("shortage_prob", ascending=False).iloc[0]
    fair_idx = fairness_index(df)
    if any(k in q for k in ["اخطر", "أخطر", "highest risk", "most risky"]):
        return f"أعلى حي خطورة هو {worst_risk['district_name']} في {worst_risk['governorate_ar']} بدرجة خطر {worst_risk['risk_score']}. {worst_risk['explanation']}"
    if any(k in q for k in ["تسرب", "فاقد", "leak", "loss"]):
        return f"أعلى حي في خطر الفاقد أو التسرب هو {worst_leak['district_name']} باحتمال {worst_leak['leakage_prob']:.0%}، ونسبة فاقد {worst_leak['water_loss_pct']}%."
    if any(k in q for k in ["نقص", "الأسبوع القادم", "shortage", "next week"]):
        return f"أكثر حي معرض لنقص المياه الأسبوع القادم هو {worst_short['district_name']} باحتمال {worst_short['shortage_prob']:.0%}. الإجراء المقترح: {worst_short['recommended_action']}."
    if any(k in q for k in ["عدالة", "fair", "equity"]):
        return f"مؤشر العدالة الحالي هو {fair_idx}. كلما اقترب الرقم من 1 كان التوزيع أكثر عدالة. التحسين يكون بنقل ساعات إضافية من الأحياء منخفضة الخطر إلى الأحياء الأكثر عرضة للنقص."
    if any(k in q for k in ["خطة", "حل", "plan", "solve", "recommendation"]):
        return "\n".join(build_action_plan(df))
    return "أنا مساعد متخصص في إدارة المياه في الأردن. اسألني عن الفاقد، التسرب، النقص، العدالة، أولوية الصيانة، الصهاريج، أو توزيع الأسبوع القادم."


def show_official_fact_cards():
    facts = load_official_facts()
    cols = st.columns(len(facts))
    for col, fact in zip(cols, facts):
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                <div style="font-size:0.95rem; opacity:0.9;">{fact['label_ar']}</div>
                <div style="font-size:1.35rem; font-weight:800; margin-top:10px;">{fact['value']}</div>
                <div style="font-size:0.78rem; opacity:0.85; margin-top:12px;">{fact['source_title']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def init_session_state():
    if "ai_ran" not in st.session_state:
        st.session_state.ai_ran = False
    if "ai_results" not in st.session_state:
        st.session_state.ai_results = None
    if "schedule_results" not in st.session_state:
        st.session_state.schedule_results = None
    if "last_seed" not in st.session_state:
        st.session_state.last_seed = None
    if "data_signature" not in st.session_state:
        st.session_state.data_signature = None


def current_signature(raw_df: pd.DataFrame, seed: int, uploaded_name: str) -> str:
    return f"rows={len(raw_df)}|seed={seed}|upload={uploaded_name}|sum={round(float(raw_df['population'].sum()), 2)}"


def render_demo_banner():
    st.markdown(
        """
        <div class="run-box">
            <div style="font-size:1.15rem; font-weight:800; margin-bottom:8px;">🤖 تجربة الذكاء الاصطناعي أمام اللجنة</div>
            <div style="line-height:1.9;">
                اضغط زر تشغيل التحليل الذكي ليبدأ النظام أمام اللجنة بتحليل بيانات الأحياء،
                ثم التنبؤ بنقص المياه، كشف احتمالات الفاقد والتسرب، ترتيب أولويات الصيانة،
                وإنشاء خطة توزيع أسبوعية مع تفسير واضح لكل قرار.
            </div>
            <div style="margin-top:10px;">
                <span class="info-chip">تنبؤ بالنقص</span>
                <span class="info-chip">كشف الفاقد</span>
                <span class="info-chip">أولوية الصيانة</span>
                <span class="info-chip">تفسير القرار</span>
                <span class="info-chip">خطة أسبوعية</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ai_run_controls(raw_df: pd.DataFrame, seed: int, uploaded_name: str):
    render_demo_banner()
    col_run1, col_run2 = st.columns([1, 3])

    with col_run1:
        if st.button("🚀 تشغيل التحليل الذكي", use_container_width=True, type="primary"):
            progress = st.progress(0)
            status = st.empty()

            status.info("جاري تجهيز البيانات...")
            progress.progress(20)

            status.info("جاري تشغيل نموذج التنبؤ بنقص المياه...")
            progress.progress(45)
            ai_df = predict_all(raw_df)

            status.info("جاري إعداد خطة التوزيع الأسبوعية...")
            progress.progress(75)
            ai_schedule = weekly_schedule_plan(ai_df)

            status.success("تم تشغيل الذكاء الاصطناعي بنجاح.")
            progress.progress(100)

            st.session_state.ai_ran = True
            st.session_state.ai_results = ai_df
            st.session_state.schedule_results = ai_schedule
            st.session_state.last_seed = seed
            st.session_state.data_signature = current_signature(raw_df, seed, uploaded_name)

    with col_run2:
        if st.session_state.ai_ran:
            st.success("التحليل الذكي جاهز الآن ويمكنك استعراض نتائجه في التبويبات بالأسفل.")
        else:
            st.warning("لم يتم تشغيل التحليل الذكي بعد. اضغط على الزر لعرض قيمة الذكاء الاصطناعي أمام اللجنة.")


def get_display_data(raw_df: pd.DataFrame, seed: int, uploaded_name: str):
    signature = current_signature(raw_df, seed, uploaded_name)
    if st.session_state.data_signature is not None and st.session_state.data_signature != signature:
        st.session_state.ai_ran = False
        st.session_state.ai_results = None
        st.session_state.schedule_results = None
        st.session_state.data_signature = signature

    if st.session_state.ai_ran and st.session_state.ai_results is not None:
        return st.session_state.ai_results.copy(), st.session_state.schedule_results.copy()

    df = engineer_features(raw_df.copy())
    if "risk_score" not in df.columns:
        df["risk_score"] = 0.0
    if "water_loss_pct" not in df.columns:
        df["water_loss_pct"] = 0.0
    if "shortage_prob" not in df.columns:
        df["shortage_prob"] = 0.0
    if "leakage_prob" not in df.columns:
        df["leakage_prob"] = 0.0
    if "recommended_action" not in df.columns:
        df["recommended_action"] = "شغل التحليل الذكي أولا"
    if "explanation" not in df.columns:
        df["explanation"] = "لم يتم تشغيل نموذج الذكاء الاصطناعي بعد"
    if "tankers_needed" not in df.columns:
        df["tankers_needed"] = 0
    if "maintenance_priority_rank" not in df.columns:
        df["maintenance_priority_rank"] = 0
    if "maintenance_priority_score" not in df.columns:
        df["maintenance_priority_score"] = 0.0
    if "anomaly_flag" not in df.columns:
        df["anomaly_flag"] = 0
    if "predicted_next_week_demand_m3" not in df.columns:
        df["predicted_next_week_demand_m3"] = df["water_consumed_m3"]
    return df, None


def main():
    init_session_state()

    st.sidebar.title("💧 منصة المياه الأردنية")
    uploaded = st.sidebar.file_uploader("رفع ملف CSV اختياري", type=["csv"])
    use_demo = st.sidebar.checkbox("استخدام البيانات التجريبية المضمنة", value=True)
    seed = st.sidebar.slider("بذرة المحاكاة", 1, 999, 42)

    uploaded_name = uploaded.name if uploaded is not None else ""

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        raw_df = engineer_features(raw_df)
        st.sidebar.success("تم رفع ملف البيانات بنجاح.")
    elif use_demo:
        raw_df = generate_demo_dataset(seed=seed)
    else:
        raw_df = generate_demo_dataset(seed=seed)

    df, schedule_df = get_display_data(raw_df, seed, uploaded_name)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### الفلاتر السريعة")
    selected_governorates = st.sidebar.multiselect(
        "المحافظات",
        sorted(df["governorate_ar"].unique().tolist()),
        default=sorted(df["governorate_ar"].unique().tolist()),
    )
    risk_filter = st.sidebar.multiselect("مستوى الخطر", ["منخفض", "متوسط", "مرتفع"], default=["منخفض", "متوسط", "مرتفع"])

    filtered = df[
        df["governorate_ar"].isin(selected_governorates) & df["risk_score"].apply(risk_label).isin(risk_filter)
    ].copy()

    if filtered.empty:
        st.warning("لا توجد نتائج بعد تطبيق الفلاتر الحالية. عدل الفلاتر من الشريط الجانبي.")
        st.stop()

    left, right = st.columns([1.2, 0.8])
    with left:
        st.markdown(
            """
            <div class="hero">
                <div class="hero-title">منصة ذكاء اصطناعي لإدارة المياه في الأردن</div>
                <div class="hero-sub">
                    نموذج عرض مسابقات احترافي يدعم كشف الفاقد المائي، التنبؤ بنقص المياه، تحليل العدالة بين الأحياء،
                    ترتيب أولويات الصيانة، تحليل الشكاوى، واقتراح خطة تشغيل أسبوعية تناسب واقع التزويد المتقطع في الأردن.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        hero_path = ASSETS_DIR / "unicef_hero.webp"
        if hero_path.exists():
            st.image(str(hero_path), caption="صورة رسمية من UNICEF Jordan", use_container_width=True)

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("<div class='pitch-card'><div class='section-badge'>المشكلة</div><h4>شح مائي مزمن وتزويد متقطع</h4><p>الأردن من أكثر الدول شحا بالمياه، مع ضغط على الشبكات وارتفاع الفاقد وتفاوت التزويد بين المناطق.</p></div>", unsafe_allow_html=True)
    with p2:
        st.markdown("<div class='pitch-card'><div class='section-badge'>الحل</div><h4>مساعد تشغيلي ذكي</h4><p>النظام يحلل بيانات الأحياء، يتوقع النقص القادم، يرصد مؤشرات التسرب والاعتداءات، ويقترح قرارات قابلة للتنفيذ.</p></div>", unsafe_allow_html=True)
    with p3:
        st.markdown("<div class='pitch-card'><div class='section-badge'>القيمة</div><h4>قرار أسرع وعدالة أعلى</h4><p>تقليل الفاقد، دعم الصيانة، تحسين العدالة، وتقديم شرح واضح لأسباب كل تنبيه وتوصية.</p></div>", unsafe_allow_html=True)

    show_official_fact_cards()
    render_ai_run_controls(raw_df, seed, uploaded_name)

    with st.expander("كيف يعمل الذكاء الاصطناعي في هذه المنصة؟"):
        st.markdown(
            """
            - يعتمد النظام على **بيانات سكانية رسمية** للأحياء والمحافظات في الأردن.
            - عند استخدام الوضع التجريبي، يتم إنشاء **بيانات تشغيلية واقعية** مثل الضغط، ساعات التزويد، الفاقد، الشكاوى، وحصة الفرد اليومية.
            - عند رفع ملف CSV، يمكن للنظام تحليل بياناتك مباشرة إذا كانت الأعمدة الأساسية موجودة أو قريبة من ذلك.
            - بعد الضغط على زر **تشغيل التحليل الذكي**، تُستخدم نماذج تعلم آلي للتنبؤ بالنقص، واحتمال التسرب، والطلب القادم، مع ترتيب أولويات الصيانة وتوليد توصيات واضحة.
            """
        )
        st.code("\n".join(REQUIRED_UPLOAD_COLUMNS), language="text")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "نظرة عامة",
            "لوحة المؤشرات",
            "الخريطة والعدالة",
            "تنبؤات الذكاء الاصطناعي",
            "تحليل الشكاوى",
            "المحاكاة",
            "المساعد الذكي",
            "المصادر الرسمية",
        ]
    )

    with tab1:
        st.markdown("### ملخص تنفيذي للمشروع")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("عدد الأحياء المحللة", len(filtered))
        m2.metric("متوسط الفاقد المائي", f"{filtered['water_loss_pct'].mean():.1f}%")
        m3.metric("أحياء دون 40 لتر/يوم", int((filtered["liters_per_capita_day"] < 40).sum()))
        m4.metric("مؤشر العدالة", fairness_index(filtered))

        st.markdown("#### أهم أولويات الصيانة")
        priority_view = filtered.sort_values("maintenance_priority_score", ascending=False).head(10)[
            [
                "district_name",
                "governorate_ar",
                "maintenance_priority_rank",
                "risk_score",
                "water_loss_pct",
                "shortage_prob",
                "leakage_prob",
                "recommended_action",
            ]
        ].copy()
        priority_view.columns = ["الحي", "المحافظة", "ترتيب الأولوية", "درجة الخطر", "الفاقـد %", "احتمال النقص", "احتمال التسرب", "الإجراء المقترح"]
        priority_view["احتمال النقص"] = (priority_view["احتمال النقص"] * 100).round(1)
        priority_view["احتمال التسرب"] = (priority_view["احتمال التسرب"] * 100).round(1)
        st.dataframe(priority_view, use_container_width=True)

        st.markdown("#### خطة حل فورية بضغطة زر")
        if st.button("إنشاء خطة الحل", use_container_width=False):
            for item in build_action_plan(filtered):
                st.success(item)

        st.markdown("#### صورة معلومات رسمية عن قطاع المياه")
        facts_img = ASSETS_DIR / "unicef_wash_facts.webp"
        if facts_img.exists():
            st.image(str(facts_img), caption="إنفوغرافيك رسمي من UNICEF Jordan", use_container_width=True)

    with tab2:
        c1, c2 = st.columns(2)
        with c1:
            fig_loss = px.bar(
                filtered.sort_values("water_loss_pct", ascending=False).head(15),
                x="district_name",
                y="water_loss_pct",
                color="governorate_ar",
                title="الأحياء الأعلى في نسبة الفاقد المائي",
            )
            fig_loss.update_layout(xaxis_title="", yaxis_title="نسبة الفاقد %")
            st.plotly_chart(fig_loss, use_container_width=True)
        with c2:
            fig_short = px.scatter(
                filtered,
                x="pressure_bar",
                y="liters_per_capita_day",
                size="complaints_count",
                color="shortage_prob",
                hover_name="district_name",
                title="الضغط مقابل حصة الفرد اليومية",
            )
            fig_short.update_layout(xaxis_title="الضغط بار", yaxis_title="لتر/فرد/يوم")
            st.plotly_chart(fig_short, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            heat = filtered.groupby("governorate_ar", as_index=False)[["water_loss_pct", "shortage_prob", "leakage_prob"]].mean()
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=heat[["water_loss_pct", "shortage_prob", "leakage_prob"]].values,
                    x=["الفاقد %", "احتمال النقص", "احتمال التسرب"],
                    y=heat["governorate_ar"],
                    colorscale="Blues",
                )
            )
            fig_heat.update_layout(title="متوسط مؤشرات الخطر حسب المحافظة")
            st.plotly_chart(fig_heat, use_container_width=True)
        with c4:
            if schedule_df is not None:
                fig_sched = px.bar(
                    schedule_df.head(15),
                    x="district_name",
                    y="recommended_supply_hours_next_week",
                    color="priority_group",
                    title="ساعات التزويد المقترحة للأسبوع القادم",
                )
                fig_sched.update_layout(xaxis_title="", yaxis_title="الساعات")
                st.plotly_chart(fig_sched, use_container_width=True)
            else:
                st.info("شغل التحليل الذكي أولا لإظهار خطة التزويد الأسبوعية المقترحة.")

    with tab3:
        map_df = filtered.copy()
        map_df["مستوى الخطر"] = map_df["risk_score"].apply(risk_label)
        fig_map = px.scatter_mapbox(
            map_df,
            lat="lat",
            lon="lon",
            color="مستوى الخطر",
            size="risk_score",
            hover_name="district_name",
            hover_data=["governorate_ar", "water_loss_pct", "liters_per_capita_day"],
            zoom=5.7,
            height=620,
            title="خريطة الأحياء حسب مستوى الخطر",
        )
        fig_map.update_layout(mapbox_style="open-street-map", margin={"r": 0, "t": 50, "l": 0, "b": 0})
        st.plotly_chart(fig_map, use_container_width=True)

        f1, f2 = st.columns(2)
        with f1:
            fairness_df = filtered[["district_name", "liters_per_capita_day"]].sort_values("liters_per_capita_day")
            fig_fair = px.bar(fairness_df, x="district_name", y="liters_per_capita_day", title="حصة الفرد اليومية حسب الحي")
            fig_fair.add_hline(y=40, line_dash="dash", annotation_text="الحد الحرج 40 لتر/يوم")
            st.plotly_chart(fig_fair, use_container_width=True)
        with f2:
            st.markdown("#### تشخيص العدالة")
            idx = fairness_index(filtered)
            st.metric("مؤشر العدالة", idx)
            if idx < 0.78:
                st.error("يوجد تفاوت واضح في التوزيع. يوصى بإعادة توزيع ساعات الضخ باتجاه الأحياء المعرضة للنقص.")
            elif idx < 0.88:
                st.warning("العدالة متوسطة. بعض الأحياء ما زالت أقل من المستوى المقبول.")
            else:
                st.success("التوزيع في هذه المحاكاة يبدو أقرب إلى العدالة.")
            fairness_table = filtered.sort_values("liters_per_capita_day")[[
                "district_name",
                "governorate_ar",
                "liters_per_capita_day",
                "shortage_prob",
                "tankers_needed",
            ]].head(12).copy()
            fairness_table.columns = ["الحي", "المحافظة", "لتر/فرد/يوم", "احتمال النقص", "الصهاريج المطلوبة"]
            fairness_table["احتمال النقص"] = (fairness_table["احتمال النقص"] * 100).round(1)
            st.dataframe(fairness_table, use_container_width=True)

    with tab4:
        st.info("في هذا القسم تظهر نتائج الذكاء الاصطناعي بعد تشغيل التحليل: احتمال نقص المياه، احتمال التسرب، الشذوذ، أولوية الصيانة، والتوصية التشغيلية مع تفسير القرار.")
        if st.button("📍 عرض أخطر حي الآن"):
            top_row = filtered.sort_values("risk_score", ascending=False).iloc[0]
            st.error(f"أخطر حي حاليًا هو: {top_row['district_name']} - {top_row['governorate_ar']}")
            st.write(f"درجة الخطر: {top_row['risk_score']}")
            st.write(f"احتمال النقص: {top_row['shortage_prob']:.0%}")
            st.write(f"احتمال التسرب: {top_row['leakage_prob']:.0%}")
            st.write(f"التفسير: {top_row['explanation']}")
            st.write(f"الإجراء المقترح: {top_row['recommended_action']}")

        pred_view = filtered[
            [
                "district_name",
                "governorate_ar",
                "risk_score",
                "water_loss_pct",
                "shortage_prob",
                "leakage_prob",
                "anomaly_flag",
                "tankers_needed",
                "maintenance_priority_rank",
                "recommended_action",
                "explanation",
            ]
        ].sort_values("risk_score", ascending=False).copy()
        pred_view.columns = [
            "الحي",
            "المحافظة",
            "درجة الخطر",
            "الفاقـد %",
            "احتمال النقص",
            "احتمال التسرب",
            "إشارة شذوذ",
            "الصهاريج المطلوبة",
            "ترتيب الصيانة",
            "الإجراء المقترح",
            "تفسير الذكاء الاصطناعي",
        ]
        pred_view["احتمال النقص"] = (pred_view["احتمال النقص"] * 100).round(1)
        pred_view["احتمال التسرب"] = (pred_view["احتمال التسرب"] * 100).round(1)
        st.dataframe(pred_view, use_container_width=True)

        st.markdown("#### فحص حي محدد")
        district_choice = st.selectbox("اختر الحي", filtered["district_name"].tolist(), key="district_inspection")
        row = filtered.loc[filtered["district_name"] == district_choice].iloc[0]
        cols = st.columns(4)
        cols[0].metric("درجة الخطر", row["risk_score"])
        cols[1].metric("احتمال النقص", f"{row['shortage_prob']:.0%}")
        cols[2].metric("احتمال التسرب", f"{row['leakage_prob']:.0%}")
        cols[3].metric("الصهاريج المطلوبة", int(row["tankers_needed"]))
        st.markdown(f"**تفسير القرار:** {row['explanation']}")
        st.markdown(f"**الإجراء المقترح:** {row['recommended_action']}")

    with tab5:
        st.markdown("#### تحليل كلمات الشكاوى")
        counts = []
        for _, row in filtered.iterrows():
            c = parse_complaints(row["complaints_text"])
            c["district_name"] = row["district_name"]
            counts.append(c)
        cdf = pd.DataFrame(counts).fillna(0)
        totals = cdf.drop(columns=["district_name"]).sum().sort_values(ascending=False).reset_index()
        totals.columns = ["فئة الشكوى", "عدد التكرارات"]
        fig_nlp = px.bar(totals, x="فئة الشكوى", y="عدد التكرارات", title="الفئات الأكثر تكرارا في الشكاوى")
        st.plotly_chart(fig_nlp, use_container_width=True)

        st.markdown("#### مستعرض الشكاوى")
        district_complaint = st.selectbox("اختر الحي لعرض الشكاوى", filtered["district_name"].tolist(), key="complaints_choice")
        row = filtered.loc[filtered["district_name"] == district_complaint].iloc[0]
        st.code(row["complaints_text"], language="text")
        st.json(parse_complaints(row["complaints_text"]))

    with tab6:
        st.markdown("#### محاكاة ماذا لو")
        district_sim = st.selectbox("اختر الحي للمحاكاة", filtered["district_name"].tolist(), key="sim")
        base_row = filtered.loc[filtered["district_name"] == district_sim].iloc[0].copy()

        c1, c2, c3, c4 = st.columns(4)
        pop_change = c1.slider("تغير عدد السكان %", -20, 40, 0)
        supply_change = c2.slider("تغير المياه الموردة %", -30, 40, 0)
        pressure_change = c3.slider("تغير الضغط", -1.5, 1.5, 0.0, 0.1)
        temp_change = c4.slider("تغير الحرارة °م", -5, 8, 0)

        sim = base_row.copy()
        sim["population"] = int(sim["population"] * (1 + pop_change / 100))
        sim["water_supplied_m3"] = round(sim["water_supplied_m3"] * (1 + supply_change / 100), 1)
        sim["pressure_bar"] = round(max(0.8, sim["pressure_bar"] + pressure_change), 2)
        sim["temperature_c"] = round(sim["temperature_c"] + temp_change, 1)
        sim["liters_per_capita_day"] = round((sim["water_consumed_m3"] * 1000) / (sim["population"] * 7), 1)
        sim_df = engineer_features(pd.DataFrame([sim]))
        sim_pred = predict_all(sim_df).iloc[0]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("درجة الخطر الجديدة", sim_pred["risk_score"], delta=round(sim_pred["risk_score"] - base_row["risk_score"], 1))
        s2.metric("احتمال النقص الجديد", f"{sim_pred['shortage_prob']:.0%}")
        s3.metric("احتمال التسرب الجديد", f"{sim_pred['leakage_prob']:.0%}")
        s4.metric("الصهاريج المطلوبة", int(sim_pred["tankers_needed"]))

        st.markdown(f"**تفسير الذكاء الاصطناعي بعد المحاكاة:** {sim_pred['explanation']}")
        st.markdown(f"**الإجراء المقترح:** {sim_pred['recommended_action']}")

    with tab7:
        st.markdown("#### اسأل المساعد المتخصص")
        example_prompts = [
            "ما هو أخطر حي حاليًا؟",
            "أي حي لديه أعلى خطر تسرب؟",
            "ما هو أكثر حي معرض لنقص المياه الأسبوع القادم؟",
            "هل التوزيع الحالي عادل؟",
            "اعطني خطة كاملة للحل",
        ]
        st.write("أمثلة أسئلة:")
        for p in example_prompts:
            st.caption(f"- {p}")

        user_q = st.text_input("اكتب سؤالك")
        if user_q:
            st.success(assistant_reply(user_q, filtered))

        top_risk = filtered.sort_values("risk_score", ascending=False).head(5)
        summary = (
            f"حللت المنصة {len(filtered)} حيًا. متوسط الفاقد الحالي هو {filtered['water_loss_pct'].mean():.1f}%، "
            f"ومؤشر العدالة هو {fairness_index(filtered)}. أكثر ثلاثة أحياء خطورة هي: "
            f"{', '.join(top_risk['district_name'].head(3).tolist())}. "
            f"توصي المنصة بالتركيز على خفض الفاقد، تثبيت الضغط، وتحسين توزيع الأسبوع القادم بصورة أكثر عدالة."
        )
        st.info(summary)

    with tab8:
        st.markdown("### المصادر الرسمية داخل التطبيق")
        st.markdown("يستخدم التطبيق حقائق رسمية وبيانات سكان رسمية. بيانات التشغيل المائي داخل النسخة التجريبية بيانات محاكاة واقعية لأغراض النموذج الأولي فقط.")
        for fact in load_official_facts():
            st.markdown(
                f"""
                <div class="source-box">
                <div><strong>{fact['label_ar']}</strong></div>
                <div>{fact['value']}</div>
                <div class="small-note">{fact['note']}</div>
                <div><a href="{fact['source_url']}" target="_blank">{fact['source_title']}</a></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("#### الملفات الرسمية المرفقة")
        st.write("- official_district_population_2024.csv")
        st.write("- Population.xlsx")
        st.write("- صور رسمية من UNICEF Jordan داخل مجلد assets")

        if st.checkbox("عرض جدول السكان الرسمي"):
            pop_df = load_official_population()
            st.dataframe(pop_df, use_container_width=True)


if __name__ == "__main__":
    main()
