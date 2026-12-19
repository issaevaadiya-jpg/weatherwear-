import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="WeatherWear", page_icon="🌸")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

.stApp, .stApp p, .stApp label, .stApp input, .stApp textarea, .stApp button, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp div[data-testid="stMarkdownContainer"] {font-family: 'Nunito', system-ui, sans-serif;}
[data-testid="stIconMaterial"], span[class*="material-symbols"], .material-icons {
    font-family: 'Material Symbols Rounded', 'Material Symbols Outlined', 'Material Icons' !important;
}

/* ---------- фон ---------- */
[data-testid="stAppViewContainer"], .stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(240, 166, 202, 0.55) 0, transparent 38%),
        radial-gradient(circle at 92% 22%, rgba(177, 140, 235, 0.50) 0, transparent 40%),
        radial-gradient(circle at 20% 92%, rgba(201, 167, 240, 0.55) 0, transparent 42%),
        radial-gradient(circle at 88% 90%, rgba(255, 199, 225, 0.60) 0, transparent 40%),
        linear-gradient(160deg, #f6edfd 0%, #fdeef7 50%, #efe4fc 100%);
    background-attachment: fixed;
}
.stApp::before {
    content: "🌸"; position: fixed; top: 70px; left: -14px; font-size: 64px; opacity: .35;
    pointer-events: none; animation: sway 7s ease-in-out infinite; z-index: 0;
}
.stApp::after {
    content: "🪻"; position: fixed; bottom: 40px; right: -8px; font-size: 70px; opacity: .35;
    pointer-events: none; animation: sway 9s ease-in-out infinite reverse; z-index: 0;
}
@keyframes sway {0%,100% {transform: rotate(-8deg) translateY(0);} 50% {transform: rotate(8deg) translateY(-14px);}}
@keyframes shimmer {0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} 100% {background-position: 0% 50%;}}
@keyframes floaty {0%,100% {transform: translateY(0);} 50% {transform: translateY(-8px);}}
@keyframes pop {0% {opacity: 0; transform: translateY(14px) scale(.96);} 100% {opacity: 1; transform: none;}}

[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer {display: none !important;}
.block-container {max-width: 640px; padding-top: 3rem;}

/* ---------- текст ---------- */
.stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {color: #3b2a52 !important;}
h2, h3 {color: #6a3fa8 !important; font-family: 'Playfair Display', serif !important; font-weight: 700 !important;}

/* ---------- шапка ---------- */
.hero {
    position: relative; overflow: hidden; text-align: center; padding: 30px 16px 26px; border-radius: 30px;
    background: linear-gradient(120deg, #7f4fd0, #b36fdc, #f09ac6, #b36fdc, #7f4fd0);
    background-size: 300% 300%; animation: shimmer 10s ease infinite;
    box-shadow: 0 14px 40px rgba(127, 79, 208, .35), inset 0 1px 0 rgba(255,255,255,.5);
}
.hero::before {content: "🌸"; position: absolute; left: 14px; top: 10px; font-size: 30px; animation: floaty 5s ease-in-out infinite;}
.hero::after {content: "🌷"; position: absolute; right: 14px; bottom: 10px; font-size: 30px; animation: floaty 6s ease-in-out infinite reverse;}
.hero h1 {
    color: #ffffff !important; margin: 0; font-family: 'Playfair Display', serif !important;
    font-size: 2.4rem; font-weight: 800; letter-spacing: .5px; text-shadow: 0 3px 14px rgba(70, 20, 120, .35);
}
.hero p {color: #fff0fa !important; margin: 6px 0 0; font-size: 1rem; font-weight: 600;}
.petals {text-align: center; letter-spacing: 10px; font-size: 1.15rem; margin: 10px 0 14px;}

/* ---------- кнопки ---------- */
.stButton > button, .stDownloadButton > button {
    width: 100%; background: linear-gradient(135deg, #8a58d6, #c26fcf 60%, #ee8fc0); color: #ffffff !important;
    border: 0; border-radius: 18px; padding: .75rem 1rem; font-weight: 800; font-size: 1.05rem;
    box-shadow: 0 8px 20px rgba(138, 88, 214, .38); transition: all .2s ease;
}
.stButton > button p, .stDownloadButton > button p {color: #ffffff !important; font-weight: 800;}
.stButton > button:hover, .stDownloadButton > button:hover {transform: translateY(-2px); box-shadow: 0 12px 26px rgba(138, 88, 214, .5); border: 0;}
.stButton > button:active {transform: scale(.98);}

/* ---------- вкладки ---------- */
.stTabs [data-baseweb="tab-list"] {gap: 10px; background: transparent;}
.stTabs [data-baseweb="tab"] {
    flex: 1; justify-content: center; background: rgba(255,255,255,.55); border-radius: 18px; padding: 12px 10px;
    font-weight: 800; backdrop-filter: blur(8px); border: 1px solid rgba(255,255,255,.8);
}
.stTabs [aria-selected="true"] {background: #ffffff; box-shadow: 0 6px 18px rgba(138, 88, 214, .28);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}

/* ---------- поля ---------- */
div[data-baseweb="input"], div[data-baseweb="select"] > div, [data-testid="stNumberInput"] div[data-baseweb="input"] {
    background: rgba(255,255,255,.92) !important; border-radius: 14px !important; border: 1px solid #e4d2f5 !important;
}
input, textarea {color: #3b2a52 !important;}
div[data-baseweb="popover"] div, div[data-baseweb="popover"] li, div[data-baseweb="popover"] span {color: #3b2a52 !important;}
div[data-baseweb="popover"] ul {background: #ffffff !important;}
div[role="radiogroup"] label {background: rgba(255,255,255,.7); padding: 6px 14px; border-radius: 14px; margin-right: 6px;}
[data-baseweb="tag"] {background: #8a58d6 !important; border-radius: 10px !important;}
[data-baseweb="tag"] span {color: #ffffff !important;}

/* ---------- карточки ---------- */
[data-testid="stExpander"] {
    background: rgba(255,255,255,.62); border: 1px solid rgba(255,255,255,.9); border-radius: 20px;
    backdrop-filter: blur(10px); box-shadow: 0 6px 22px rgba(138, 88, 214, .12);
}
[data-testid="stFileUploader"] section {
    background: rgba(255,255,255,.7); border: 2px dashed #c9a6e6; border-radius: 20px;
}
[data-testid="stFileUploader"] section button {background: #8a58d6; color: #fff !important; border-radius: 12px;}
[data-testid="stImage"] img {border-radius: 20px; box-shadow: 0 8px 22px rgba(124, 77, 189, .25); border: 3px solid #ffffff;}
[data-testid="stCaptionContainer"] {text-align: center;}

/* карточка погоды */
.wcard {
    animation: pop .6s ease both; text-align: center; padding: 24px 16px; margin: 14px 0; border-radius: 28px;
    background: linear-gradient(145deg, rgba(255,255,255,.85), rgba(255,235,248,.7));
    border: 1px solid rgba(255,255,255,.95); backdrop-filter: blur(12px);
    box-shadow: 0 14px 36px rgba(138, 88, 214, .22);
}
.wcard .wemoji {font-size: 64px; line-height: 1; animation: floaty 4s ease-in-out infinite;}
.wcard .wtemp {font-family: 'Playfair Display', serif; font-size: 58px; font-weight: 800; color: #6a3fa8; line-height: 1.1;}
.wcard .wname {display: inline-block; margin: 8px 0 10px; padding: 6px 18px; border-radius: 30px; color: #fff;
    font-weight: 800; background: linear-gradient(135deg, #8a58d6, #ee8fc0);}
.wcard .wmeta {font-size: .92rem; color: #7a6592; font-weight: 600; line-height: 1.6;}

/* заголовок раздела */
.sect {font-family: 'Playfair Display', serif; font-size: 1.5rem; font-weight: 700; color: #6a3fa8;
    margin: 18px 0 8px; text-align: center;}
.sect::before, .sect::after {content: " ✿ "; color: #e39bc6;}

/* карточка вещи */
.itemcard {
    animation: pop .5s ease both; display: flex; align-items: center; gap: 12px; padding: 14px 16px; margin: 8px 0;
    border-radius: 20px; background: rgba(255,255,255,.78); border: 1px solid rgba(255,255,255,.95);
    box-shadow: 0 6px 18px rgba(138, 88, 214, .14);
}
.itemcard .ipart {min-width: 112px; font-size: .78rem; font-weight: 800; text-transform: uppercase; letter-spacing: 1px;
    color: #b06fd0;}
.itemcard .iname {font-weight: 700; color: #3b2a52; flex: 1;}
.itemcard .inote {font-size: .75rem; color: #a08ab8; display: block; font-weight: 600;}

/* ---------- исправления ---------- */
.stTabs [role="tablist"] {border-bottom: 0 !important; box-shadow: none !important; gap: 10px;}
.stTabs [role="tablist"] > div:not([role="tab"]) {display: none !important;}
.stTabs button[role="tab"] {
    flex: 1; justify-content: center; overflow: hidden; border-radius: 18px !important;
    border: 1px solid rgba(255,255,255,.85) !important; background: rgba(255,255,255,.55) !important;
}
.stTabs button[role="tab"][aria-selected="true"] {background: #ffffff !important; box-shadow: 0 6px 18px rgba(138,88,214,.28);}
.stTabs button[role="tab"] p {color: #6a3fa8 !important; font-weight: 800;}

[data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="textarea"] {
    background-color: #ffffff !important; border-radius: 14px !important;
}
[data-baseweb="select"] *, [data-baseweb="input"] input, [data-baseweb="base-input"] input, textarea {
    color: #3b2a52 !important; -webkit-text-fill-color: #3b2a52 !important;
}
[data-baseweb="select"] svg {fill: #8a58d6 !important;}
input::placeholder {color: #a08ab8 !important; -webkit-text-fill-color: #a08ab8 !important;}
[data-testid="stNumberInput"] button {background: #f1e6fb !important;}
[data-testid="stNumberInput"] button svg {fill: #6a3fa8 !important;}
[data-testid="stFileUploader"] section button, [data-testid="stFileUploader"] section button * {color: #ffffff !important;}
[data-testid="stFileUploader"] section small, [data-testid="stFileUploader"] section span {color: #7a6592 !important;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {color: #3b2a52 !important;}
</style>
""", unsafe_allow_html=True)

FEATURES = ["temp_c", "feels_like_c", "wind_ms", "humidity", "precipitation"]
CLASS_NAMES = {
    0: "Лёгкий летний",
    1: "Лёгкий с длинным рукавом",
    2: "Демисезонный ветрозащитный",
    3: "Дождевой / влагозащитный",
    4: "Тёплый зимний",
}
ALL = ["Школа", "Прогулка", "Спорт", "Мероприятие"]

# Гардероб: класс -> часть образа -> список (вещь, поводы)
WARDROBE = [
    {"weather_class": 0, "part": "Верх", "name": "Футболка", "occasions": ALL},
    {"weather_class": 0, "part": "Верх", "name": "Лёгкая рубашка", "occasions": ["Школа", "Мероприятие"]},
    {"weather_class": 0, "part": "Низ", "name": "Лёгкие брюки", "occasions": ["Школа", "Мероприятие", "Прогулка"]},
    {"weather_class": 0, "part": "Низ", "name": "Шорты", "occasions": ["Прогулка", "Спорт"]},
    {"weather_class": 0, "part": "Обувь", "name": "Кеды / кроссовки", "occasions": ["Школа", "Прогулка", "Спорт"]},
    {"weather_class": 0, "part": "Обувь", "name": "Лоферы", "occasions": ["Мероприятие"]},
    {"weather_class": 0, "part": "Аксессуары", "name": "Кепка и очки", "occasions": ["Прогулка", "Спорт"]},
    {"weather_class": 1, "part": "Верх", "name": "Лонгслив / тонкий свитшот", "occasions": ["Школа", "Прогулка", "Спорт"]},
    {"weather_class": 1, "part": "Верх", "name": "Рубашка", "occasions": ["Мероприятие"]},
    {"weather_class": 1, "part": "Низ", "name": "Джинсы", "occasions": ["Школа", "Прогулка"]},
    {"weather_class": 1, "part": "Низ", "name": "Классические брюки", "occasions": ["Мероприятие"]},
    {"weather_class": 1, "part": "Низ", "name": "Спортивные штаны", "occasions": ["Спорт"]},
    {"weather_class": 1, "part": "Обувь", "name": "Кроссовки", "occasions": ["Школа", "Прогулка", "Спорт"]},
    {"weather_class": 1, "part": "Обувь", "name": "Туфли", "occasions": ["Мероприятие"]},
    {"weather_class": 2, "part": "Верх", "name": "Худи или свитер", "occasions": ["Школа", "Прогулка", "Спорт"]},
    {"weather_class": 2, "part": "Верх", "name": "Рубашка и тонкий джемпер", "occasions": ["Мероприятие"]},
    {"weather_class": 2, "part": "Низ", "name": "Плотные брюки", "occasions": ["Школа", "Мероприятие"]},
    {"weather_class": 2, "part": "Низ", "name": "Джинсы", "occasions": ["Прогулка"]},
    {"weather_class": 2, "part": "Низ", "name": "Утеплённые спортивные штаны", "occasions": ["Спорт"]},
    {"weather_class": 2, "part": "Верхняя одежда", "name": "Ветровка", "occasions": ["Школа", "Прогулка", "Спорт"]},
    {"weather_class": 2, "part": "Верхняя одежда", "name": "Тренч / пальто", "occasions": ["Мероприятие"]},
    {"weather_class": 2, "part": "Обувь", "name": "Закрытые кроссовки", "occasions": ["Школа", "Прогулка", "Спорт"]},
    {"weather_class": 2, "part": "Обувь", "name": "Ботинки", "occasions": ["Мероприятие"]},
    {"weather_class": 3, "part": "Верх", "name": "Свитшот или кофта", "occasions": ALL},
    {"weather_class": 3, "part": "Низ", "name": "Тёмные брюки", "occasions": ["Школа", "Мероприятие", "Прогулка"]},
    {"weather_class": 3, "part": "Низ", "name": "Быстросохнущие штаны", "occasions": ["Спорт"]},
    {"weather_class": 3, "part": "Верхняя одежда", "name": "Непромокаемая куртка / плащ", "occasions": ALL},
    {"weather_class": 3, "part": "Обувь", "name": "Водостойкая обувь", "occasions": ALL},
    {"weather_class": 3, "part": "Аксессуары", "name": "Зонт", "occasions": ALL},
    {"weather_class": 4, "part": "Верх", "name": "Термобельё и тёплый свитер", "occasions": ALL},
    {"weather_class": 4, "part": "Низ", "name": "Утеплённые брюки", "occasions": ALL},
    {"weather_class": 4, "part": "Верхняя одежда", "name": "Пуховик / зимняя парка", "occasions": ALL},
    {"weather_class": 4, "part": "Обувь", "name": "Зимние ботинки", "occasions": ALL},
    {"weather_class": 4, "part": "Аксессуары", "name": "Шапка, шарф, перчатки", "occasions": ALL},
]
PARTS = ["Верх", "Низ", "Верхняя одежда", "Обувь", "Аксессуары"]


def feels_like(t, w):
    return t - (0.8 if t < 12 else 0.3) * w


def label(t, f, pr):
    if pr and -2 < f < 18:
        return 3
    if f < 5:
        return 4
    if f < 15:
        return 2
    if f < 22:
        return 1
    return 0


@st.cache_data
def load_data():
    """Берёт ваш weather_outfits_dataset.csv, если он лежит рядом; иначе делает учебный датасет."""
    if os.path.exists("weather_outfits_dataset.csv"):
        return pd.read_csv("weather_outfits_dataset.csv")
    rng = np.random.default_rng(42)
    n = 250
    t = rng.uniform(-20, 35, n)
    w = rng.uniform(0, 12, n)
    h = rng.uniform(30, 95, n)
    pr = (rng.random(n) < 0.25).astype(int)
    f = np.array([feels_like(a, b) for a, b in zip(t, w)])
    y = np.array([label(a, b, c) for a, b, c in zip(t, f, pr)])
    noise = rng.random(n) < 0.04
    y[noise] = np.clip(y[noise] + rng.choice([-1, 1], noise.sum()), 0, 4)
    return pd.DataFrame({"temp_c": t, "feels_like_c": f, "wind_ms": w,
                         "humidity": h, "precipitation": pr, "outfit_class": y})


@st.cache_resource
def train_model():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["outfit_class"], test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    best_k, best_acc, scores = 5, 0.0, {}
    for k in range(1, 12, 2):  # нечётные k, чтобы не было ничьих
        m = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_train_s, y_train)
        scores[k] = m.score(X_test_s, y_test)
        if scores[k] > best_acc:
            best_k, best_acc = k, scores[k]
    model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean").fit(X_train_s, y_train)
    return model, scaler, best_k, best_acc, scores


def build_outfit(outfit_class, occasion, wardrobe_items):
    selected = {}
    for item in wardrobe_items:
        if item["weather_class"] == outfit_class and occasion in item["occasions"]:
            selected.setdefault(item["part"], item["name"])
    return selected


def get_weather(city):
    """Возвращает (погода, ошибка). Open-Meteo: геокодинг + текущая погода."""
    city = city.strip()
    if not city:
        return None, "Введите название города."
    try:
        g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": city, "count": 1, "language": "ru"}, timeout=10).json()
        if "results" not in g:
            return None, f"Город «{city}» не найден. Проверьте написание."
        p = g["results"][0]
        r = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": p["latitude"], "longitude": p["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                       "precipitation,wind_speed_10m",
            "wind_speed_unit": "ms"}, timeout=10).json()["current"]
        return {"city": p["name"], "temp": r["temperature_2m"], "feels": r["apparent_temperature"],
                "wind": r["wind_speed_10m"], "hum": r["relative_humidity_2m"],
                "prec": 1 if r["precipitation"] > 0 else 0}, None
    except Exception:
        return None, "Не удалось получить погоду. Проверьте интернет и повторите."


model, scaler, K, ACC, SCORES = train_model()

import base64
import io
import json
from PIL import Image

CLASS_HINT = {0: "жара, выше +22 °C", 1: "тепло, +15…+22 °C", 2: "прохладно, +5…+15 °C",
              3: "дождь, +2…+18 °C", 4: "холодно, ниже +5 °C"}
ss = st.session_state
ss.setdefault("wardrobe", [])
ss.setdefault("weather", None)
ss.setdefault("up_key", 0)


def to_thumb(file):
    img = Image.open(file).convert("RGB")
    img.thumbnail((400, 400))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=80)
    return buf.getvalue()


st.markdown("""
<div class="hero">
  <h1>WeatherWear</h1>
  <p>Твой идеальный образ по погоде, из твоего гардероба</p>
</div>
<div class="petals">🌷 🌸 💜 🌺 🪻</div>
""", unsafe_allow_html=True)
tab1, tab2 = st.tabs(["🌸 Подобрать образ", "👗 Мой гардероб"])

# ---------- Вкладка 2: гардероб ----------
with tab2:
    st.write("Загрузите фото вещи, отметьте тип, погоду и поводы. Вещи хранятся, пока открыта страница; "
             "чтобы не потерять их, сохраните гардероб в файл.")
    k = ss.up_key
    up = st.file_uploader("Фото вещи", type=["jpg", "jpeg", "png", "webp"], key=f"up{k}")
    if up:
        st.image(up, width=160)
        name = st.text_input("Название (например, «Чёрное худи»)", key=f"nm{k}")
        part = st.selectbox("Тип вещи", PARTS, key=f"pt{k}")
        classes = st.multiselect("Для какой погоды", list(CLASS_NAMES), key=f"cl{k}",
                                 format_func=lambda c: f"{CLASS_NAMES[c]} ({CLASS_HINT[c]})")
        occs = st.multiselect("Для каких поводов", ALL, default=ALL, key=f"oc{k}")
        if st.button("Добавить в гардероб", type="primary"):
            if not name.strip():
                st.error("Введите название вещи.")
            elif not classes or not occs:
                st.error("Выберите хотя бы одну погоду и один повод.")
            else:
                ss.wardrobe.append({"name": name.strip(), "part": part, "classes": classes,
                                    "occasions": occs, "img": to_thumb(up)})
                ss.up_key += 1
                st.rerun()

    st.subheader(f"Мои вещи ({len(ss.wardrobe)})")
    cols = st.columns(3)
    for i, it in enumerate(ss.wardrobe):
        with cols[i % 3]:
            st.image(it["img"], caption=f"{it['name']} · {it['part']}")
            if st.button("Удалить", key=f"del{i}"):
                ss.wardrobe.pop(i)
                st.rerun()

    if ss.wardrobe:
        data = json.dumps([{**i, "img": base64.b64encode(i["img"]).decode()} for i in ss.wardrobe])
        st.download_button("Сохранить гардероб в файл", data, "wardrobe.json", "application/json")
    imp = st.file_uploader("Восстановить гардероб из файла", type=["json"], key="imp")
    if imp and st.button("Восстановить"):
        try:
            ss.wardrobe = [{**i, "img": base64.b64decode(i["img"])} for i in json.load(imp)]
            st.rerun()
        except Exception:
            st.error("Файл повреждён или не подходит.")

# ---------- Вкладка 1: подбор ----------
with tab1:
    mode = st.radio("Откуда взять погоду?", ["По городу", "Ввести вручную"], horizontal=True)
    occasion = st.selectbox("Повод", ALL)
    if mode == "По городу":
        city = st.text_input("Город", "Алматы")
        if st.button("Подобрать образ", type="primary"):
            ss.weather, err = get_weather(city)
            if err:
                st.error(err)
    else:
        c1, c2 = st.columns(2)
        t = c1.number_input("Температура, °C", value=7.0, step=0.5)
        w = c2.number_input("Ветер, м/с", value=6.0, min_value=0.0, step=0.5)
        h = c1.number_input("Влажность, %", value=60, min_value=0, max_value=100)
        pr = c2.checkbox("Идут осадки")
        if st.button("Подобрать образ", type="primary"):
            ss.weather = {"city": "—", "temp": t, "feels": feels_like(t, w), "wind": w,
                          "hum": h, "prec": int(pr)}

    weather = ss.weather
    if weather:
        x = pd.DataFrame([[weather["temp"], weather["feels"], weather["wind"],
                           weather["hum"], weather["prec"]]], columns=FEATURES)
        x_s = scaler.transform(x)
        cls = int(model.predict(x_s)[0])
        proba = model.predict_proba(x_s)[0]

        CLASS_EMOJI = {0: "☀️", 1: "🌤", 2: "🍃", 3: "☔", 4: "❄️"}
        place = f"{weather['city']} · " if weather["city"] != "—" else ""
        prec = "осадки" if weather["prec"] else "без осадков"
        st.markdown(f"""
<div class="wcard">
  <div class="wemoji">{CLASS_EMOJI[cls]}</div>
  <div class="wtemp">{weather['temp']:.0f}°</div>
  <div class="wname">{CLASS_NAMES[cls]}</div>
  <div class="wmeta">{place}ощущается как {weather['feels']:.0f}°<br>
  ветер {weather['wind']:.1f} м/с · влажность {weather['hum']:.0f} % · {prec}</div>
</div>
<div class="sect">Твой образ</div>
""", unsafe_allow_html=True)

        default = build_outfit(cls, occasion, WARDROBE)
        for part in PARTS:
            mine = [it for it in ss.wardrobe
                    if it["part"] == part and cls in it["classes"] and occasion in it["occasions"]]
            if mine:
                names = [it["name"] for it in mine]
                pick = st.selectbox(part, names, key=f"pick_{part}_{cls}_{occasion}")
                st.image(mine[names.index(pick)]["img"], width=160)
            elif part in default:
                note = " (в вашем гардеробе подходящей вещи нет)" if ss.wardrobe else ""
                st.markdown(f'<div class="itemcard"><span class="ipart">{part}</span>'
                            f'<span class="iname">{default[part]}'
                            f'<span class="inote">{note.strip(" ()")}</span></span></div>',
                            unsafe_allow_html=True)

        with st.expander("Голоса соседей"):
            for c, p in zip(model.classes_, proba):
                if p > 0:
                    st.write(f"{CLASS_NAMES[int(c)]}: {p * 100:.0f} %")

    with st.expander("О модели"):
        st.write(f"KNN, k = {K}, точность на тесте {ACC * 100:.1f} %")
        st.line_chart(pd.Series(SCORES, name="Точность"))



