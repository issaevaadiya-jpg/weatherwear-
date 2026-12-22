
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

import base64
import io
import json
from PIL import Image


# =========================
# НАСТРОЙКИ СТРАНИЦЫ
# =========================

st.set_page_config(
    page_title="WeatherWear",
    page_icon="🌤",
    layout="centered"
)


# =========================
# ОФОРМЛЕНИЕ CSS
# =========================

st.markdown("""
<style>

/* Основной фон */
.stApp {
    background: linear-gradient(
        135deg,
        #f5d5f0,
        #e6d0fa,
        #fce5f4
    );
}

/* Основной текст */
.stApp, .stApp p, .stApp label,
.stApp span, .stApp div {
    color: #39264f;
}

/* Поля ввода текста */
.stTextInput input,
.stNumberInput input {
    background-color: #fffaff !important;
    color: #39264f !important;
    border: 1px solid #dfb9e9 !important;
    border-radius: 12px !important;
}

/* Выпадающие списки */
.stSelectbox [data-baseweb="select"] > div {
    background-color: #fffaff !important;
    color: #39264f !important;
    border: 1px solid #dfb9e9 !important;
    border-radius: 12px !important;
}

/* Текст выбранного значения */
.stSelectbox [data-baseweb="select"] span {
    color: #39264f !important;
}

/* Стрелка выпадающего списка */
.stSelectbox [data-baseweb="select"] svg {
    fill: #70418e !important;
}

/* Выпадающее меню */
div[data-baseweb="popover"],
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #fffaff !important;
}

/* Варианты в меню */
li[role="option"] {
    background-color: #fffaff !important;
    color: #39264f !important;
}

/* Выбранный вариант при наведении */
li[role="option"]:hover {
    background-color: #f0d9f5 !important;
    color: #39264f !important;
}

/* Подписи */
.stTextInput label,
.stSelectbox label,
.stNumberInput label,
.stRadio label,
.stCheckbox label {
    color: #39264f !important;
}

/* Радиокнопки */
.stRadio div[role="radiogroup"] label {
    color: #39264f !important;
}

/* Кнопки */
.stButton button {
    background: linear-gradient(
        90deg,
        #9955d5,
        #d96dbb
    ) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: bold !important;
}

/* Текст кнопок */
.stButton button p {
    color: white !important;
}

/* Заголовки */
h1, h2, h3 {
    color: #63378f !important;
}

/* Разделители и раскрывающиеся блоки */
div[data-testid="stExpander"] {
    background-color: rgba(255, 250, 255, 0.7);
    border: 1px solid #dfb9e9;
    border-radius: 14px;
}

/* Текст внутри раскрывающихся блоков */
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
    color: #39264f !important;
}

/* Поля загрузки */
div[data-testid="stFileUploader"] {
    color: #39264f !important;
}

/* Подписи и пояснения */
.stCaption {
    color: #765c88 !important;
}

/* Убираем лишнюю верхнюю полоску */
header[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)


# =========================
# ДАННЫЕ И КАТЕГОРИИ
# =========================

FEATURES = [
    "temp_c",
    "feels_like_c",
    "wind_ms",
    "humidity",
    "precipitation"
]

CLASS_NAMES = {
    0: "Лёгкий летний",
    1: "Лёгкий с длинным рукавом",
    2: "Демисезонный ветрозащитный",
    3: "Дождевой / влагозащитный",
    4: "Тёплый зимний"
}

ALL = ["Школа", "Прогулка", "Спорт", "Мероприятие"]

PARTS = [
    "Верх",
    "Низ",
    "Верхняя одежда",
    "Обувь",
    "Аксессуары"
]


# =========================
# ГАРДЕРОБ
# =========================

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
    {"weather_class": 4, "part": "Аксессуары", "name": "Шапка, шарф, перчатки", "occasions": ALL}
]


CLASS_HINT = {
    0: "жара, выше +22 °C",
    1: "тепло, +15…+22 °C",
    2: "прохладно, +5…+15 °C",
    3: "дождь, +2…+18 °C",
    4: "холодно, ниже +5 °C"
}


# =========================
# РАСЧЁТ ОЩУЩАЕМОЙ ТЕМПЕРАТУРЫ
# =========================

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


# =========================
# ЗАГРУЗКА ДАННЫХ
# =========================

@st.cache_data
def load_data():

    if os.path.exists("weather_outfits_dataset.csv"):
        return pd.read_csv("weather_outfits_dataset.csv")

    rng = np.random.default_rng(42)

    n = 250

    t = rng.uniform(-20, 35, n)
    w = rng.uniform(0, 12, n)
    h = rng.uniform(30, 95, n)

    pr = (rng.random(n) < 0.25).astype(int)

    f = np.array([
        feels_like(a, b)
        for a, b in zip(t, w)
    ])

    y = np.array([
        label(a, b, c)
        for a, b, c in zip(t, f, pr)
    ])

    noise = rng.random(n) < 0.04

    y[noise] = np.clip(
        y[noise] + rng.choice([-1, 1], noise.sum()),
        0,
        4
    )

    return pd.DataFrame({
        "temp_c": t,
        "feels_like_c": f,
        "wind_ms": w,
        "humidity": h,
        "precipitation": pr,
        "outfit_class": y
    })


# =========================
# ОБУЧЕНИЕ KNN
# =========================

@st.cache_resource
def train_model():

    df = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES],
        df["outfit_class"],
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    best_k = 5
    best_acc = 0.0
    scores = {}

    for k in range(1, 12, 2):

        m = KNeighborsClassifier(
            n_neighbors=k,
            metric="euclidean"
        ).fit(X_train_s, y_train)

        scores[k] = m.score(X_test_s, y_test)

        if scores[k] > best_acc:
            best_k = k
            best_acc = scores[k]

    model = KNeighborsClassifier(
        n_neighbors=best_k,
        metric="euclidean"
    ).fit(X_train_s, y_train)

    return model, scaler, best_k, best_acc, scores


model, scaler, K, ACC, SCORES = train_model()


# =========================
# СОЗДАНИЕ ОБРАЗА
# =========================

def build_outfit(outfit_class, occasion, wardrobe_items):

    selected = {}

    for item in wardrobe_items:

        if (
            item["weather_class"] == outfit_class
            and occasion in item["occasions"]
        ):

            selected.setdefault(
                item["part"],
                item["name"]
            )

    return selected


# =========================
# ПОЛУЧЕНИЕ ПОГОДЫ
# =========================

def get_weather(city):

    city = city.strip()

    if not city:
        return None, "Введите название города."

    try:

        g = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": city,
                "count": 1,
                "language": "ru"
            },
            timeout=10
        ).json()

        if "results" not in g:
            return None, f"Город «{city}» не найден. Проверьте написание."

        p = g["results"][0]

        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "current": (
                    "temperature_2m,apparent_temperature,"
                    "relative_humidity_2m,precipitation,wind_speed_10m"
                ),
                "wind_speed_unit": "ms"
            },
            timeout=10
        ).json()["current"]

        return {
            "city": p["name"],
            "temp": r["temperature_2m"],
            "feels": r["apparent_temperature"],
            "wind": r["wind_speed_10m"],
            "hum": r["relative_humidity_2m"],
            "prec": 1 if r["precipitation"] > 0 else 0
        }, None

    except Exception:

        return None, "Не удалось получить погоду. Проверьте интернет и повторите."


# =========================
# РАБОТА С ГАРДЕРОБОМ
# =========================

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


# =========================
# ЗАГОЛОВОК
# =========================

st.title("🌤 WeatherWear")

st.caption(
    "Подбор образа по погоде из вашего собственного гардероба "
    "(алгоритм KNN)"
)

tab1, tab2 = st.tabs([
    "🌸 Подобрать образ",
    "👗 Мой гардероб"
])


# =========================
# ВКЛАДКА 2: МОЙ ГАРДЕРОБ
# =========================

with tab2:

    st.write(
        "Загрузите фото вещи, отметьте её тип, погоду и поводы. "
        "Вещи хранятся, пока открыта страница; "
        "чтобы не потерять их, сохраните гардероб в файл."
    )

    k = ss.up_key

    up = st.file_uploader(
        "Фото вещи",
        type=["jpg", "jpeg", "png", "webp"],
        key=f"up{k}"
    )

    if up:

        st.image(up, width=160)

        name = st.text_input(
            "Название (например, «Чёрное худи»)",
            key=f"nm{k}"
        )

        part = st.selectbox(
            "Тип вещи",
            PARTS,
            key=f"pt{k}"
        )

        classes = st.multiselect(
            "Для какой погоды",
            list(CLASS_NAMES),
            key=f"cl{k}",
            format_func=lambda c:
                f"{CLASS_NAMES[c]} ({CLASS_HINT[c]})"
        )

        occs = st.multiselect(
            "Для каких поводов",
            ALL,
            default=ALL,
            key=f"oc{k}"
        )

        if st.button("Добавить в гардероб", type="primary"):

            if not name.strip():

                st.error("Введите название вещи.")

            elif not classes or not occs:

                st.error("Выберите хотя бы одну погоду и один повод.")

            else:

                ss.wardrobe.append({
                    "name": name.strip(),
                    "part": part,
                    "classes": classes,
                    "occasions": occs,
                    "img": to_thumb(up)
                })

                ss.up_key += 1

                st.rerun()

    st.subheader(f"Мои вещи ({len(ss.wardrobe)})")

    cols = st.columns(3)

    for i, it in enumerate(ss.wardrobe):

        with cols[i % 3]:

            st.image(
                it["img"],
                caption=f"{it['name']} · {it['part']}"
            )

            if st.button("Удалить", key=f"del{i}"):

                ss.wardrobe.pop(i)

                st.rerun()

    if ss.wardrobe:

        data = json.dumps([
            {
                **i,
                "img": base64.b64encode(i["img"]).decode()
            }
            for i in ss.wardrobe
        ])

        st.download_button(
            "Сохранить гардероб в файл",
            data,
            "wardrobe.json",
            "application/json"
        )

    imp = st.file_uploader(
        "Восстановить гардероб из файла",
        type=["json"],
        key="imp"
    )

    if imp and st.button("Восстановить"):

        try:

            ss.wardrobe = [
                {
                    **i,
                    "img": base64.b64decode(i["img"])
                }
                for i in json.load(imp)
            ]

            st.rerun()

        except Exception:

            st.error("Файл повреждён или не подходит.")


# =========================
# ВКЛАДКА 1: ПОДБОР ОБРАЗА
# =========================

with tab1:

    mode = st.radio(
        "Откуда взять погоду?",
        ["По городу", "Ввести вручную"],
        horizontal=True
    )

    occasion = st.selectbox(
        "Повод",
        ALL
    )

    if mode == "По городу":

        city = st.text_input(
            "Город",
            value="Алматы",
            placeholder="Введите название города"
        )

        if st.button("Подобрать образ", type="primary"):

            ss.weather, err = get_weather(city)

            if err:
                st.error(err)

    else:

        c1, c2 = st.columns(2)

        t = c1.number_input(
            "Температура, °C",
            value=7.0,
            step=0.5
        )

        w = c2.number_input(
            "Ветер, м/с",
            value=6.0,
            min_value=0.0,
            step=0.5
        )

        h = c1.number_input(
            "Влажность, %",
            value=60,
            min_value=0,
            max_value=100
        )

        pr = c2.checkbox("Идут осадки")

        if st.button("Подобрать образ", type="primary"):

            ss.weather = {
                "city": "—",
                "temp": t,
                "feels": feels_like(t, w),
                "wind": w,
                "hum": h,
                "prec": int(pr)
            }

    # =========================
    # РЕЗУЛЬТАТ
    # =========================

    weather = ss.weather

    if weather:

        x = pd.DataFrame(
            [[
                weather["temp"],
                weather["feels"],
                weather["wind"],
                weather["hum"],
                weather["prec"]
            ]],
            columns=FEATURES
        )

        x_s = scaler.transform(x)

        cls = int(model.predict(x_s)[0])

        proba = model.predict_proba(x_s)[0]

        st.subheader(CLASS_NAMES[cls])

        st.write(
            f"{weather['city']}: "
            f"{weather['temp']:.1f} °C, "
            f"ощущается как {weather['feels']:.1f} °C, "
            f"ветер {weather['wind']:.1f} м/с, "
            f"влажность {weather['hum']:.0f} %, "
            f"осадки: {'да' if weather['prec'] else 'нет'}"
        )

        # Подбор одежды

        default = build_outfit(
            cls,
            occasion,
            WARDROBE
        )

        for part in PARTS:

            mine = [
                it for it in ss.wardrobe
                if (
                    it["part"] == part
                    and cls in it["classes"]
                    and occasion in it["occasions"]
                )
            ]

            if mine:

                names = [
                    it["name"]
                    for it in mine
                ]

                pick = st.selectbox(
                    part,
                    names,
                    key=f"pick_{part}_{cls}_{occasion}"
                )

                st.image(
                    mine[names.index(pick)]["img"],
                    width=160
                )

            elif part in default:

                note = (
                    " (в вашем гардеробе подходящей вещи нет)"
                    if ss.wardrobe else ""
                )

                st.markdown(
                    f"**{part}:** {default[part]}{note}"
                )

        # =========================
        # ОБЪЯСНЕНИЕ РАБОТЫ МОДЕЛИ
        # =========================

        with st.expander("Как модель выбрала образ"):

            st.write(
                "Алгоритм KNN сравнивает текущие погодные условия "
                "с похожими примерами из обучающей базы данных."
            )

            st.write(
                "Распределение голосов ближайших примеров:"
            )

            for c, p in zip(model.classes_, proba):

                if p > 0:

                    st.write(
                        f"• {CLASS_NAMES[int(c)]}: {p * 100:.0f}%"
                    )

            st.caption(
                "Проценты показывают распределение голосов модели, "
                "а не гарантированную вероятность правильного выбора."
            )

    # =========================
    # ИНФОРМАЦИЯ О МОДЕЛИ
    # =========================

    with st.expander("О модели"):

        st.write(
            f"Алгоритм: K-ближайших соседей (KNN)"
        )

        st.write(
            f"Количество соседей (k): {K}"
        )

        st.write(
            f"Точность на тестовой выборке: {ACC * 100:.1f}%"
        )

        st.write(
            "График точности модели при разных значениях k:"
        )

        st.line_chart(
            pd.Series(
                SCORES,
                name="Точность"
            )
        )




