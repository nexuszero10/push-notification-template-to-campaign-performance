# pyright: reportUndefinedVariable=false
import re

import pandas as pd
import plotly.express as px # type: ignore[reportMissingImports]
import plotly.graph_objects as go  # type: ignore[reportMissingImports]
import shap # type: ignore[reportMissingImports]

MODEL_DIR = ROOT_DIR / "models"

MAE_CONVERSION = 29323998
MAE_RATE = 0.0379

LENGTH_LABELS = ["short", "medium", "long"]
READABILITY = ["ari", "coleman_liau", "lix", "rix"]
FEATURE_ALIAS = {"character_sount_subject": "character_count_subject"}

EXAMPLES = {
    "Kosong": ("", "", ""),
    "Paket data": (
        "Cashback Rp15 Ribu untuk Beli Paket Data",
        "Halo ${name}, ada cashback untuk kamu!",
        "Beli paket data Telkomsel lewat BYOND by BSI minimal Rp50 ribu dan dapatkan cashback Rp15 ribu. "
        "Periode promo hingga 31 Desember. Yuk transaksi sekarang!",
    ),
    "Emas": (
        "Hadiah Emas Gratis untuk Pembelian Emas Pertamamu!",
        "Mulai investasi emas",
        "Lakukan pembelian emas pertama melalui BYOND by BSI dan raih hadiah emas 0,02 gram. Buka rekening emas sekarang.",
    ),
}

PDP_BEST = [
    ("uppercase_percentage_subject", "30,43%", "30,43%"),
    ("word_count_subject", "11 kata", "13 kata"),
    ("character_count_subject", "23 karakter", "66 karakter"),
    ("has_deadline_subject", "Ada", "Ada"),
    ("has_discount_subject", "Tidak ada", "Tidak ada"),
    ("has_money_subject", "Ada", "Ada"),
    ("sentence_count_body", "1 kalimat", "1 kalimat"),
    ("word_count_body", "38 kata", "38 kata"),
    ("exclamation_count_body", "4 tanda seru", "1 tanda seru"),
    ("placeholder_count_body", "1 placeholder", "4 placeholder"),
    ("list_item_count_body", "5 item list", "5 item list"),
    ("has_cta_body", "Tidak ada", "Tidak ada"),
    ("has_deadline_body", "Tidak ada", "Tidak ada"),
    ("has_discount_body", "Tidak ada", "Tidak ada"),
    ("has_personalization_body", "Ada", "Tidak ada"),
    ("has_money_body", "Tidak ada", "Tidak ada"),
]

POS_UNIGRAMS = ["pilih", "paket", "cashback", "pulsa", "kartu", "ribu", "top", "up", "qris", "wallet", "transaksi", "rp", "data", "promo", "bayar"]
NEG_UNIGRAMS = ["emas", "rekening", "gram", "hadiah", "cicil", "pertama", "program", "kode", "pembukaan", "sebesar", "investasi", "tidak", "langkahemasbsi", "gramasi", "berakhirnya"]
POS_BIGRAMS = ["paket data", "cashback rp", "rp ribu", "pulsa paket", "top up", "up wallet", "cashback biaya", "periode promo", "biaya admin", "yuk transaksi", "beli pulsa", "transaksi sekarang", "kartu debit", "untukmu cashback", "ribu untuk"]
NEG_BIGRAMS = ["emas pertama", "rekening emas", "transaksi emas", "pembelian emas", "hadiah emas", "cicil emas", "cashback emas", "pembukaan rekening", "investasi emas", "periode program", "emas lakukan", "emas gram", "emas sebesar", "program periode", "ketentuan program"]

DEADLINE_PATTERN = r"hari ini|hingga|terakhir|sampai|periode|berakhir|batas waktu|s\.d|s/d"
MONEY_PATTERN = r"rp\.?\s?\d|\bribu\b|\bjuta\b|\bmiliar\b"
DISCOUNT_PATTERN = r"\d+(?:[.,]\d+)?\s?%|cash\s?back|diskon|discount|potongan|hemat|gratis|bebas biaya|promo"
HTML_PATTERNS = [
    (r"(?is)<!--.*?-->", " "), (r"(?i)<!doctype\b[^>]*>", " "),
    (r"(?i)</?br\b[^>]*>", " "), (r"(?i)</?p\b[^>]*>", " "), (r"(?i)</?div\b[^>]*>", " "),
    (r"(?i)</?li\b[^>]*>", " "), (r"(?i)</?ul\b[^>]*>", " "), (r"(?i)</?ol\b[^>]*>", " "),
    (r"(?i)</?tr\b[^>]*>", " "), (r"(?i)</?td\b[^>]*>", " "), (r"(?i)</?table\b[^>]*>", " "),
    (r"(?i)</?b\b[^>]*>", ""), (r"(?i)</?strong\b[^>]*>", ""), (r"(?i)</?i\b[^>]*>", ""),
    (r"(?i)</?em\b[^>]*>", ""), (r"(?i)</?u\b[^>]*>", ""), (r"(?i)</?a\b[^>]*>", ""), (r"(?i)</?span\b[^>]*>", ""),
]


@st.cache_resource
def load_model():
    return joblib.load(MODEL_DIR / "model_final.joblib")


@st.cache_resource
def load_artifact(file_name):
    return joblib.load(ARTIFACT_DIR / file_name)


@st.cache_resource
def load_explainer(_rf_model):
    return shap.TreeExplainer(_rf_model)


def display_value(name, value):
    if name.startswith("has_"):
        return "Ada" if value == 1 else "Tidak ada"
    if name == "uppercase_percentage_subject":
        return fmt_num(value, 2) + "%"
    return fmt_num(value, 0) if float(value).is_integer() else fmt_num(value, 2)


def feature_group(name):
    if name in READABILITY:
        return "Keterbacaan"
    if name.startswith("svd_"):
        return "Representasi vektor"
    return "Struktural"


def shap_per_target(shap_raw, n_features):
    if isinstance(shap_raw, list):
        return [np.asarray(shap_raw[0])[0], np.asarray(shap_raw[1])[0]]
    arr = np.asarray(shap_raw)
    if arr.ndim == 3 and arr.shape[1] == n_features:
        return [arr[0, :, 0], arr[0, :, 1]]
    if arr.ndim == 3 and arr.shape[2] == n_features:
        return [arr[0, 0, :], arr[0, 1, :]]
    return None


def clean_body(raw_html):
    text = raw_html
    for pattern, replacement in HTML_PATTERNS:
        text = re.sub(pattern, replacement, text)
    for old, new in [("&nbsp;", " "), ("&#39;", "'"), ("&lt;", "<"), ("&#38;", "&"), ("&amp;", "&")]:
        text = text.replace(old, new)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_features(subject, body_html, body_clean, action_link, length_q1, length_q2):
    row = {}
    subject = subject.strip()
    row["word_count_subject"] = len(subject.split())
    row["character_count_subject"] = len(subject)
    row["uppercase_percentage_subject"] = len(re.findall(r"[A-Z]", subject)) / len(subject) * 100
    row["has_deadline_subject"] = int(re.search(DEADLINE_PATTERN, subject, re.IGNORECASE) is not None)
    row["has_money_subject"] = int(re.search(MONEY_PATTERN, subject, re.IGNORECASE) is not None)
    row["has_discount_subject"] = int(re.search(DISCOUNT_PATTERN, subject, re.IGNORECASE) is not None)

    n_words = len(body_clean.split())
    no_abbrev = re.sub(r"(?i)\b(?:dll|dsb|dst|no|tgl|hlm|rp|s\.d|yth|dr|ir|hj)\.", " ", body_clean)
    n_sentences = max(len(re.findall(r"[.!?]+(?=\s|$)", no_abbrev)), 1)

    row["sentence_count_body"] = n_sentences
    row["word_count_body"] = n_words
    row["length_category_body"] = 0 if n_words <= length_q1 else 1 if n_words <= length_q2 else 2
    row["placeholder_count_body"] = len(re.findall(r"\$\{[^}]*\}", body_html))
    row["list_item_count_body"] = len(re.findall(r"(?i)<li\b", body_html))
    row["exclamation_count_body"] = body_clean.count("!")
    row["has_deadline_body"] = int(re.search(DEADLINE_PATTERN, body_clean, re.IGNORECASE) is not None)
    row["has_personalization_body"] = int(re.search(r"\$\{[^}]*(?:name|nama)[^}]*\}", body_html, re.IGNORECASE) is not None)
    row["has_cta_body"] = int(action_link.strip() != "")
    row["has_money_body"] = int(re.search(MONEY_PATTERN, body_clean, re.IGNORECASE) is not None)
    row["has_discount_body"] = int(re.search(DISCOUNT_PATTERN, body_clean, re.IGNORECASE) is not None)

    n_long = len(re.findall(r"\b\w{7,}\b", body_clean))
    n_alnum = len(re.findall(r"[A-Za-z0-9]", body_clean))
    n_letters = len(re.findall(r"[A-Za-z]", body_clean))
    row["ari"] = 4.71 * (n_alnum / n_words) + 0.5 * (n_words / n_sentences) - 21.43
    row["coleman_liau"] = 0.0588 * (n_letters / n_words * 100) - 0.296 * (n_sentences / n_words * 100) - 15.8
    row["lix"] = n_words / n_sentences + 100 * (n_long / n_words)
    row["rix"] = n_long / n_sentences
    return row


def vector_text(body_clean):
    text = body_clean.lower()
    text = re.sub(r"\$\{[^}]*\}", " ", text)
    text = re.sub(r"['’]", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def prediction_page():
    st.header("Prediction & Explainability")
    note("Masukkan teks push notification untuk memprediksi number_of_conversion dan conversion_rate, lalu lihat fitur yang mendorong hasilnya.")

    try:
        model = load_model()
        feature_config = load_artifact("feature_config.joblib")
        feature_importance = load_artifact("feature_importance.joblib")
        bow_vectorizer = load_artifact("bow_vectorizer.joblib")
        tfidf_vectorizer = load_artifact("tfidf_vectorizer.joblib")
        svd_bow = load_artifact("svd_bow.joblib")
        svd_tfidf = load_artifact("svd_tfidf.joblib")
    except FileNotFoundError as err:
        st.error(f"File model atau artifact tidak ditemukan: {err.filename}. Pastikan folder models/ dan artifacts/ berada di samping app.py.")
        return

    if not hasattr(model, "regressor_"):
        st.error("models/model_final.joblib harus berupa best_estimator_ (TransformedTargetRegressor) hasil fitting, bukan RandomForest saja.")
        return

    rf_model = model.regressor_
    target_scaler = model.transformer_
    explainer = load_explainer(rf_model)

    required = ["feature_columns", "bow_components", "tfidf_components", "length_q1", "length_q2"]
    missing = [k for k in required if k not in feature_config]
    if missing:
        st.error(f"feature_config.joblib belum memuat: {', '.join(missing)}")
        st.code('"length_q1": float(df_model["word_count_body"].quantile(1/3)),\n'
                '"length_q2": float(df_model["word_count_body"].quantile(2/3)),', language="python")
        return

    feature_columns = list(feature_config["feature_columns"])
    n_bow = int(feature_config["bow_components"])
    n_tfidf = int(feature_config["tfidf_components"])
    length_q1 = float(feature_config["length_q1"])
    length_q2 = float(feature_config["length_q2"])

    if "Group" not in feature_importance.columns:
        feature_importance = feature_importance.copy()
        feature_importance["Group"] = feature_importance["Feature"].map(feature_group)

    left, right = st.columns([5, 4])
    with left:
        choice = st.selectbox("Muat contoh teks", list(EXAMPLES.keys()))
        example = EXAMPLES[choice]
        with st.form("prediction_form"):
            subject_in = st.text_input("Message subject", value=example[0], key=f"s_{choice}", placeholder="Contoh: Cashback Rp50 ribu untuk beli pulsa")
            title_in = st.text_input("Message title", value=example[1], key=f"t_{choice}", placeholder="Contoh: Halo ${name}, ada cashback untuk kamu!")
            content_in = st.text_area("Message content", value=example[2], key=f"c_{choice}", placeholder="Isi pesan notifikasi...", height=150)
            has_link = st.checkbox("Notifikasi memiliki action link (CTA)", value=True,
                                   help="has_cta_body pada data latih berasal dari kolom action_link, sehingga diisi manual di sini.")
            submitted = st.form_submit_button("Prediksi")
        st.caption("Subject wajib diisi; title atau content minimal salah satu. Tag HTML dan placeholder seperti &#36;{name} boleh dipakai.")

    if submitted:
        st.session_state["pn_input"] = {"subject": subject_in, "title": title_in, "content": content_in, "has_link": has_link}
    if "pn_input" not in st.session_state:
        with right:
            card("Hasil prediksi", "<p>Isi teks (atau pilih contoh), lalu klik <b>Prediksi</b>. Hasil akan tampil di sini.</p>", "accent", height=120)
        return

    data = st.session_state["pn_input"]
    subject, title, content = data["subject"], data["title"], data["content"]
    action_link = "link" if data["has_link"] else ""

    if subject.strip() == "":
        with right:
            st.warning("Message subject wajib diisi.")
        return
    if title.strip() == "" and content.strip() == "":
        with right:
            st.warning("Isi message title atau message content.")
        return

    body_html = title + " " + content
    body_clean = clean_body(body_html)
    if len(body_clean.split()) == 0:
        with right:
            st.warning("Body kosong setelah tag HTML dibersihkan. Isi title atau content dengan teks.")
        return

    row = extract_features(subject, body_html, body_clean, action_link, length_q1, length_q2)
    clean_tokens = vector_text(body_clean)

    bow_result = svd_bow.transform(bow_vectorizer.transform([clean_tokens]))
    tfidf_result = svd_tfidf.transform(tfidf_vectorizer.transform([clean_tokens]))
    for i in range(n_bow):
        row[f"svd_bow_{i + 1}"] = float(bow_result[0, i])
    for i in range(n_tfidf):
        row[f"svd_tfidf_{i + 1}"] = float(tfidf_result[0, i])

    for model_name, code_name in FEATURE_ALIAS.items():
        if model_name in feature_columns and model_name not in row:
            row[model_name] = row[code_name]

    absent = [n for n in feature_columns if n not in row]
    if absent:
        with right:
            st.error("Fitur hasil ekstraksi tidak sesuai dengan feature_columns model: " + ", ".join(absent))
        return

    X_row = pd.DataFrame([row])[feature_columns]

    pred = model.predict(X_row)
    pred_conversion = float(pred[0, 0])
    pred_rate = float(pred[0, 1])

    with right:
        st.markdown(f'<div class="result"><div class="kpi-label">number_of_conversion</div><div class="kpi-value">{fmt_num(pred_conversion)}</div>'
                    f'<div class="kpi-desc">MAE data uji ± {fmt_num(MAE_CONVERSION)}</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="result accent"><div class="kpi-label">conversion_rate</div><div class="kpi-value">{fmt_num(pred_rate * 100, 2)}%</div>'
                    f'<div class="kpi-desc">MAE data uji ± {fmt_num(MAE_RATE * 100, 2)} poin persen</div></div>', unsafe_allow_html=True)
        callout("R² data uji hanya 0,18 (number_of_conversion) dan 0,25 (conversion_rate), dan Mean CV R² negatif. Anggap hasil sebagai perkiraan pola, bukan angka pasti.")

    shap_raw = explainer.shap_values(X_row, check_additivity=False)
    shap_vectors = shap_per_target(shap_raw, len(feature_columns))
    if shap_vectors is None:
        st.error("Format output SHAP tidak sesuai dengan model multi-target.")
        return
    shap_original = [shap_vectors[t] * target_scaler.scale_[t] for t in range(2)]
    base_value = target_scaler.inverse_transform(np.asarray(explainer.expected_value).reshape(1, -1))[0]
    target_names = ["number_of_conversion", "conversion_rate"]
    row_values = X_row.iloc[0].to_numpy()

    idx_bow = [i for i, k in enumerate(feature_columns) if k.startswith("svd_bow_")]
    idx_tfidf = [i for i, k in enumerate(feature_columns) if k.startswith("svd_tfidf_")]
    idx_other = [i for i, k in enumerate(feature_columns) if not k.startswith("svd_")]

    def shap_table(t):
        v = shap_original[t]
        names = [feature_columns[i] for i in idx_other] + ["Bag of Words", "TF-IDF"]
        inputs = [float(row_values[i]) for i in idx_other] + [float(row_values[idx_bow].sum()), float(row_values[idx_tfidf].sum())]
        contrib = [float(v[i]) for i in idx_other] + [float(v[idx_bow].sum()), float(v[idx_tfidf].sum())]
        df = pd.DataFrame({"Fitur": names, "Input": inputs, "SHAP": contrib})
        df["abs"] = df["SHAP"].abs()
        return df.sort_values("abs", ascending=False).reset_index(drop=True)

    shap_tables = [shap_table(0), shap_table(1)]

    st.markdown("&nbsp;", unsafe_allow_html=True)
    tab_summary, tab_features, tab_mdi, tab_shap, tab_info = st.tabs(["Ringkasan", "Fitur Teks", "Feature Importance", "SHAP", "Info Model"])

    with tab_summary:
        section_label("Karakteristik teks dibandingkan dengan nilai fitur dengan prediksi tertinggi (PDP)")
        table(pd.DataFrame({
            "Fitur": [r[0] for r in PDP_BEST],
            "Teks Anda": [display_value(r[0], row[r[0]]) for r in PDP_BEST],
            "PDP tertinggi: number_of_conversion": [r[1] for r in PDP_BEST],
            "PDP tertinggi: conversion_rate": [r[2] for r in PDP_BEST],
        }))

        section_label("Kontribusi karakteristik teks (SHAP)")
        cols = st.columns(2)
        for t in range(2):
            df = shap_tables[t]
            up = df[df["SHAP"] > 0].head(3)["Fitur"].tolist()
            down = df[df["SHAP"] < 0].head(3)["Fitur"].tolist()
            with cols[t]:
                card(target_names[t], f"<p><b>Menaikkan:</b> {', '.join(up) if up else '-'}</p><p><b>Menurunkan:</b> {', '.join(down) if down else '-'}</p>",
                     "primary" if t == 0 else "accent", height=125)

        tokens = clean_tokens.split()
        bigram_set = {f"{a} {b}" for a, b in zip(tokens, tokens[1:])}
        token_set = set(tokens)
        section_label("Term pada teks yang berpengaruh berdasarkan proyeksi SHAP")
        c1, c2 = st.columns(2)
        with c1:
            card("Unigram positif", f"<p>{', '.join(k for k in POS_UNIGRAMS if k in token_set) or '-'}</p>", "primary", height=80)
            card("Bigram positif", f"<p>{', '.join(k for k in POS_BIGRAMS if k in bigram_set) or '-'}</p>", "primary", height=80)
        with c2:
            card("Unigram negatif", f"<p>{', '.join(k for k in NEG_UNIGRAMS if k in token_set) or '-'}</p>", "neg", height=80)
            card("Bigram negatif", f"<p>{', '.join(k for k in NEG_BIGRAMS if k in bigram_set) or '-'}</p>", "neg", height=80)

    with tab_features:
        feature_rows = []
        for name, value in row.items():
            if name.startswith("svd_") or name in FEATURE_ALIAS:
                continue
            if name == "length_category_body":
                shown = f"{LENGTH_LABELS[int(value)]} ({int(value)})"
            elif name.startswith("has_"):
                shown = str(int(value))
            else:
                shown = display_value(name, value)
            feature_rows.append({"Kelompok": feature_group(name), "Fitur": name, "Nilai": shown})
        table(pd.DataFrame(feature_rows))
        st.caption(f"Ditambah {n_bow} komponen SVD Bag of Words dan {n_tfidf} komponen SVD TF-IDF. "
                   f"Kategori panjang body: short hingga {fmt_num(length_q1, 1)} kata, medium hingga {fmt_num(length_q2, 1)} kata, selebihnya long.")

    with tab_mdi:
        note("MDI menunjukkan seberapa besar peran tiap fitur dalam model secara umum. Nilai input dihitung dari teks Anda.")
        top_n = st.slider("Jumlah fitur teratas", 5, 20, 10, key="slider_mdi")
        mdi = feature_importance.sort_values("Importance", ascending=False).head(top_n).copy()
        mdi["Input"] = mdi["Feature"].map(X_row.iloc[0].to_dict())
        group_colors = {"Struktural": COLOR_PRIMARY, "Keterbacaan": COLOR_ACCENT, "Representasi vektor": COLOR_DARK}
        c1, c2 = st.columns([3, 2])
        with c1:
            fig = px.bar(mdi.sort_values("Importance"), x="Importance", y="Feature", color="Group", orientation="h", color_discrete_map=group_colors)
            fig.update_yaxes(title=None)
            show_chart(fig, 90 + 30 * top_n)
        with c2:
            by_group = feature_importance.groupby("Group")["Importance"].sum().reset_index()
            fig = px.pie(by_group, names="Group", values="Importance", hole=0.5, color="Group", color_discrete_map=group_colors)
            fig.update_traces(textinfo="label+percent", showlegend=False)
            show_chart(fig, 300)
        with st.expander("Tabel"):
            table(mdi[["Feature", "Group", "Importance", "Input"]].round(4))

    with tab_shap:
        note("Waterfall menunjukkan bagaimana fitur menggeser prediksi dari nilai dasar (rata-rata prediksi model). "
             "Komponen Bag of Words dan TF-IDF dijumlahkan; rincian komponen beserta term penyusunnya ada di bawah grafik.")
        top_k = st.slider("Jumlah fitur pada waterfall", 5, 20, 10, key="slider_shap")
        sub_tabs = st.tabs(target_names)
        for t in range(2):
            with sub_tabs[t]:
                df = shap_tables[t]
                top, rest = df.head(top_k), df.iloc[top_k:]
                x, y, measure = ["Nilai dasar"], [base_value[t]], ["absolute"]
                for j in range(len(top)):
                    x.append(f"{top['Fitur'].iloc[j]} = {fmt_num(top['Input'].iloc[j], 2)}")
                    y.append(top["SHAP"].iloc[j])
                    measure.append("relative")
                if len(rest) > 0:
                    x.append(f"{len(rest)} fitur lainnya")
                    y.append(rest["SHAP"].sum())
                    measure.append("relative")
                x.append("Prediksi")
                y.append(base_value[t] + df["SHAP"].sum())
                measure.append("total")
                fig = go.Figure(go.Waterfall(x=x, y=y, measure=measure,
                                             increasing=dict(marker=dict(color=COLOR_PRIMARY)), decreasing=dict(marker=dict(color=COLOR_NEG)),
                                             totals=dict(marker=dict(color=COLOR_ACCENT)), connector=dict(line=dict(color=COLOR_GREY, width=1))))
                fig.update_layout(yaxis_title=target_names[t], showlegend=False)
                fig.update_xaxes(tickangle=-35)
                show_chart(fig, 460)

                decimals = 0 if t == 0 else 5
                up = df[df["SHAP"] > 0].head(5)
                down = df[df["SHAP"] < 0].sort_values("SHAP").head(5)
                c1, c2 = st.columns(2)
                for col, part, chip_html in [(c1, up, '<span class="chip">Kontribusi positif</span>'),
                                             (c2, down, '<span class="chip neg">Kontribusi negatif</span>')]:
                    with col:
                        st.markdown(chip_html, unsafe_allow_html=True)
                        if len(part):
                            table(pd.DataFrame({"Fitur": part["Fitur"], "Input": [fmt_num(v, 2) for v in part["Input"]],
                                                "SHAP": [fmt_num(v, decimals) for v in part["SHAP"]]}))
                        else:
                            st.caption("Tidak ada.")

                section_label("Komponen vektor paling berpengaruh beserta term penyusunnya")
                components = pd.DataFrame({"Komponen": [feature_columns[i] for i in idx_bow + idx_tfidf],
                                           "SHAP": [float(shap_original[t][i]) for i in idx_bow + idx_tfidf]})
                components["abs"] = components["SHAP"].abs()
                c1, c2 = st.columns(2)
                for col, prefix, vector_name in [(c1, "svd_bow_", "Bag of Words"), (c2, "svd_tfidf_", "TF-IDF")]:
                    part = components[components["Komponen"].str.startswith(prefix)].sort_values("abs", ascending=False).head(3)
                    with col:
                        st.markdown(f"**{vector_name}**")
                        table(pd.DataFrame({"Komponen": part["Komponen"].tolist(), "SHAP": [fmt_num(v, decimals) for v in part["SHAP"]],
                                            "Term penyusun": [term_html(k, 3) for k in part["Komponen"]]}), html_cols=["Term penyusun"])

        callout("SHAP menjelaskan pola yang dipelajari model dari data historis. Hasilnya tidak membuktikan bahwa mengubah teks akan mengubah konversi aktual.")

    with tab_info:
        note("Model dan artifact yang dimuat halaman ini.")
        params = rf_model.get_params()
        c1, c2 = st.columns(2)
        with c1:
            table(pd.DataFrame({
                "Item": ["File model", "Estimator", "Target", "Scaler target", "Jumlah fitur", "n_estimators", "max_depth", "max_features"],
                "Nilai": ["models/model_final.joblib", type(rf_model).__name__, "number_of_conversion, conversion_rate", type(target_scaler).__name__,
                          str(len(feature_columns)), str(params.get("n_estimators")), str(params.get("max_depth")), str(params.get("max_features"))],
            }))
        with c2:
            config_text = f"Daftar fitur, jumlah komponen, batas panjang (q1 {fmt_num(length_q1, 1)}, q2 {fmt_num(length_q2, 1)})"
            if "selected_variance" in feature_config:
                config_text += f", variansi SVD {feature_config['selected_variance']}"
            table(pd.DataFrame({
                "Artifact": ["bow_vectorizer", "tfidf_vectorizer", "svd_bow", "svd_tfidf", "feature_config", "feature_importance"],
                "Isi": [f"CountVectorizer, {fmt_num(len(bow_vectorizer.get_feature_names_out()))} term (unigram + bigram)",
                        f"TfidfVectorizer, {fmt_num(len(tfidf_vectorizer.get_feature_names_out()))} term (unigram + bigram)",
                        f"TruncatedSVD, {svd_bow.components_.shape[0]} komponen tersimpan, {n_bow} dipakai model",
                        f"TruncatedSVD, {svd_tfidf.components_.shape[0]} komponen tersimpan, {n_tfidf} dipakai model",
                        config_text, f"Tabel MDI, {len(feature_importance)} fitur"],
            }))
        if len(idx_bow) != n_bow or len(idx_tfidf) != n_tfidf:
            st.warning("Jumlah komponen SVD pada feature_columns tidak sama dengan feature_config.")


prediction_page()