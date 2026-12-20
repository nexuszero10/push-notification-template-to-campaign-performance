# pyright: reportUndefinedVariable=false
import pandas as pd
import plotly.express as px  # pyright: ignore[reportMissingImports]

st.header("Research Workflow")

MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
YEARS = ["2024", "2025", "2026"]
YEAR_COLORS = {"2024": COLOR_GREY, "2025": COLOR_PRIMARY, "2026": COLOR_ACCENT}


def load_optional_artifact(name):
    try:
        return joblib.load(ARTIFACT_DIR / name)
    except Exception:
        return None


def feature_group(name):
    if name in ["ari", "coleman_liau", "lix", "rix"]:
        return "Keterbacaan"
    if name.startswith("svd_"):
        return "Representasi vektor"
    return "Struktural"


def year_bar(values, title, fmt="%{text:,.0f}", y_title=None):
    df = pd.DataFrame({"Tahun": YEARS, "Nilai": values})
    fig = px.bar(df, x="Tahun", y="Nilai", text="Nilai", color="Tahun", color_discrete_map=YEAR_COLORS, title=title)
    fig.update_traces(texttemplate=fmt, textposition="outside", cliponaxis=False, showlegend=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=y_title, range=[0, max(values) * 1.2])
    show_chart(fig, 300)


def grouped_bar(categories, data, title, fmt="%{text:,.0f}", y_title=None):
    df = pd.DataFrame({"Kategori": categories, **data}).melt(id_vars="Kategori", var_name="Tahun", value_name="Nilai")
    fig = px.bar(df, x="Kategori", y="Nilai", color="Tahun", barmode="group", text="Nilai", color_discrete_map=YEAR_COLORS, title=title)
    fig.update_traces(texttemplate=fmt, textposition="outside", cliponaxis=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=y_title, range=[0, df["Nilai"].max() * 1.2])
    show_chart(fig, 320)


def monthly_line(data, title, y_title):
    df = pd.DataFrame({"Bulan": MONTHS, **data}).melt(id_vars="Bulan", var_name="Tahun", value_name="Nilai")
    fig = px.line(df, x="Bulan", y="Nilai", color="Tahun", markers=True, title=title, color_discrete_map=YEAR_COLORS)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title=y_title)
    show_chart(fig, 330)


stages = st.tabs(["Research Objective", "Data Collection", "EDA", "Data Preprocessing", "Feature Engineering", "Modeling & Evaluation", "Explainable AI"])

# ===================== 01. RESEARCH OBJECTIVE =====================
with stages[0]:
    stage_box(
        "Menentukan arah penelitian: mengaitkan karakteristik teks push notification dengan performa konversi di BYOND by BSI.",
        ["Mengidentifikasi celah: fitur teks umumnya dianalisis terpisah dan hanya dengan satu ukuran respons",
         "Merumuskan tiga pertanyaan penelitian beserta tujuannya",
         "Menetapkan dua target: number_of_conversion dan conversion_rate",
         "Menetapkan batasan data dan analisis (hanya pola dan asosiasi)",
         "Memilih Random Forest multi-target dengan MDI, SHAP, dan PDP"],
        ["Rumusan masalah", "Batasan masalah", "Definisi target", "Pemilihan metode"],
    )
    st.subheader("Hasil")
    table(pd.DataFrame({
        "Pertanyaan penelitian": ["Penerapan fitur struktural, keterbacaan, dan vektor secara bersama", "Karakteristik teks yang paling berkontribusi", "Perbedaan antar target"],
        "Tujuan": ["Menerapkan semua kelompok fitur dalam satu model multi-target", "Mengidentifikasi fitur dominan per target", "Membandingkan pola kontribusi pada kedua target"],
        "Metode": ["Feature engineering + Random Forest", "MDI dan SHAP", "SHAP per target dan PDP"],
        "Ditampilkan pada": ["Tahap 05–06", "Tahap 07: MDI, SHAP, Term", "Tahap 07: SHAP, PDP"],
    }))
    left, right = st.columns(2)
    with left:
        card("Batasan masalah", bullets([
            "Data historis 2024 sampai Agustus 2026",
            "Hanya BYOND Mobile Banking dan channel push notification",
            "Unit analisis id_pushnotif yang dipakai satu campaign",
            "Fitur: struktural, ARI, Coleman-Liau, Lix, Rix, Bag of Words, TF-IDF",
            "Hanya asosiasi, tanpa klaim sebab-akibat"]), "primary", height=200)
    with right:
        card("Definisi target", bullets([
            "<b>number_of_conversion</b>: nasabah yang bertransaksi setelah teridentifikasi sebagai leads",
            "<b>conversion_rate</b>: number_of_conversion dibanding number_of_delivered"]), "accent", height=200)

# ===================== 02. DATA COLLECTION =====================
with stages[1]:
    stage_box(
        "Mengambil data historis campaign dari database BSI dalam tiga representasi: metadata campaign, teks notifikasi, dan metrik performa.",
        ["Menentukan tabel sumber di database BSI",
         "Menulis raw query SQL di DBeaver untuk tiap representasi data",
         "Mengekspor hasil query ke CSV",
         "Mencatat dimensi dan atribut tiap dataset",
         "Mengidentifikasi kunci relasi antar dataset"],
        ["5 file CSV", "Kunci: id_pushnotif = template_code", "Kunci: id_campaign"],
    )
    st.subheader("Hasil")
    table(pd.DataFrame({
        "Dataset": ["pn_cm_id", "pn_template", "pn_metrik_2024", "pn_metrik_2025", "pn_metrik_2026_aug"],
        "Konten": ["Metadata push notification dan campaign", "Template pesan push notification", "Metrik performa 2024", "Metrik performa 2025", "Metrik performa 2026"],
        "Baris": [510, 570, 8861, 7928, 6777],
        "Kolom": [5, 8, 7, 7, 7],
    }))
    choice = st.selectbox("Skema dan sampel dataset", ["pn_cm_id", "pn_template", "pn_metrik (2024, 2025, 2026)"])
    left, right = st.columns(2)
    if choice == "pn_cm_id":
        with left:
            table(pd.DataFrame({
                "Kolom": ["id_campaign", "id_pushnotif", "campaign_nm", "campaign_type", "status_campaign"],
                "Tipe": ["Object"] * 5,
                "Deskripsi": ["Kode unik campaign", "Kode unik template yang dipakai campaign", "Nama campaign", "Kategori tujuan bisnis", "Status campaign"],
            }))
        with right:
            table(pd.DataFrame({
                "id_campaign": ["CP379", "CP423", "CP1156", "CP1239", "CP1373", "CP1061", "CP407"],
                "id_pushnotif": ["DDM_PN313", "DDM_PN345", "DDM_PN464", "DDM_PN535", "DDM_PN578", "DDM_PN385", "DDM_PN318"],
                "campaign_type": ["Boosting Usak E-channel", "Boosting Ureg E-channel", "Financing", "Funding", "Investment", "Engagement", "Awareness"],
            }))
    elif choice == "pn_template":
        with left:
            table(pd.DataFrame({
                "Kolom": ["template_code", "message_sender", "message_subject", "message_title", "message_content", "action_info", "action_link", "additional_info"],
                "Tipe": ["Object"] * 7 + ["Float"],
                "Deskripsi": ["Kode unik template", "Hampir sama dengan message_title", "Subjek singkat (preview notifikasi)", "Judul pesan",
                              "Isi lengkap pesan, sumber utama fitur teks", "Elemen call to action", "Tautan ke informasi campaign", "Seluruh nilai null"],
            }))
        with right:
            sample = {
                "template_code": "DDM_PN340",
                "message_sender": "Jajan Hemat dan Kenyang",
                "message_subject": "Jajan di Es Teler Kesayanganmu dan Dapatkan Cashback Hingga Rp 15 Ribu..",
                "message_title": "Jajan Hemat dan Kenyang",
                "action_info": "Informasi Promo",
                "action_link": "https://www.bankbsi.co.id/promo/jajan-hemat-di-es-teler-77",
                "additional_info": "NaN",
            }
            content = ("Hai, ${nama}!<BR><BR>Jajan hemat di seluruh gerai Es Teler 77 minimal belanja Rp 100 ribu pakai QRIS BYOND by BSI dan scan QRIS "
                       "di BSI EDC. Dapatkan cashback 10% (maksimal Rp 15 ribu)<BR><BR> <b>Periode promo: 1 Agustus 2024 - 31 Januari 2025</b><BR><BR> "
                       "#BYONDbyBSI<BR>#SemuaJadiMudah<BR><BR>Pemberitahuan privasi bisa diakses di website resmi Bank Syariah Indonesia :bankbsi.co.id/kebijakanprivacy/bsi")
            preview = html.escape(content[:110]).replace("$", "&#36;") + "…"
            rows = list(sample.items())
            rows.insert(4, ("message_content", f'<span style="color:#6B8282;">{preview}</span>'))
            table(pd.DataFrame({"Kolom": [k for k, _ in rows],
                                "Nilai": [v if k == "message_content" else html.escape(v).replace("$", "&#36;") for k, v in rows]}), html_cols=["Nilai"])
            with st.expander("Lihat message_content lengkap"):
                st.markdown('<div style="font-family:monospace;font-size:12.5px;line-height:1.6;white-space:pre-wrap;overflow-wrap:anywhere;color:#33494A;">'
                            + html.escape(content).replace("$", "&#36;") + "</div>", unsafe_allow_html=True)
    else:
        with left:
            table(pd.DataFrame({
                "Kolom": ["id_campaign", "number_of_leads", "number_of_delivered", "number_of_read", "number_of_conversion", "channel", "blast_date"],
                "Tipe": ["Object", "Int64", "Int64", "Int64", "Int64", "Object", "Date"],
                "Deskripsi": ["Kode unik campaign", "Target penerima", "Notifikasi terkirim", "Notifikasi dibaca", "Pengguna yang berkonversi", "Kanal pengiriman (PUSH NOTIF)", "Tanggal kirim"],
            }))
        with right:
            table(pd.DataFrame({
                "id_campaign": ["CP019", "CP105", "CP105"], "leads": [20900072, 3538429, 2166849],
                "delivered": [17583478, 3130767, 0], "conversion": [18001, 3215, 0],
                "blast_date": ["22-08-2024", "21-07-2024", "18-11-2024"],
            }))
            st.caption("Baris ketiga memiliki delivered = 0, sehingga conversion rate tidak dapat dihitung.")

# ===================== 03. EDA =====================
with stages[2]:
    stage_box(
        "Mengindentifikasi distribusi dan insight data sebelum preprocessing serta mengecek data sebelum tahapan preprocessing",
        ["Metadata campaign: campaign_type, status, dan penggunaan ulang template",
         "Template: missing value, kesamaan sender dan title, CTA, placeholder, tag HTML, dan HTML entity",
         "Blast: jumlah per tahun, per bulan, per campaign, weekday vs weekend, dan payday",
         "Number of conversion dan conversion rate: per tahun, per bulan, 10 campaign teratas, weekday vs weekend, dan payday vs regular day",
         "Funnel: zero delivered dan zero reads, kemunculan campaign antar tahun, efisiensi konversi per blast, korelasi indikator, dan conversion rate per kelompok jumlah leads",         
         "Memeriksa kualitas data tiap dataset: dimensi, missing value, duplikasi baris, tipe data, data irrelevnt, dan data tidak tersetrukutr"],
        ["Insight data sebelum training dan preprocessing", "Problem pada setiap daatset", "Metode preprocessing handling sesuai hasil checking dan konteks"],
    )
    eda = st.tabs(["Metadata Campaign", "Template", "Blast", "Number of Conversion", "Conversion Rate", "Funnel & Efisiensi", "Kualitas Data"])

    with eda[0]:
        left, right = st.columns(2)
        with left:
            hbar(pd.DataFrame({"campaign_type": ["Boosting Usak E-channel", "Engagement", "Financing", "Investment", "Awareness", "Funding", "Boosting Ureg E-channel"],
                               "jumlah": [230, 86, 76, 52, 31, 22, 13]}), "jumlah", "campaign_type", COLOR_PRIMARY, 320, "Distribusi campaign type (510 record)")
        with right:
            df = pd.DataFrame({"status": ["Live", "End"], "jumlah": [506, 4]})
            fig = px.pie(df, names="status", values="jumlah", hole=0.55, color="status", title="Status campaign",
                         color_discrete_map={"Live": COLOR_PRIMARY, "End": COLOR_ACCENT})
            fig.update_traces(textinfo="label+value+percent", showlegend=False)
            show_chart(fig, 320)
        section_label("Cross tabulation status vs campaign type")
        table(pd.DataFrame({
            "campaign_type": ["Awareness", "Boosting Ureg E-channel", "Boosting Usak E-channel", "Engagement", "Financing", "Funding", "Investment", "Total"],
            "End": [0, 2, 2, 0, 0, 0, 0, 4], "Live": [31, 11, 228, 86, 76, 22, 52, 506], "Total": [31, 13, 230, 86, 76, 22, 52, 510],
        }))
        left, right = st.columns(2)
        with left:
            df = pd.DataFrame({"campaign": ["2", "3", "4", "5", "6"], "template": [23, 1, 3, 3, 2]})
            fig = px.bar(df, x="campaign", y="template", text="template", color_discrete_sequence=[COLOR_ACCENT], title="Template yang dipakai lebih dari satu campaign")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_xaxes(title="Jumlah campaign per template")
            fig.update_yaxes(title="Jumlah template", range=[0, 27])
            show_chart(fig, 320)
        with right:
            card("Temuan", bullets([
                "Boosting Usak E-channel mendominasi (230 record, 45%). USAK = nasabah yang sudah aktivasi dan bertransaksi; UREG = baru mendaftar.",
                "Hampir seluruh campaign berstatus Live (506 atau 99,2%); hanya 4 berstatus End, dari Boosting Ureg dan Usak.",
                "32 id_pushnotif dipakai di lebih dari satu campaign (one-to-many), dua di antaranya (DDM_PN647, DDM_PN651) dipakai 6 kali.",
                "Hanya template yang dipakai satu campaign yang dianalisis, agar metrik dapat dikaitkan ke satu teks."]), "primary", height=320)

    with eda[1]:
        left, right = st.columns(2)
        with left:
            hbar(pd.DataFrame({"kolom": ["additional_info", "action_info", "action_link", "message_subject", "template_code", "message_sender", "message_title", "message_content"],
                               "kosong": [570, 359, 354, 2, 0, 0, 0, 0]}), "kosong", "kolom", COLOR_NEG, 320, "Missing value per kolom (570 baris)")
        with right:
            df = pd.DataFrame({"kategori": ["Sama persis", "Berbeda"], "jumlah": [555, 15]})
            fig = px.pie(df, names="kategori", values="jumlah", hole=0.55, color="kategori", title="message_sender vs message_title",
                         color_discrete_map={"Sama persis": COLOR_PRIMARY, "Berbeda": COLOR_ACCENT})
            fig.update_traces(textinfo="label+value", showlegend=False)
            show_chart(fig, 320)
        left, right = st.columns(2)
        with left:
            hbar(pd.DataFrame({"indikator": ["Tanpa CTA", "Lengkap (link dan info)", "Hanya link"], "jumlah": [354, 211, 5]}),
                 "jumlah", "indikator", COLOR_PRIMARY, 260, "Distribusi call to action")
        with right:
            hbar(pd.DataFrame({"placeholder": ["name", "nama", "date", "kuota", "merchant", "hadiah", "kode", "amount", "nama_nasabah", "total"],
                               "jumlah": [370, 61, 14, 12, 9, 7, 7, 5, 5, 4]}), "jumlah", "placeholder", COLOR_ACCENT, 340, "Placeholder ${...} teratas")
        left, right = st.columns(2)
        with left:
            hbar(pd.DataFrame({"tag": ["br", "b", "p", "li", "td", "i", "div", "strong", "BR", "tr", "ul", "a", "ol", "span", "table"],
                               "jumlah": [6711, 1539, 970, 709, 230, 168, 160, 141, 115, 106, 96, 92, 66, 28, 26]}), "jumlah", "tag", COLOR_PRIMARY, 420, "Tag HTML teratas")
        with right:
            hbar(pd.DataFrame({"entity": [e.replace("&", "&amp;") for e in ["&#39;", "&#38;", "&amp;", "&nbsp;", "&lt;", "&quot;", "&gt;"]], "jumlah": [69, 44, 37, 30, 9, 6, 6]}),
                 "jumlah", "entity", COLOR_ACCENT, 300, "HTML entity")
            card("Temuan", bullets([
                "additional_info seluruhnya kosong dan message_sender hampir selalu sama dengan message_title, sehingga keduanya dibuang.",
                "Sebagian besar template tidak memiliki CTA (354 dari 570).",
                "Placeholder nama penerima paling sering dipakai (name 370, nama 61).",
                "Konten penuh tag HTML (br 6.711 kali) dan entity, sehingga perlu dibersihkan sebelum ekstraksi fitur."]), "primary")

    with eda[2]:
        left, right = st.columns(2)
        with left:
            year_bar([8861, 7928, 6777], "Total blast per tahun")
        with right:
            hbar(pd.DataFrame({"campaign": ["CP1146", "CP1147", "CP1148", "CP1149", "CP1160", "CP1216", "CP1224", "CP1217", "CP1215", "CP1218"],
                               "blast": [457, 452, 445, 442, 419, 386, 382, 379, 378, 373]}), "blast", "campaign", COLOR_PRIMARY, 300, "10 campaign dengan blast terbanyak")
        monthly_line({"2024": [None, None, 552, 570, 558, 880, 949, 1111, 1084, 1035, 1104, 1018],
                      "2025": [624, 91, 171, 178, 313, 337, 788, 1091, 1080, 986, 1123, 1146],
                      "2026": [812, 699, 968, 916, 736, 910, 899, 837, None, None, None, None]}, "Jumlah blast per bulan", "Blast")
        left, right = st.columns(2)
        with left:
            grouped_bar(["Weekday", "Weekend"], {"2024": [6350, 2511], "2025": [5889, 2039], "2026": [4943, 1834]}, "Blast: weekday vs weekend")
        with right:
            grouped_bar(["Payday (25–3)", "Regular day"], {"2024": [2710, 6151], "2025": [2423, 5505], "2026": [2234, 4543]}, "Blast: payday vs regular day")
        callout("Data 2024 dimulai Maret. Blast tertinggi: Agustus 2024 (1.111), Desember 2025 (1.146), Maret 2026 (968); terendah Februari 2025 (91). "
                "Sekitar 72–73% blast dikirim di hari kerja dan sekitar 30% di periode payday. Campaign dengan blast terbanyak berasal dari 2025–2026.")

    with eda[3]:
        left, right = st.columns(2)
        with left:
            year_bar([8759.1, 7376.6, 1923.7], "Total number of conversion per tahun (juta)", "%{text:,.1f}")
        with right:
            hbar(pd.DataFrame({"campaign": ["CP303", "CP1233", "CP1232", "CP335", "CP375", "CP999", "CP1212", "CP1004", "CP1431", "CP091"],
                               "juta": [1231.9, 1159.6, 1120.5, 940.1, 880.9, 680.1, 668.6, 643.9, 481.2, 442.0]}), "juta", "campaign", COLOR_PRIMARY, 300,
                 "10 campaign dengan konversi terbanyak (juta)", "%{text:,.1f}")
        monthly_line({"2024": [None, None, 72.2, 180.1, 190.5, 397.8, 651.4, 770.8, 2835.4, 1667.1, 1401.0, 592.7],
                      "2025": [1895.6, 281.3, 219.8, 194.4, 69.5, 149.5, 364.4, 1012.7, 646.3, 625.5, 866.1, 1051.4],
                      "2026": [477.3, 221.0, 392.5, 182.8, 261.1, 159.0, 113.0, 117.0, None, None, None, None]}, "Number of conversion per bulan (juta)", "Juta")
        left, right = st.columns(2)
        with left:
            grouped_bar(["Weekday", "Weekend"], {"2024": [6927.2, 1831.9], "2025": [6023.5, 1353.0], "2026": [1466.7, 457.0]},
                        "Konversi: weekday vs weekend (juta)", "%{text:,.0f}")
        with right:
            grouped_bar(["Payday (25–3)", "Regular day"], {"2024": [1414.7, 7344.4], "2025": [2999.8, 4376.8], "2026": [782.1, 1141.6]},
                        "Konversi: payday vs regular day (juta)", "%{text:,.0f}")
        hbar(pd.DataFrame({"campaign_type": ["Boosting Usak E-channel", "Funding", "Investment", "Financing", "Boosting Ureg E-channel", "Awareness", "Engagement"],
                           "juta": [8033.7, 223.3, 49.5, 21.0, 19.0, 0.0, 0.0]}), "juta", "campaign_type", COLOR_ACCENT, 300, "Total konversi per campaign type (juta)", "%{text:,.1f}")
        callout("Total konversi turun dari 8,76 miliar (2024) ke 7,38 miliar (2025); 2026 baru 1,92 miliar sampai Agustus. Puncak bulanan: September 2024 (2,84 miliar) "
                "dan Januari 2025 (1,90 miliar). Konversi hampir seluruhnya berasal dari Boosting Usak E-channel; Awareness dan Engagement tidak mencatat konversi.")

    with eda[4]:
        left, right = st.columns(2)
        with left:
            year_bar([5.13, 3.66, 3.78], "Conversion rate per tahun (%)", "%{text:.2f}%")
        with right:
            hbar(pd.DataFrame({"campaign": ["CP375", "CP1431", "CP335", "CP1993", "CP1478", "CP1716", "CP1469", "CP303", "CP1432", "CP660"],
                               "persen": [74.78, 60.30, 52.43, 52.37, 51.24, 51.22, 48.57, 46.24, 45.15, 44.21]}), "persen", "campaign", COLOR_ACCENT, 300,
                 "10 campaign dengan conversion rate tertinggi (%)", "%{text:.2f}")
        monthly_line({"2024": [None, None, 0.61, 2.23, 5.21, 1.42, 3.33, 3.21, 11.53, 8.49, 10.89, 3.25],
                      "2025": [8.15, 2.28, 1.37, 1.34, 0.63, 1.60, 1.31, 6.66, 3.63, 3.74, 4.96, 5.21],
                      "2026": [4.96, 3.36, 4.21, 2.31, 4.52, 3.16, 2.84, 4.38, None, None, None, None]}, "Conversion rate per bulan (%)", "%")
        left, right = st.columns(2)
        with left:
            grouped_bar(["Weekday", "Weekend"], {"2024": [4.92, 6.12], "2025": [3.50, 4.52], "2026": [3.47, 5.34]}, "Conversion rate: weekday vs weekend (%)", "%{text:.2f}")
        with right:
            grouped_bar(["Payday (25–3)", "Regular day"], {"2024": [2.97, 5.97], "2025": [4.24, 3.34], "2026": [5.01, 3.24]}, "Conversion rate: payday vs regular day (%)", "%{text:.2f}")
        callout("Pada EDA, conversion rate dihitung sebagai konversi dibagi leads. Rate tertinggi 2024 (5,13%), lalu turun di 2025 (3,66%) dan 2026 (3,78%). "
                "Puncak bulanan menurun tiap tahun: 11,53% (September 2024), 8,15% (Januari 2025), 4,96% (Januari 2026). "
                "Weekend selalu lebih tinggi dari weekday, sedangkan payday lebih tinggi pada 2025 dan 2026 tetapi lebih rendah pada 2024.")

    with eda[5]:
        k = st.columns(4)
        k[0].metric("Leads", "423,3 M")
        k[1].metric("Delivered", "313,6 M")
        k[2].metric("Reads", "1,39 M")
        k[3].metric("Conversion", "18,06 M")
        st.caption("Total 2024–2026 (M = miliar). Number of reads jauh lebih kecil dari conversion, sehingga reads tidak dipakai sebagai target maupun fitur.")
        left, right = st.columns(2)
        with left:
            grouped_bar(["Zero delivered", "Zero reads"], {"2024": [1225, 1543], "2025": [479, 5606], "2026": [955, 3152]}, "Event blast dengan zero delivered dan zero reads")
        with right:
            hbar(pd.DataFrame({"kategori": ["Zero delivered", "Zero reads", "Zero conversion"], "campaign": [16, 209, 208]}),
                 "campaign", "kategori", COLOR_NEG, 320, "Campaign (agregat 2024–2026) dengan nilai nol")
        left, right = st.columns(2)
        with left:
            df = pd.DataFrame({"tahun": ["1 tahun", "2 tahun"], "campaign": [488, 122]})
            fig = px.bar(df, x="tahun", y="campaign", text="campaign", color_discrete_sequence=[COLOR_PRIMARY], title="Kemunculan campaign lintas tahun")
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_xaxes(title=None)
            fig.update_yaxes(range=[0, 560], title=None)
            show_chart(fig, 300)
        with right:
            df = pd.DataFrame({"bucket": ["Small", "Medium", "Large", "Mega"], "rate": [4.69, 3.26, 4.49, 5.82]})
            fig = px.bar(df, x="bucket", y="rate", text="rate", color_discrete_sequence=[COLOR_ACCENT], title="Rata-rata conversion rate per ukuran leads (kuartil)")
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
            fig.update_xaxes(title=None)
            fig.update_yaxes(range=[0, 7], title="%")
            show_chart(fig, 300)
        left, right = st.columns(2)
        with left:
            hbar(pd.DataFrame({"campaign": ["CP375", "CP303", "CP999", "CP313", "CP414", "CP415", "CP335", "CP348", "CP1249", "CP1063"],
                               "juta": [880.9, 410.6, 340.0, 219.9, 182.2, 180.5, 104.5, 97.6, 96.6, 88.1]}), "juta", "campaign", COLOR_PRIMARY, 320,
                 "Efisiensi terbaik: konversi per blast (juta)", "%{text:,.1f}")
        with right:
            hbar(pd.DataFrame({"campaign": ["CP1211", "CP1222", "CP1220", "CP369", "CP075", "CP104", "CP100", "CP106", "CP064", "CP1225"],
                               "blast": [349, 347, 325, 321, 289, 286, 284, 282, 272, 272]}), "blast", "campaign", COLOR_NEG, 320,
                 "Efisiensi terburuk: blast ≥ 10 dengan konversi rendah atau nol")
        delta = pd.DataFrame({
            "campaign": ["CP1212", "CP1431", "CP091", "CP232", "CP1226", "CP098", "CP1233", "CP233", "CP1232", "CP102",
                         "CP1159", "CP440", "CP1240", "CP1479", "CP442", "CP672", "CP671", "CP670", "CP445", "CP448"],
            "selisih": [-603.4, -390.3, -373.4, -326.9, -315.2, -302.9, -257.8, -245.6, -237.8, -234.6, 2.1, 2.7, 5.6, 5.7, 8.3, 9.7, 19.2, 23.1, 63.4, 83.8]})
        delta["arah"] = delta["selisih"].map(lambda v: "Kenaikan" if v >= 0 else "Penurunan")
        fig = px.bar(delta, x="selisih", y="campaign", orientation="h", color="arah", text="selisih", title="Perubahan konversi campaign yang muncul dua tahun berturut-turut (juta)",
                     color_discrete_map={"Kenaikan": COLOR_PRIMARY, "Penurunan": COLOR_NEG})
        fig.update_traces(texttemplate="%{text:+,.1f}", textposition="outside", cliponaxis=False)
        fig.update_yaxes(title=None, categoryorder="total ascending")
        fig.update_xaxes(title=None, range=[-720, 160])
        show_chart(fig, 560)
        left, right = st.columns(2)
        with left:
            section_label("Korelasi indikator funnel (agregat per campaign)")
            names = ["leads", "delivered", "reads", "conversion", "conv_rate"]
            corr = pd.DataFrame([[1.00, 0.91, 0.33, 0.31, -0.01], [0.91, 1.00, 0.24, 0.30, 0.00], [0.33, 0.24, 1.00, 0.23, 0.06],
                                 [0.31, 0.30, 0.23, 1.00, 0.49], [-0.01, 0.00, 0.06, 0.49, 1.00]], index=names, columns=names)
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=["#FFFFFF", COLOR_PRIMARY], zmin=-0.1, zmax=1)
            fig.update_layout(coloraxis_showscale=False)
            show_chart(fig, 340)
        with right:
            section_label("Delivery rate dan read rate per campaign (%)")
            table(pd.DataFrame({"Statistik": ["Mean", "Std", "Min", "Q1", "Median", "Q3", "Max"],
                                "Delivery rate": ["82,90", "24,99", "0,00", "74,00", "95,57", "100,00", "100,00"],
                                "Read rate": ["0,77", "4,22", "0,00", "0,00", "0,35", "0,72", "100,00"]}))
            hbar(pd.DataFrame({"campaign": ["CP375", "CP1431", "CP335", "CP1993", "CP1478", "CP1716", "CP303", "CP660", "CP1541", "CP1228"],
                               "persen": [74.78, 60.30, 52.43, 52.37, 51.24, 51.22, 46.24, 44.21, 43.53, 41.13]}), "persen", "campaign", COLOR_ACCENT, 300,
                 "Conversion rate tertinggi (leads ≥ 100.000)", "%{text:.2f}")
        callout("Sebagian besar campaign hanya muncul di satu tahun (488 dari 610). Jumlah leads dan delivered sangat berkorelasi (0,91), tetapi conversion_rate hampir tidak "
                "berkorelasi dengan volume leads (−0,01); korelasi tertingginya dengan number_of_conversion (0,49). Banyak campaign dengan blast ratusan kali tetap "
                "berkonversi rendah, dan 16 campaign memiliki delivered = 0.")

    with eda[6]:
        table(pd.DataFrame({
            "Dataset": ["pn_cm_id", "pn_cm_id", "pn_cm_id", "pn_template", "pn_template", "pn_template", "pn_metrik_2024", "pn_metrik_2025, 2026", "id_pushnotif dan id_campaign"],
            "Temuan": ["7 missing value pada id_campaign", "503 id_campaign unik dan 454 id_pushnotif unik dari 510 baris; 7 campaign type; 2 status",
                       "2 id_pushnotif tidak terstruktur (beberapa kode dalam satu sel)", "540 template_code unik dari 570 baris", "35 duplikat pada message_content",
                       "60 duplikat pada template_code", "5 campaign dengan leads = 0", "Tidak ada missing value maupun duplikasi",
                       "32 id_pushnotif dipakai lebih dari satu campaign"],
            "Penanganan": ["Baris dihapus", "Hanya informasi", "Dipecah dengan explode", "Hanya informasi", "Dipilih sesuai konteks campaign", "Dipilih sesuai konteks campaign",
                           "Baris dihapus", "Tidak perlu", "Hanya template dengan satu campaign yang dipertahankan"],
        }))

# ===================== 04. DATA PREPROCESSING =====================
with stages[3]:
    stage_box(
        "Menyusun satu dataset yang digunakan untuk pemodelan.",
        ["<b>Selection:</b> memilih atribut yang relevan",
         "<b>Cleaning:</b> menangani missing value, duplikasi, format tidak terstruktur, dan baris tidak relevan, kardinalitas campaign, nilai irrelevent",
         "<b>Integration:</b> agregasi metrik 3 tahun per campaign, lalu join dengan metadata campaign dan template push notification",
        ],
        ["Dataset cleaned" , "Atribut untuk tahap feature engineering"],
    )
    st.subheader("Hasil")
    section_label("1. Data Selection")
    table(pd.DataFrame({
        "Dataset": ["pn_cm_id", "pn_cm_id", "pn_template", "pn_template", "pn_metrik", "pn_metrik", "pn_metrik"],
        "Atribut": ["id_campaign, id_pushnotif", "campaign_nm, campaign_type, status_campaign", "message_subject, message_title, message_content",
                    "message_sender, additional_info", "id_campaign, blast_date, number_of_leads, number_of_delivered, number_of_conversion", "number_of_reads", "channel"],
        "Keputusan": ["Dipakai", "Dibuang", "Dipakai", "Dibuang", "Dipakai", "Dibuang", "Dibuang"],
        "Alasan": ["Foreign key untuk integrasi dan agregasi", "Analisis difokuskan pada teks push notification", "Sumber fitur struktural, keterbacaan, dan vektor",
                   "message_sender mirip message_title; additional_info seluruhnya null", "delivered dan conversion membentuk conversion_rate; blast_date membatasi periode",
                   "Tidak dipakai sebagai target maupun fitur", "Seluruh nilainya sama"],
    }))
    section_label("2. Data Cleaning")
    table(pd.DataFrame({
        "Dataset": ["pn_cm_id", "pn_template", "pn_metrik_2024", "pn_metrik_2025, 2026"],
        "Penanganan": ["Hapus id_campaign kosong, handle id_pushnotif tidak terstruktur dengan explode, menysesuaikan konteks dengan template_code",
                       "Hapus duplikat penuh; pilih template berdasarkan kelengkapan elemen, konteks campaign, subject, title, action link, drop template A/B testing",
                       "Hapus 5 baris dengan leads = 0", "Tidak diperlukan"],
        "Baris sebelum": ["510", "570", "8.861", "-"],
        "Baris sesudah": ["507", "548", "8.856", "-"],
    }))
    section_label("Data Integration")
    left, right = st.columns([3, 2])
    with left:
        table(pd.DataFrame({
            "Langkah": ["1", "2", "3", "4", "5", "6", "7", "8"],
            "Proses": ["Agregasi dengan sum pada number of leads dan number of conversion berdasarkan id_campaign pada pn_metrik", "Concat pn_metrik 2024 - 2026",
                       "Agregasi kembali dengan sum number of leads dan number of conversion berdasarkan id_campaign", "Inner join pn_cm_id dan pn_template pada id_pushnotif",
                       "Join dengan metrik pada id_campaign", "Drop 74 campaign dengan kardinalitas lebih dari satu template push notification",
                       "Drop duplikat id_campaign", "Drop 12 baris dengan delivered = 0"],
            "Baris": ["169 (2024), 295 (2025), 268 (2026)", "732", "610", "499", "417", "343", "337", "325"],
        }))
    with right:
        df = pd.DataFrame({
            "step": ["Agregasi per tahun", "Concat 2024 - 2026", "Agregasi ulang", "Join campaign x template",
                     "Join metrik", "Drop kardinalitas > 1", "Drop duplikat id_campaign", "Drop delivered = 0"],
            "rows": [732, 732, 610, 499, 417, 343, 337, 325],
            "label": ["169+295+268", "732", "610", "499", "417", "343", "337", "325"],
        })
        fig = px.bar(df.assign(step=df["step"].map(lambda t: wrap_text(t, 16))), x="rows", y="step", orientation="h", text="label",
                     color_discrete_sequence=[COLOR_ACCENT], title="Jumlah baris setelah tiap langkah")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_yaxes(autorange="reversed", title=None)
        fig.update_xaxes(range=[0, 1180], title=None)
        show_chart(fig, 508)
    callout("<b>Dataset akhir: 325 baris.</b> Setiap baris adalah satu template push notification yang terhubung ke satu campaign beserta metrik konversinya.")

# ===================== 05. FEATURE ENGINEERING =====================
with stages[4]:
    stage_box(
        "Mengubah teks menjadi angka dari message_subject (preview notifikasi) dan gabungan message_title + message_content (body).",
        ["Membersihkan tag HTML, entitas, dan karakter kontrol pada body",
         "Mengekstrak fitur struktural dari subject dan body",
         "Menghitung empat indeks keterbacaan pada body",
         "Membentuk Bag of Words dan TF-IDF (unigram + bigram), lalu mereduksi dengan TruncatedSVD",
         "Menentukan jumlah komponen SVD dengan cumulative explained variance, K-Fold, dan Repeated K-Fold",
         "Menghitung target conversion_rate"],
        ["45 fitur model", "dataset_feature_engineering_result.csv", "Vectorizer dan SVD tersimpan sebagai artifact"],
    )
    k = st.columns(4)
    k[0].metric("Fitur struktural", "17", help="6 subject + 11 body")
    k[1].metric("Indeks keterbacaan", "4", help="ARI, Coleman-Liau, Lix, Rix")
    k[2].metric("Komponen BoW", "6")
    k[3].metric("Komponen TF-IDF", "18")

    st.subheader("Hasil")
    section_label("1. Pembersihan teks body")
    table(pd.DataFrame({
        "Proses": ["Hapus komentar dan tag", "Ganti tag pemisah (br, p, div, li, ul, ol, tr, td, table) dengan spasi", "Hapus tag format (b, strong, i, em, u, a, span)",
                   "Kembalikan entitas HTML (&nbsp;, &amp;, &lt;)", "Hapus karakter kontrol dan rapikan spasi"],
        "Alasan": ["Tag bukan isi pesan", "Menjaga batas kata dan kalimat", "Tidak mengubah batas kata", "Teks terbaca seperti tampilan sebenarnya", "Jumlah kata dan kalimat akurat"],
    }))
    section_label("2. Fitur struktural")
    left, right = st.columns(2)
    with left:
        table(pd.DataFrame({
            "Fitur subject": ["word_count_subject", "character_count_subject", "uppercase_percentage_subject", "has_deadline_subject", "has_money_subject", "has_discount_subject"],
            "Definisi": ["Jumlah kata", "Jumlah karakter", "Persentase huruf kapital terhadap jumlah karakter subject", "Ada pola batas waktu atau periode",
                         "Ada pola nominal uang (Rp, ribu, juta)", "Ada tanda % atau kata cashback, diskon, promo"],
        }))
    with right:
        table(pd.DataFrame({
            "Fitur body": ["sentence_count_body", "word_count_body", "length_category_body", "placeholder_count_body", "list_item_count_body", "exclamation_count_body",
                           "has_deadline_body", "has_personalization_body", "has_cta_body", "has_money_body", "has_discount_body"],
            "Definisi": ["Jumlah kalimat (singkatan baku diabaikan)", "Jumlah kata", "short / medium / long dari tertil jumlah kata", "Jumlah placeholder dinamis", "Jumlah tag &lt;li&gt;",
                         "Jumlah tanda seru", "Ada pola batas waktu", "Ada placeholder nama penerima", "Ada action link", "Ada pola nominal uang", "Ada pola diskon atau cashback"],
        }), html_cols=["Definisi"])
    section_label("3. Indeks keterbacaan")
    table(pd.DataFrame({
        "Indeks": ["ARI", "Coleman-Liau", "Lix", "Rix"],
        "Dasar perhitungan": ["Karakter per kata dan kata per kalimat", "Huruf per 100 kata dan kalimat per 100 kata",
                              "Rata-rata panjang kalimat dan proporsi kata panjang (lebih dari 6 huruf)", "Kata panjang per kalimat"],
    }))
    with st.expander("Rumus indeks keterbacaan"):
        c1, c2 = st.columns(2)
        with c1:
            st.latex(r"ARI = 4.71\,\frac{karakter}{kata} + 0.5\,\frac{kata}{kalimat} - 21.43")
            st.latex(r"Lix = \frac{kata}{kalimat} + 100\,\frac{kata\ panjang}{kata}")
        with c2:
            st.latex(r"CLI = 0.0588\,L - 0.296\,S - 15.8")
            st.latex(r"Rix = \frac{kata\ panjang}{kalimat}")

    section_label("4. Representasi vektor dan pemilihan jumlah komponen SVD")
    left, right = st.columns(2)
    with left:
        cev = pd.DataFrame({"komponen": [5, 10, 15, 20, 25, 30, 40, 50, 80, 100],
                            "Bag of Words": [32.27, 44.96, 52.74, 58.26, 62.70, 66.45, 71.97, 76.18, 84.83, 88.60],
                            "TF-IDF": [15.91, 25.11, 31.78, 37.22, 41.71, 45.67, 52.43, 57.94, 70.71, 77.02]})
        fig = px.line(cev.melt(id_vars="komponen", var_name="Representasi", value_name="CEV (%)"), x="komponen", y="CEV (%)",
                      color="Representasi", markers=True, title="Cumulative explained variance",
                      color_discrete_map={"Bag of Words": COLOR_PRIMARY, "TF-IDF": COLOR_ACCENT})
        fig.add_hline(y=35, line_dash="dash", line_color=COLOR_GREY)
        fig.update_xaxes(title="Jumlah komponen")
        show_chart(fig, 340)
    with right:
        variance = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
        kfold = [0.088727, 0.086342, 0.101629, 0.165553, 0.167405, 0.157125, 0.149743, 0.118959, 0.078662, 0.051729, 0.037767, 0.014383]
        repeated = [-0.063134, -0.045246, -0.019364, 0.034944, 0.046368, 0.059259, 0.011589, -0.001403, 0.012023, -0.003841, 0.002622, -0.008750]
        cv = pd.DataFrame({"Variansi": variance * 2, "Mean R²": kfold + repeated, "Metode": ["5-Fold CV"] * 12 + ["Repeated 5-Fold CV"] * 12})
        fig = px.line(cv, x="Variansi", y="Mean R²", color="Metode", markers=True, title="Mean R² per tingkat variansi SVD",
                      color_discrete_map={"5-Fold CV": COLOR_PRIMARY, "Repeated 5-Fold CV": COLOR_ACCENT})
        fig.add_vline(x=0.35, line_dash="dash", line_color=COLOR_DARK)
        show_chart(fig, 340)
    table(pd.DataFrame({
        "Variansi": variance, "Komponen BoW": [3.4, 4.6, 6.0, 7.6, 9.8, 12.8, 15.8, 20.2, 25.6, 32.4, 41.8, 54.0],
        "Komponen TF-IDF": [9.8, 12.8, 16.6, 21.2, 26.2, 32.2, 39.2, 47.0, 56.4, 66.8, 79.2, 93.4],
        "Mean R² (5-fold)": kfold, "Std R² (5-fold)": [0.270717, 0.210461, 0.256475, 0.116186, 0.108073, 0.095736, 0.104534, 0.063918, 0.069501, 0.054354, 0.039953, 0.029426],
        "Mean R² (repeated)": repeated, "Std R² (repeated)": [0.457537, 0.419959, 0.368774, 0.304928, 0.310630, 0.251627, 0.328839, 0.307800, 0.262084, 0.241516, 0.209625, 0.182213],
    }))
    callout("<b>Konfigurasi dipilih: variansi 0,35 = 6 komponen Bag of Words (CEV 35,66%) dan 18 komponen TF-IDF (CEV 35,21%).</b> "
            "Mean R² tertinggi ada di variansi 0,45 (5-fold) dan 0,50 (repeated), tetapi 0,35 dipilih karena CEV kedua representasi seimbang, "
            "performa masih cukup baik, dan jumlah fitur tidak terlalu banyak untuk data 325 baris.")
    cols = st.columns(2)
    with cols[0]:
        card("Matriks fitur akhir", bullets(["17 struktural", "4 keterbacaan", "6 komponen BoW (svd_bow_1..6)", "18 komponen TF-IDF (svd_tfidf_1..18)", "<b>Total 45 fitur</b>"]),
             "primary", height=170)
    with cols[1]:
        card("Encoding dan target", bullets(["length_category_body: short = 0, medium = 1, long = 2 (ordinal)", "conversion_rate ditambahkan sebagai target kedua"]),
             "accent", height=170)

# ===================== 06. MODELING & EVALUATION =====================
with stages[5]:
    stage_box(
        "Membangun model yang memprediksi dua target sekaligus, lalu menilai kemampuannya pada data baru.",
        ["Membagi data 80:20 (260 latih, 65 uji, random_state=42)",
         "Meng-encode length_category_body secara ordinal",
         "Membangun Random Forest default dengan TransformedTargetRegressor + StandardScaler",
         "Mengevaluasi model default pada data uji",
         "Tuning dengan RandomizedSearchCV (5-fold, kriteria R²) pada lima hyperparameter",
         "Membandingkan model tuned dan default dengan 5-fold CV dan train-test split"],
        ["models/model_final.joblib", "Metrik MAE, RMSE, R²", "Hyperparameter terbaik"],
    )
    st.subheader("Hasil")
    k = st.columns(4)
    k[0].metric("R² uji: number_of_conversion", "0,1821")
    k[1].metric("R² uji: conversion_rate", "0,2482")
    k[2].metric("Data latih / uji", "260 / 65")
    k[3].metric("Mean CV R² (tuned)", "-0,2528")

    section_label("1. Model default pada data uji")
    table(pd.DataFrame({"Target": ["number_of_conversion", "conversion_rate"], "MAE": ["32.771.609,09", "0,0395"], "RMSE": ["61.150.995,98", "0,0628"], "R²": ["-0,1029", "0,0215"]}))
    section_label("2. Hyperparameter tuning")
    left, right = st.columns([2, 3])
    with left:
        table(pd.DataFrame({
            "Hyperparameter": ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"],
            "Ruang pencarian": ["100, 200, 300, 400, 500", "None, 3, 5, 8, 10, 15", "2, 5, 10", "1, 2, 4, 8", "sqrt, log2, 0.5, 0.7, 1.0"],
            "Terbaik": ["100", "5", "2", "1", "log2"],
        }))
    with right:
        table(pd.DataFrame({"Rank": ["1", "2", "3", "4", "5"], "n_estimators": [100, 200, 200, 300, 400], "max_depth": [5, 15, 15, 3, 10],
                            "min_split": [2, 2, 2, 5, 5], "min_leaf": [1, 1, 4, 2, 4], "max_features": ["log2", "log2", "log2", "sqrt", "log2"],
                            "R² latih": ["0,7919", "0,8860", "0,4997", "0,4831", "0,4966"], "R² CV": ["-0,2528", "-0,2708", "-0,3134", "-0,3161", "-0,3270"],
                            "Std CV": ["0,9142", "0,9592", "1,0452", "0,9561", "1,0752"]}))
    section_label("3. Default vs tuned")
    left, right = st.columns([2, 3])
    with left:
        result = pd.DataFrame({"Target": ["number_of_conversion"] * 2 + ["conversion_rate"] * 2, "Model": ["Default", "Tuned"] * 2, "R²": [-0.1029, 0.1821, 0.0215, 0.2482]})
        fig = px.bar(result, x="Target", y="R²", color="Model", barmode="group", text="R²", title="R² data uji",
                     color_discrete_map={"Default": COLOR_GREY, "Tuned": COLOR_PRIMARY})
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
        fig.update_xaxes(title=None)
        fig.update_yaxes(range=[-0.3, 0.3])
        show_chart(fig, 340)
    with right:
        table(pd.DataFrame({"Target": ["number_of_conversion", "conversion_rate"], "MAE default": ["32.771.609", "0,0395"], "MAE tuned": ["29.323.998", "0,0379"],
                            "RMSE default": ["61.150.996", "0,0628"], "RMSE tuned": ["52.658.914", "0,0550"]}))
        section_label("5-fold cross-validation (data latih)")
        table(pd.DataFrame({"Model": ["Default", "Tuned"], "MAE": ["21.211.018,7", "19.153.916,8"], "RMSE": ["59.898.884,0", "54.519.024,4"],
                            "R² latih": ["0,871", "0,792"], "R² CV": ["-0,72", "-0,25"], "Std CV": ["1,77", "0,91"]}))
    callout("<b>Tuning memperbaiki model, tetapi kemampuannya masih terbatas.</b> Model tuned lebih stabil antar fold (Std CV 0,91 vs 1,77) dan errornya lebih rendah "
            "pada seluruh metrik di kedua target. Mean CV R² masih negatif (-0,25) dan R² latih (0,79) jauh di atas R² validasi, sehingga ada indikasi overfitting.")

# ===================== 07. EXPLAINABLE AI =====================
with stages[6]:
    stage_box(
        "Membuka Random Forest: fitur teks mana yang berperan, ke arah mana, dan bagaimana perubahan nilainya menggeser prediksi.",
        ["<b>MDI:</b> peran tiap kelompok dan tiap fitur secara umum",
         "<b>SHAP (global):</b> arah dan besar kontribusi fitur pada tiap target",
         "<b>Kontribusi term:</b> unigram dan bigram di balik komponen Bag of Words dan TF-IDF",
         "<b>PDP:</b> perubahan prediksi saat satu fitur diubah",
         "Menyusun insight untuk tim campaign"],
        ["Peringkat fitur", "Arah kontribusi", "Term positif dan negatif", "Insight"],
    )
    xai = st.tabs(["MDI", "SHAP", "Kontribusi Term", "PDP", "Insight"])

    with xai[0]:
        fi = load_optional_artifact("feature_importance.joblib")
        if fi is not None and {"Feature", "Importance"} <= set(fi.columns):
            fi = fi.copy()
            fi["Kelompok"] = fi["Feature"].apply(feature_group)
            groups = fi.groupby("Kelompok", as_index=False)["Importance"].sum()
            top_struct = fi[fi["Kelompok"] == "Struktural"].nlargest(6, "Importance")[["Feature", "Importance"]]
            top_read = fi[fi["Kelompok"] == "Keterbacaan"].nlargest(4, "Importance")[["Feature", "Importance"]]
            top_bow = fi[fi["Feature"].str.startswith("svd_bow_")].nlargest(5, "Importance")[["Feature", "Importance"]]
            top_tfidf = fi[fi["Feature"].str.startswith("svd_tfidf_")].nlargest(5, "Importance")[["Feature", "Importance"]]
            source = "artifacts/feature_importance.joblib"
        else:
            groups = pd.DataFrame({"Kelompok": ["Representasi vektor", "Struktural", "Keterbacaan"], "Importance": [0.6904, 0.1830, 0.1266]})
            top_struct = pd.DataFrame({"Feature": ["uppercase_percentage_subject", "word_count_body", "sentence_count_body", "exclamation_count_body",
                                                   "character_count_subject", "length_category_body"],
                                       "Importance": [0.056131, 0.020518, 0.019682, 0.015064, 0.013589, 0.013266]})
            top_read = pd.DataFrame({"Feature": ["lix", "ari", "coleman_liau", "rix"], "Importance": [0.0415, 0.0331, 0.0279, 0.0240]})
            top_bow = pd.DataFrame({"Feature": ["svd_bow_1", "svd_bow_3", "svd_bow_5"], "Importance": [0.0389, 0.0370, 0.0341]})
            top_tfidf = pd.DataFrame({"Feature": ["svd_tfidf_18", "svd_tfidf_3", "svd_tfidf_15", "svd_tfidf_4", "svd_tfidf_8"],
                                      "Importance": [0.0497, 0.0474, 0.0381, 0.0381, 0.0349]})
            source = "laporan skripsi (artifact tidak ditemukan)"
        st.caption(f"Sumber data: {source}")

        left, right = st.columns([2, 3])
        with left:
            fig = px.pie(groups, names="Kelompok", values="Importance", hole=0.55, color="Kelompok", title="Importance per kelompok fitur",
                         color_discrete_map={"Representasi vektor": COLOR_PRIMARY, "Struktural": COLOR_ACCENT, "Keterbacaan": COLOR_DARK})
            fig.update_traces(textinfo="label+percent", showlegend=False)
            show_chart(fig, 320)
        with right:
            callout("MDI mengukur seberapa besar sebuah fitur berperan dalam pemisahan pohon keputusan dan tidak menunjukkan arah. Representasi vektor memegang sekitar 69% importance "
                    "dari 24 komponen, dengan tujuh dari sepuluh komponen teratas berasal dari TF-IDF. Pada tingkat fitur tunggal, <b>uppercase_percentage_subject</b> "
                    "paling menonjol, dan Lix tertinggi di kelompok keterbacaan.")
        c1, c2 = st.columns(2)
        with c1:
            hbar(top_struct, "Importance", "Feature", COLOR_ACCENT, 290, "Struktural (6 teratas)", "%{text:.4f}", 30)
        with c2:
            hbar(top_read, "Importance", "Feature", COLOR_DARK, 290, "Keterbacaan", "%{text:.4f}")

        section_label("Komponen vektor teratas beserta term penyusunnya (loading SVD)")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Bag of Words**")
            table(pd.DataFrame({"Komponen": top_bow["Feature"], "Importance": [round(float(v), 4) for v in top_bow["Importance"]],
                                "Term penyusun": [term_html(n) for n in top_bow["Feature"]]}), html_cols=["Term penyusun"])
        with c2:
            st.markdown("**TF-IDF**")
            table(pd.DataFrame({"Komponen": top_tfidf["Feature"], "Importance": [round(float(v), 4) for v in top_tfidf["Importance"]],
                                "Term penyusun": [term_html(n) for n in top_tfidf["Feature"]]}), html_cols=["Term penyusun"])

        section_label("Kontribusi kolektif term (loading terbobot MDI)")
        c1, c2 = st.columns(2)
        with c1:
            hbar(pd.DataFrame({"term": ["emas", "rp", "cashback", "kartu", "ribu", "pilih", "transaksi", "hadiah", "untuk", "promo"],
                               "pct": [1.27, 0.93, 0.86, 0.81, 0.72, 0.63, 0.57, 0.57, 0.55, 0.52]}), "pct", "term", COLOR_PRIMARY, 330, "Bag of Words · unigram (%)", "%{text:.2f}")
        with c2:
            hbar(pd.DataFrame({"term": ["rp ribu", "paket data", "pulsa paket", "kartu debit", "pembelian emas", "transaksi emas", "emas pertama", "dapatkan cashback",
                                        "cashback rp", "hadiah emas"],
                               "pct": [0.72, 0.36, 0.33, 0.32, 0.29, 0.29, 0.26, 0.25, 0.24, 0.23]}), "pct", "term", COLOR_PRIMARY, 330, "Bag of Words · bigram (%)", "%{text:.2f}")
        c1, c2 = st.columns(2)
        with c1:
            hbar(pd.DataFrame({"term": ["emas", "gadai", "qris", "haji", "cashback", "paket", "ribu", "listrik", "rp", "kartu"],
                               "pct": [0.45, 0.33, 0.29, 0.28, 0.27, 0.26, 0.25, 0.25, 0.25, 0.24]}), "pct", "term", COLOR_ACCENT, 330, "TF-IDF · unigram (%)", "%{text:.2f}")
        with c2:
            hbar(pd.DataFrame({"term": ["gadai emas", "paket data", "rp ribu", "pulsa paket", "top up", "cashback rp", "cicil emas", "tabungan haji", "cashback biaya", "biaya admin"],
                               "pct": [0.31, 0.26, 0.25, 0.23, 0.22, 0.22, 0.21, 0.21, 0.19, 0.19]}), "pct", "term", COLOR_ACCENT, 330, "TF-IDF · bigram (%)", "%{text:.2f}")

    with xai[1]:
        note("SHAP positif menaikkan prediksi, SHAP negatif menurunkannya. Baris TF-IDF dan Bag of Words adalah akumulasi seluruh komponen SVD-nya.")

        meaning = {
            "uppercase_percentage_subject": "Persentase huruf kapital pada subject",
            "word_count_subject": "Jumlah kata pada subject",
            "character_count_subject": "Jumlah karakter pada subject",
            "has_deadline_body": "Body menyebut batas waktu atau periode",
            "has_discount_body": "Body memuat tanda % atau kata cashback, diskon, promo",
            "has_money_body": "Body memuat nominal uang (Rp, ribu, juta)",
            "has_cta_body": "Notifikasi memiliki action link",
            "length_category_body": "Kategori panjang body (short, medium, long)",
            "sentence_count_body": "Jumlah kalimat pada body",
            "placeholder_count_body": "Jumlah placeholder dinamis pada body",
            "exclamation_count_body": "Jumlah tanda seru pada body",
            "coleman_liau": "Indeks keterbacaan dari huruf per kata dan kalimat per kata",
            "lix": "Indeks keterbacaan dari panjang kalimat dan proporsi kata panjang",
            "ari": "Indeks keterbacaan dari karakter per kata dan kata per kalimat",
            "rix": "Indeks keterbacaan dari jumlah kata panjang per kalimat",
            "word_count_body": "Jumlah kata pada body (title + content)",
        }

        def interpret(name):
            return html.escape(meaning[name]) if name in meaning else term_html(name, 3)

        def top5_table(pos, pos_values, neg, neg_values):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<span class="chip">5 fitur menaikkan prediksi</span>', unsafe_allow_html=True)
                table(pd.DataFrame({"Fitur": pos, "Mean SHAP": pos_values, "Interpretasi": [interpret(x) for x in pos]}), html_cols=["Interpretasi"])
            with c2:
                st.markdown('<span class="chip neg">5 fitur menurunkan prediksi</span>', unsafe_allow_html=True)
                table(pd.DataFrame({"Fitur": neg, "Mean SHAP": neg_values, "Interpretasi": [interpret(x) for x in neg]}), html_cols=["Interpretasi"])

        global_conv = pd.DataFrame({
            "Fitur": ["TF-IDF", "Bag of Words", "uppercase_percentage_subject", "lix", "ari", "coleman_liau", "sentence_count_body", "has_discount_body", "rix",
                      "has_deadline_body", "word_count_body", "length_category_body", "exclamation_count_body", "word_count_subject", "has_discount_subject",
                      "character_count_subject", "has_money_body", "placeholder_count_body", "has_cta_body", "has_personalization_body", "has_deadline_subject",
                      "has_money_subject", "list_item_count_body"],
            "Mean SHAP": [-3469880, 1388392, -45954.08, -616173.2, -299355.9, 495041.8, 8794.67, 495709.5, 194244.3, 602843.4, 132419.3, 218107.8, 29485.88,
                          155650.8, 127410.1, 151811.9, -45653.54, 12617.49, -22065.62, 2275.39, -4634.71, -1417.29, -187.48],
            "Mean |SHAP|": [20678560, 7192796, 3882414, 2859746, 2040533, 1758140, 1544801, 1388751, 1055865, 946662, 736072, 725185.6, 628464.4, 506069.7,
                            488319.8, 456750.7, 369970.7, 102646.8, 101614.9, 51473, 44352.13, 2192.07, 1482.91],
        })
        global_rate = pd.DataFrame({
            "Fitur": ["TF-IDF", "Bag of Words", "uppercase_percentage_subject", "coleman_liau", "word_count_body", "sentence_count_body", "ari", "lix", "rix",
                      "placeholder_count_body", "has_discount_body", "character_count_subject", "word_count_subject", "length_category_body", "exclamation_count_body",
                      "has_discount_subject", "has_deadline_body", "has_money_body", "has_cta_body", "has_personalization_body", "list_item_count_body",
                      "has_money_subject", "has_deadline_subject"],
            "Mean SHAP": [-0.002569, 0.000757, -0.000264, 0.000006, 0.000561, 0.000274, 0.000361, 0.000120, 0.000203, 0.000222, 0.000223, 0.000037, 0.000151,
                          -0.000165, 0.000256, 0.000161, 0.000123, -0.000013, -0.000047, 0.000023, 0.000001, -0.000008, -0.000001],
            "Mean |SHAP|": [0.023701, 0.007235, 0.003467, 0.002220, 0.001700, 0.001653, 0.001113, 0.001059, 0.001044, 0.000960, 0.000847, 0.000775, 0.000569,
                            0.000492, 0.000446, 0.000398, 0.000225, 0.000140, 0.000110, 0.000048, 0.000045, 0.000013, 0.000009],
        })
        components_conv = pd.DataFrame({
            "Komponen": ["svd_tfidf_3", "svd_bow_1", "svd_tfidf_18", "svd_tfidf_8", "svd_tfidf_11", "svd_tfidf_4", "svd_bow_3", "svd_tfidf_10", "svd_bow_4", "svd_tfidf_7"],
            "Mean |SHAP|": [11113220, 5169140, 4371296, 3821813, 3255341, 3152448, 2688495, 2102128, 1937067, 1658630]})
        components_rate = pd.DataFrame({
            "Komponen": ["svd_tfidf_3", "svd_bow_3", "svd_tfidf_9", "svd_tfidf_4", "svd_tfidf_12", "svd_bow_1", "svd_tfidf_16", "svd_tfidf_18", "svd_tfidf_13", "svd_tfidf_15"],
            "Mean |SHAP|": [0.011161, 0.004667, 0.004061, 0.002861, 0.002683, 0.002659, 0.002499, 0.002492, 0.002290, 0.002222]})

        def shap_section(global_df, components, color, fmt_abs, decimals):
            top = global_df.head(10)
            c1, c2 = st.columns([3, 2])
            with c1:
                hbar(pd.DataFrame({"fitur": top["Fitur"], "abs": top["Mean |SHAP|"]}), "abs", "fitur", color, 370, "Mean |SHAP|, 10 teratas", fmt_abs, 26)
            with c2:
                signed = top.assign(arah=top["Mean SHAP"].map(lambda v: "Menaikkan" if v >= 0 else "Menurunkan"))
                fig = px.bar(signed.iloc[::-1], x="Mean SHAP", y="Fitur", orientation="h", color="arah", title="Arah rata-rata (Mean SHAP)",
                             color_discrete_map={"Menaikkan": COLOR_PRIMARY, "Menurunkan": COLOR_NEG})
                fig.update_yaxes(title=None)
                fig.update_xaxes(title=None)
                show_chart(fig, 370)
            with st.expander("Rincian seluruh fitur dan komponen vektor"):
                c1, c2 = st.columns(2)
                with c1:
                    table(pd.DataFrame({"Fitur": global_df["Fitur"],
                                        "Kelompok": ["Representasi vektor" if f in ["TF-IDF", "Bag of Words"] else feature_group(f) for f in global_df["Fitur"]],
                                        "Mean SHAP": [fmt_num(v, decimals) for v in global_df["Mean SHAP"]],
                                        "Mean |SHAP|": [fmt_num(v, decimals) for v in global_df["Mean |SHAP|"]]}))
                with c2:
                    table(pd.DataFrame({"Komponen": components["Komponen"], "Mean |SHAP|": [fmt_num(v, decimals) for v in components["Mean |SHAP|"]],
                                        "Term penyusun": [term_html(k, 3) for k in components["Komponen"]]}), html_cols=["Term penyusun"])

        target_tabs = st.tabs(["number_of_conversion", "conversion_rate"])
        with target_tabs[0]:
            shap_section(global_conv, components_conv, COLOR_PRIMARY, "%{text:,.0f}", 0)
            top5_table(["svd_bow_4", "has_deadline_body", "has_discount_body", "coleman_liau", "svd_tfidf_14"], ["671.846", "602.843", "495.709", "495.042", "402.580"],
                       ["svd_tfidf_3", "lix", "svd_tfidf_18", "svd_tfidf_4", "svd_tfidf_11"], ["-3.382.709", "-616.173", "-601.644", "-570.165", "-516.792"])
            callout("<b>svd_tfidf_3</b> adalah penekan terbesar dengan selisih sangat jauh, sedangkan <b>svd_bow_4</b> memberi kontribusi positif terbesar. "
                    "Pada fitur struktural, <b>deadline</b> dan <b>diskon pada body</b> paling mendorong number_of_conversion, sementara huruf kapital pada subject, "
                    "nominal uang pada body, dan CTA cenderung menurunkan. Coleman-Liau dan Rix cenderung menaikkan, Lix dan ARI cenderung menurunkan.")
        with target_tabs[1]:
            shap_section(global_rate, components_rate, COLOR_ACCENT, "%{text:.4f}", 6)
            top5_table(["svd_bow_5", "word_count_body", "svd_tfidf_7", "ari", "svd_bow_2"], ["0,000867", "0,000561", "0,000457", "0,000361", "0,000348"],
                       ["svd_tfidf_3", "svd_tfidf_9", "svd_bow_3", "svd_tfidf_13", "uppercase_percentage_subject"], ["-0,002035", "-0,000738", "-0,000446", "-0,000389", "-0,000264"])
            callout("<b>svd_tfidf_3</b> kembali menjadi penekan terbesar. Huruf kapital pada subject adalah fitur struktural dengan kontribusi absolut terbesar dan arahnya negatif, "
                    "sedangkan jumlah kata, jumlah kalimat, tanda seru, diskon, dan placeholder pada body cenderung menaikkan. Keempat indeks keterbacaan cenderung "
                    "menaikkan conversion_rate, dengan Coleman-Liau paling besar secara absolut.")

    with xai[2]:
        note("Skor proyeksi = nilai SHAP komponen SVD × loading SVD, sehingga setiap unigram dan bigram memiliki arah kontribusi "
             "(laporan Tabel 4.43 sampai 4.46, dihitung pada target conversion_rate).")
        c1, c2 = st.columns(2)
        with c1:
            hbar(pd.DataFrame({"term": ["pilih", "paket", "cashback", "pulsa", "kartu", "ribu", "top", "up", "qris", "wallet"],
                               "skor": [0.005251, 0.004381, 0.004369, 0.003863, 0.003801, 0.003786, 0.003699, 0.003625, 0.003420, 0.003415]}),
                 "skor", "term", COLOR_PRIMARY, 330, "Unigram · positif", "%{text:.4f}")
        with c2:
            hbar(pd.DataFrame({"term": ["emas", "rekening", "gram", "hadiah", "cicil", "pertama", "program", "kode", "pembukaan", "sebesar"],
                               "skor": [0.012895, 0.003286, 0.003243, 0.002632, 0.002332, 0.002199, 0.001854, 0.001832, 0.001811, 0.001805]}),
                 "skor", "term", COLOR_NEG, 330, "Unigram · negatif (nilai absolut)", "-%{text:.4f}")
        c1, c2 = st.columns(2)
        with c1:
            hbar(pd.DataFrame({"term": ["paket data", "cashback rp", "rp ribu", "pulsa paket", "top up", "up wallet", "cashback biaya", "periode promo", "biaya admin", "yuk transaksi"],
                               "skor": [0.004107, 0.003974, 0.003838, 0.003749, 0.003694, 0.002872, 0.002557, 0.002513, 0.002477, 0.002185]}),
                 "skor", "term", COLOR_PRIMARY, 330, "Bigram · positif", "%{text:.4f}")
        with c2:
            hbar(pd.DataFrame({"term": ["emas pertama", "rekening emas", "transaksi emas", "pembelian emas", "hadiah emas", "cicil emas", "cashback emas",
                                        "pembukaan rekening", "investasi emas", "periode program"],
                               "skor": [0.003035, 0.002865, 0.002749, 0.002455, 0.002382, 0.002332, 0.001929, 0.001850, 0.001741, 0.001738]}),
                 "skor", "term", COLOR_NEG, 330, "Bigram · negatif (nilai absolut)", "-%{text:.4f}")
        cols = st.columns(2)
        with cols[0]:
            card("Cenderung menaikkan prediksi", "<p>Pilihan produk dan telekomunikasi (pilih, paket data, pulsa), pembayaran digital (top up, wallet, QRIS, kartu debit), "
                                                 "dan promosi (cashback, cashback rp, periode promo, yuk transaksi).</p>", "primary", height=110)
        with cols[1]:
            card("Cenderung menurunkan prediksi", "<p>Produk emas dan investasi (emas, gram, cicil emas, investasi emas), program berhadiah (hadiah, ketentuan program), "
                                                  "dan pembukaan rekening.</p>", "neg", height=110)

    with xai[3]:
        note("PDP mengubah satu fitur sambil menahan fitur lain, lalu mengukur pergeseran rata-rata prediksi. Rentang PD relatif = (PD maksimum − PD minimum) ÷ rata-rata prediksi. "
             "Garis putus-putus adalah median seluruh fitur yang dipakai sebagai threshold (laporan Tabel 4.82 sampai 4.87).")
        pdp_conv = pd.DataFrame({
            "fitur": ["uppercase_percentage_subject", "lix", "ari", "sentence_count_body", "rix", "coleman_liau", "has_discount_body", "exclamation_count_body",
                      "has_deadline_body", "word_count_body", "has_money_body", "character_count_subject", "has_discount_subject", "word_count_subject",
                      "placeholder_count_body", "length_category_body", "has_deadline_subject", "has_cta_body", "has_personalization_body", "has_money_subject",
                      "list_item_count_body"],
            "perubahan": [63.13, 53.65, 52.57, 39.04, 22.61, 14.50, 14.42, 11.74, 11.18, 10.39, 4.54, 4.29, 3.57, 3.31, 2.48, 2.35, 0.74, 0.60, 0.30, 0.03, 0.01]})
        pdp_rate = pd.DataFrame({
            "fitur": ["uppercase_percentage_subject", "sentence_count_body", "ari", "placeholder_count_body", "word_count_body", "rix", "lix", "coleman_liau",
                      "character_count_subject", "has_discount_body", "word_count_subject", "has_deadline_body", "length_category_body", "exclamation_count_body",
                      "has_money_body", "has_discount_subject", "has_personalization_body", "list_item_count_body", "has_cta_body", "has_money_subject",
                      "has_deadline_subject"],
            "perubahan": [58.82, 39.52, 28.86, 21.89, 16.14, 15.15, 14.63, 12.97, 5.63, 5.32, 3.44, 1.76, 1.65, 1.57, 1.06, 0.94, 0.48, 0.23, 0.14, 0.12, 0.11]})

        def pdp_chart(df, color, threshold, title):
            d = df.assign(Kelompok=df["fitur"].map(feature_group)).sort_values("perubahan")
            fig = px.bar(d, x="perubahan", y="fitur", orientation="h", text="perubahan", color="Kelompok", title=title,
                         color_discrete_map={"Struktural": color, "Keterbacaan": COLOR_DARK})
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside", cliponaxis=False)
            fig.add_vline(x=threshold, line_dash="dash", line_color=COLOR_NEG)
            fig.update_xaxes(range=[0, float(d["perubahan"].max()) * 1.25], title=None)
            fig.update_yaxes(title=None, categoryorder="total ascending")
            show_chart(fig, 640)

        c1, c2 = st.columns(2)
        with c1:
            pdp_chart(pdp_conv, COLOR_PRIMARY, 4.54, "number_of_conversion (rentang PD relatif, %)")
            st.caption("Threshold median 4,54%. Tertinggi: huruf kapital subject, Lix, ARI, dan jumlah kalimat body.")
        with c2:
            pdp_chart(pdp_rate, COLOR_ACCENT, 3.44, "conversion_rate (rentang PD relatif, %)")
            st.caption("Threshold median 3,44%. Tertinggi: huruf kapital subject, jumlah kalimat body, ARI, dan jumlah placeholder.")

        section_label("Karakteristik teks dengan partial dependence tertinggi (Tabel 4.88)")
        table(pd.DataFrame({
            "Fitur": ["uppercase_percentage_subject", "word_count_subject", "character_count_subject", "has_deadline_subject", "has_discount_subject", "has_money_subject",
                      "sentence_count_body", "word_count_body", "exclamation_count_body", "placeholder_count_body", "list_item_count_body", "has_cta_body",
                      "has_deadline_body", "has_discount_body", "has_personalization_body", "has_money_body"],
            "number_of_conversion": ["30,43%", "11 kata", "23 karakter", "Ada", "Tidak ada", "Ada", "1 kalimat", "38 kata", "4 tanda seru", "1 placeholder",
                                     "5 item list", "Tidak ada", "Tidak ada", "Tidak ada", "Ada", "Tidak ada"],
            "conversion_rate": ["30,43%", "13 kata", "66 karakter", "Ada", "Tidak ada", "Ada", "1 kalimat", "38 kata", "1 tanda seru", "4 placeholder",
                                "5 item list", "Tidak ada", "Tidak ada", "Tidak ada", "Tidak ada", "Tidak ada"],
        }))
        st.caption("Nilai ini adalah karakteristik yang berasosiasi dengan prediksi tertinggi menurut model, bukan target yang harus dicapai.")

    with xai[4]:
        insights = [
            ("Isi kata paling menentukan", "Representasi vektor memimpin MDI (69%) dan SHAP; TF-IDF memiliki kontribusi absolut terbesar pada kedua target. "
             "Tema pilihan produk, paket data, pulsa, pembayaran digital, dan cashback berasosiasi positif, sedangkan emas, rekening, hadiah, dan investasi berasosiasi negatif.", "primary"),
            ("Bentuk subject penting", "Persentase huruf kapital pada subject adalah fitur struktural terkuat di MDI, SHAP, dan PDP pada kedua target. "
             "Pada body, jumlah kalimat memberi perubahan PDP terbesar; diskon, tanda seru, dan deadline menonjol pada number_of_conversion, "
             "sedangkan placeholder menonjol pada conversion_rate.", "accent"),
            ("Keterbacaan berbeda per target", "Lix memimpin pada number_of_conversion (MDI, SHAP, PDP). Pada conversion_rate, Coleman-Liau terbesar secara SHAP "
             "dan ARI terbesar secara PDP.", "accent"),
            ("Indikator biner kecil pengaruhnya", "List item, personalisasi, CTA, dan nominal uang pada subject menunjukkan perubahan prediksi yang relatif kecil "
             "pada kedua target.", "primary"),
        ]
        for i in range(0, 4, 2):
            cols = st.columns(2)
            for col, (title, body, tone) in zip(cols, insights[i:i + 2]):
                with col:
                    card(title, f"<p>{body}</p>", tone, height=170)
        callout("Insight ini menggambarkan pola yang dipelajari model, bukan efek sebab-akibat. Dengan R² uji 0,18 dan 0,25 serta Mean CV R² negatif, "
                "gunakan sebagai bahan hipotesis dan uji coba (misalnya A/B testing), bukan aturan baku.")