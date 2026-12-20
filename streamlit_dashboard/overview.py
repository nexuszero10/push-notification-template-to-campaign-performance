# pyright: reportUndefinedVariable=false
import pandas as pd

st.header("Overview")

cols = st.columns(4)
with cols[0]:
    kpi_card("Observasi", "325 data", "Template push notification", height=128)
with cols[1]:
    kpi_card("Periode data", "2024 – 2026", "Data historis campaign BYOND by BSI", "accent", height=128)
with cols[2]:
    kpi_card("Fitur", "45", "Kelompok struktural, indeks keterbacaan, dan representasi vektor", height=128)
with cols[3]:
    kpi_card("Target", "2", "Number of Conversion dan Conversion Rate", "accent", height=128)

st.subheader("Latar Belakang")
st.markdown(
    "BYOND by BSI merupakan kanal layanan perbankan sekaligus media komunikasi dengan nasabah. "
    "Tim Campaign & Leads Management menggunakan *push notification* untuk menyampaikan informasi, "
    "promosi, dan edukasi produk. Setiap pesan memiliki karakteristik teks yang beragam dan berkaitan "
    "dengan performa konversi campaign."
)   
cols = st.columns(2)
with cols[0]:
    card("number_of_conversion", "<p>Jumlah transaksi dari nasabah setelah teridentifikasi sebagai leads.</p>", "primary", height=105)
with cols[1]:
    card("conversion_rate", "<p>Proporsi konversi terhadap pesan yang berhasil terkirim.</p>", "accent", height=105)

st.subheader("Pertanyaan dan Tujuan Penelitian")
table(pd.DataFrame({
    "No": ["RQ1", "RQ2", "RQ3"],
    "Pertanyaan penelitian": [
        "Bagaimana penerapan fitur struktural, indeks keterbacaan, dan representasi vektor teks push notification secara bersama dalam pemodelan regresi multi-target pada campaign BYOND by BSI ?",
        "Karakteristik teks push notification apa saja yang paling berkontribusi terhadap number of conversion dan conversion rate pada campaign BYOND by BSI ?",
        "Bagaimana perbedaan karakteristik teks push notification antara target number of conversion dan conversion rate pada campaign BYOND by BSI?"],
    "Tujuan": [
        "Menerapkan fitur struktural, indeks keterbacaan, dan representasi vektor teks push notification secara bersama dalam pemodelan regresi multi-target pada campaign BYOND by BSI",
        "Mengidentifikasi karakteristik teks push notification yang paling berkontribusi terhadap number of conversion dan conversion rate pada campaign BYOND by BSI.",
        "Menganalisis perbedaan karakteristik teks push notification antara target number of conversion dan conversion rate pada campaign BYOND by BSI."],
}))

st.subheader("Ruang Lingkup")
left, right = st.columns(2)
with left:
    card("Cakupan penelitian", bullets([
        "Data historis push notification BYOND by BSI periode 2024 hingga 2026",
        "Kanal BYOND Mobile Banking dengan id_pushnotif sebagai unit analisis",
        "Template pesan yang hanya digunakan oleh satu campaign",
        "Fitur struktural, indeks keterbacaan ARI, Coleman-Liau, LIX, dan RIX, serta representasi teks Bag of Words dan TF-IDF",
        "Performa konversi berdasarkan number_of_conversion dan conversion_rate",
        "Random Forest Regressor multi-target dengan interpretasi MDI, SHAP, dan PDP",
        "Identifikasi pola dan asosiasi serta penyusunan rekomendasi campaign"
        ]), "primary", height=200)
with right:
    card("Batasan Penelitian", bullets([
        "Tidak mencakup BSI Mobile",
        "Tidak menganalisis hubungan sebab-akibat"
        ]), "accent", height=200)

st.markdown("**Metodologi:** " + chips(["Business Understanding", "Data Understanding", "Data Preparation", "Modeling", "Evaluation", "Deployment"]),
            unsafe_allow_html=True)