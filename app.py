import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Sistem Rekomendasi Menu Obesitas (CBF)",
    page_icon="🥗",
    layout="wide"
)

if "sudah_submit" not in st.session_state:
    st.session_state.sudah_submit = False

# ==========================================
# 1. LOAD & PREPROCESSING DATASET
# ==========================================
@st.cache_data
def load_and_clean_data(filepath="nilai-gizi.csv"):
    df_raw = pd.read_csv(filepath)

    kolom_utama = [
        "name", "manufacturer", "energy_kcal", "protein_g",
        "carbohydrate_g", "fat_g", "sugar_g", "sodium_mg", "fiber_g"
    ]
    df = df_raw[kolom_utama].copy()

    # Hapus item 0 kalori / minuman tawar & outlier kalori ekstrem (> 900 kkal)
    df = df[(df["energy_kcal"] > 20) & (df["energy_kcal"] <= 900)]

    # Prioritaskan makanan non-kemasan / tradisional Indonesia
    df = df[df["manufacturer"] == "Tidak Diketahui"]

    # Kecualikan bahan mentah / bumbu / tepung yang tidak dikonsumsi langsung
    kata_kecuali = [
        "mentah", "tepung", "bubuk", "minyak", "lemak", "garam",
        "gula pasir", "ragi", "terigu", "kanji", "tapioka", "maizena",
        "agar-agar", "bungkil", "dedak", "ampas"
    ]
    pola = "|".join(kata_kecuali)
    df = df[~df["name"].str.lower().str.contains(pola, na=False)]

    return df.reset_index(drop=True)

# ==========================================
# 2. KALKULASI IMT, BMR, TDEE & TARGET GIZI
# ==========================================
def hitung_status_dan_target(berat_kg, tinggi_cm, usia, gender, faktor_aktivitas):
    tinggi_m = tinggi_cm / 100.0
    imt = berat_kg / (tinggi_m ** 2)

    if imt < 18.5:
        kategori_imt = "Berat Badan Kurang (Underweight)"
    elif imt < 23.0:
        kategori_imt = "Normal"
    elif imt < 25.0:
        kategori_imt = "Kelebihan Berat Badan (Overweight)"
    elif imt < 30.0:
        kategori_imt = "Obesitas Tingkat I"
    else:
        kategori_imt = "Obesitas Tingkat II"

    # Hitung BMR (Mifflin-St Jeor)
    if gender == "Pria":
        bmr = (10 * berat_kg) + (6.25 * tinggi_cm) - (5 * usia) + 5
        batas_aman = 1500.0
    else:
        bmr = (10 * berat_kg) + (6.25 * tinggi_cm) - (5 * usia) - 161
        batas_aman = 1200.0

    tdee = bmr * faktor_aktivitas

    # Aturan baku klinis: defisit 500 kkal jika IMT >= 23.0
    defisit_kkal = 500.0
    if imt >= 23.0:
        target_kalori = max(tdee - defisit_kkal, batas_aman)
    else:
        target_kalori = tdee

    # Proporsi makronutrien baku obesitas: 25% Protein, 50% Karbohidrat, 25% Lemak
    target_harian = {
        "energy_kcal": round(target_kalori, 1),
        "protein_g": round((0.25 * target_kalori) / 4.0, 1),
        "carbohydrate_g": round((0.50 * target_kalori) / 4.0, 1),
        "fat_g": round((0.25 * target_kalori) / 9.0, 1),
        "fiber_g": 28.0
    }

    return round(imt, 2), kategori_imt, round(bmr, 1), round(tdee, 1), target_harian

# ==========================================
# 3. ALGORITMA CONTENT-BASED FILTERING
# ==========================================
def jalankan_cbf(df_menu, target_sesi, top_n=5, exclude_names=None):
    df_kandidat = df_menu.copy()

    # Filter klinis baku per porsi sajian (Gula <= 10g, Lemak <= 20g, Natrium <= 700mg)
    df_kandidat = df_kandidat[
        (df_kandidat["sugar_g"] <= 10.0) &
        (df_kandidat["fat_g"] <= 20.0) &
        (df_kandidat["sodium_mg"] <= 700.0)
    ]

    if exclude_names:
        df_kandidat = df_kandidat[~df_kandidat["name"].isin(exclude_names)]

    if df_kandidat.empty:
        return pd.DataFrame()

    fitur_cbf = ["energy_kcal", "protein_g", "carbohydrate_g", "fat_g", "fiber_g"]
    vektor_target = pd.DataFrame([{col: target_sesi[col] for col in fitur_cbf}])

    scaler = MinMaxScaler()
    gabungan = pd.concat([df_kandidat[fitur_cbf], vektor_target], ignore_index=True)
    scaled = scaler.fit_transform(gabungan)

    matriks_makanan = scaled[:-1]
    vektor_user = scaled[-1].reshape(1, -1)

    skor_kemiripan = cosine_similarity(vektor_user, matriks_makanan).flatten()
    df_kandidat = df_kandidat.copy()
    df_kandidat["similarity_score"] = np.round(skor_kemiripan, 4)

    return df_kandidat.sort_values(by="similarity_score", ascending=False).head(top_n)

# ==========================================
# 4. ANTARMUKA PENGGUNA (UI STREAMLIT)
# ==========================================
st.title("🥗 Sistem Rekomendasi Menu Makanan Indonesia bagi Individu dengan Obesitas")
st.markdown(
    "Menggunakan pendekatan **Rule-Based Nutritional Calculation (Mifflin-St Jeor)** dan "
    "**Content-Based Filtering (MinMaxScaler + Cosine Similarity)** pada dataset *Informasi Nilai Gizi Indonesia*."
)

# --- SIDEBAR: HANYA INPUT PROFIL ANTROPOMETRI ---
with st.sidebar:
    st.header("📋 Profil Pengguna")
    gender = st.radio("Jenis Kelamin", ["Pria", "Wanita"], index=None, horizontal=True)
    usia = st.number_input("Usia (tahun)", min_value=15, max_value=80, value=None, placeholder="Masukkan usia...")
    berat_kg = st.number_input("Berat Badan (kg)", min_value=35.0, max_value=250.0, value=None, step=0.5, placeholder="Contoh: 85.0")
    tinggi_cm = st.number_input("Tinggi Badan (cm)", min_value=120.0, max_value=220.0, value=None, step=0.5, placeholder="Contoh: 165.0")

    aktivitas_opsi = {
        "Sangat Jarang Olahraga (1.2)": 1.2,
        "Olahraga Ringan 1-3x/minggu (1.375)": 1.375,
        "Olahraga Sedang 3-5x/minggu (1.55)": 1.55,
        "Olahraga Berat 6-7x/minggu (1.725)": 1.725,
    }
    label_aktivitas = st.selectbox(
        "Tingkat Aktivitas Fisik",
        list(aktivitas_opsi.keys()),
        index=None,
        placeholder="Pilih tingkat aktivitas..."
    )

    st.markdown("")
    tombol_hitung = st.button("🔍 Rekomendasikan Menu", use_container_width=True, type="primary")

    if st.session_state.sudah_submit:
        if st.button("🔄 Reset Data Input", use_container_width=True):
            st.session_state.sudah_submit = False
            st.rerun()

if tombol_hitung:
    if None in (gender, usia, berat_kg, tinggi_cm, label_aktivitas):
        st.sidebar.error("⚠️ Harap lengkapi seluruh data profil Anda terlebih dahulu.")
    else:
        st.session_state.sudah_submit = True

# ==========================================
# 5. TAMPILAN UTAMA
# ==========================================
if not st.session_state.sudah_submit:
    st.info("👈 **Silakan isi data Profil Anda pada panel di sebelah kiri**, lalu klik tombol **Rekomendasikan Menu** untuk memulai.")

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.markdown("### 1️⃣ Input Profil")
        st.write("Masukkan jenis kelamin, usia, berat badan, tinggi badan, serta tingkat aktivitas fisik Anda.")
    with col_info2:
        st.markdown("### 2️⃣ Kalkulasi Gizi")
        st.write("Sistem menghitung IMT (standar Asia-Pasifik), BMR (*Mifflin-St Jeor*), dan target defisit kalori aman secara otomatis.")
    with col_info3:
        st.markdown("### 3️⃣ Rekomendasi CBF")
        st.write("Algoritma *Cosine Similarity* mencocokkan target makronutrien Anda dengan dataset makanan Indonesia.")
else:
    faktor_aktivitas = aktivitas_opsi[label_aktivitas]

    try:
        df_menu = load_and_clean_data("nilai-gizi.csv")
    except FileNotFoundError:
        st.error("File `nilai-gizi.csv` tidak ditemukan. Pastikan file berada dalam satu folder dengan `app.py`.")
        st.stop()

    imt, kategori_imt, bmr, tdee, target_harian = hitung_status_dan_target(
        berat_kg, tinggi_cm, usia, gender, faktor_aktivitas
    )

    # --- BAGIAN 1: RINGKASAN STATUS GIZI & TARGET HARIAN ---
    st.subheader("📊 Hasil Analisis Kebutuhan Nutrisi Harian")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Indeks Massa Tubuh (IMT)", f"{imt} kg/m²", kategori_imt)
    col2.metric("BMR / TDEE", f"{bmr} / {tdee} kkal", "Energi Dasar & Total")
    col3.metric(
        "Target Kalori Harian",
        f"{target_harian['energy_kcal']} kkal",
        "-500 kkal defisit" if imt >= 23.0 else "Kalori Pemeliharaan"
    )
    col4.metric("Kandidat Menu", f"{len(df_menu)} menu", "Makanan Indonesia")

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        st.markdown("#### Rincian Target Makronutrien Harian")
        df_target_tabel = pd.DataFrame({
            "Zat Gizi": ["Energi (Kalori)", "Protein", "Karbohidrat", "Lemak", "Serat Pangan (Target)"],
            "Target Harian": [
                f"{target_harian['energy_kcal']} kkal",
                f"{target_harian['protein_g']} g",
                f"{target_harian['carbohydrate_g']} g",
                f"{target_harian['fat_g']} g",
                f"{target_harian['fiber_g']} g"
            ],
            "Keterangan": [
                "Target energi harian aman",
                "25% total kalori (menjaga massa otot)",
                "50% total kalori (energi utama)",
                "25% total kalori (dibatasi lemak jenuh)",
                "Mendukung rasa kenyang lebih lama"
            ]
        })
        st.dataframe(df_target_tabel, use_container_width=True, hide_index=True)

    with c_right:
        fig_pie = px.pie(
            names=["Protein", "Karbohidrat", "Lemak"],
            values=[target_harian["protein_g"] * 4, target_harian["carbohydrate_g"] * 4, target_harian["fat_g"] * 9],
            title="Distribusi Kalori Makronutrien (%)",
            hole=0.45,
            color_discrete_sequence=["#2E86C1", "#28B463", "#F39C12"]
        )
        fig_pie.update_layout(height=280, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    st.divider()

    # --- BAGIAN 2: REKOMENDASI MENU PER WAKTU MAKAN ---
    st.subheader("🍽️ Rekomendasi Menu Harian (Content-Based Filtering)")

    jadwal_makan = {
        "🌅 Sarapan (25%)": 0.25,
        "☀️ Makan Siang (35%)": 0.35,
        "🌙 Makan Malam (30%)": 0.30,
        "🍎 Selingan / Camilan Sehat (10%)": 0.10
    }

    tabs = st.tabs(list(jadwal_makan.keys()))
    menu_terpilih_harian = []
    sudah_direkomendasikan = []

    for tab, (nama_sesi, proporsi) in zip(tabs, jadwal_makan.items()):
        with tab:
            target_sesi = {k: round(v * proporsi, 1) for k, v in target_harian.items()}

            st.info(
                f"**Target {nama_sesi}:** Energi **{target_sesi['energy_kcal']} kkal** | "
                f"Protein **{target_sesi['protein_g']} g** | Karbohidrat **{target_sesi['carbohydrate_g']} g** | "
                f"Lemak **{target_sesi['fat_g']} g** | Serat **{target_sesi['fiber_g']} g**"
            )

            hasil_cbf = jalankan_cbf(
                df_menu=df_menu,
                target_sesi=target_sesi,
                top_n=5,
                exclude_names=sudah_direkomendasikan
            )

            if hasil_cbf.empty:
                st.warning("Tidak ada menu yang sesuai dengan kriteria gizi pada sesi ini.")
            else:
                top_1 = hasil_cbf.iloc[0]
                sudah_direkomendasikan.append(top_1["name"])
                menu_terpilih_harian.append({
                    "Waktu Makan": nama_sesi,
                    "Menu Rekomendasi Utama": top_1["name"],
                    "Kalori (kkal)": top_1["energy_kcal"],
                    "Protein (g)": top_1["protein_g"],
                    "Karbohidrat (g)": top_1["carbohydrate_g"],
                    "Lemak (g)": top_1["fat_g"],
                    "Gula (g)": top_1["sugar_g"],
                    "Serat (g)": top_1["fiber_g"],
                    "Cosine Similarity": top_1["similarity_score"]
                })

                tampil_cols = [
                    "name", "energy_kcal", "protein_g", "carbohydrate_g",
                    "fat_g", "sugar_g", "sodium_mg", "fiber_g", "similarity_score"
                ]
                st.dataframe(
                    hasil_cbf[tampil_cols].rename(columns={
                        "name": "Nama Makanan",
                        "energy_kcal": "Kalori (kkal)",
                        "protein_g": "Protein (g)",
                        "carbohydrate_g": "Karbo (g)",
                        "fat_g": "Lemak (g)",
                        "sugar_g": "Gula (g)",
                        "sodium_mg": "Natrium (mg)",
                        "fiber_g": "Serat (g)",
                        "similarity_score": "Skor Kemiripan"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

    # --- BAGIAN 3: REKAPITULASI & EVALUASI PAKET MENU HARIAN ---
    if menu_terpilih_harian:
        st.divider()
        st.subheader("📋 Ringkasan Paket Menu Sehari Penuh (Top-1 per Waktu Makan)")
        df_rekap = pd.DataFrame(menu_terpilih_harian)
        st.dataframe(df_rekap, use_container_width=True, hide_index=True)

        aktual_kalori = round(df_rekap["Kalori (kkal)"].sum(), 1)
        aktual_protein = round(df_rekap["Protein (g)"].sum(), 1)
        aktual_karbo = round(df_rekap["Karbohidrat (g)"].sum(), 1)
        aktual_lemak = round(df_rekap["Lemak (g)"].sum(), 1)

        fig_bar = go.Figure(data=[
            go.Bar(
                name="Target Kebutuhan Harian",
                x=["Protein (g)", "Karbohidrat (g)", "Lemak (g)"],
                y=[target_harian["protein_g"], target_harian["carbohydrate_g"], target_harian["fat_g"]],
                marker_color="#2E86C1"
            ),
            go.Bar(
                name="Total Aktual Menu Rekomendasi",
                x=["Protein (g)", "Karbohidrat (g)", "Lemak (g)"],
                y=[aktual_protein, aktual_karbo, aktual_lemak],
                marker_color="#28B463"
            )
        ])
        fig_bar.update_layout(
            barmode="group",
            title=f"Perbandingan Makronutrien Harian (Total Kalori Rekomendasi: {aktual_kalori} kkal vs Target: {target_harian['energy_kcal']} kkal)",
            height=350
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        csv_export = df_rekap.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Rencana Menu Harian (CSV)",
            data=csv_export,
            file_name="rekomendasi_menu_obesitas.csv",
            mime="text/csv"
        )