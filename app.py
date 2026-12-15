import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="NutriMatch ID | Sistem Rekomendasi Menu Obesitas",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "sudah_submit" not in st.session_state:
    st.session_state.sudah_submit = False

# ==========================================
# CUSTOM CSS STYLING (MODERN HEALTH-TECH UI)
# ==========================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Ruang utama lebih proporsional */
.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    max-width: 1280px;
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, #064E3B 0%, #0F766E 55%, #0D9488 100%);
    padding: 2rem 2.25rem;
    border-radius: 18px;
    color: #FFFFFF;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 118, 110, 0.25);
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.hero-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 0.85rem;
}
.hero-badge {
    background: rgba(255, 255, 255, 0.16);
    backdrop-filter: blur(6px);
    color: #ECFDF5;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid rgba(255, 255, 255, 0.2);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    line-height: 1.25;
    margin: 0 0 0.5rem 0;
    color: #FFFFFF;
}
.hero-subtitle {
    font-size: 0.95rem;
    line-height: 1.55;
    color: #D1FAE5;
    margin: 0;
    max-width: 880px;
}

/* Onboarding Step Cards */
.step-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 1.4rem 1.35rem;
    height: 100%;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.step-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 22px rgba(15, 118, 110, 0.08);
    border-color: #99F6E4;
}
.step-pill {
    display: inline-block;
    background: #CCFBF1;
    color: #0F766E;
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 0.65rem;
    letter-spacing: 0.04em;
}
.step-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.4rem 0;
}
.step-desc {
    font-size: 0.88rem;
    color: #475569;
    line-height: 1.55;
    margin: 0;
}

/* Status Diagnosis Banner */
.status-card {
    border-radius: 16px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.25rem;
    border-left: 6px solid;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05);
}
.status-error {
    background: #FEF2F2;
    border-color: #DC2626;
    border-top: 1px solid #FECACA;
    border-right: 1px solid #FECACA;
    border-bottom: 1px solid #FECACA;
    color: #7F1D1D;
}
.status-warning {
    background: #FFFBEB;
    border-color: #D97706;
    border-top: 1px solid #FDE68A;
    border-right: 1px solid #FDE68A;
    border-bottom: 1px solid #FDE68A;
    color: #78350F;
}
.status-success {
    background: #F0FDF4;
    border-color: #16A34A;
    border-top: 1px solid #BBF7D0;
    border-right: 1px solid #BBF7D0;
    border-bottom: 1px solid #BBF7D0;
    color: #14532D;
}
.status-info {
    background: #EFF6FF;
    border-color: #2563EB;
    border-top: 1px solid #BFDBFE;
    border-right: 1px solid #BFDBFE;
    border-bottom: 1px solid #BFDBFE;
    color: #1E3A8A;
}
.status-header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 0.5rem;
}
.status-title {
    font-size: 1.2rem;
    font-weight: 800;
    margin: 0;
}
.status-imt-pill {
    font-size: 0.82rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid rgba(0, 0, 0, 0.08);
}
.status-desc {
    font-size: 0.92rem;
    line-height: 1.55;
    margin: 0;
    opacity: 0.95;
}

/* KPI Metric Cards */
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
    height: 100%;
}
.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.35rem;
}
.kpi-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
    margin-bottom: 0.3rem;
}
.kpi-sub {
    font-size: 0.8rem;
    font-weight: 600;
    color: #0F766E;
}

/* Macro Target Cards */
.macro-card {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    height: 100%;
}
.macro-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.35rem;
}
.macro-name {
    font-size: 0.85rem;
    font-weight: 700;
    color: #334155;
}
.macro-ratio {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: #E2E8F0;
    color: #1E293B;
}
.macro-val {
    font-size: 1.35rem;
    font-weight: 800;
    color: #0F766E;
    margin-bottom: 0.25rem;
}
.macro-note {
    font-size: 0.78rem;
    color: #64748B;
    line-height: 1.4;
}

/* Section Title */
.section-heading {
    font-size: 1.22rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0.5rem 0 0.85rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Target Sesi Strip */
.session-target-bar {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-radius: 12px;
    padding: 0.85rem 1.15rem;
    margin-bottom: 1rem;
    color: #115E59;
    font-size: 0.88rem;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
}

/* Top-1 Spotlight Card */
.spotlight-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #F0FDF4 100%);
    border: 1.5px solid #86EFAC;
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(22, 163, 74, 0.07);
}
.spotlight-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.45rem;
}
.spotlight-badge {
    background: #16A34A;
    color: #FFFFFF;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    letter-spacing: 0.03em;
}
.spotlight-score {
    background: #DCFCE7;
    color: #15803D;
    font-size: 0.82rem;
    font-weight: 800;
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid #86EFAC;
}
.spotlight-food {
    font-size: 1.25rem;
    font-weight: 800;
    color: #0F172A;
    margin: 0.2rem 0;
}
.spotlight-mfg {
    font-size: 0.82rem;
    color: #475569;
    margin-bottom: 0.75rem;
}
.nutrient-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.nutrient-pill {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 4px 10px;
    font-size: 0.8rem;
    color: #1E293B;
    font-weight: 600;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    border-right: 1px solid #E2E8F0;
}
.sidebar-brand {
    background: linear-gradient(135deg, #064E3B 0%, #0F766E 100%);
    color: #FFFFFF;
    padding: 1rem 1.1rem;
    border-radius: 14px;
    margin-bottom: 1rem;
}
.sidebar-brand h3 {
    margin: 0 0 0.2rem 0;
    font-size: 1.05rem;
    font-weight: 800;
    color: #FFFFFF;
}
.sidebar-brand p {
    margin: 0;
    font-size: 0.78rem;
    color: #CCFBF1;
}
.sidebar-note {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    font-size: 0.78rem;
    color: #475569;
    line-height: 1.5;
    margin-top: 1rem;
}

/* Tabs Styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
    font-weight: 700;
}

/* Tombol Primary */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0F766E 0%, #0D9488 100%);
    border: none;
    border-radius: 10px;
    font-weight: 700;
    padding: 0.55rem 1rem;
    box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25);
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #115E59 0%, #0F766E 100%);
}
</style>
""", unsafe_allow_html=True)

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

    # 1. Hapus item <= 20 kkal (air tawar/pemanis) & outlier kalori ekstrem (> 900 kkal)
    df = df[(df["energy_kcal"] > 20) & (df["energy_kcal"] <= 900)]

    # 2. Kecualikan bahan mentah/bumbu dapur & produk khusus populasi tertentu
    kata_kecuali = [
        "mentah", "tepung", "bubuk", "minyak", "lemak", "garam",
        "gula pasir", "ragi", "terigu", "kanji", "tapioka", "maizena",
        "agar-agar", "bungkil", "dedak", "ampas",
        "ibu hamil", "menyusui", "susu ibu", "susu mama", "lovamil",
        "prenagen", "lactamil", "anmum", "hydromama", "bayi", "bebelac",
        "sgm", "pediasure", "milna", "promina", "sun bubur", "diabetasol", "nephrisol"
    ]
    pola = "|".join(kata_kecuali)
    df = df[~df["name"].str.lower().str.contains(pola, na=False)]

    # Rapikan label produsen yang kosong/tidak diketahui
    df["manufacturer"] = df["manufacturer"].fillna("Non-Kemasan / Umum").replace(
        {"Tidak Diketahui": "Non-Kemasan / Umum"}
    )

    return df.reset_index(drop=True)

# ==========================================
# 2. KALKULASI IMT, BMR, TDEE & TARGET GIZI
# ==========================================
def hitung_status_dan_target(berat_kg, tinggi_cm, usia, gender, faktor_aktivitas):
    tinggi_m = tinggi_cm / 100.0
    imt = berat_kg / (tinggi_m ** 2)

    # Klasifikasi IMT Asia-Pasifik / Kemenkes RI
    if imt < 18.5:
        status_info = {
            "kategori": "Berat Badan Kurang (Underweight)",
            "rentang": "IMT < 18,5 kg/m²",
            "css_class": "status-info",
            "icon": "ℹ️",
            "keterangan": "Tidak diterapkan defisit kalori. Sistem menyusun menu untuk memenuhi energi pemeliharaan harian."
        }
    elif imt < 23.0:
        status_info = {
            "kategori": "Berat Badan Normal",
            "rentang": "IMT 18,5 – 22,9 kg/m²",
            "css_class": "status-success",
            "icon": "✅",
            "keterangan": "Status gizi ideal. Tidak diterapkan defisit kalori (menggunakan kalori pemeliharaan / TDEE)."
        }
    elif imt < 25.0:
        status_info = {
            "kategori": "Kelebihan Berat Badan (Overweight / Pra-Obesitas)",
            "rentang": "IMT 23,0 – 24,9 kg/m²",
            "css_class": "status-warning",
            "icon": "⚠️",
            "keterangan": "Sistem mengaktifkan defisit kalori ringan (-500 kkal/hari) dan pembatasan gula, lemak, serta natrium."
        }
    elif imt < 30.0:
        status_info = {
            "kategori": "Obesitas Tingkat I",
            "rentang": "IMT 25,0 – 29,9 kg/m²",
            "css_class": "status-warning",
            "icon": "⚠️",
            "keterangan": "Terdeteksi Obesitas Tingkat I. Sistem menerapkan defisit aman -500 kkal/hari dengan pola tinggi protein (25%)."
        }
    else:
        status_info = {
            "kategori": "Obesitas Tingkat II (Obesitas Berat)",
            "rentang": "IMT ≥ 30,0 kg/m²",
            "css_class": "status-error",
            "icon": "🚨",
            "keterangan": "Terdeteksi Obesitas Tingkat II. Sistem menerapkan defisit terkendali -500 kkal/hari, tinggi protein (25%), dan filter ketat gula/lemak/natrium."
        }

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

    return round(imt, 2), status_info, round(bmr, 1), round(tdee, 1), target_harian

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
# 4. HERO HEADER & SIDEBAR PROFIL
# ==========================================
st.markdown("""
<div class="hero-banner">
    <div class="hero-badge-row">
        <span class="hero-badge">🥗 Smart Clinical Nutrition</span>
        <span class="hero-badge">📐 Mifflin-St Jeor & IMT Kemenkes RI</span>
        <span class="hero-badge">🤖 Content-Based Filtering (Cosine Similarity)</span>
    </div>
    <h1 class="hero-title">Sistem Rekomendasi Menu Makanan Indonesia bagi Individu dengan Obesitas</h1>
    <p class="hero-subtitle">
        Personalisasi rencana menu harian berdasarkan kebutuhan kalori dan keseimbangan makronutrien 
        menggunakan dataset <em>Informasi Nilai Gizi Indonesia</em>.
    </p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <h3>📋 Profil Antropometri</h3>
        <p>Lengkapi data fisik untuk kalkulasi target gizi</p>
    </div>
    """, unsafe_allow_html=True)

    gender = st.radio("Jenis Kelamin", ["Pria", "Wanita"], index=None, horizontal=True)
    usia = st.number_input(
        "Usia (tahun)", min_value=15, max_value=80, value=None,
        placeholder="Contoh: 30", help="Rentang usia dewasa 15–80 tahun"
    )

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        berat_kg = st.number_input(
            "Berat (kg)", min_value=35.0, max_value=250.0, value=None,
            step=0.5, placeholder="85.0"
        )
    with col_sb2:
        tinggi_cm = st.number_input(
            "Tinggi (cm)", min_value=120.0, max_value=220.0, value=None,
            step=0.5, placeholder="165.0"
        )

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

    st.markdown("""
    <div class="sidebar-note">
        <strong>🛡️ Batas Aman Klinis per Sajian:</strong><br>
        • Gula ≤ 10 g &nbsp;|&nbsp; Lemak ≤ 20 g<br>
        • Natrium ≤ 700 mg<br>
        • Defisit terkendali -500 kkal (IMT ≥ 23)
    </div>
    """, unsafe_allow_html=True)

if tombol_hitung:
    if None in (gender, usia, berat_kg, tinggi_cm, label_aktivitas):
        st.sidebar.error("⚠️ Harap lengkapi seluruh data profil Anda terlebih dahulu.")
    else:
        st.session_state.sudah_submit = True

# ==========================================
# 5. TAMPILAN UTAMA
# ==========================================
if not st.session_state.sudah_submit:
    st.info("👈 **Mulai Sekarang:** Lengkapi data profil Anda pada panel **Profil Antropometri** di sebelah kiri, lalu klik tombol **Rekomendasikan Menu**.")

    col_info1, col_info2, col_info3 = st.columns(3, gap="medium")
    with col_info1:
        st.markdown("""
        <div class="step-card">
            <span class="step-pill">LANGKAH 01</span>
            <h3 class="step-title">1️⃣ Input Profil Pengguna</h3>
            <p class="step-desc">Masukkan jenis kelamin, usia, berat badan, tinggi badan, serta tingkat aktivitas fisik harian Anda pada sidebar.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_info2:
        st.markdown("""
        <div class="step-card">
            <span class="step-pill">LANGKAH 02</span>
            <h3 class="step-title">2️⃣ Analisis Klinis & Gizi</h3>
            <p class="step-desc">Sistem menentukan kategori IMT (standar Asia-Pasifik/Kemenkes RI), BMR (<em>Mifflin-St Jeor</em>), dan target defisit aman.</p>
        </div>
        """, unsafe_allow_html=True)
    with col_info3:
        st.markdown("""
        <div class="step-card">
            <span class="step-pill">LANGKAH 03</span>
            <h3 class="step-title">3️⃣ Rekomendasi Menu CBF</h3>
            <p class="step-desc">Algoritma <em>Cosine Similarity</em> menyusun menu sarapan, makan siang, malam, dan selingan yang paling selaras dengan kebutuhan gizi Anda.</p>
        </div>
        """, unsafe_allow_html=True)
else:
    faktor_aktivitas = aktivitas_opsi[label_aktivitas]

    try:
        df_menu = load_and_clean_data("nilai-gizi.csv")
    except FileNotFoundError:
        st.error("File `nilai-gizi.csv` tidak ditemukan. Pastikan file berada dalam satu folder dengan `app.py`.")
        st.stop()

    imt, status_info, bmr, tdee, target_harian = hitung_status_dan_target(
        berat_kg, tinggi_cm, usia, gender, faktor_aktivitas
    )

    # --- BAGIAN 1: STATUS TINGKAT OBESITAS & TARGET HARIAN ---
    st.markdown('<div class="section-heading">📊 Status Gizi & Target Kebutuhan Nutrisi Harian</div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="status-card {status_info['css_class']}">
        <div class="status-header">
            <h3 class="status-title">{status_info['icon']} Status Gizi: {status_info['kategori']}</h3>
            <span class="status-imt-pill">IMT: {imt} kg/m² ({status_info['rentang']})</span>
        </div>
        <p class="status-desc">{status_info['keterangan']}</p>
    </div>
    """, unsafe_allow_html=True)

    # 4 KPI Cards
    col1, col2, col3, col4 = st.columns(4, gap="medium")
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Indeks Massa Tubuh</div>
            <div class="kpi-value">{imt} <span style="font-size:0.95rem;font-weight:600;">kg/m²</span></div>
            <div class="kpi-sub">{status_info['rentang']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">BMR / TDEE Harian</div>
            <div class="kpi-value">{bmr} / {tdee}</div>
            <div class="kpi-sub">Energi Basal & Total (kkal)</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        sub_kal = "-500 kkal defisit aman" if imt >= 23.0 else "Kalori pemeliharaan"
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Target Kalori Harian</div>
            <div class="kpi-value">{target_harian['energy_kcal']} <span style="font-size:0.95rem;font-weight:600;">kkal</span></div>
            <div class="kpi-sub">{sub_kal}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">Basis Data Kandidat</div>
            <div class="kpi-value">{len(df_menu)} <span style="font-size:0.95rem;font-weight:600;">menu</span></div>
            <div class="kpi-sub">Kemasan & Non-Kemasan</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 4 Macro Target Cards
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        st.markdown(f"""
        <div class="macro-card">
            <div class="macro-top">
                <span class="macro-name">🥩 Target Protein</span>
                <span class="macro-ratio">25% Kalori</span>
            </div>
            <div class="macro-val">{target_harian['protein_g']} g</div>
            <div class="macro-note">Menjaga massa otot selama program penurunan berat badan.</div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="macro-card">
            <div class="macro-top">
                <span class="macro-name">🍚 Target Karbohidrat</span>
                <span class="macro-ratio">50% Kalori</span>
            </div>
            <div class="macro-val">{target_harian['carbohydrate_g']} g</div>
            <div class="macro-note">Sumber energi utama untuk aktivitas fisik dan fungsi otak.</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
        <div class="macro-card">
            <div class="macro-top">
                <span class="macro-name">🥑 Target Lemak</span>
                <span class="macro-ratio">25% Kalori</span>
            </div>
            <div class="macro-val">{target_harian['fat_g']} g</div>
            <div class="macro-note">Mendukung penyerapan vitamin dengan pembatasan lemak berlebih.</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
        <div class="macro-card">
            <div class="macro-top">
                <span class="macro-name">🥦 Target Serat Pangan</span>
                <span class="macro-ratio">AKG Harian</span>
            </div>
            <div class="macro-val">{target_harian['fiber_g']} g</div>
            <div class="macro-note">Memperlambat pengosongan lambung agar kenyang lebih lama.</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # --- BAGIAN 2: REKOMENDASI MENU PER WAKTU MAKAN ---
    st.markdown('<div class="section-heading">🍽️ Rekomendasi Menu Harian (Content-Based Filtering)</div>', unsafe_allow_html=True)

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

            st.markdown(f"""
            <div class="session-target-bar">
                <span><strong>🎯 Target {nama_sesi}:</strong></span>
                <span>🔥 Energi: <strong>{target_sesi['energy_kcal']} kkal</strong></span>
                <span>🥩 Protein: <strong>{target_sesi['protein_g']} g</strong></span>
                <span>🍚 Karbo: <strong>{target_sesi['carbohydrate_g']} g</strong></span>
                <span>🥑 Lemak: <strong>{target_sesi['fat_g']} g</strong></span>
                <span>🥦 Serat: <strong>{target_sesi['fiber_g']} g</strong></span>
            </div>
            """, unsafe_allow_html=True)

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
                    "Produsen / Kategori": top_1["manufacturer"],
                    "Kalori (kkal)": top_1["energy_kcal"],
                    "Protein (g)": top_1["protein_g"],
                    "Karbohidrat (g)": top_1["carbohydrate_g"],
                    "Lemak (g)": top_1["fat_g"],
                    "Gula (g)": top_1["sugar_g"],
                    "Serat (g)": top_1["fiber_g"],
                    "Cosine Similarity": top_1["similarity_score"]
                })

                # Spotlight Card untuk Rekomendasi #1
                st.markdown(f"""
                <div class="spotlight-card">
                    <div class="spotlight-header">
                        <span class="spotlight-badge">🏆 REKOMENDASI UTAMA (TOP-1)</span>
                        <span class="spotlight-score">Skor Kemiripan: {top_1['similarity_score']:.4f}</span>
                    </div>
                    <div class="spotlight-food">{top_1['name']}</div>
                    <div class="spotlight-mfg">Kategori / Produsen: <strong>{top_1['manufacturer']}</strong></div>
                    <div class="nutrient-pills">
                        <span class="nutrient-pill">🔥 {top_1['energy_kcal']} kkal</span>
                        <span class="nutrient-pill">🥩 Protein {top_1['protein_g']} g</span>
                        <span class="nutrient-pill">🍚 Karbo {top_1['carbohydrate_g']} g</span>
                        <span class="nutrient-pill">🥑 Lemak {top_1['fat_g']} g</span>
                        <span class="nutrient-pill">🍬 Gula {top_1['sugar_g']} g</span>
                        <span class="nutrient-pill">🧂 Natrium {top_1['sodium_mg']} mg</span>
                        <span class="nutrient-pill">🥦 Serat {top_1['fiber_g']} g</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.caption("📋 **5 Kandidat Menu Teratas (Top-5) Berdasarkan Cosine Similarity:**")
                tampil_cols = [
                    "name", "manufacturer", "energy_kcal", "protein_g", "carbohydrate_g",
                    "fat_g", "sugar_g", "sodium_mg", "fiber_g", "similarity_score"
                ]
                df_tampil = hasil_cbf[tampil_cols].rename(columns={
                    "name": "Nama Makanan",
                    "manufacturer": "Produsen / Kategori",
                    "energy_kcal": "Kalori (kkal)",
                    "protein_g": "Protein (g)",
                    "carbohydrate_g": "Karbo (g)",
                    "fat_g": "Lemak (g)",
                    "sugar_g": "Gula (g)",
                    "sodium_mg": "Natrium (mg)",
                    "fiber_g": "Serat (g)",
                    "similarity_score": "Skor Kemiripan"
                })
                st.dataframe(
                    df_tampil,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Skor Kemiripan": st.column_config.ProgressColumn(
                            "Skor Kemiripan",
                            help="Nilai Cosine Similarity (0.0000 - 1.0000)",
                            format="%.4f",
                            min_value=0.0,
                            max_value=1.0,
                        )
                    }
                )

    # --- BAGIAN 3: REKAPITULASI PAKET MENU HARIAN ---
    if menu_terpilih_harian:
        st.divider()
        st.markdown('<div class="section-heading">📋 Ringkasan Paket Menu Sehari Penuh (Top-1 per Waktu Makan)</div>', unsafe_allow_html=True)
        df_rekap = pd.DataFrame(menu_terpilih_harian)
        st.dataframe(
            df_rekap,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Cosine Similarity": st.column_config.ProgressColumn(
                    "Cosine Similarity",
                    format="%.4f",
                    min_value=0.0,
                    max_value=1.0,
                )
            }
        )

        csv_export = df_rekap.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Rencana Menu Harian (CSV)",
            data=csv_export,
            file_name="rekomendasi_menu_obesitas.csv",
            mime="text/csv",
            type="primary"
        )
