import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="DDD — Çok Matrisli Simülasyon ve Zaman Serisi Sistemi", layout="wide")

st.title("Dinamik Denge Diyalektiği (DDD) — Simülasyon ve Zaman Serisi Analizi")
st.markdown(
    "**Matematiksel Çekirdek:** $\\ddot{x} + \\delta \\dot{x} - \\alpha x + \\beta x^3 = \\gamma \\cos(\\omega t)$ "
    "| **Kritik Kırılma Eşiği:** $R > 1.20$"
)

# --- YAN PANEL: MATRİSLER ARASI AĞIRLIK VE BAŞLANGIÇ KOŞULLARI ---
st.sidebar.header("1. Matrisler Arası Birleşim Ağırlıkları")
w_psiko = st.sidebar.slider("Psikoloji / Bilinç Matrisi Payı (%)", 0, 100, 35)
w_tarih = st.sidebar.slider("Tarih / Siyaset Matrisi Payı (%)", 0, 100, 40)
w_ekono = st.sidebar.slider("Ekonomi / Mali Yapı Matrisi Payı (%)", 0, 100, 25)

toplam_w = max(w_psiko + w_tarih + w_ekono, 1)
W_P, W_T, W_E = w_psiko / toplam_w, w_tarih / toplam_w, w_ekono / toplam_w

st.sidebar.header("2. Duffing Çekirdeği & Başlangıç Koşulları")
x0 = st.sidebar.slider("Başlangıç Konumu x(0)", -2.0, 2.0, 0.15, 0.05)
v0 = st.sidebar.slider("Başlangıç Değişim Hızı v(0)", -2.0, 2.0, 0.00, 0.05)
omega = st.sidebar.slider("Dış Zorlama Frekansı (ω)", 0.50, 2.00, 1.20, 0.05)
t_max = st.sidebar.slider("Simülasyon Süresi (t)", 20, 150, 60, 10)

# --- SCIPY BAĞIMSIZ SAF NUMPY RK4 DİFERANSİYEL DENKLEM ÇÖZÜCÜ ---
def duffing_ivme(t, x, v, delta, alpha, beta, gamma, omega):
    return -delta * v + alpha * x - beta * (x ** 3) + gamma * np.cos(omega * t)

def coz_duffing_rk4(x0, v0, t_max, delta, alpha, beta, gamma, omega, adim_sayisi=2500):
    t = np.linspace(0, t_max, adim_sayisi)
    dt = t[1] - t[0]
    x = np.zeros(adim_sayisi)
    v = np.zeros(adim_sayisi)
    x[0], v[0] = x0, v0

    for i in range(adim_sayisi - 1):
        ti, xi, vi = t[i], x[i], v[i]

        k1_x = vi
        k1_v = duffing_ivme(ti, xi, vi, delta, alpha, beta, gamma, omega)

        k2_x = vi + 0.5 * dt * k1_v
        k2_v = duffing_ivme(ti + 0.5 * dt, xi + 0.5 * dt * k1_x, vi + 0.5 * dt * k1_v, delta, alpha, beta, gamma, omega)

        k3_x = vi + 0.5 * dt * k2_v
        k3_v = duffing_ivme(ti + 0.5 * dt, xi + 0.5 * dt * k2_x, vi + 0.5 * dt * k2_v, delta, alpha, beta, gamma, omega)

        k4_x = vi + dt * k3_v
        k4_v = duffing_ivme(ti + dt, xi + dt * k3_x, vi + dt * k3_v, delta, alpha, beta, gamma, omega)

        x[i + 1] = xi + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
        v[i + 1] = vi + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)

    return t, x, v

# --- ORTAK KATSAYI HESAPLAMA FONKSİYONU ---
def hesapla_katsayilar(satir, W_P, W_T, W_E):
    # 1. Psikoloji Matrisi
    delta_p = (0.20*satir["p_d1"] + 0.16*satir["p_d2"] + 0.14*satir["p_d3"] +
               0.19*satir["p_d4"] + 0.16*satir["p_d5"] + 0.15*satir["p_d6"]) / 10.0
    alpha_p = (0.37*satir["p_a1"] + 0.33*satir["p_a2"] + 0.30*satir["p_a3"]) / 5.0
    beta_p  = ((0.36*satir["p_b1"] + 0.34*satir["p_b2"] + 0.30*satir["p_b3"]) / 5.0) * 1.25
    gamma_p = ((0.28*satir["p_g1"] + 0.26*satir["p_g2"] + 0.24*satir["p_g3"] + 0.22*satir["p_g4"]) / 10.0) * 1.20

    # 2. Tarih / Siyaset Matrisi
    delta_t = (0.36*satir["t_d1"] + 0.34*satir["t_d2"] + 0.30*satir["t_d3"]) / 10.0
    alpha_t = (0.37*satir["t_a1"] + 0.33*satir["t_a2"] + 0.30*satir["t_a3"]) / 5.0
    beta_t  = ((0.36*satir["t_b1"] + 0.34*satir["t_b2"] + 0.30*satir["t_b3"]) / 5.0) * 1.25
    gamma_t = ((0.36*satir["t_g1"] + 0.34*satir["t_g2"] + 0.30*satir["t_g3"]) / 10.0) * 1.20

    # 3. Ekonomi Matrisi
    delta_e = (0.40*satir["e_d1"] + 0.35*satir["e_d2"] + 0.25*satir["e_d3"]) / 10.0
    alpha_e = (0.40*satir["e_a1"] + 0.35*satir["e_a2"] + 0.25*satir["e_a3"]) / 5.0
    beta_e  = ((0.40*satir["e_b1"] + 0.35*satir["e_b2"] + 0.25*satir["e_b3"]) / 5.0) * 1.25
    gamma_e = ((0.45*satir["e_g1"] + 0.35*satir["e_g2"] + 0.20*satir["e_g3"]) / 10.0) * 1.20

    delta = max(W_P * delta_p + W_T * delta_t + W_E * delta_e, 0.05)
    alpha = max(W_P * alpha_p + W_T * alpha_t + W_E * alpha_e, 0.10)
    beta  = max(W_P * beta_p  + W_T * beta_t  + W_E * beta_e,  0.10)
    gamma = W_P * gamma_p + W_T * gamma_t + W_E * gamma_e
    R_val = gamma / (delta * np.sqrt(alpha))

    return pd.Series([delta, alpha, beta, gamma, R_val], index=["delta", "alpha", "beta", "gamma", "R"])

# --- ANA MODÜL SEÇİMİ ---
mod_csv, mod_manuel = st.tabs([
    "Tarihsel Zaman Serisi Analizi (CSV Yükle & R(t) Grafiği)",
    "Tekil Olay / Manuel Parametre Simülasyonu"
])

# ==============================================================================
# MODÜL 1: CSV YÜKLEME VE ZAMAN İÇİNDE R DEĞİŞİMİ GRAFİĞİ
# ==============================================================================
with mod_csv:
    st.subheader("1. Kodlama Cetveli (CSV) Yükleme ve Şablon İndirme")
    st.markdown(
        "Birincil kaynaklardan kodlanan tarihsel kesitleri (0–10 arası puanlar) içeren CSV dosyasını yükleyin. "
        "Sistem her tarihsel olay için $\\delta, \\alpha, \\beta, \\gamma$ ve $R$ değerlerini otomatik hesaplar."
    )

    ornek_veri = pd.DataFrame([
        {
            "Tarih": "1876-08-31", "Olay": "II. Abdülhamid'in Cülusu", "Kaynak": "BOA / Takvim-i Vekayi",
            "p_d1": 5.0, "p_d2": 4.5, "p_d3": 5.5, "p_d4": 5.0, "p_d5": 4.0, "p_d6": 4.5,
            "p_a1": 6.5, "p_a2": 6.0, "p_a3": 6.0, "p_b1": 5.0, "p_b2": 4.5, "p_b3": 4.5,
            "p_g1": 5.5, "p_g2": 5.0, "p_g3": 5.0, "p_g4": 5.0,
            "t_d1": 5.0, "t_d2": 6.0, "t_d3": 5.5, "t_a1": 6.0, "t_a2": 6.0, "t_a3": 6.0,
            "t_b1": 5.0, "t_b2": 4.5, "t_b3": 4.5, "t_g1": 6.0, "t_g2": 6.5, "t_g3": 4.5,
            "e_d1": 4.5, "e_d2": 5.0, "e_d3": 5.0, "e_a1": 5.5, "e_a2": 5.5, "e_a3": 5.0,
            "e_b1": 5.5, "e_b2": 5.0, "e_b3": 5.0, "e_g1": 6.5, "e_g2": 5.0, "e_g3": 5.0
        },
        {
            "Tarih": "1876-12-23", "Olay": "Kanun-ı Esasi'nin İlanı ve Tersane Konferansı", "Kaynak": "Meclis-i Mebusan Zabıtları",
            "p_d1": 5.5, "p_d2": 5.0, "p_d3": 6.0, "p_d4": 5.5, "p_d5": 4.5, "p_d6": 4.5,
            "p_a1": 6.0, "p_a2": 5.0, "p_a3": 5.5, "p_b1": 6.0, "p_b2": 6.5, "p_b3": 6.0,
            "p_g1": 6.5, "p_g2": 6.0, "p_g3": 5.5, "p_g4": 5.0,
            "t_d1": 4.5, "t_d2": 5.5, "t_d3": 5.0, "t_a1": 5.5, "t_a2": 5.0, "t_a3": 5.5,
            "t_b1": 6.0, "t_b2": 5.5, "t_b3": 6.0, "t_g1": 7.5, "t_g2": 7.0, "t_g3": 5.5,
            "e_d1": 4.0, "e_d2": 4.5, "e_d3": 5.0, "e_a1": 5.0, "e_a2": 5.5, "e_a3": 5.0,
            "e_b1": 6.0, "e_b2": 5.5, "e_b3": 5.5, "e_g1": 7.0, "e_g2": 6.0, "e_g3": 5.0
        },
        {
            "Tarih": "1877-04-24", "Olay": "93 Harbi'nin Başlaması", "Kaynak": "BOA Hariciye ve İrade Tasnifleri",
            "p_d1": 6.0, "p_d2": 5.5, "p_d3": 5.0, "p_d4": 7.0, "p_d5": 5.0, "p_d6": 4.5,
            "p_a1": 5.5, "p_a2": 4.5, "p_a3": 5.0, "p_b1": 7.0, "p_b2": 6.5, "p_b3": 7.0,
            "p_g1": 8.0, "p_g2": 7.0, "p_g3": 6.5, "p_g4": 6.5,
            "t_d1": 5.5, "t_d2": 5.0, "t_d3": 5.0, "t_a1": 6.5, "t_a2": 4.5, "t_a3": 5.5,
            "t_b1": 7.0, "t_b2": 6.5, "t_b3": 7.0, "t_g1": 8.5, "t_g2": 7.5, "t_g3": 6.0,
            "e_d1": 3.5, "e_d2": 4.0, "e_d3": 4.5, "e_a1": 4.5, "e_a2": 5.0, "e_a3": 4.5,
            "e_b1": 7.5, "e_b2": 7.0, "e_b3": 6.5, "e_g1": 7.5, "e_g2": 8.5, "e_g3": 6.0
        },
        {
            "Tarih": "1878-02-13", "Olay": "Meclis-i Mebusan'ın Tatili", "Kaynak": "BOA Yıldız Esas Evrakı",
            "p_d1": 6.5, "p_d2": 5.5, "p_d3": 6.5, "p_d4": 7.5, "p_d5": 5.5, "p_d6": 5.0,
            "p_a1": 7.0, "p_a2": 5.5, "p_a3": 5.0, "p_b1": 7.5, "p_b2": 7.0, "p_b3": 7.5,
            "p_g1": 8.5, "p_g2": 7.5, "p_g3": 6.0, "p_g4": 7.0,
            "t_d1": 7.0, "t_d2": 5.5, "t_d3": 6.0, "t_a1": 7.5, "t_a2": 5.5, "t_a3": 5.5,
            "t_b1": 7.5, "t_b2": 7.5, "t_b3": 7.5, "t_g1": 8.5, "t_g2": 8.0, "t_g3": 7.0,
            "e_d1": 3.0, "e_d2": 3.5, "e_d3": 4.0, "e_a1": 4.5, "e_a2": 5.0, "e_a3": 4.0,
            "e_b1": 8.0, "e_b2": 8.0, "e_b3": 7.0, "e_g1": 8.0, "e_g2": 8.5, "e_g3": 6.5
        },
        {
            "Tarih": "1878-05-20", "Olay": "Çırağan Vakası (Ali Suavi Baskını)", "Kaynak": "Basiret Gazetesi / Yıldız Mahkeme Zabıtları",
            "p_d1": 4.5, "p_d2": 4.0, "p_d3": 4.5, "p_d4": 6.5, "p_d5": 4.5, "p_d6": 4.0,
            "p_a1": 5.0, "p_a2": 3.5, "p_a3": 4.0, "p_b1": 9.0, "p_b2": 8.5, "p_b3": 9.0,
            "p_g1": 9.5, "p_g2": 8.5, "p_g3": 8.0, "p_g4": 7.5,
            "t_d1": 5.0, "t_d2": 4.0, "t_d3": 4.5, "t_a1": 5.5, "t_a2": 4.0, "t_a3": 4.5,
            "t_b1": 9.5, "t_b2": 9.0, "t_b3": 9.0, "t_g1": 9.0, "t_g2": 8.5, "t_g3": 8.5,
            "e_d1": 2.5, "e_d2": 3.0, "e_d3": 3.5, "e_a1": 4.0, "e_a2": 4.5, "e_a3": 4.0,
            "e_b1": 8.5, "e_b2": 9.0, "e_b3": 7.5, "e_g1": 8.5, "e_g2": 8.5, "e_g3": 7.0
        },
        {
            "Tarih": "1878-07-13", "Olay": "Berlin Antlaşması ve Yıldız Rejiminin Konsolidasyonu", "Kaynak": "BOA Muahedenameler",
            "p_d1": 7.5, "p_d2": 6.5, "p_d3": 7.0, "p_d4": 8.0, "p_d5": 6.5, "p_d6": 6.0,
            "p_a1": 7.5, "p_a2": 7.0, "p_a3": 6.5, "p_b1": 6.0, "p_b2": 5.5, "p_b3": 5.5,
            "p_g1": 6.5, "p_g2": 6.5, "p_g3": 5.0, "p_g4": 6.0,
            "t_d1": 8.5, "t_d2": 7.5, "t_d3": 7.5, "t_a1": 8.5, "t_a2": 7.0, "t_a3": 7.0,
            "t_b1": 5.5, "t_b2": 5.5, "t_b3": 5.0, "t_g1": 7.0, "t_g2": 7.5, "t_g3": 5.5,
            "e_d1": 4.0, "e_d2": 4.5, "e_d3": 4.5, "e_a1": 5.5, "e_a2": 5.5, "e_a3": 5.0,
            "e_b1": 6.5, "e_b2": 6.5, "e_b3": 6.0, "e_g1": 7.5, "e_g2": 6.0, "e_g3": 5.5
        }
    ])

    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        yuklenen_dosya = st.file_uploader("Kodlama Cetveli CSV Dosyasını Seçin (.csv)", type=["csv"])
    with col_up2:
        st.markdown("**Şablon CSV Dosyası**")
        csv_sablon = ornek_veri.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="Örnek Kodlama Cetvelini İndir (.csv)",
            data=csv_sablon,
            file_name="ddd_kodlama_cetveli_sablon.csv",
            mime="text/csv"
        )

    if yuklenen_dosya is not None:
        df = pd.read_csv(yuklenen_dosya)
        st.success(f"Yüklenen veri seti aktif: {len(df)} tarihsel kesit işlendi.")
    else:
        df = ornek_veri.copy()
        st.info("Dosya yüklenmediği için yerleşik **Çırağan Vakası (1876–1878)** örnek kodlama seti gösteriliyor.")

    sonuc_df = df.copy()
    sonuc_df[["delta", "alpha", "beta", "gamma", "R"]] = sonuc_df.apply(
        hesapla_katsayilar, args=(W_P, W_T, W_E), axis=1
    )
    sonuc_df["Durum"] = np.where(sonuc_df["R"] > 1.20, "EŞİK AŞILDI (Kırılma)", "Eşik Altı (Denge)")

    # --- ZAMAN İÇİNDE R DEĞİŞİMİ GRAFİĞİ ---
    fig_r = go.Figure()
    renkler = ["#d62728" if r > 1.20 else "#1f77b4" for r in sonuc_df["R"]]
    fig_r.add_trace(go.Scatter(
        x=sonuc_df["Tarih"],
        y=sonuc_df["R"],
        mode="lines+markers+text",
        name="Sistem Kırılma Oranı R(t)",
        text=sonuc_df["R"].round(2),
        textposition="top center",
        line=dict(color="#2c3e50", width=2.5),
        marker=dict(size=12, color=renkler, line=dict(width=1.5, color="white")),
        customdata=np.stack((sonuc_df["Olay"], sonuc_df["Kaynak"], sonuc_df["Durum"]), axis=-1),
        hovertemplate=(
            "<b>%{x} — %{customdata[0]}</b><br>"
            "Hesaplanan R: %{y:.3f}<br>"
            "Rejim: %{customdata[2]}<br>"
            "Birincil Kaynak: %{customdata[1]}<extra></extra>"
        )
    ))

    fig_r.add_hline(
        y=1.20,
        line_dash="dash",
        line_color="#d62728",
        annotation_text="Kritik Kırılma Eşiği (R = 1.20)",
        annotation_position="bottom right"
    )

    fig_r.update_layout(
        title="Tarihsel Süreçte R(t) Değişimi ve Kritik Eşik Kırılma Analizi",
        xaxis_title="Tarihsel Kesit",
        yaxis_title="Boyutsuz Kırılma Oranı (R)",
        height=460,
        template="plotly_white"
    )
    st.plotly_chart(fig_r, use_container_width=True)

    # --- SEÇİLİ TARİHSEL OLAYIN FAZ UZAYI SİMÜLASYONU ---
    st.subheader("2. Seçili Tarihsel Kesitin Faz Uzayı ve Çekici Analizi")
    secili_olay = st.selectbox(
        "Faz uzayını incelemek istediğiniz tarihsel kesiti seçin:",
        options=sonuc_df.index,
        format_func=lambda idx: f"{sonuc_df.loc[idx, 'Tarih']} — {sonuc_df.loc[idx, 'Olay']} (R = {sonuc_df.loc[idx, 'R']:.2f})"
    )

    satir_sec = sonuc_df.loc[secili_olay]
    t_sim, x_sim, v_sim = coz_duffing_rk4(
        x0, v0, t_max,
        satir_sec["delta"], satir_sec["alpha"], satir_sec["beta"], satir_sec["gamma"], omega
    )

    fig_faz = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"Zaman Serisi x(t) — {satir_sec['Olay']}", "Faz Uzayı Yörüngesi (x vs dx/dt)")
    )
    fig_faz.add_trace(
        go.Scatter(x=t_sim, y=x_sim, mode="lines", name="Konum x(t)", line=dict(color="#1f77b4", width=2)),
        row=1, col=1
    )
    fig_faz.add_trace(
        go.Scatter(x=x_sim, y=v_sim, mode="lines", name="Faz Yörüngesi", line=dict(color="#d62728", width=1.5)),
        row=1, col=2
    )
    fig_faz.add_trace(
        go.Scatter(x=[x0], y=[v0], mode="markers", name="Başlangıç (t=0)", marker=dict(color="black", size=9)),
        row=1, col=2
    )
    fig_faz.update_xaxes(title_text="Simülasyon Zamanı (t)", row=1, col=1)
    fig_faz.update_yaxes(title_text="Konum / Enerji (x)", row=1, col=1)
    fig_faz.update_xaxes(title_text="Konum (x)", row=1, col=2)
    fig_faz.update_yaxes(title_text="Değişim Hızı (dx/dt)", row=1, col=2)
    fig_faz.update_layout(height=440, template="plotly_white")
    st.plotly_chart(fig_faz, use_container_width=True)

    st.subheader("3. Hesaplanan Katsayılar Tablosu")
    ozet_tablo = sonuc_df[["Tarih", "Olay", "Kaynak", "delta", "alpha", "beta", "gamma", "R", "Durum"]]
    st.dataframe(ozet_tablo, use_container_width=True)

    cikti_csv = ozet_tablo.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Analiz Sonuçlarını TÜBİTAK Raporu İçin İndir (.csv)",
        data=cikti_csv,
        file_name="ddd_analiz_sonuclari.csv",
        mime="text/csv"
    )

# ==============================================================================
# MODÜL 2: MANUEL SÜRGÜLER İLE TEKİL DENEY MODU
# ==============================================================================
with mod_manuel:
    st.subheader("Tekil Kesit İçin Manuel Matris Sürgüleri")
    tab_p, tab_t, tab_e = st.tabs(["1. Psikoloji Matrisi", "2. Tarih / Siyaset Matrisi", "3. Ekonomi Matrisi"])

    with tab_p:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            p_d1 = st.slider("2.1.1 Bastırma (%20)", 0.0, 10.0, 5.0, 0.5, key="m_pd1")
            p_d2 = st.slider("2.1.2 İnkâr (%16)", 0.0, 10.0, 5.0, 0.5, key="m_pd2")
            p_d3 = st.slider("2.1.3 Rasyonalizasyon (%14)", 0.0, 10.0, 5.0, 0.5, key="m_pd3")
            p_d4 = st.slider("2.2.1 Korku/Tehdit (%19)", 0.0, 10.0, 6.0, 0.5, key="m_pd4")
            p_d5 = st.slider("2.2.2 Suçluluk/Utanç (%16)", 0.0, 10.0, 4.0, 0.5, key="m_pd5")
            p_d6 = st.slider("2.2.3 Dışlanma Korkusu (%15)", 0.0, 10.0, 4.0, 0.5, key="m_pd6")
        with c2:
            p_a1 = st.slider("4.1 Bilişsel Tutarlılık (%37)", 0.0, 10.0, 6.0, 0.5, key="m_pa1")
            p_a2 = st.slider("4.2 Alışkanlık/Atalet (%33)", 0.0, 10.0, 5.0, 0.5, key="m_pa2")
            p_a3 = st.slider("4.3 Normatif Uyum (%30)", 0.0, 10.0, 5.0, 0.5, key="m_pa3")
        with c3:
            p_b1 = st.slider("6.1 Polarizasyon (%36)", 0.0, 10.0, 6.5, 0.5, key="m_pb1")
            p_b2 = st.slider("6.2 Paradigma Dönüşümü (%34)", 0.0, 10.0, 6.0, 0.5, key="m_pb2")
            p_b3 = st.slider("6.3 Bifurkasyon (%30)", 0.0, 10.0, 6.0, 0.5, key="m_pb3")
        with c4:
            p_g1 = st.slider("7.1 Akut Kriz (%28)", 0.0, 10.0, 7.0, 0.5, key="m_pg1")
            p_g2 = st.slider("7.2 Sosyal Tazyik (%26)", 0.0, 10.0, 6.0, 0.5, key="m_pg2")
            p_g3 = st.slider("7.3 Arketipsel Tetikleyici (%24)", 0.0, 10.0, 5.0, 0.5, key="m_pg3")
            p_g4 = st.slider("7.4 Kronik Yükler (%22)", 0.0, 10.0, 5.0, 0.5, key="m_pg4")

    with tab_t:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            t_d1 = st.slider("2.1 Kolluk/İstihbarat (%36)", 0.0, 10.0, 6.5, 0.5, key="m_td1")
            t_d2 = st.slider("2.2 Bürokrasi Ataleti (%34)", 0.0, 10.0, 5.5, 0.5, key="m_td2")
            t_d3 = st.slider("2.3 Geleneksel Sansür (%30)", 0.0, 10.0, 5.0, 0.5, key="m_td3")
        with c2:
            t_a1 = st.slider("4.1 Merkezi Otorite (%37)", 0.0, 10.0, 7.0, 0.5, key="m_ta1")
            t_a2 = st.slider("4.2 İdari Atalet (%33)", 0.0, 10.0, 5.5, 0.5, key="m_ta2")
            t_a3 = st.slider("4.3 İtaat Kültürü (%30)", 0.0, 10.0, 5.0, 0.5, key="m_ta3")
        with c3:
            t_b1 = st.slider("6.1 İhtilal Çarpanı (%36)", 0.0, 10.0, 7.5, 0.5, key="m_tb1")
            t_b2 = st.slider("6.2 Meşruiyet Çöküşü (%34)", 0.0, 10.0, 6.5, 0.5, key="m_tb2")
            t_b3 = st.slider("6.3 Kaos Alanı (%30)", 0.0, 10.0, 6.5, 0.5, key="m_tb3")
        with c4:
            t_g1 = st.slider("7.1 Büyük Devletler (%36)", 0.0, 10.0, 7.5, 0.5, key="m_tg1")
            t_g2 = st.slider("7.2 Düyun-u Umumiye (%34)", 0.0, 10.0, 7.0, 0.5, key="m_tg2")
            t_g3 = st.slider("7.3 Sürgün Muhalefet (%30)", 0.0, 10.0, 6.0, 0.5, key="m_tg3")

    with tab_e:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            e_d1 = st.slider("Hazine Rezervi (%40)", 0.0, 10.0, 4.0, 0.5, key="m_ed1")
            e_d2 = st.slider("Vergi Tahsilatı (%35)", 0.0, 10.0, 4.5, 0.5, key="m_ed2")
            e_d3 = st.slider("İç Üretim Direnci (%25)", 0.0, 10.0, 5.0, 0.5, key="m_ed3")
        with c2:
            e_a1 = st.slider("Bütçe Disiplini (%40)", 0.0, 10.0, 5.0, 0.5, key="m_ea1")
            e_a2 = st.slider("Mülkiyet İstikrarı (%35)", 0.0, 10.0, 5.5, 0.5, key="m_ea2")
            e_a3 = st.slider("Piyasa Uyumu (%25)", 0.0, 10.0, 5.0, 0.5, key="m_ea3")
        with c3:
            e_b1 = st.slider("Enflasyon / Kaime (%40)", 0.0, 10.0, 7.0, 0.5, key="m_eb1")
            e_b2 = st.slider("Geçim Krizi (%35)", 0.0, 10.0, 7.0, 0.5, key="m_eb2")
            e_b3 = st.slider("Ticari Daralma (%25)", 0.0, 10.0, 6.0, 0.5, key="m_eb3")
        with c4:
            e_g1 = st.slider("Dış Borç Yükü (%45)", 0.0, 10.0, 7.5, 0.5, key="m_eg1")
            e_g2 = st.slider("Savaş Finansmanı (%35)", 0.0, 10.0, 7.5, 0.5, key="m_eg2")
            e_g3 = st.slider("Ticaret Şoku (%20)", 0.0, 10.0, 5.5, 0.5, key="m_eg3")

    manuel_satir = {
        "p_d1": p_d1, "p_d2": p_d2, "p_d3": p_d3, "p_d4": p_d4, "p_d5": p_d5, "p_d6": p_d6,
        "p_a1": p_a1, "p_a2": p_a2, "p_a3": p_a3, "p_b1": p_b1, "p_b2": p_b2, "p_b3": p_b3,
        "p_g1": p_g1, "p_g2": p_g2, "p_g3": p_g3, "p_g4": p_g4,
        "t_d1": t_d1, "t_d2": t_d2, "t_d3": t_d3, "t_a1": t_a1, "t_a2": t_a2, "t_a3": t_a3,
        "t_b1": t_b1, "t_b2": t_b2, "t_b3": t_b3, "t_g1": t_g1, "t_g2": t_g2, "t_g3": t_g3,
        "e_d1": e_d1, "e_d2": e_d2, "e_d3": e_d3, "e_a1": e_a1, "e_a2": e_a2, "e_a3": e_a3,
        "e_b1": e_b1, "e_b2": e_b2, "e_b3": e_b3, "e_g1": e_g1, "e_g2": e_g2, "e_g3": e_g3
    }
    m_sonuc = hesapla_katsayilar(manuel_satir, W_P, W_T, W_E)

    st.divider()
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Sönüm (δ)", f"{m_sonuc['delta']:.3f}")
    k2.metric("Sertlik (α)", f"{m_sonuc['alpha']:.3f}")
    k3.metric("Nonlineerlik (β)", f"{m_sonuc['beta']:.3f}")
    k4.metric("Dış Kuvvet (γ)", f"{m_sonuc['gamma']:.3f}")
    k5.metric("Hesaplanan R", f"{m_sonuc['R']:.2f}", delta=f"{m_sonuc['R'] - 1.20:+.2f}")
