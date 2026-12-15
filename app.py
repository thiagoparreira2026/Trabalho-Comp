import base64
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from sklearn.metrics import accuracy_score, log_loss

from campeonato import (
    Campeonato,
    ModeloEnsemble,
    criar_estado_inicial,
    derivar_diferencas,
    lado_poisson,
    probs_de_lambdas,
    simular_varios,
)

TIMES_20 = [
    "Athletico-PR", "Atletico-GO", "Atletico-MG", "Bahia", "Botafogo-RJ",
    "Corinthians", "Cuiaba", "Flamengo", "Fluminense", "Fortaleza",
    "Gremio", "Internacional", "Juventude", "Palmeiras", "Bragantino",
    "Santos", "Sao Paulo", "Vasco", "Cruzeiro", "Coritiba",
]

COLUNAS = [
    "d_elo", "abs_d_elo", "d_ppg5", "d_saldo5", "d_mando",
    "d_temp", "d_descanso", "derrotas_seq_m", "derrotas_seq_v",
]

# Troque pelo valor de gamma que apareceu no print do Colab (ex: 1.0, 1.15, 1.3 ou 1.5)
GAMMA = 1.3

ZONAS = [
    (1, 4, "#2e9e5b", "Libertadores"),
    (5, 6, "#8fd19e", "Pré-Liberta"),
    (7, 12, "#4a90d9", "Sul-Americana"),
    (17, 20, "#d64545", "Rebaixamento"),
]


def nome_resultado(codigo, mandante, visitante):
    return [f"{mandante} vence", "Empate", f"{visitante} vence"][codigo]


PASTA = Path(__file__).parent

ESTILOS = {
    "Flamengo": ("#e53935", "#111111", "-", "o"),
    "Internacional": ("#ad1457", None, "-", "s"),
    "Sao Paulo": ("#ffffff", "#c62828", "-", "^"),
    "Fluminense": ("#6d1b3c", "#2e7d32", "-", "D"),
    "Atletico-GO": ("#ff7043", "#111111", "--", "v"),
    "Athletico-PR": ("#8b0000", "#111111", "-", "p"),
    "Bragantino": ("#ffb300", None, "-", "X"),
    "Cuiaba": ("#ffeb3b", "#2e7d32", "-", "*"),
    "Palmeiras": ("#1b5e20", None, "-", "h"),
    "Juventude": ("#66bb6a", None, "--", "p"),
    "Coritiba": ("#ffffff", "#2e7d32", "-", "8"),
    "Cruzeiro": ("#1e40af", None, "-", "o"),
    "Bahia": ("#29b6f6", None, "-", "s"),
    "Gremio": ("#00838f", None, "--", "^"),
    "Fortaleza": ("#5e35b1", None, "-", "v"),
    "Corinthians": ("#6d4c41", None, "-", "D"),
    "Santos": ("#ffffff", "#212121", "-", "P"),
    "Botafogo-RJ": ("#757575", None, "--", "X"),
    "Vasco": ("#90a4ae", "#111111", "-", "*"),
    "Atletico-MG": ("#111111", None, "-", "h"),
}
PADRAO = ("#9e9e9e", None, "-", "o")

st.set_page_config(page_title="Simulador do Brasileirão", page_icon="⚽", layout="wide")

ESTILO = """
<style>
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1250px; background: rgba(8, 8, 8, 0.93); border-radius: 18px;
    padding: 1.5rem 2rem 2rem 2rem; margin: 1.2rem auto; box-shadow: 0 8px 28px rgba(0,0,0,0.45);}
[data-testid="stMainBlockContainer"] h1, [data-testid="stMainBlockContainer"] h2,
[data-testid="stMainBlockContainer"] h3, [data-testid="stMainBlockContainer"] h4,
[data-testid="stMainBlockContainer"] p, [data-testid="stMainBlockContainer"] li,
[data-testid="stMainBlockContainer"] label, [data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {color: #f2f2f2;}
[data-testid="stMainBlockContainer"] img {border-radius: 12px;}

.banner {display: flex; align-items: center; gap: 18px; padding: 16px 24px;
    border-radius: 14px; margin-bottom: 14px; border-bottom: 5px solid #f5c518;
    background: linear-gradient(100deg, #0b6b2e, #1b9a44);}
.banner h1 {color: #ffffff !important; margin: 0; padding: 0 !important; font-size: 2.1rem;}
.banner p {margin: 2px 0 0 0; color: #eaffea !important; font-size: 0.95rem;}
.banner .bola {font-size: 3.2rem; line-height: 1;}

.aviso {padding: 12px 16px; border-radius: 10px; margin: 8px 0; color: #ffffff;}
.aviso.info {background: #12385c; border-left: 5px solid #4aa3ff;}
.aviso.success {background: #0f3d22; border-left: 5px solid #2ecc71;}
.aviso.warning {background: #4a3a0a; border-left: 5px solid #f5c518;}

/* tabelas brancas, no estilo dos sites de futebol */
.tabela {background: #ffffff; border-radius: 14px; padding: 10px 14px 14px 14px;
    overflow-x: auto; margin: 6px 0 16px 0;}
.tabela table {width: 100%; border-collapse: separate; border-spacing: 0 5px; font-size: 0.90rem;}
.tabela th {color: #2b2b55 !important; font-weight: 600; font-size: 0.78rem; text-align: center;
    padding: 6px 8px; white-space: nowrap; border: none !important; background: transparent !important;}
.tabela td {color: #3c3c5c !important; text-align: center; padding: 9px 8px; white-space: nowrap;
    border: none !important; background: #ffffff;}
.tabela tbody tr:nth-child(odd) td {background: #f6f6f8 !important;}
.tabela td:first-child {border-radius: 10px 0 0 10px;}
.tabela td:last-child {border-radius: 0 10px 10px 0;}
.tabela td.nome {text-align: left; color: #1b1b6b !important; font-weight: 600;}
.tabela td.pts {font-weight: 700; color: #16165a !important;}
.tabela td.up {color: #12a150 !important; font-weight: 600;}
.tabela td.down {color: #d62839 !important; font-weight: 600;}
.tabela td.eq {color: #9a9aa8 !important;}
.tabela td.zebra {color: #d62839 !important; font-weight: 700;}
.tabela tbody tr.meu td {background: #fff1b8 !important;}

.legenda-zonas {display: flex; flex-wrap: wrap; gap: 16px; margin-top: 8px; padding-left: 4px;
    font-size: 0.80rem; color: #4a4a68;}
.legenda-zonas span {display: inline-flex; align-items: center; gap: 6px;}
.legenda-zonas i {display: inline-block; width: 12px; height: 12px; border-radius: 3px;}

.bolinha-sm {display: inline-block; width: 20px; height: 20px; line-height: 20px; border-radius: 50%;
    text-align: center; color: #ffffff; font-size: 0.70rem; font-weight: 700; margin-right: 3px;}
.bolinha-sm.V {background: #2e9e5b;} .bolinha-sm.E {background: #8a8f98;} .bolinha-sm.D {background: #d64545;}

/* barras de probabilidade */
.barra-wrap {position: relative; background: #eef0f6; border-radius: 6px; min-width: 66px;
    height: 22px; overflow: hidden; display: inline-block; vertical-align: middle;}
.barra-fill {position: absolute; left: 0; top: 0; bottom: 0; border-radius: 6px; opacity: 0.85;}
.barra-txt {position: relative; z-index: 1; font-size: 0.82rem; font-weight: 600; color: #16165a; line-height: 22px;}

/* cartao do "Meu time" */
.cartao {background: #ffffff; color: #3c3c5c; border-radius: 14px; padding: 18px 22px; margin: 6px 0 16px 0;}
.cartao .titulo {font-size: 1.6rem; font-weight: 700; color: #16165a;}
.cartao p, .cartao li, .cartao b {color: #2b2b45 !important;}
.cartao .grade {display: flex; flex-wrap: wrap; gap: 26px; margin: 12px 0 14px 0;}
.cartao .grade div {display: flex; flex-direction: column;}
.cartao .grade span {font-size: 0.75rem; color: #7a7a90;}
.cartao .grade b {font-size: 1.35rem; color: #16165a;}
.cartao .rotulo {font-size: 0.78rem; color: #7a7a90; margin-right: 10px;}
.cartao .forma {margin: 6px 0 14px 0;}
.bolinha {display: inline-block; width: 26px; height: 26px; line-height: 26px; border-radius: 50%;
    text-align: center; color: #ffffff; font-size: 0.75rem; font-weight: 700; margin-right: 5px;}
.bolinha.V {background: #1fc77b;} .bolinha.E {background: #b8b8c2;} .bolinha.D {background: #ef3b4f;}
.cartao .proximo b {color: #1b1b6b;}
.cartao .pilula {display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.85rem;
    margin: 6px 8px 0 0; color: #16165a; background: #eef0f6;}
.cartao .pilula.vit {background: #d9f5e8;} .cartao .pilula.der {background: #fde0e4;}

@keyframes surgir {from {opacity: 0; transform: translateY(8px);} to {opacity: 1; transform: translateY(0);}}
.tabela, .cartao {animation: surgir 0.45s ease-out;}

@keyframes apito {
    0% {opacity: 0; transform: translateY(-18px) scale(0.96); max-height: 90px;}
    12% {opacity: 1; transform: translateY(0) scale(1.03);}
    20% {transform: scale(1);}
    78% {opacity: 1; max-height: 90px;}
    100% {opacity: 0; max-height: 0; padding-top: 0; padding-bottom: 0; margin: 0; transform: translateY(-10px);}
}
@keyframes balancar {0%, 100% {transform: rotate(0deg);} 25% {transform: rotate(-18deg);} 75% {transform: rotate(18deg);}}
.apito {display: flex; align-items: center; gap: 12px; overflow: hidden; color: #1a1a1a; font-weight: 700;
    background: linear-gradient(100deg, #f5c518, #ffd84d); padding: 12px 18px; border-radius: 12px;
    margin: 8px 0; animation: apito 3.4s ease-in-out forwards;}
.apito .icone {font-size: 1.6rem; display: inline-block; animation: balancar 0.6s ease-in-out 3;}
</style>
"""

def banner_topo(pagina):
    if pagina == "Analisando o modelo":
        return (
            '<div class="banner"><div class="bola">📊</div><div>'
            '<h1>Analisando o Modelo Estatístico</h1>'
            '<p>Entenda como as probabilidades são calculadas, quais fatores pesam mais e o desempenho dos algoritmos</p>'
            '</div></div>'
        )
    return (
        '<div class="banner"><div class="bola">⚽</div><div>'
        '<h1>Simulador do Brasileirão</h1>'
        '<p>20 times · 38 rodadas · as chances de cada jogo vêm de um modelo estatístico</p>'
        '</div></div>'
    )

@st.cache_resource
def imagem_base64(nome):
    try:
        return base64.b64encode((PASTA / "imagens" / nome).read_bytes()).decode()
    except OSError:
        return None


def css_fundo():
    img = imagem_base64("gramado.jpg")
    if img:
        return ("<style>.stApp {background-color: #2f8f46; "
                f"background-image: url('data:image/jpeg;base64,{img}'); "
                "background-repeat: repeat; background-attachment: fixed;}</style>")
    return ("<style>.stApp {background: repeating-linear-gradient(90deg, #2f8f46 0px, #2f8f46 90px, "
            "#37a050 90px, #37a050 180px);}</style>")


def imagem_lateral():
    img = imagem_base64("campo3d.jpg")
    if not img:
        return ""
    return (f'<img src="data:image/jpeg;base64,{img}" '
            'style="width:100%;border-radius:12px;margin-bottom:6px;">')


@st.cache_resource
def carregar():
    jogos = pd.read_csv(PASTA / "jogos.csv", parse_dates=["data"])
    primeira = jogos["temporada"].min()
    treino = jogos[~((jogos["temporada"] == primeira) & (jogos["rodada"] <= 10))]
    modelo = ModeloEnsemble(COLUNAS, alpha_poisson=0.01, gamma=GAMMA).fit(treino)
    estado = criar_estado_inicial(jogos, TIMES_20)
    return modelo, estado


@st.cache_data(show_spinner=False)
def calcular_probabilidades(n_sim=200, seed=0):
    modelo, estado = carregar()
    posicoes, pontos = simular_varios(n_sim, modelo, estado, seed=seed)
    out = pd.DataFrame({
        "Time": list(estado.keys()),
        "Elo": [estado[t]["elo"] for t in estado.keys()],
        "Pts médios": [pontos[t].mean() for t in estado.keys()],
        "Pts (5%–95%)": [f"{pontos[t].quantile(0.05):.0f}–{pontos[t].quantile(0.95):.0f}" for t in estado.keys()],
        "Pos média": [posicoes[t].mean() for t in estado.keys()],
        "Título %": [(posicoes[t] == 1).mean() * 100 for t in estado.keys()],
        "G4 %": [(posicoes[t] <= 4).mean() * 100 for t in estado.keys()],
        "G6 %": [(posicoes[t] <= 6).mean() * 100 for t in estado.keys()],
        "Sul-Am. %": [((posicoes[t] >= 7) & (posicoes[t] <= 12)).mean() * 100 for t in estado.keys()],
        "Z4 %": [(posicoes[t] >= 17).mean() * 100 for t in estado.keys()],
    }).sort_values("Pts médios", ascending=False).reset_index(drop=True)
    out.insert(0, "Pos", range(1, len(out) + 1))
    return out


NOMES_VARS = {
    "d_ppg5": "Fase recente (últimos 5 jogos)",
    "d_saldo5": "Saldo de gols recente",
    "d_mando": "Desempenho como mandante vs. visitante",
    "d_temp": "Campanha no campeonato",
    "d_descanso": "Tempo de descanso",
}


def rps(y, p):
    dif = np.cumsum(p, axis=1) - np.cumsum(np.eye(3)[y], axis=1)
    return float((dif[:, :2] ** 2).sum(axis=1).mean() / 2)


@st.cache_data(show_spinner=False)
def avaliar_modelos_e_variaveis():
    jogos = pd.read_csv(PASTA / "jogos.csv", parse_dates=["data"])
    primeira = jogos["temporada"].min()
    temporadas_teste = sorted(t for t in jogos["temporada"].unique() if t >= primeira + 2)

    acum_comp = {
        "Regressão Logística": {"acuracia": [], "rps": [], "logloss": []},
        "Árvore (Gradient Boosting)": {"acuracia": [], "rps": [], "logloss": []},
        "Poisson (Gols)": {"acuracia": [], "rps": [], "logloss": []},
        "Ensemble (Modelo Final)": {"acuracia": [], "rps": [], "logloss": []},
    }
    vars_comparadas = list(NOMES_VARS.keys())
    acum_imp = {col: [] for col in vars_comparadas}
    total_jogos = 0
    rng = np.random.default_rng(42)

    for ano in temporadas_teste:
        treino = jogos[(jogos["temporada"] < ano) & ~((jogos["temporada"] == primeira) & (jogos["rodada"] <= 10))]
        teste = jogos[jogos["temporada"] == ano].copy()
        y_test = teste["resultado"].to_numpy()
        total_jogos += len(teste)

        m = ModeloEnsemble(COLUNAS, alpha_poisson=0.01, gamma=GAMMA).fit(treino)

        p_logit = m.logit.predict_proba(teste[COLUNAS])
        p_arvore = m.arvore.predict_proba(teste[COLUNAS])
        lam_m = m.poisson.predict(lado_poisson(teste, True))
        lam_v = m.poisson.predict(lado_poisson(teste, False))
        p_poisson = probs_de_lambdas(lam_m, lam_v)
        p_ens, _, _ = m.prever(teste)

        for nome, p in [
            ("Regressão Logística", p_logit),
            ("Árvore (Gradient Boosting)", p_arvore),
            ("Poisson (Gols)", p_poisson),
            ("Ensemble (Modelo Final)", p_ens),
        ]:
            acum_comp[nome]["acuracia"].append(accuracy_score(y_test, p.argmax(axis=1)) * 100)
            acum_comp[nome]["rps"].append(rps(y_test, p))
            acum_comp[nome]["logloss"].append(log_loss(y_test, np.clip(p, 1e-6, 1.0)))

        rps_base = rps(y_test, p_ens)
        for col in vars_comparadas:
            pioras = []
            for _ in range(8):
                df_perm = teste.copy()
                df_perm[col] = rng.permutation(df_perm[col].to_numpy())
                p_perm, _, _ = m.prever(df_perm)
                pioras.append(rps(y_test, p_perm) - rps_base)
            acum_imp[col].append(max(0.0, float(np.mean(pioras))))

    df_comp = pd.DataFrame([
        {
            "Modelo": nome,
            "Acurácia (%)": float(np.mean(vals["acuracia"])),
            "RPS (menor é melhor)": float(np.mean(vals["rps"])),
            "Log-Loss (menor é melhor)": float(np.mean(vals["logloss"])),
        }
        for nome, vals in acum_comp.items()
    ])

    df_imp = pd.DataFrame([
        {"Variável": NOMES_VARS[col], "Impacto": float(np.mean(acum_imp[col]))}
        for col in vars_comparadas
    ]).sort_values("Impacto", ascending=True)
    soma = df_imp["Impacto"].sum()
    df_imp["Peso (%)"] = (df_imp["Impacto"] / soma * 100) if soma > 0 else 0.0

    periodo = f"{int(min(temporadas_teste))}–{int(max(temporadas_teste))}"
    return df_comp, df_imp, periodo, total_jogos


def grafico_comparacao_modelos(df_comp):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4.0), sharey=True)
    cores = ["#4a90d9", "#f5a623", "#9b59b6", "#2e9e5b"]

    ax1.barh(df_comp["Modelo"], df_comp["Acurácia (%)"], color=cores)
    ax1.set_title("Acurácia (%) — maior é melhor", fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, max(df_comp["Acurácia (%)"]) * 1.24)
    for i, v in enumerate(df_comp["Acurácia (%)"]):
        ax1.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")

    ax2.barh(df_comp["Modelo"], df_comp["RPS (menor é melhor)"], color=cores)
    ax2.set_title("RPS — menor é melhor", fontsize=9.5, fontweight="bold")
    ax2.set_xlim(0, max(df_comp["RPS (menor é melhor)"]) * 1.28)
    for i, v in enumerate(df_comp["RPS (menor é melhor)"]):
        ax2.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")

    ax3.barh(df_comp["Modelo"], df_comp["Log-Loss (menor é melhor)"], color=cores)
    ax3.set_title("Log-Loss — menor é melhor", fontsize=9.5, fontweight="bold")
    ax3.set_xlim(0, max(df_comp["Log-Loss (menor é melhor)"]) * 1.28)
    for i, v in enumerate(df_comp["Log-Loss (menor é melhor)"]):
        ax3.text(v + 0.02, i, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig


def grafico_importancia_variaveis(df_imp):
    fig, ax = plt.subplots(figsize=(10, 4.6))
    cores = ["#2e9e5b" if i >= len(df_imp) - 3 else "#4a90d9" for i in range(len(df_imp))]
    ax.barh(df_imp["Variável"], df_imp["Peso (%)"], color=cores)
    ax.set_xlabel("Participação relativa no poder de previsão (%)")
    ax.set_title("O que mais pesa na previsão de uma partida", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(df_imp["Peso (%)"].max() * 1.18, 10))
    for i, v in enumerate(df_imp["Peso (%)"]):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return fig

def grafico_influencia_fatores(modelo):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8))
    cenarios = [
        (
            "d_elo",
            np.linspace(-250, 250, 40),
            "Diferença de Elo (Mandante − Visitante)",
            "1. Influência da força geral (Elo)",
        ),
        (
            "d_ppg5",
            np.linspace(-2.4, 2.4, 40),
            "Diferença de pts/jogo nos últimos 5 jogos",
            "2. Influência da fase recente",
        ),
        (
            "d_mando",
            np.linspace(-1.8, 1.8, 40),
            "Aproveitamento (Mandante em casa − Visitante fora)",
            "3. Influência do desempenho como mandante vs. visitante",
        ),
        (
            "d_temp",
            np.linspace(-1.8, 1.8, 40),
            "Diferença de pts/jogo no campeonato",
            "4. Influência da campanha no campeonato",
        ),
    ]

    for ax, (col, valores, xlabel, titulo) in zip(axes.ravel(), cenarios):
        base = pd.DataFrame({
            "d_elo": 0.0, "abs_d_elo": 0.0, "d_ppg5": 0.0, "d_saldo5": 0.0,
            "d_mando": 0.0, "d_temp": 0.0, "d_descanso": 0.0,
            "derrotas_seq_m": 0.0, "derrotas_seq_v": 0.0,
            "gf_5_m": 1.3, "gf_5_v": 1.3, "gs_5_m": 1.3, "gs_5_v": 1.3,
        }, index=range(len(valores)))
        base[col] = valores
        if col == "d_elo":
            base["abs_d_elo"] = np.abs(valores)

        probs, _, _ = modelo.prever(base)
        ax.axvline(0, color="#bbbbbb", linestyle=":", linewidth=1.3, zorder=1)
        ax.plot(valores, probs[:, 0] * 100, label="Mandante vence", color="#2e9e5b", lw=2.3)
        ax.plot(valores, probs[:, 1] * 100, label="Empate", color="#8a8f98", lw=2.0, ls="--")
        ax.plot(valores, probs[:, 2] * 100, label="Visitante vence", color="#d64545", lw=2.3)

        ax.set_title(titulo, fontsize=10, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel("Probabilidade (%)", fontsize=9)
        ax.set_ylim(0, 92)
        ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
        ax.grid(alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    return fig

def novo_campeonato(seed):
    modelo, estado = carregar()
    return Campeonato(modelo, estado, seed=seed)


def aviso(texto, tipo="info"):
    st.markdown(f'<div class="aviso {tipo}">{texto}</div>', unsafe_allow_html=True)


def tabela_pontos(camp):
    return pd.DataFrame({i + 1: t.set_index('time')['pontos']
                         for i, t in enumerate(camp.historico_classificacao)})


def desenhar_linhas(tabela, times, total_rodadas, ylabel, posicao=False):
    fig, ax = plt.subplots(figsize=(11, 5.6))
    poucos = len(times) <= 3
    ultimo = {t: tabela.loc[t].iloc[-1] for t in times}
    ordem = sorted(times, key=lambda t: ultimo[t], reverse=not posicao)

    handles, nomes = [], []
    for time in ordem:
        cor, contorno, linha, marcador = ESTILOS.get(time, PADRAO)
        x = tabela.columns.to_numpy()
        y = tabela.loc[time].to_numpy()
        largura = 2.6 if poucos else 2.0
        mostrar = 1 if poucos else [len(x) - 1]

        if contorno:
            ax.plot(x, y, color=contorno, linewidth=largura + 2.6, linestyle=linha,
                    solid_capstyle="round", zorder=2)
        ax.plot(x, y, color=cor, linewidth=largura, linestyle=linha, solid_capstyle="round", zorder=3)
        ax.plot(x, y, linestyle="None", marker=marcador, markersize=7 if poucos else 8,
                markerfacecolor=cor, markeredgecolor=contorno or cor, markeredgewidth=1.5,
                markevery=mostrar, zorder=4)

        principal = Line2D([0], [0], color=cor, linewidth=largura, linestyle=linha, marker=marcador,
                           markerfacecolor=cor, markeredgecolor=contorno or cor, markersize=7)
        if contorno:
            base = Line2D([0], [0], color=contorno, linewidth=largura + 2.6, linestyle=linha)
            handles.append((base, principal))
        else:
            handles.append(principal)
        if posicao:
            nomes.append(f"{int(ultimo[time])}º  {time}")
        else:
            nomes.append(f"{time}  ({int(ultimo[time])} pts)")

    ax.set_xlim(0.5, total_rodadas + 0.5)
    ax.set_xticks(range(1, total_rodadas + 1, 1 if total_rodadas <= 20 else 2))
    ax.set_xlabel("Rodada", fontsize=10, color="#444444")
    ax.set_ylabel(ylabel, fontsize=10, color="#444444")
    ax.tick_params(colors="#555555", labelsize=9, length=0)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#cccccc")
    ax.grid(axis="y", color="#e8e8e8", linewidth=1)
    ax.set_axisbelow(True)

    if posicao:
        ax.set_ylim(20.5, 0.5)
        ax.set_yticks(range(1, 21))
        ax.axhspan(0.5, 4.5, color="#2e7d32", alpha=0.09)
        ax.axhspan(16.5, 20.5, color="#c62828", alpha=0.09)
        ax.text(total_rodadas - 0.3, 2.5, "G4", ha="right", va="center", fontsize=9, color="#2e7d32")
        ax.text(total_rodadas - 0.3, 18.5, "Rebaixamento", ha="right", va="center", fontsize=9, color="#c62828")
    else:
        ax.set_ylim(0, max(max(ultimo.values()), 3) * 1.08)

    muitos = len(nomes) > 8
    ax.legend(handles, nomes, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
              title="Posição atual" if posicao else "Pontos atuais", title_fontsize=10,
              loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, ncol=1,
              fontsize=9 if muitos else 10, labelspacing=0.5 if muitos else 0.9, handlelength=2.8)
    fig.tight_layout()
    return fig


def formatar_pct(v):
    return f"{v * 100:.1f}%"


def seta(v):
    v = int(v)
    if v > 0:
        return f"▲ {v}"
    if v < 0:
        return f"▼ {-v}"
    return "–"


def tabela_jogos(rodada_df):
    return pd.DataFrame({
        "Jogo": range(1, len(rodada_df) + 1),
        "Mandante": rodada_df["mandante"].to_numpy(),
        "Visitante": rodada_df["visitante"].to_numpy(),
        "Mandante vence": rodada_df["p_mandante"].map(formatar_pct).to_numpy(),
        "Empate": rodada_df["p_empate"].map(formatar_pct).to_numpy(),
        "Visitante vence": rodada_df["p_visitante"].map(formatar_pct).to_numpy(),
        "Placar (mandante x visitante)": [f"{m} x {v}" for m, v in
                                          zip(rodada_df["gols_mandante"], rodada_df["gols_visitante"])],
        "Favorito": rodada_df["favorito"].to_numpy(),
        "Zebra?": ["Sim" if z else "" for z in rodada_df["zebra"]],
    })


NOMES = ("Time", "Mandante", "Visitante", "Favorito", "Partida")


def celula(coluna, valor):
    texto = escape(str(valor))
    if coluna == "Variação":
        classe = "up" if texto.startswith("▲") else "down" if texto.startswith("▼") else "eq"
    elif coluna == "Pontos":
        classe = "pts"
    elif coluna.endswith("acertou?"):
        classe = "up" if texto == "Sim" else "down"
    elif coluna in NOMES:
        classe = "nome"
    elif coluna == "Zebra?":
        classe = "zebra" if texto else ""
    else:
        classe = ""
    return f'<td class="{classe}">{texto}</td>'


def html_tabela(df, destaque=None):
    cabecalho = "".join(f"<th>{escape(str(c))}</th>" for c in df.columns)
    linhas = []
    for _, linha in df.iterrows():
        marcada = destaque is not None and any(str(v) == destaque for v in linha.to_numpy())
        celulas = "".join(celula(c, v) for c, v in zip(df.columns, linha.to_numpy()))
        linhas.append(f'<tr class="{"meu" if marcada else ""}">{celulas}</tr>')
    return (f'<div class="tabela"><table><thead><tr>{cabecalho}</tr></thead>'
            f'<tbody>{"".join(linhas)}</tbody></table></div>')


def cor_zona(posicao):
    return next((c for ini, fim, c, _ in ZONAS if ini <= posicao <= fim), "transparent")


def html_classificacao_avancada(camp, ver, destaque=None):
    tab = camp.historico_classificacao[ver - 1]
    colunas = ["#", "Time", "Pts", "J", "V", "E", "D", "GP", "GC", "SG", "Aprov.", "Pts esp.", "Var.", "Últimos 5"]
    cabecalho = "".join(f"<th>{c}</th>" for c in colunas)

    linhas = []
    for r in tab.itertuples():
        marcada = destaque is not None and r.time == destaque
        aprov = 100 * r.pontos / (3 * r.jogos) if r.jogos else 0
        var_txt = seta(r.variacao)
        var_cls = "up" if r.variacao > 0 else ("down" if r.variacao < 0 else "eq")
        forma = forma_recente(camp, r.time, ver)
        bolinhas = "".join(f'<span class="bolinha-sm {x}">{x}</span>' for x in forma)
        cor = cor_zona(r.posicao)
        faixa = f"box-shadow: inset 6px 0 0 {cor}; padding-left: 12px;" if cor != "transparent" else ""

        linhas.append(
            f'<tr class="{"meu" if marcada else ""}">'
            f'<td style="{faixa}"><b>{r.posicao}</b></td>'
            f'<td class="nome">{escape(str(r.time))}</td>'
            f'<td class="pts">{r.pontos}</td>'
            f'<td>{r.jogos}</td>'
            f'<td>{r.vitorias}</td>'
            f'<td>{r.empates}</td>'
            f'<td>{r.derrotas}</td>'
            f'<td>{r.gols_pro}</td>'
            f'<td>{r.gols_contra}</td>'
            f'<td>{r.saldo:+d}</td>'
            f'<td>{aprov:.0f}%</td>'
            f'<td>{r.pontos_esperados:.1f}</td>'
            f'<td class="{var_cls}">{var_txt}</td>'
            f'<td>{bolinhas}</td>'
            f'</tr>'
        )

    legenda = "".join(f'<span><i style="background:{cor}"></i>{nome}</span>' for _, _, cor, nome in ZONAS)
    return (
        f'<div class="tabela"><table><thead><tr>{cabecalho}</tr></thead>'
        f'<tbody>{"".join(linhas)}</tbody></table>'
        f'<div class="legenda-zonas">{legenda}</div></div>'
    )


def html_barra(pct, cor):
    largura = max(0.0, min(100.0, float(pct)))
    return (
        f'<div class="barra-wrap">'
        f'<div class="barra-fill" style="width:{largura:.1f}%;background:{cor};"></div>'
        f'<span class="barra-txt">{pct:.0f}%</span>'
        f'</div>'
    )


def html_tabela_probabilidades(df, destaque=None):
    colunas = ["Pos", "Time", "Elo", "Pts médios", "Pts (5%–95%)", "Pos média", "Título %", "G4 %", "G6 %", "Sul-Am. %", "Z4 %"]
    cabecalho = "".join(f"<th>{c}</th>" for c in colunas)
    linhas = []
    for r in df.itertuples():
        marcada = destaque is not None and r.Time == destaque
        linhas.append(
            f'<tr class="{"meu" if marcada else ""}">'
            f'<td><b>{r.Pos}</b></td>'
            f'<td class="nome">{escape(str(r.Time))}</td>'
            f'<td>{r.Elo:.0f}</td>'
            f'<td class="pts">{r._4:.1f}</td>'
            f'<td>{escape(str(r._5))}</td>'
            f'<td>{r._6:.1f}</td>'
            f'<td>{html_barra(r._7, "#2e9e5b")}</td>'
            f'<td>{html_barra(r._8, "#8fd19e")}</td>'
            f'<td>{html_barra(r._9, "#8fd19e")}</td>'
            f'<td>{html_barra(r._10, "#90caf9")}</td>'
            f'<td>{html_barra(r._11, "#e57373")}</td>'
            f'</tr>'
        )
    return (
        f'<div class="tabela"><table><thead><tr>{cabecalho}</tr></thead>'
        f'<tbody>{"".join(linhas)}</tbody></table></div>'
    )


def chances_proxima_rodada(camp):
    if camp.rodada_atual >= len(camp.calendario):
        return None
    confrontos = camp.calendario[camp.rodada_atual]
    X = derivar_diferencas(pd.DataFrame([camp._linha_bruta(m, v) for m, v in confrontos]))
    probs, _, _ = camp.modelo.prever(X)
    return list(zip(confrontos, probs))


def forma_recente(camp, time, ate):
    if ate < 1:
        return []
    jogos = pd.concat(camp.resultados[:ate], ignore_index=True)
    casa = jogos[jogos["mandante"] == time]
    fora = jogos[jogos["visitante"] == time]
    lista = [(r, "V" if x == 0 else "E" if x == 1 else "D") for r, x in zip(casa["rodada"], casa["resultado"])]
    lista += [(r, "V" if x == 2 else "E" if x == 1 else "D") for r, x in zip(fora["rodada"], fora["resultado"])]
    lista.sort()
    return [letra for _, letra in lista[-5:]]


def cartao_meu_time(camp, time, ver):
    partes = [f'<div class="cartao"><div class="titulo">{escape(time)}</div>']

    if ver >= 1:
        tab = camp.historico_classificacao[ver - 1].set_index("time").loc[time]
        dados = [("Posição", f"{int(tab['posicao'])}º"), ("Pontos", int(tab["pontos"])),
                 ("Jogos", int(tab["jogos"])),
                 ("V · E · D", f"{int(tab['vitorias'])} · {int(tab['empates'])} · {int(tab['derrotas'])}"),
                 ("Saldo de gols", int(tab["saldo"])), ("Pontos esperados", round(float(tab["pontos_esperados"]), 1))]
        partes.append('<div class="grade">' + "".join(
            f"<div><span>{r}</span><b>{v}</b></div>" for r, v in dados) + "</div>")

    forma = forma_recente(camp, time, ver)
    if forma:
        bolas = "".join(f'<span class="bolinha {x}">{x}</span>' for x in forma)
        partes.append(f'<div class="forma"><span class="rotulo">Últimos jogos (do mais antigo ao mais recente)</span>{bolas}</div>')
    else:
        partes.append('<div class="forma"><span class="rotulo">Ainda sem jogos neste campeonato.</span></div>')

    previsoes = chances_proxima_rodada(camp)
    if previsoes is None:
        partes.append('<div class="proximo"><span class="rotulo">O campeonato terminou.</span></div>')
    else:
        for (m, v), p in previsoes:
            if time in (m, v):
                em_casa = (time == m)
                rival = v if em_casa else m
                vit, der = (p[0], p[2]) if em_casa else (p[2], p[0])
                local = "em casa" if em_casa else "fora de casa"
                partes.append(
                    f'<div class="proximo"><span class="rotulo">Próximo jogo (rodada {camp.rodada_atual + 1})</span>'
                    f'<b>{escape(time)} x {escape(rival)}</b> · {local}<br>'
                    f'<span class="pilula vit">Vitória {vit * 100:.1f}%</span>'
                    f'<span class="pilula">Empate {p[1] * 100:.1f}%</span>'
                    f'<span class="pilula der">Derrota {der * 100:.1f}%</span></div>')
                break
    partes.append("</div>")
    return "".join(partes)


def jogar_rodada(camp, numero):
    previsoes = chances_proxima_rodada(camp)
    rodada = camp.rodada_atual
    escolhas = [st.session_state.get(f"palpite_{numero}_{rodada}_{i}") for i in range(len(previsoes))]
    df = camp.avancar_rodada()

    detalhe, voce, modelo = [], 0, 0
    for i, (((m, v), p), esc) in enumerate(zip(previsoes, escolhas)):
        if esc is None:
            continue
        real = int(df.iloc[i]["resultado"])
        aposta = 0 if p[0] >= p[2] else 2
        voce += int(esc == real)
        modelo += int(aposta == real)
        detalhe.append({"Jogo": i + 1, "Mandante": m, "Visitante": v,
                        "Seu palpite": nome_resultado(esc, m, v),
                        "Aposta do modelo": nome_resultado(aposta, m, v),
                        "O que aconteceu": f"{nome_resultado(real, m, v)} ({df.iloc[i]['gols_mandante']} x {df.iloc[i]['gols_visitante']})",
                        "Você acertou?": "Sim" if esc == real else "Não",
                        "Modelo acertou?": "Sim" if aposta == real else "Não"})
    if detalhe:
        st.session_state.palpites.setdefault(numero, []).append(
            {"rodada": rodada + 1, "feitos": len(detalhe), "voce": voce, "modelo": modelo, "detalhe": detalhe})

    if rodada == 0:
        st.session_state.evento = ("inicio", numero)
    else:
        st.session_state.evento = ("rodada", numero, rodada + 1, int(df["zebra"].sum()))
    if len(detalhe) == 10 and voce == 10:
        st.session_state.festa = True


def definir_times(chave, times):
    st.session_state[f"sel_{chave}"] = list(times)


def escolher_times(chave, camp, ver, meu_time):
    campo = f"sel_{chave}"
    if campo not in st.session_state:
        st.session_state[campo] = [meu_time] if meu_time else [t for t in ("Flamengo", "Palmeiras") if t in TIMES_20]

    tabela = camp.historico_classificacao[ver - 1]
    c1, c2, c3, c4 = st.columns(4)
    c1.button("Top 4 da tabela", key=f"top_{chave}", on_click=definir_times, args=(chave, tabela["time"].head(4)))
    c2.button("Zona de rebaixamento", key=f"z4_{chave}", on_click=definir_times, args=(chave, tabela["time"].tail(4)))
    c3.button("Só o meu time", key=f"meu_{chave}", disabled=meu_time is None,
              on_click=definir_times, args=(chave, [meu_time] if meu_time else []))
    c4.button("Limpar", key=f"limpar_{chave}", on_click=definir_times, args=(chave, []))
    return st.multiselect(
        "Escolha os times que você quer comparar",
        sorted(TIMES_20),
        key=campo,
        placeholder="Escolha os times...",
    )


def iniciar_campeonato(numero):
    st.session_state.campeonatos[numero] = novo_campeonato(numero)
    st.session_state.numero = numero


st.markdown(ESTILO, unsafe_allow_html=True)
st.markdown(css_fundo(), unsafe_allow_html=True)

def traduzir_interface():
    components.html(
        """
        <script>
        const mapa = {
            "No results": "Nenhum resultado",
            "Select all": "Selecionar todos",
            "Choose options": "Escolha os times..."
        };
        function traduzir(raiz) {
            const walker = document.createTreeWalker(raiz, NodeFilter.SHOW_TEXT);
            let node;
            while (node = walker.nextNode()) {
                const txt = node.nodeValue.trim();
                if (mapa[txt]) node.nodeValue = mapa[txt];
            }
        }
        const obs = new MutationObserver(() => traduzir(window.parent.document.body));
        obs.observe(window.parent.document.body, { childList: true, subtree: true });
        traduzir(window.parent.document.body);
        </script>
        """,
        height=0,
    )

traduzir_interface()

if "palpites" not in st.session_state:
    st.session_state.palpites = {}

if "campeonatos" not in st.session_state:
    st.session_state.campeonatos = {}
    iniciar_campeonato(1)

with st.sidebar:
    st.markdown(imagem_lateral(), unsafe_allow_html=True)
    st.header("Campeonatos")
    numeros = sorted(st.session_state.campeonatos)
    escolhido = st.selectbox("Escolha o campeonato", numeros,
                             index=numeros.index(st.session_state.numero),
                             format_func=lambda n: f"Campeonato {n}")
    st.session_state.numero = escolhido
    atual = st.session_state.campeonatos[escolhido]
    st.caption(f"Campeonato {escolhido}: rodada {atual.rodada_atual} de {len(atual.calendario)}")
    if st.button("Começar um novo campeonato"):
        iniciar_campeonato(max(numeros) + 1)
        st.rerun()
    st.caption("Cada campeonato é diferente dos outros e sempre acontece do mesmo jeito. "
               "Você pode voltar a qualquer campeonato.")

    st.header("Meu time")
    escolha_time = st.selectbox("Escolha o time para acompanhar", ["(nenhum)"] + sorted(TIMES_20))
    meu_time = None if escolha_time == "(nenhum)" else escolha_time

    st.divider()
    st.header("Análises")
    pagina = st.radio(
        "O que você quer ver?",
        ["Simulador do campeonato", "Analisando o modelo"],
        label_visibility="collapsed",
    )

st.markdown(banner_topo(pagina), unsafe_allow_html=True)

if pagina == "Analisando o modelo":
    st.markdown("## Analisando o modelo")
    st.caption(
        "Explore como o simulador calcula as chances de cada jogo: as probabilidades gerais do campeonato, "
        "o peso de cada fator em campo, a comparação entre os algoritmos e como cada variável muda o placar."
    )

    est1, est2, est3 = st.tabs([
        "Chances de título",
        "Peso dos fatores",
        "Comparação dos modelos",
    ])

    with est1:
        st.markdown("### Chances de título e classificação")
        st.caption("Simula diversos campeonatos centenas de vezes a partir do estado inicial (baseado no histórico de 2020–2025) para estimar as probabilidades de título, G4, G6, Sul-Americana e rebaixamento (Z4).")
        n_sim = st.select_slider("Número de campeonatos simulados", options=[50, 100, 200, 300], value=200)
        with st.spinner(f"Simulando {n_sim} campeonatos..."):
            df_prob = calcular_probabilidades(n_sim=n_sim, seed=0)
        st.markdown(html_tabela_probabilidades(df_prob, meu_time), unsafe_allow_html=True)

        with st.expander("Como ler esta tabela"):
            st.markdown(
                "- **Estado inicial:** é o ponto de partida de cada time antes da 1ª rodada começar, baseado no "
                "histórico recente de resultados reais (força atual, desempenho em casa/fora e últimos jogos).\n"
                "- **Elo:** uma nota de força do time (a média começa em 1500). Quanto maior o Elo, mais forte o "
                "time entra no campeonato; vencer times fortes faz o Elo subir mais.\n"
                "- **Pts médios:** a média de pontos que o time fez ao final de todos os campeonatos simulados.\n"
                "- **Pts (5%–95%):** a faixa mais provável de pontuação do time — em 90% das simulações, ele terminou "
                "entre o primeiro número (cenário ruim) e o segundo número (cenário bom).\n"
                "- **Pos média:** a posição média em que o time terminou na tabela somando todas as simulações."
            )

    with est2:
        st.markdown("### O que mais influencia o resultado de uma partida?")
        with st.spinner("Testando o modelo em todas as temporadas..."):
            df_comp, df_imp, periodo_teste, n_jogos_teste = avaliar_modelos_e_variaveis()
        st.caption(
            f"Média dos testes nas temporadas {periodo_teste} ({n_jogos_teste} jogos reais). "
            "Para medir a importância de cada fator, escolhemos uma informação por vez (substituindo seus valores "
            "por dados aleatórios) e vemos o quanto as previsões pioram. Quanto maior a barra, mais aquele fator "
            "ajuda a acertar o resultado."
        )
        fig_imp = grafico_importancia_variaveis(df_imp)
        st.pyplot(fig_imp)
        plt.close(fig_imp)
        aviso(
            "<b>Importante:</b> nenhum modelo estatístico captura tudo o que acontece em campo. "
            "Fatores como lesões de última hora, arbitragem, expulsões, clima, desgaste de viagens "
            "ou motivação em clássicos não entram na conta — e é justamente isso que gera a zebra no futebol.",
            "info",
        )

    with est3:
        st.markdown("### Comparação entre os modelos")
        df_comp, _, periodo_teste, n_jogos_teste = avaliar_modelos_e_variaveis()

        st.markdown(
            """
            <div class="cartao">
                <div class="titulo" style="font-size:1.15rem;margin-bottom:8px;">Quais modelos combinamos?</div>
                <p style="color:#2b2b45 !important;margin:6px 0;line-height:1.55;">
                    <b>• Regressão Logística:</b> funciona como uma balança. Cada fator, como jogar em casa, força Elo, fase recente, entre outros, ganha um peso fixo. O modelo logístico soma tudo e transforma em chances de vitória, empate ou derrota.<br>
                    <b>• Árvore (Gradient Boosting):</b> funciona como um jogo de perguntas "se... então..." em equipe. Inicialmente, há apenas uma árvore de perguntas e o modelo utilizaria apenas ela para prever o resultado dos jogos. O algoritmo cria centenas de pequenas árvores em fila, onde cada nova árvore tenta corrigir os erros que as anteriores deixaram para trás, capturando padrões mais complexos.<br>
                    <b>• Poisson:</b> o modelo PoissonRegressor olha para todos os jogos históricos do treino (2020–2025) para aprender uma fórmula que estima quantos gols um time deve fazer naquela partida específica. Para calcular isso, ele usa diferença de Elo, média de gols feitos pelo time nos últimos 5 jogos, a média de gols sofridos pelo adversário nos últimos 5 jogos, a fase recente e se está jogando em casa. Assim, em vez de prever direto quem ganha, estima a média de gols esperada de cada time na partida. A partir daí, calcula a chance de cada placar exato e soma os placares para chegar às probabilidades finais.<br>
                    <b>• Ensemble (Modelo Final):</b> junta a média dos três modelos acima. Como cada um enxerga o jogo de um jeito e erra em situações diferentes, a combinação equilibra os exageros e gera probabilidades mais seguras.
                </p>
                <div class="titulo" style="font-size:1.15rem;margin:16px 0 8px 0;">Como avaliamos quem é melhor?</div>
                <p style="color:#2b2b45 !important;margin:6px 0;line-height:1.55;">
                    <b>• Acurácia (%):</b> de todos os jogos testados, em quantos o resultado apontado como mais provável realmente aconteceu. Quanto maior, melhor.<br>
                    <b>• Log-Loss:</b> mede a "humildade" do modelo específico. Se ele dá 90% de chance para um time e esse time perde, leva uma punição pesada; se foi mais cauteloso, a punição é menor. Quanto menor, melhor.<br>
                    <b>• RPS (Ranked Probability Score):</b> mede a distância do erro respeitando a ordem do futebol (Vitória → Empate → Derrota). Apostar na vitória e dar empate é um erro por pouco, enquanto que se der derrota, será um erro grande. Quanto menor, melhor.
                </p>
                <p style="color:#4a4a68 !important;margin:10px 0 0 0;font-size:0.88rem;line-height:1.45;">
    <i>Nota: na média de 2022–2025, o Poisson lidera isoladamente porque performa bem mesmo nos anos iniciais com menos dados de treino, enquanto a Árvore puxa a média simples do Ensemble para baixo. Ainda assim, mantemos o Ensemble com ajuste de dispersão (gamma) para evitar que um único modelo domine as simulações e para gerar classificações finais mais realistas ao longo das 38 rodadas.</i>
</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption(f"Desempenho médio nas temporadas {periodo_teste} ({n_jogos_teste} jogos reais):")
        fig_comp = grafico_comparacao_modelos(df_comp)
        st.pyplot(fig_comp)
        plt.close(fig_comp)

else:
    numero = st.session_state.numero
    camp = st.session_state.campeonatos[numero]
    total = len(camp.calendario)
    terminou = camp.rodada_atual >= total

    st.subheader(f"Campeonato {numero} · Rodada {camp.rodada_atual} de {total}")

    evento = st.session_state.get("evento")
    if evento and evento[1] == numero:
        if evento[0] == "inicio":
            st.markdown(f'<div class="apito"><span class="icone">🏁</span>'
                        f'<span>Apita o árbitro! O Campeonato {numero} começou.</span></div>',
                        unsafe_allow_html=True)
        else:
            zebras = evento[3]
            st.toast(f"Rodada {evento[2]} concluída · {zebras} zebra{'s' if zebras != 1 else ''}", icon="⚽")
    st.session_state.evento = None
    if st.session_state.get("festa"):
        st.balloons()
        st.session_state.festa = False

    if terminou:
        lider = camp.classificacao().iloc[0]
        aviso(f"Campeonato encerrado! Campeão: <b>{escape(str(lider['time']))}</b> com {lider['pontos']} pontos.", "success")
    else:
        rotulo = "Começar campeonato" if camp.rodada_atual == 0 else "Próxima rodada"
        c1, c2 = st.columns(2)
        if c1.button(rotulo, type="primary"):
            jogar_rodada(camp, numero)
            st.rerun()
        if c2.button("Simular até o final"):
            camp.rodar_tudo()
            st.rerun()

    ver = camp.rodada_atual
    if camp.rodada_atual >= 2:
        ver = st.slider("Rodada que você quer ver (arraste para voltar no tempo)",
                        1, camp.rodada_atual, camp.rodada_atual,
                        key=f"ver_{numero}_{camp.rodada_atual}")
        if ver < camp.rodada_atual:
            aviso(f"Você está vendo a rodada {ver}. O campeonato está na rodada {camp.rodada_atual}.", "info")

    aba1, aba2, aba3, aba4, aba5 = st.tabs(
        ["Classificação", "Posição por rodada", "Pontos acumulados", "Meu time", "Palpites"])

    with aba1:
        if camp.resultados:
            st.markdown(f"### Jogos da rodada {ver}")
            st.caption("As colunas **Mandante vence**, **Empate** e **Visitante vence** mostram a chance para "
                       "cada um, calculada pelo modelo antes do jogo acontecer. O **favorito** é o time que "
                       "apontam como o vencedor mais provável e **zebra** é quando o favorito perde, "
                       "inesperadamente, a partida.")
            st.markdown(html_tabela(tabela_jogos(camp.resultados[ver - 1]), meu_time), unsafe_allow_html=True)

            st.markdown("### Classificação")
            st.markdown(html_classificacao_avancada(camp, ver, meu_time), unsafe_allow_html=True)
            with st.expander("Como ler a classificação"):
                st.markdown(
                    "- **Pts esp. (Pontos esperados):** quantos pontos o time deveria ter, segundo as chances que o modelo "
                    "dá para cada jogo. A vitória vale 3 e o empate 1. Se o time conseguiu mais pontos do que o "
                    "esperado, teve sorte, mas se acumulou menos, teve azar.\n"
                    "- **Var. (Variação):** quantas posições o time subiu (▲) ou caiu (▼) em relação à rodada anterior.\n"
                    "- **Aprov.:** aproveitamento percentual dos pontos disputados.\n"
                    "- **Últimos 5:** sequência dos 5 jogos mais recentes (Vitória, Empate ou Derrota)."
                )
        else:
            aviso("Clique em 'Começar campeonato' para jogar a primeira rodada.", "info")

    with aba2:
        if camp.rodada_atual == 0:
            aviso("Avance pelo menos uma rodada.", "info")
        else:
            st.markdown("### Posição por rodada")
            st.caption("Quanto mais alto no gráfico, melhor a posição. A faixa verde marca o G4 e a vermelha, "
                       "a zona de rebaixamento.")
            sel = escolher_times("posicao", camp, ver, meu_time)
            if sel:
                fig = desenhar_linhas(camp.posicoes_por_rodada().loc[:, :ver], sel, total, "Posição", posicao=True)
                st.pyplot(fig)
                plt.close(fig)
            else:
                aviso("Escolha pelo menos um time para ver o gráfico.", "info")

    with aba3:
        if camp.rodada_atual == 0:
            aviso("Avance pelo menos uma rodada.", "info")
        else:
            st.markdown("### Pontos acumulados")
            sel = escolher_times("pontos", camp, ver, meu_time)
            if sel:
                fig = desenhar_linhas(tabela_pontos(camp).loc[:, :ver], sel, total, "Pontos acumulados")
                st.pyplot(fig)
                plt.close(fig)
            else:
                aviso("Escolha pelo menos um time para ver o gráfico.", "info")

    with aba4:
        if meu_time is None:
            aviso("Escolha o seu time na barra lateral, em <b>Meu time</b>, para acompanhá-lo aqui.", "info")
        else:
            st.markdown(cartao_meu_time(camp, meu_time, ver), unsafe_allow_html=True)

    with aba5:
        historico = st.session_state.palpites.get(numero, [])
        feitos = sum(h["feitos"] for h in historico)
        acertos_voce = sum(h["voce"] for h in historico)
        acertos_modelo = sum(h["modelo"] for h in historico)

        st.markdown("### Você contra o modelo")
        st.caption("Antes de cada rodada, aposte no resultado de cada jogo. O modelo sempre aposta no favorito "
                   "e nunca aposta em empate. Só contam os jogos em que você deu palpite.")
        m1, m2 = st.columns(2)
        m1.metric("Seus acertos", f"{acertos_voce} de {feitos}")
        m2.metric("Acertos do modelo (nos mesmos jogos)", f"{acertos_modelo} de {feitos}")

        previsoes = chances_proxima_rodada(camp)
        if previsoes is None:
            aviso("O campeonato terminou, então não há mais palpites.", "info")
        else:
            st.markdown(f"#### Seus palpites para a rodada {camp.rodada_atual + 1}")
            espiar = st.checkbox("Mostrar as chances do modelo (vale espiar?)", key=f"espiar_{numero}")
            for i, ((m, v), p) in enumerate(previsoes):
                col_jogo, col_palpite = st.columns([2, 3])
                texto = f"**{m}** x **{v}**"
                if espiar:
                    texto += f"  \n{m} {p[0] * 100:.0f}% · Empate {p[1] * 100:.0f}% · {v} {p[2] * 100:.0f}%"
                col_jogo.markdown(texto)
                col_palpite.radio(f"{m} x {v}", [0, 1, 2], index=None, horizontal=True,
                                  format_func=lambda c, m=m, v=v: nome_resultado(c, m, v),
                                  label_visibility="collapsed",
                                  key=f"palpite_{numero}_{camp.rodada_atual}_{i}")
            if st.button("Jogar a rodada com meus palpites"):
                jogar_rodada(camp, numero)
                st.rerun()

        if historico:
            st.markdown(f"#### Resultado dos seus palpites na rodada {historico[-1]['rodada']}")
            st.markdown(html_tabela(pd.DataFrame(historico[-1]["detalhe"]), meu_time), unsafe_allow_html=True)
            with st.expander("Histórico por rodada"):
                resumo = pd.DataFrame([{"Rodada": h["rodada"], "Palpites feitos": h["feitos"],
                                        "Seus acertos": h["voce"], "Acertos do modelo": h["modelo"]}
                                       for h in reversed(historico)])
                st.markdown(html_tabela(resumo), unsafe_allow_html=True)