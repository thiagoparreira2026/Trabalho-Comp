import base64
import __main__
from html import escape
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

from campeonato import (
    Campeonato,
    ModeloEnsemble,
    criar_estado_inicial,
    derivar_diferencas,
    simular_varios,
)

TIMES_20 = [
    "Athletico-PR", "Atletico-GO", "Atletico-MG", "Bahia", "Botafogo-RJ",
    "Corinthians", "Cuiaba", "Flamengo", "Fluminense", "Fortaleza",
    "Gremio", "Internacional", "Juventude", "Palmeiras", "Bragantino",
    "Santos", "Sao Paulo", "Vasco", "Cruzeiro", "Coritiba",
]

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
    "Gremio": ("#00838f", "--", "^") if False else ("#00838f", None, "--", "^"),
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

BANNER = (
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
    setattr(__main__, "ModeloEnsemble", ModeloEnsemble)
    modelo = joblib.load(PASTA / "modelo.joblib")
    jogos = pd.read_csv(PASTA / "jogos.csv", parse_dates=["data"])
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
        borda = f"border-left: 5px solid {cor_zona(r.posicao)} !important;"

        linhas.append(
            f'<tr class="{"meu" if marcada else ""}">'
            f'<td style="{borda}"><b>{r.posicao}</b></td>'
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
    return st.multiselect("Escolha os times que você quer comparar", sorted(TIMES_20), key=campo)


def iniciar_campeonato(numero):
    st.session_state.campeonatos[numero] = novo_campeonato(numero)
    st.session_state.numero = numero


st.markdown(ESTILO, unsafe_allow_html=True)
st.markdown(css_fundo(), unsafe_allow_html=True)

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

st.markdown(BANNER, unsafe_allow_html=True)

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

aba1, aba2, aba3, aba4, aba5, aba6 = st.tabs(
    ["Classificação", "Posição por rodada", "Pontos acumulados", "Meu time", "Palpites", "Chances de título"])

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

with aba6:
    st.markdown("### Chances de título e classificação (Monte Carlo)")
    st.caption("Simula o campeonato inteiro centenas de vezes a partir do estado inicial para estimar "
               "as probabilidades de título, G4, G6, Sul-Americana e rebaixamento (Z4).")
    n_sim = st.select_slider("Número de campeonatos simulados", options=[50, 100, 200, 300], value=100)
    with st.spinner(f"Simulando {n_sim} campeonatos..."):
        df_prob = calcular_probabilidades(n_sim=n_sim, seed=0)
    st.markdown(html_tabela_probabilidades(df_prob, meu_time), unsafe_allow_html=True)
