import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple

from campeonato import Campeonato, criar_estado_inicial, criar_pool_gols

TIMES_20 = [
    "Athletico-PR", "Atletico-GO", "Atletico-MG", "Bahia", "Botafogo-RJ",
    "Corinthians", "Cuiaba", "Flamengo", "Fluminense", "Fortaleza",
    "Gremio", "Internacional", "Juventude", "Palmeiras", "Bragantino",
    "Santos", "Sao Paulo", "Vasco", "Cruzeiro", "Coritiba",
]

COLUNAS = ['taxa_casa_hist', 'taxa_fora_hist', 'pts_5_mandante',
           'pts_5_visitante', 'derrotas_seq_mandante', 'derrotas_seq_visitante']

# cor simples = uma cor; tupla = (cor principal, cor do contorno)
CORES = {
    "Atletico-MG": "black",
    "Bahia": "royalblue",
    "Botafogo-RJ": ("white", "black"),
    "Bragantino": "orangered",
    "Corinthians": "saddlebrown",
    "Cruzeiro": "blue",
    "Flamengo": ("red", "black"),
    "Gremio": "deepskyblue",
    "Internacional": "crimson",
    "Juventude": "green",
    "Coritiba": ("darkgreen", "white"),
    "Palmeiras": "darkgreen",
    "Santos": ("white", "black"),
    "Sao Paulo": "firebrick",
    "Fluminense": "darkred",
    "Fortaleza": ("darkblue", "white"),
    "Vasco": ("black", "white"),
    "Cuiaba": ("yellow", "green"),
    "Athletico-PR": ("black", "red"),
    "Atletico-GO": ("red", "black"),
}

st.set_page_config(page_title="Simulador do Brasileirão", page_icon="⚽", layout="wide")

ESTILO = """
<style>
.stApp {background: repeating-linear-gradient(90deg, #2f8f46 0px, #2f8f46 90px, #37a050 90px, #37a050 180px);}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1250px; background: #ffffff; border-radius: 18px;
    padding: 1.5rem 2rem 2rem 2rem; margin: 1.2rem auto; box-shadow: 0 6px 24px rgba(0,0,0,0.28);}
.banner {display: flex; align-items: center; gap: 18px; color: #ffffff; padding: 16px 24px;
    border-radius: 14px; margin-bottom: 14px; border-bottom: 5px solid #f5c518;
    background: linear-gradient(100deg, #0b6b2e, #1b9a44);}
.banner h1 {color: #ffffff; margin: 0; padding: 0 !important; font-size: 2.1rem;}
.banner p {margin: 2px 0 0 0; color: #eaffea; font-size: 0.95rem;}
.banner .bola {font-size: 3.2rem; line-height: 1;}
</style>
"""

BANNER = (
    '<div class="banner"><div class="bola">⚽</div><div>'
    '<h1>Simulador do Brasileirão</h1>'
    '<p>20 times · 38 rodadas · as chances de cada jogo vêm de um modelo estatístico</p>'
    '</div></div>'
)

# desenho de um campo de futebol (visto de cima) para a barra lateral
CAMPO = (
    '<svg viewBox="0 0 200 130" xmlns="http://www.w3.org/2000/svg" style="width:100%;border-radius:10px;">'
    '<rect width="200" height="130" fill="#2f8f46"/>'
    '<rect x="0" y="0" width="25" height="130" fill="#37a050"/>'
    '<rect x="50" y="0" width="25" height="130" fill="#37a050"/>'
    '<rect x="100" y="0" width="25" height="130" fill="#37a050"/>'
    '<rect x="150" y="0" width="25" height="130" fill="#37a050"/>'
    '<g fill="none" stroke="#ffffff" stroke-width="1.8">'
    '<rect x="8" y="8" width="184" height="114"/>'
    '<line x1="100" y1="8" x2="100" y2="122"/>'
    '<circle cx="100" cy="65" r="16"/>'
    '<rect x="8" y="35" width="28" height="60"/>'
    '<rect x="164" y="35" width="28" height="60"/>'
    '<rect x="8" y="50" width="11" height="30"/>'
    '<rect x="181" y="50" width="11" height="30"/>'
    '</g>'
    '<circle cx="100" cy="65" r="2.5" fill="#ffffff"/>'
    '<text x="100" y="72" font-size="20" text-anchor="middle">⚽</text>'
    '</svg>'
)


@st.cache_resource
def carregar():
    modelo = joblib.load("modelo.joblib")
    jogos = pd.read_csv("jogos.csv")
    estado = criar_estado_inicial(jogos, TIMES_20)
    pool = criar_pool_gols(jogos)
    return modelo, estado, pool


def novo_campeonato(seed):
    modelo, estado, pool = carregar()
    return Campeonato(modelo, estado, pool, COLUNAS, seed=seed)


def tabela_pontos(camp):
    # times x rodadas, com os pontos acumulados depois de cada rodada
    return pd.DataFrame({i + 1: t.set_index('time')['pontos']
                         for i, t in enumerate(camp.historico_classificacao)})


def desenhar_linhas(tabela, times, ylabel, total_rodadas, posicao=False):
    fig, ax = plt.subplots(figsize=(11, 6))
    destaque = len(times) <= 3          # poucas linhas -> mais grossas e com bolinhas
    marcador = 'o' if destaque else None
    handles, labels = [], []

    for time in times:
        cor = CORES.get(time, "lightgray")
        x = tabela.columns.to_numpy()
        y = tabela.loc[time].to_numpy()
        espessura = 1.6 if destaque else 1.0

        if isinstance(cor, tuple):
            principal, contorno = cor
            ax.plot(x, y, color=contorno, linewidth=5 * espessura, marker=marcador, markersize=9)
            ax.plot(x, y, color=principal, linewidth=2.5 * espessura, marker=marcador, markersize=5)
            handles.append((Line2D([0], [0], color=contorno, linewidth=6),
                            Line2D([0], [0], color=principal, linewidth=3)))
        else:
            ax.plot(x, y, color=cor, linewidth=2.5 * espessura, marker=marcador, markersize=6)
            handles.append(Line2D([0], [0], color=cor, linewidth=2.5))
        labels.append(time)

    ax.set_xlim(1, total_rodadas)
    ax.set_xticks(range(1, total_rodadas + 1, 1 if total_rodadas <= 20 else 2))
    ax.set_xlabel("Rodada")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)

    if posicao:
        ax.set_ylim(20.5, 0.5)                       # 1o lugar em cima
        ax.set_yticks(range(1, 21))
        ax.axhspan(0.5, 4.5, color="green", alpha=0.08)    # G4
        ax.axhspan(16.5, 20.5, color="red", alpha=0.08)    # rebaixamento

    if handles:
        ax.legend(handles, labels, handler_map={tuple: HandlerTuple()}, fontsize=7,
                  ncol=2, bbox_to_anchor=(1.01, 1), loc="upper left")
    plt.tight_layout()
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
    # tabela dos jogos de UMA rodada, com nomes que qualquer pessoa entende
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


def tabela_classificacao(df):
    return pd.DataFrame({
        "Posição": df["posicao"].to_numpy(),
        "Time": df["time"].to_numpy(),
        "Pontos": df["pontos"].to_numpy(),
        "Jogos": df["jogos"].to_numpy(),
        "Vitórias": df["vitorias"].to_numpy(),
        "Empates": df["empates"].to_numpy(),
        "Derrotas": df["derrotas"].to_numpy(),
        "Gols a favor": df["gols_pro"].to_numpy(),
        "Gols contra": df["gols_contra"].to_numpy(),
        "Saldo de gols": df["saldo"].to_numpy(),
        "Pontos esperados": df["pontos_esperados"].round(1).to_numpy(),
        "Variação": df["variacao"].map(seta).to_numpy(),
    })


def escolher_times(chave):
    todos = st.checkbox("Mostrar todos os times", value=True, key=f"todos_{chave}")
    if todos:
        return list(TIMES_20)
    padrao = [t for t in ("Flamengo", "Palmeiras") if t in TIMES_20]
    return st.multiselect("Escolha os times (1, 2 ou quantos quiser)", sorted(TIMES_20),
                          default=padrao, key=f"sel_{chave}")


def iniciar_campeonato(numero):
    st.session_state.campeonatos[numero] = novo_campeonato(numero)   # o numero e a "semente"
    st.session_state.numero = numero


st.markdown(ESTILO, unsafe_allow_html=True)

if "campeonatos" not in st.session_state:
    st.session_state.campeonatos = {}
    iniciar_campeonato(1)

with st.sidebar:
    st.markdown(CAMPO, unsafe_allow_html=True)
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
    st.caption("Cada campeonato é diferente dos outros, mas o campeonato 1 "
               "sempre acontece do mesmo jeito. Você pode voltar a qualquer campeonato já começado.")

st.markdown(BANNER, unsafe_allow_html=True)

numero = st.session_state.numero
camp = st.session_state.campeonatos[numero]
total = len(camp.calendario)
terminou = camp.rodada_atual >= total

st.subheader(f"Campeonato {numero} · Rodada {camp.rodada_atual} de {total}")

if terminou:
    lider = camp.classificacao().iloc[0]
    st.success(f"Campeonato encerrado! Campeão: {lider['time']} com {lider['pontos']} pontos.")
else:
    rotulo = "Começar campeonato" if camp.rodada_atual == 0 else "Próxima rodada"
    c1, c2 = st.columns(2)
    if c1.button(rotulo, type="primary"):
        camp.avancar_rodada()
        st.rerun()
    if c2.button("Simular até o final"):
        camp.rodar_tudo()
        st.rerun()

# voltar no tempo: escolher qual rodada ver (a chave muda a cada rodada, entao o controle
# sempre volta para a rodada mais recente quando o campeonato avanca)
ver = camp.rodada_atual
if camp.rodada_atual >= 2:
    ver = st.slider("Rodada que você quer ver (arraste para voltar no tempo)",
                    1, camp.rodada_atual, camp.rodada_atual,
                    key=f"ver_{numero}_{camp.rodada_atual}")
    if ver < camp.rodada_atual:
        st.info(f"Você está vendo a rodada {ver}. O campeonato está na rodada {camp.rodada_atual}.")

aba1, aba2, aba3 = st.tabs(["Classificação", "Posição por rodada (bump chart)", "Pontos acumulados"])

with aba1:
    if camp.resultados:
        st.markdown(f"### Jogos da rodada {ver}")
        st.caption("As colunas **Mandante vence**, **Empate** e **Visitante vence** mostram a chance de "
                   "cada resultado, calculada pelo modelo antes do jogo. O **favorito** é o time com "
                   "mais chance de vencer; **zebra** é quando o favorito não vence.")
        st.dataframe(tabela_jogos(camp.resultados[ver - 1]), use_container_width=True, hide_index=True)

        st.markdown("### Classificação")
        st.dataframe(tabela_classificacao(camp.historico_classificacao[ver - 1]), use_container_width=True, hide_index=True)
        with st.expander("Como ler a classificação"):
            st.markdown(
                "- **Pontos esperados:** quantos pontos o time \"deveria\" ter, segundo as chances que o "
                "modelo deu a cada jogo (vitória vale 3, empate 1). Se o time tem **mais** pontos do que o "
                "esperado, teve sorte; se tem **menos**, azar.\n"
                "- **Variação:** quantas posições o time subiu (▲) ou caiu (▼) em relação à rodada anterior. "
                "O traço (–) significa que ficou no mesmo lugar."
            )
    else:
        st.info("Clique em 'Começar campeonato' para jogar a primeira rodada.")

with aba2:
    if camp.rodada_atual == 0:
        st.info("Avance pelo menos uma rodada.")
    else:
        sel = escolher_times("bump")
        if sel:
            fig = desenhar_linhas(camp.posicoes_por_rodada().loc[:, :ver], sel, "Posição", total, posicao=True)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("Escolha pelo menos um time.")

with aba3:
    if camp.rodada_atual == 0:
        st.info("Avance pelo menos uma rodada.")
    else:
        sel = escolher_times("pontos")
        if sel:
            fig = desenhar_linhas(tabela_pontos(camp).loc[:, :ver], sel, "Pontos acumulados", total)
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("Escolha pelo menos um time.")