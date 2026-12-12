import joblib
import pandas as pd
import streamlit as st

from campeonato import Campeonato, criar_estado_inicial, criar_pool_gols

TIMES_20 = [
    "Athletico-PR", "Atletico-GO", "Atletico-MG", "Bahia", "Botafogo-RJ",
    "Corinthians", "Cuiaba", "Flamengo", "Fluminense", "Fortaleza",
    "Gremio", "Internacional", "Juventude", "Palmeiras", "Bragantino",
    "Santos", "Sao Paulo", "Vasco", "Cruzeiro", "Coritiba"
]

COLUNAS = ['taxa_casa_hist', 'taxa_fora_hist', 'pts_5_mandante',
           'pts_5_visitante', 'derrotas_seq_mandante', 'derrotas_seq_visitante']

st.set_page_config(page_title="Brasileirão simulado", layout="wide")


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


st.title("Brasileirão simulado")

seed = st.sidebar.number_input("Seed (mesma seed = mesmo campeonato)", value=42, step=1)
if st.sidebar.button("Reiniciar campeonato"):
    st.session_state.camp = novo_campeonato(int(seed))

if "camp" not in st.session_state:
    st.session_state.camp = novo_campeonato(int(seed))

camp = st.session_state.camp
total = len(camp.calendario)

st.subheader(f"Rodada {camp.rodada_atual} de {total}")

c1, c2 = st.columns(2)
if c1.button("Próxima rodada", disabled=camp.rodada_atual >= total):
    camp.avancar_rodada()
    st.rerun()
if c2.button("Rodar até o fim", disabled=camp.rodada_atual >= total):
    camp.rodar_tudo()
    st.rerun()

if camp.resultados:
    st.markdown("**Jogos da última rodada**")
    st.dataframe(camp.resultados[-1], use_container_width=True, hide_index=True)

st.markdown("**Classificação**")
if camp.rodada_atual > 0:
    st.dataframe(camp.classificacao(), use_container_width=True, hide_index=True)
else:
    st.info("Clique em 'Próxima rodada' para começar.")