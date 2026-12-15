from collections import deque
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Parâmetros globais do modelo
ELO_K, ELO_CASA, ELO_REGRESSAO, ELO_BASE = 20, 60, 0.15, 1500
PPG_PADRAO, GOLS_PADRAO, DESCANSO_PADRAO = 1.35, 1.3, 7


def delta_elo(em, ev, gm, gv, k=ELO_K):
    esperado = 1 / (1 + 10 ** (-(em + ELO_CASA - ev) / 400))
    real = 1.0 if gm > gv else (0.5 if gm == gv else 0.0)
    mult = np.log(abs(gm - gv) + 1) + 1
    return k * mult * (real - esperado)


def processar_elo(df):
    elo, temporada_atual = {}, None
    elo_m, elo_v = [], []
    ultima_temp = df["temporada"].max()
    times_ultima = set(df[df["temporada"] == ultima_temp]["mandante"])

    for r in df.itertuples():
        if r.temporada != temporada_atual:
            if temporada_atual is not None and elo:
                media = np.mean(list(elo.values()))
                elo = {t: v + ELO_REGRESSAO * (media - v) for t, v in elo.items()}
            temporada_atual = r.temporada
        em, ev = elo.get(r.mandante, ELO_BASE), elo.get(r.visitante, ELO_BASE)
        elo_m.append(em)
        elo_v.append(ev)
        fator_rec = 1.25 if r.temporada == ultima_temp else 1.0
        d = delta_elo(em, ev, r.gols_mandante, r.gols_visitante) * fator_rec
        elo[r.mandante], elo[r.visitante] = em + d, ev - d

    df = df.copy()
    df["elo_m"], df["elo_v"] = elo_m, elo_v

    media = np.mean(list(elo.values()))
    elos_finais = {t: v + ELO_REGRESSAO * (media - v) for t, v in elo.items()}
    for t in elos_finais:
        if t not in times_ultima:
            elos_finais[t] = min(elos_finais[t], 1445.0)
    return df, elos_finais


def derivar_diferencas(df):
    df = df.copy()
    df["d_elo"] = df["elo_m"] - df["elo_v"]
    df["abs_d_elo"] = df["d_elo"].abs()
    df["d_ppg5"] = df["ppg_5_m"] - df["ppg_5_v"]
    df["d_saldo5"] = (df["gf_5_m"] - df["gs_5_m"]) - (df["gf_5_v"] - df["gs_5_v"])
    df["d_mando"] = df["ppg_mando_m"] - df["ppg_mando_v"]
    df["d_temp"] = df["ppg_temp_m"] - df["ppg_temp_v"]
    df["d_descanso"] = df["descanso_m"] - df["descanso_v"]
    return df


def lado_poisson(df, mandante=True):
    s = 1 if mandante else -1
    return pd.DataFrame({
        "dif_elo": s * df["d_elo"],
        "ataque": df["gf_5_m"] if mandante else df["gf_5_v"],
        "defesa_adv": df["gs_5_v"] if mandante else df["gs_5_m"],
        "forma": s * df["d_ppg5"],
        "casa": int(mandante),
    })


def probs_de_lambdas(lam_m, lam_v, max_gols=8):
    g = np.arange(max_gols + 1)
    mat = poisson.pmf(g[None, :], lam_m[:, None])[:, :, None] * poisson.pmf(g[None, :], lam_v[:, None])[:, None, :]
    tri = np.tril(np.ones((max_gols + 1, max_gols + 1)), -1)
    p = np.stack([(mat * tri).sum((1, 2)), np.einsum("nii->n", mat), (mat * tri.T).sum((1, 2))], axis=1)
    return p / p.sum(axis=1, keepdims=True)


def afiar(p, gamma):
    p_emp = p[:, 1:2]
    p_dec = np.power(np.clip(np.column_stack([p[:, 0], p[:, 2]]), 1e-6, 1.0), gamma)
    p_dec = p_dec / p_dec.sum(axis=1, keepdims=True) * (1.0 - p_emp)
    return np.column_stack([p_dec[:, 0], p_emp[:, 0], p_dec[:, 1]])


def sortear_placar(rng, lam_m, lam_v, res, max_gols=7, rho=-0.08):
    g = np.arange(max_gols + 1)
    mat = np.outer(poisson.pmf(g, lam_m), poisson.pmf(g, lam_v))
    mat[0, 0] *= max(0.0, 1.0 - lam_m * lam_v * rho)
    mat[0, 1] *= max(0.0, 1.0 + lam_m * rho)
    mat[1, 0] *= max(0.0, 1.0 + lam_v * rho)
    mat[1, 1] *= max(0.0, 1.0 - rho)
    tri = np.tril(np.ones_like(mat), -1)
    mascara = tri if res == 0 else (np.eye(len(g)) if res == 1 else tri.T)
    w = (mat * mascara).ravel()
    if w.sum() <= 0:
        return {0: (1, 0), 1: (1, 1), 2: (0, 1)}[res]
    gm, gv = divmod(int(rng.choice(w.size, p=w / w.sum())), len(g))
    return int(gm), int(gv)


class ModeloEnsemble:
    def __init__(self, colunas, alpha_poisson=0.01, gamma=1.0):
        self.colunas = list(colunas)
        self.alpha_poisson = alpha_poisson
        self.gamma = gamma

    def fit(self, tr):
        y = tr["resultado"].to_numpy()
        self.logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(tr[self.colunas], y)
        self.arvore = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=200, min_samples_leaf=40, l2_regularization=1.0, random_state=0
        ).fit(tr[self.colunas], y)
        X = pd.concat([lado_poisson(tr, True), lado_poisson(tr, False)], ignore_index=True)
        g = np.concatenate([tr["gols_mandante"], tr["gols_visitante"]])
        self.poisson = make_pipeline(StandardScaler(), PoissonRegressor(alpha=self.alpha_poisson, max_iter=1000)).fit(X, g)
        return self

    def prever(self, df):
        lam_m = self.poisson.predict(lado_poisson(df, True))
        lam_v = self.poisson.predict(lado_poisson(df, False))
        p = (self.logit.predict_proba(df[self.colunas]) + self.arvore.predict_proba(df[self.colunas]) + probs_de_lambdas(lam_m, lam_v)) / 3
        return afiar(p, self.gamma), lam_m, lam_v


def gerar_calendario(times):
    times = list(times)
    fixo, resto, ida = times[0], times[1:], []
    for r in range(len(times) - 1):
        c = [fixo] + resto
        ida.append([((c[i], c[-1 - i]) if (r if i == 0 else i) % 2 == 0 else (c[-1 - i], c[i])) for i in range(len(times) // 2)])
        resto = [resto[-1]] + resto[:-1]
    return ida + [[(v, m) for (m, v) in rod] for rod in ida]


def criar_estado_inicial(jogos, times, elos=None):
    if elos is None:
        _, elos = processar_elo(jogos)
    estados = {}
    for t in times:
        hist = pd.concat([
            jogos[jogos["mandante"] == t][["data", "gols_mandante", "gols_visitante"]]
            .rename(columns={"gols_mandante": "gf", "gols_visitante": "gs"}).assign(mando="casa"),
            jogos[jogos["visitante"] == t][["data", "gols_visitante", "gols_mandante"]]
            .rename(columns={"gols_visitante": "gf", "gols_mandante": "gs"}).assign(mando="fora"),
        ]).sort_values("data", kind="stable")
        if len(hist) == 0:
            raise ValueError(f"O time '{t}' nao aparece na tabela jogos (confira a grafia).")
        hist["pts"] = np.select([hist["gf"] > hist["gs"], hist["gf"] == hist["gs"]], [3, 1], default=0)
        seq = next((i for i, p in enumerate(reversed(hist["pts"].tolist())) if p != 0), len(hist))
        estados[t] = {
            "elo": float(elos.get(t, ELO_BASE)),
            "pts": hist["pts"].tail(5).tolist(),
            "gf": hist["gf"].tail(5).tolist(),
            "gs": hist["gs"].tail(5).tolist(),
            "pts_casa": hist.loc[hist["mando"] == "casa", "pts"].tail(10).tolist(),
            "pts_fora": hist.loc[hist["mando"] == "fora", "pts"].tail(10).tolist(),
            "derrotas_seguidas": seq,
        }
    return estados


class Time:
    def __init__(self, nome, est):
        self.nome, self.elo = nome, est["elo"]
        self.ult_pts = deque(est["pts"], maxlen=5)
        self.ult_gf = deque(est["gf"], maxlen=5)
        self.ult_gs = deque(est["gs"], maxlen=5)
        self.ult_casa = deque(est["pts_casa"], maxlen=10)
        self.ult_fora = deque(est["pts_fora"], maxlen=10)
        self.derrotas_seguidas = est["derrotas_seguidas"]
        self.pts_temp = []
        self.pontos = self.jogos = self.vitorias = self.empates = self.derrotas = 0
        self.gols_pro = self.gols_contra = 0
        self.pontos_esperados = 0.0

    @staticmethod
    def _media(seq, padrao, peso_prior=3.0):
        return float((np.sum(seq) + peso_prior * padrao) / (len(seq) + peso_prior)) if len(seq) else padrao

    @property
    def ppg_5(self): return self._media(self.ult_pts, PPG_PADRAO)
    @property
    def gf_5(self): return self._media(self.ult_gf, GOLS_PADRAO)
    @property
    def gs_5(self): return self._media(self.ult_gs, GOLS_PADRAO)
    @property
    def ppg_temp(self): return self._media(self.pts_temp, PPG_PADRAO)
    @property
    def saldo(self): return self.gols_pro - self.gols_contra
    def ppg_mando(self, mando): return self._media(self.ult_casa if mando == "casa" else self.ult_fora, PPG_PADRAO)

    def registrar(self, mando, gp, gc, d_elo, prob_vitoria=0.0, prob_empate=0.0):
        pts = 3 if gp > gc else (1 if gp == gc else 0)
        self.vitorias += int(pts == 3)
        self.empates += int(pts == 1)
        self.derrotas += int(pts == 0)
        self.pontos += pts
        self.jogos += 1
        self.gols_pro += gp
        self.gols_contra += gc
        self.pontos_esperados += 3 * prob_vitoria + prob_empate
        self.ult_pts.append(pts)
        self.ult_gf.append(gp)
        self.ult_gs.append(gc)
        (self.ult_casa if mando == "casa" else self.ult_fora).append(pts)
        self.pts_temp.append(pts)
        self.derrotas_seguidas = self.derrotas_seguidas + 1 if pts == 0 else 0
        self.elo += d_elo


class Campeonato:
    def __init__(self, modelo, estado_inicial, seed=None, sortear_calendario=True):
        self.rng = np.random.default_rng(seed)
        self.modelo = modelo
        self.times = {nome: Time(nome, est) for nome, est in estado_inicial.items()}
        nomes = list(self.times)
        if sortear_calendario:
            self.rng.shuffle(nomes)
        self.calendario = gerar_calendario(nomes)
        self.rodada_atual = 0
        self.resultados = []
        self.historico_classificacao = []

    def _linha_bruta(self, mand, vis):
        m, v = self.times[mand], self.times[vis]
        return {
            "elo_m": m.elo, "elo_v": v.elo, "ppg_5_m": m.ppg_5, "ppg_5_v": v.ppg_5,
            "gf_5_m": m.gf_5, "gf_5_v": v.gf_5, "gs_5_m": m.gs_5, "gs_5_v": v.gs_5,
            "ppg_mando_m": m.ppg_mando("casa"), "ppg_mando_v": v.ppg_mando("fora"),
            "ppg_temp_m": m.ppg_temp, "ppg_temp_v": v.ppg_temp,
            "derrotas_seq_m": min(m.derrotas_seguidas, 5), "derrotas_seq_v": min(v.derrotas_seguidas, 5),
            "descanso_m": DESCANSO_PADRAO, "descanso_v": DESCANSO_PADRAO,
        }

    def _aplicar_rodada(self, confrontos, probs, lam_m, lam_v, leve=False):
        linhas, registros = [], []
        for (mand, vis), p, lm, lv in zip(confrontos, probs, lam_m, lam_v):
            p = p / p.sum()
            res = int(self.rng.choice(3, p=p))
            gm, gv = sortear_placar(self.rng, lm, lv, res)
            if not leve:
                favorito = 0 if p[0] >= p[2] else 2
                zebra = res in (0, 2) and res != favorito
                linhas.append({
                    "rodada": self.rodada_atual + 1,
                    "mandante": mand, "visitante": vis,
                    "p_mandante": float(p[0]), "p_empate": float(p[1]), "p_visitante": float(p[2]),
                    "favorito": mand if favorito == 0 else vis,
                    "resultado": res,
                    "gols_mandante": gm, "gols_visitante": gv,
                    "zebra": zebra,
                })
            registros.append((mand, vis, gm, gv, p))

        for mand, vis, gm, gv, p in registros:
            d = delta_elo(self.times[mand].elo, self.times[vis].elo, gm, gv, k=12)
            self.times[mand].registrar("casa", gm, gv, +d, float(p[0]), float(p[1]))
            self.times[vis].registrar("fora", gv, gm, -d, float(p[2]), float(p[1]))

        self.rodada_atual += 1
        if not leve:
            rodada_df = pd.DataFrame(linhas)
            self.resultados.append(rodada_df)
            self.historico_classificacao.append(self.classificacao())
            return rodada_df
        return None

    def avancar_rodada(self):
        if self.rodada_atual >= len(self.calendario):
            return None
        conf = self.calendario[self.rodada_atual]
        X = derivar_diferencas(pd.DataFrame([self._linha_bruta(m, v) for m, v in conf]))
        probs, lm, lv = self.modelo.prever(X)
        return self._aplicar_rodada(conf, probs, lm, lv, leve=False)

    def rodar_ate(self, rodada):
        while self.rodada_atual < min(rodada, len(self.calendario)):
            self.avancar_rodada()

    def rodar_tudo(self):
        self.rodar_ate(len(self.calendario))
        return self.classificacao()

    def classificacao(self):
        tab = pd.DataFrame([{
            "time": t.nome, "pontos": t.pontos, "jogos": t.jogos, "vitorias": t.vitorias,
            "empates": t.empates, "derrotas": t.derrotas, "gols_pro": t.gols_pro,
            "gols_contra": t.gols_contra, "saldo": t.saldo,
            "pontos_esperados": round(t.pontos_esperados, 2),
            "elo": round(t.elo, 1),
        } for t in self.times.values()]).sort_values(
            ["pontos", "vitorias", "saldo", "gols_pro", "time"], ascending=[False, False, False, False, True]
        ).reset_index(drop=True)
        tab.insert(0, "posicao", tab.index + 1)
        if self.rodada_atual > 1 and len(self.historico_classificacao) >= self.rodada_atual - 1:
            ant = self.historico_classificacao[self.rodada_atual - 2].set_index("time")["posicao"]
            tab["variacao"] = tab["time"].map(ant) - tab["posicao"]
        else:
            tab["variacao"] = 0
        return tab

    def todos_os_jogos(self):
        return pd.concat(self.resultados, ignore_index=True)

    def posicoes_por_rodada(self):
        return pd.DataFrame({i + 1: t.set_index("time")["posicao"] for i, t in enumerate(self.historico_classificacao)})


def simular_varios(n, modelo, estado_inicial, seed=0):
    camps = [Campeonato(modelo, estado_inicial, seed=seed + i) for i in range(n)]
    for _ in range(len(camps[0].calendario)):
        linhas, fatias = [], []
        for c in camps:
            conf = c.calendario[c.rodada_atual]
            linhas.extend(c._linha_bruta(m, v) for m, v in conf)
            fatias.append(conf)
        probs, lm, lv = modelo.prever(derivar_diferencas(pd.DataFrame(linhas)))
        k = 0
        for c, conf in zip(camps, fatias):
            c._aplicar_rodada(conf, probs[k:k + len(conf)], lm[k:k + len(conf)], lv[k:k + len(conf)], leve=True)
            k += len(conf)
    tabs = [c.classificacao().set_index("time") for c in camps]
    return pd.DataFrame([t["posicao"] for t in tabs]).reset_index(drop=True), pd.DataFrame([t["pontos"] for t in tabs]).reset_index(drop=True)
