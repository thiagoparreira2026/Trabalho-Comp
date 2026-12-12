import numpy as np
import pandas as pd
from collections import deque

def gerar_calendario(times):
    times = list(times)
    n = len(times)
    fixo, resto = times[0], times[1:]
    ida = []
    for r in range(n - 1):
        circulo = [fixo] + resto
        rodada = []
        for i in range(n // 2):
            a, b = circulo[i], circulo[n - 1 - i]
            if i == 0:
                par = (a, b) if r % 2 == 0 else (b, a)
            else:
                par = (a, b) if i % 2 == 0 else (b, a)
            rodada.append(par)            # (mandante, visitante)
        ida.append(rodada)
        resto = [resto[-1]] + resto[:-1]
    volta = [[(v, m) for (m, v) in rodada] for rodada in ida]
    return ida + volta


def criar_estado_inicial(jogos, times, taxa_casa_padrao=0.45, taxa_fora_padrao=0.25):
    base = jogos.sort_values('data', kind='stable')
    estados = {}
    for t in times:
        casa = base[base['mandante'] == t]
        fora = base[base['visitante'] == t]
        if len(casa) + len(fora) == 0:
            raise ValueError(f"O time '{t}' nao aparece na tabela jogos (confira a grafia).")

        pts_casa = np.where(casa['resultado'] == 0, 3, np.where(casa['resultado'] == 1, 1, 0))
        pts_fora = np.where(fora['resultado'] == 2, 3, np.where(fora['resultado'] == 1, 1, 0))
        todos = pd.concat([
            pd.DataFrame({'data': casa['data'].values, 'pts': pts_casa}),
            pd.DataFrame({'data': fora['data'].values, 'pts': pts_fora}),
        ]).sort_values('data', kind='stable')
        pts = todos['pts'].tolist()

        seq = 0
        for p in reversed(pts):
            if p == 0:
                seq += 1
            else:
                break

        estados[t] = {
            'casa_jogos': len(casa),
            'casa_vitorias': int((casa['resultado'] == 0).sum()),
            'fora_jogos': len(fora),
            'fora_vitorias': int((fora['resultado'] == 2).sum()),
            'ultimos5': pts[-5:],
            'derrotas_seguidas': seq,
            'taxa_casa_padrao': taxa_casa_padrao,
            'taxa_fora_padrao': taxa_fora_padrao,
        }
    return estados


def criar_pool_gols(jogos):
    # placares reais agrupados pelo resultado (0 mandante, 1 empate, 2 visitante)
    return {r: jogos.loc[jogos['resultado'] == r, ['gols_mandante', 'gols_visitante']].to_numpy()
            for r in (0, 1, 2)}


class Time:
    def __init__(self, nome, estado):
        self.nome = nome
        self.casa_jogos = estado['casa_jogos']
        self.casa_vitorias = estado['casa_vitorias']
        self.fora_jogos = estado['fora_jogos']
        self.fora_vitorias = estado['fora_vitorias']
        self.ultimos5 = deque(estado['ultimos5'], maxlen=5)
        self.derrotas_seguidas = estado['derrotas_seguidas']
        self._taxa_casa_padrao = estado['taxa_casa_padrao']
        self._taxa_fora_padrao = estado['taxa_fora_padrao']
        # numeros do campeonato ficticio (comecam em zero)
        self.pontos = self.jogos = self.vitorias = self.empates = self.derrotas = 0
        self.gols_pro = self.gols_contra = 0
        self.pontos_esperados = 0.0

    @property
    def taxa_casa(self):
        return self.casa_vitorias / self.casa_jogos if self.casa_jogos else self._taxa_casa_padrao

    @property
    def taxa_fora(self):
        return self.fora_vitorias / self.fora_jogos if self.fora_jogos else self._taxa_fora_padrao

    @property
    def pts_5(self):
        return sum(self.ultimos5)

    @property
    def saldo(self):
        return self.gols_pro - self.gols_contra

    def registrar(self, mando, gols_pro, gols_contra, prob_vitoria, prob_empate):
        if gols_pro > gols_contra:
            pts = 3
            self.vitorias += 1
        elif gols_pro == gols_contra:
            pts = 1
            self.empates += 1
        else:
            pts = 0
            self.derrotas += 1

        self.pontos += pts
        self.jogos += 1
        self.gols_pro += gols_pro
        self.gols_contra += gols_contra
        self.pontos_esperados += 3 * prob_vitoria + prob_empate

        self.ultimos5.append(pts)
        self.derrotas_seguidas = self.derrotas_seguidas + 1 if pts == 0 else 0

        if mando == 'casa':
            self.casa_jogos += 1
            self.casa_vitorias += int(pts == 3)
        else:
            self.fora_jogos += 1
            self.fora_vitorias += int(pts == 3)


class Campeonato:
    def __init__(self, modelo, estado_inicial, pool_gols, colunas, seed=None, sortear_calendario=True):
        self.rng = np.random.default_rng(seed)
        self.modelo = modelo
        self.colunas = list(colunas)
        self.pool_gols = pool_gols
        self.times = {nome: Time(nome, est) for nome, est in estado_inicial.items()}

        nomes = list(self.times)
        if sortear_calendario:
            self.rng.shuffle(nomes)
        self.calendario = gerar_calendario(nomes)

        self.rodada_atual = 0
        self.resultados = []                 # um DataFrame por rodada
        self.historico_classificacao = []    # um DataFrame por rodada

    # variaveis do modelo (mesmos nomes e ordem do treino)
    def _linha_variaveis(self, mand, vis):
        m, v = self.times[mand], self.times[vis]
        return {
            'taxa_casa_hist': m.taxa_casa,
            'taxa_fora_hist': v.taxa_fora,
            'pts_5_mandante': m.pts_5,
            'pts_5_visitante': v.pts_5,
            'derrotas_seq_mandante': m.derrotas_seguidas,
            'derrotas_seq_visitante': v.derrotas_seguidas,
        }

    def avancar_rodada(self):
        if self.rodada_atual >= len(self.calendario):
            return None
        confrontos = self.calendario[self.rodada_atual]

        # 1) variaveis dos 10 jogos ANTES de atualizar qualquer time
        X = pd.DataFrame([self._linha_variaveis(m, v) for m, v in confrontos], columns=self.colunas)
        probs = self.modelo.predict_proba(X)
        probs = probs[:, np.argsort(self.modelo.classes_)]   # ordem: 0, 1, 2

        # 2) sortear resultado e placar
        linhas, registros = [], []
        for (mand, vis), p in zip(confrontos, probs):
            p = p / p.sum()
            res = int(self.rng.choice(3, p=p))
            pool = self.pool_gols[res]
            gm, gv = pool[self.rng.integers(len(pool))]
            gm, gv = int(gm), int(gv)

            favorito = 0 if p[0] >= p[2] else 2
            zebra = res in (0, 2) and res != favorito
            linhas.append({
                'rodada': self.rodada_atual + 1,
                'mandante': mand, 'visitante': vis,
                'p_mandante': p[0], 'p_empate': p[1], 'p_visitante': p[2],
                'favorito': mand if favorito == 0 else vis,
                'resultado': res,
                'gols_mandante': gm, 'gols_visitante': gv,
                'zebra': zebra,
            })
            registros.append((mand, vis, gm, gv, p))

        # 3) atualizar o estado dos times (so depois de sortear tudo)
        for mand, vis, gm, gv, p in registros:
            self.times[mand].registrar('casa', gm, gv, p[0], p[1])
            self.times[vis].registrar('fora', gv, gm, p[2], p[1])

        self.rodada_atual += 1
        rodada_df = pd.DataFrame(linhas)
        self.resultados.append(rodada_df)
        self.historico_classificacao.append(self.classificacao())
        return rodada_df

    def rodar_ate(self, rodada):
        while self.rodada_atual < min(rodada, len(self.calendario)):
            self.avancar_rodada()

    def rodar_tudo(self):
        self.rodar_ate(len(self.calendario))
        return self.classificacao()

    def classificacao(self):
        tabela = pd.DataFrame([{
            'time': t.nome, 'pontos': t.pontos, 'jogos': t.jogos,
            'vitorias': t.vitorias, 'empates': t.empates, 'derrotas': t.derrotas,
            'gols_pro': t.gols_pro, 'gols_contra': t.gols_contra, 'saldo': t.saldo,
            'pontos_esperados': round(t.pontos_esperados, 2),
        } for t in self.times.values()])
        tabela = tabela.sort_values(['pontos', 'vitorias', 'saldo', 'gols_pro', 'time'],
                                    ascending=[False, False, False, False, True]).reset_index(drop=True)
        tabela.insert(0, 'posicao', tabela.index + 1)

        # variacao de posicao em relacao a rodada anterior (positivo = subiu)
        if self.rodada_atual >= 2:
            ant = self.historico_classificacao[self.rodada_atual - 2].set_index('time')['posicao']
            tabela['variacao'] = tabela['time'].map(ant) - tabela['posicao']
        else:
            tabela['variacao'] = 0
        return tabela

    def todos_os_jogos(self):
        return pd.concat(self.resultados, ignore_index=True)

    def posicoes_por_rodada(self):
        # tabela (times x rodadas) pronta para o bump chart
        return pd.DataFrame({i + 1: t.set_index('time')['posicao']
                             for i, t in enumerate(self.historico_classificacao)})


def simular_varios(n, modelo, estado_inicial, pool_gols, colunas, seed=0):
    posicoes, pontos = [], []
    for i in range(n):
        c = Campeonato(modelo, estado_inicial, pool_gols, colunas, seed=seed + i)
        tab = c.rodar_tudo().set_index('time')
        posicoes.append(tab['posicao'])
        pontos.append(tab['pontos'])
    return pd.DataFrame(posicoes).reset_index(drop=True), pd.DataFrame(pontos).reset_index(drop=True)