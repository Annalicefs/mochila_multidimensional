# Relação entre relaxação, solução inteira, tempo e nós.

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variavel in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variavel] = '1'

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import milp, linprog, Bounds, LinearConstraint, OptimizeWarning
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mochila_multidimensional import preparar_dados
from gerar_instancia import ITENS, RECURSOS, FOLGA, NUM_SEMENTES, PASTA

BASE = Path(__file__).resolve().parent
LIMITE = 60.0  # segundos por chamada ao solver
PROCESSOS = 6
SEMENTES_PADRAO = min(10, NUM_SEMENTES)

# 1) LEITURA DAS INSTÂNCIAS DA LETRA D
def carregar(N, M, semente):
    arquivo = PASTA / f'N{N}_M{M}' / f'folga_{FOLGA}_seed_{semente:02d}.json'
    if not arquivo.exists():
        raise FileNotFoundError(f'{arquivo}\nExecute gerar_instancia.py antes.')
    dados = json.loads(arquivo.read_text(encoding='utf-8'))
    if (dados['N'], dados['M'], dados['semente']) != (N, M, semente):
        raise ValueError(f'Metadados incorretos: {arquivo}')
    p, A, C = preparar_dados(dados['valores'], dados['consumo'], dados['capacidades'])
    if (p.shape != (N,) or A.shape != (M, N) or C.shape != (M,)
            or not all(np.all(np.isfinite(v)) for v in (p, A, C))
            or np.any(A < 0) or np.any(C < 0)
            or not np.isclose(dados['folga'], FOLGA)
            or not np.allclose(C, FOLGA * A.sum(axis=1))):
        raise ValueError(f'Instância inválida: {arquivo}')
    return p, A, C

# 2) RESOLUÇÃO E COLETA DAS MÉTRICAS
def resolver(p, A, C, limite):
    N = len(p)
    restricoes = LinearConstraint(A, -np.inf, C)
    limites = Bounds(np.zeros(N), np.ones(N))
    inicio = time.perf_counter()
    ip = milp(-p, integrality=np.ones(N), bounds=limites,
              constraints=restricoes,
              options={'time_limit': limite, 'mip_rel_gap': 0.0, 'threads': 1})
    tempo_ip = time.perf_counter() - inicio

    inicio = time.perf_counter()
    lp = linprog(-p, A_ub=A, b_ub=C, bounds=(0, 1), method='highs-ds',
                 options={'time_limit': limite, 'threads': 1})
    tempo_lp = time.perf_counter() - inicio

    # Só registra um incumbente se for efetivamente binário e viável.
    z_ip = np.nan
    if ip.x is not None and np.all(np.isfinite(ip.x)):
        x = np.rint(ip.x)
        if (np.all(np.abs(ip.x - x) <= 1e-5) and np.all((x == 0) | (x == 1))
                and np.all(A @ x <= C + 1e-5)):
            z_ip = float(p @ x)
    z_lp = -float(lp.fun) if lp.success and lp.fun is not None else np.nan
    otimo = bool(ip.status == 0 and np.isfinite(z_ip))
    gap = np.nan
    if np.isfinite(z_ip) and np.isfinite(z_lp) and z_lp > 0:
        gap = 100 * (z_lp - z_ip) / z_lp
        if gap < -1e-6:
            raise RuntimeError('Valor inteiro superior ao ótimo da relaxação.')
        gap = max(0., gap)
    return {
        'valor_lp': z_lp,
        'valor_inteiro': z_ip,
        'valor_otimo_inteiro': z_ip if otimo else np.nan,
        'gap_lp_pct': gap,
        'tempo_milp_s': tempo_ip,
        'tempo_lp_s': tempo_lp,
        'nos_milp': getattr(ip, 'mip_node_count', None),
        'otimo': otimo,
        'status_milp': int(ip.status),
        'status_lp': int(lp.status),
        'mensagem_milp': str(ip.message),
        'mensagem_lp': str(lp.message),
    }

# 3) EXPERIMENTO PARALELO: SOMENTE AS INSTÂNCIAS EXISTENTES
def inicializar_worker():
    for categoria in (RuntimeWarning, OptimizeWarning):
        warnings.filterwarnings('ignore', message=r'Unrecognized options detected:.*threads',
                                category=categoria)
    r = resolver(np.array([1., 2.]), np.array([[1., 1.]]), np.array([1.]), 5.0)
    if not r['otimo'] or r['status_lp'] != 0:
        raise RuntimeError('Falha no aquecimento do solver.')

def resolver_tarefa(tarefa, limite):
    n, m, s = tarefa
    p, A, C = carregar(n, m, s)
    return dict(N=n, M=m, semente=s, folga=FOLGA, limite_s=limite,
                **resolver(p, A, C, limite))

def executar(sementes, limite, saida, processos, retomar=False):
    tarefas = [(n, m, s) for n in ITENS for m in RECURSOS if m <= n
               for s in range(sementes)]
    # Validação e assinatura dos dados antes de começar o processamento.
    assinatura = hashlib.sha256()
    for n, m, s in tarefas:
        carregar(n, m, s)
        arquivo = PASTA / f'N{n}_M{m}' / f'folga_{FOLGA}_seed_{s:02d}.json'
        assinatura.update(arquivo.read_bytes())
    np.random.default_rng(2026).shuffle(tarefas)
    processos = min(processos, len(tarefas))
    saida.mkdir(parents=True, exist_ok=True)
    caminho_csv = saida / 'resultados.csv'
    caminho_meta = saida / 'metadados.json'
    metadados = dict(python=platform.python_version(), sistema=platform.platform(),
                     processador=platform.processor(), cpus_logicas=os.cpu_count(),
                     numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                     matplotlib=matplotlib.__version__, limite_s=limite,
                     sementes=sementes, total=len(tarefas), N=ITENS, M=RECURSOS,
                     folga=FOLGA, ordem_seed=2026, mip_rel_gap=0.0,
                     processos=processos, threads_solver=1, threads_blas=1,
                     dados_sha256=assinatura.hexdigest(),
                     medicao='Tempo de parede por chamada; processos paralelos; uma thread por solver')
    concluidas = set()
    if retomar:
        if not caminho_meta.exists() or not caminho_csv.exists():
            raise FileNotFoundError('Para retomar, são necessários metadados.json e resultados.csv.')
        if json.loads(caminho_meta.read_text(encoding='utf-8')) != metadados:
            raise ValueError('Configuração ou dados alterados. Use outra pasta de saída para um novo experimento.')
        anterior = pd.read_csv(caminho_csv)
        ids = list(anterior[['N', 'M', 'semente']].itertuples(index=False, name=None))
        concluidas = set(ids)
        if len(ids) != len(concluidas) or not concluidas.issubset(set(tarefas)):
            raise ValueError('CSV anterior contém instâncias repetidas ou inesperadas.')
    else:
        if caminho_csv.exists() or caminho_meta.exists():
            raise FileExistsError(f'Já existem resultados em {saida}. Use --retomar ou --saida NOVA_PASTA.')
        caminho_meta.write_text(json.dumps(metadados, indent=2, ensure_ascii=False), encoding='utf-8')

    pendentes = [t for t in tarefas if t not in concluidas]
    print(f'{len(tarefas)} instâncias | {processos} processos | 1 thread por solver | '
          f'{len(concluidas)} já concluídas', flush=True)
    if not pendentes:
        return pd.read_csv(caminho_csv)

    inicio_lote = time.perf_counter()
    pool = ProcessPoolExecutor(max_workers=processos, mp_context=mp.get_context('spawn'),
                               initializer=inicializar_worker)
    try:
        futuros = [pool.submit(resolver_tarefa, tarefa, limite) for tarefa in pendentes]
        with caminho_csv.open('a', newline='', encoding='utf-8') as arquivo:
            escritor = None
            for i, futuro in enumerate(as_completed(futuros), len(concluidas) + 1):
                linha = futuro.result()
                if escritor is None:
                    escritor = csv.DictWriter(arquivo, fieldnames=list(linha))
                    if arquivo.tell() == 0:
                        escritor.writeheader()
                escritor.writerow(linha)
                arquivo.flush()
                os.fsync(arquivo.fileno())
                status = 'ótimo' if linha['otimo'] else 'sem prova de ótimo'
                decorrido = time.perf_counter() - inicio_lote
                print(f'[{i}/{len(tarefas)}] N={linha["N"]:3d} M={linha["M"]:2d} '
                      f'semente={linha["semente"]:02d} | {linha["tempo_milp_s"]:.3f}s | '
                      f'{status} | lote: {decorrido/60:.1f} min', flush=True)
    except KeyboardInterrupt:
        print('Interrupção solicitada. Os resultados já gravados foram preservados. '
              'Aguardando o encerramento dos workers ativos.', flush=True)
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    print(f'Tempo de parede desta execução: {(time.perf_counter()-inicio_lote)/60:.2f} min')
    return pd.read_csv(caminho_csv)

# 4) GRÁFICOS DOS RESULTADOS
def graficos(df, saida):
    pasta = saida / 'graficos'
    pasta.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    if df.empty:
        raise ValueError('Não há resultados para gerar gráficos.')
    df['otimo'] = df['otimo'].astype(str).str.lower().eq('true')
    if df['limite_s'].nunique() != 1:
        raise ValueError('Não misture resultados com limites diferentes.')
    limite = float(df['limite_s'].iloc[0])
    meta = json.loads((saida / 'metadados.json').read_text(encoding='utf-8'))
    itens = sorted(meta['N'])
    recursos = sorted(meta['M'])
    nota = f'{len(df)}/{meta["total"]} instâncias | limite de {limite:g} s'
    plt.rcParams.update({'font.size': 10, 'figure.facecolor': 'white'})

    def salvar(fig, nome):
        fig.savefig(pasta / f'{nome}.png', dpi=300, bbox_inches='tight')
        fig.savefig(pasta / f'{nome}.svg', bbox_inches='tight')
        plt.close(fig)

    def eixos(ax, xlabel, ylabel):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.25)

    # 1. Gap de integralidade: apenas pares LP/IP com ótimo inteiro comprovado.
    # Calcula o gap de cada instância antes de calcular a média.
    # Na ausência de pares válidos, deixa uma lacuna (NaN), nunca um zero.
    pares = df.loc[df['otimo']].dropna(subset=['valor_lp', 'valor_otimo_inteiro']).copy()
    pares = pares[np.isfinite(pares['valor_lp']) &
                  np.isfinite(pares['valor_otimo_inteiro']) & (pares['valor_lp'] > 0)].copy()
    pares['gap_integralidade_pct'] = (100 * (pares['valor_lp'] -
                                      pares['valor_otimo_inteiro']) / pares['valor_lp'])
    if (pares['gap_integralidade_pct'] < -1e-6).any():
        raise ValueError('Ótimo inteiro superior ao valor da relaxação.')
    pares['gap_integralidade_pct'] = pares['gap_integralidade_pct'].clip(lower=0)

    # Grade de dimensão para identificar dados ausentes e reportar o tamanho amostral.
    grade = pd.MultiIndex.from_tuples(
        [(n, m) for n in itens for m in recursos if m <= n], names=['N', 'M'])
    n_esperado = int(meta['sementes'])
    resumo = pd.DataFrame(index=grade)
    resumo['n_executadas'] = df.groupby(['N', 'M']).size().reindex(grade, fill_value=0)
    resumo['n_otimos'] = df.groupby(['N', 'M'])['otimo'].sum().reindex(grade, fill_value=0)
    resumo['n_pares'] = pares.groupby(['N', 'M']).size().reindex(grade, fill_value=0)
    resumo['gap_medio_pct'] = pares.groupby(['N', 'M'])['gap_integralidade_pct'].mean().reindex(grade)
    resumo['taxa_otimalidade_pct'] = (100 * resumo['n_otimos'] /
                                     resumo['n_executadas'].replace(0, np.nan))
    resumo['n_previstas'] = n_esperado
    resumo.reset_index().to_csv(pasta / 'resumo_por_dimensao.csv', index=False)

    colunas = min(3, len(recursos))
    linhas = (len(recursos) + colunas - 1) // colunas
    fig, axs = plt.subplots(linhas, colunas, figsize=(5.2 * colunas, 3.6 * linhas),
                            sharey=True, squeeze=False, layout='constrained')
    fig.suptitle(f'Gap de integralidade médio por dimensão\n{nota} | somente ótimos comprovados',
                 fontsize=13)
    posicoes = np.arange(len(itens))
    maior_gap = pares.groupby(['N', 'M'])['gap_integralidade_pct'].mean().max()
    teto = max(0.01, float(maior_gap) * 1.10) if np.isfinite(maior_gap) else 1.0
    for i, m in enumerate(recursos):
        ax = axs.flat[i]
        g = pares[pares['M'] == m].groupby('N')['gap_integralidade_pct']
        medias = g.mean().reindex(itens)
        contagem = g.size().reindex(itens, fill_value=0)
        ax.plot(posicoes, medias, marker='o', linewidth=2, color=f'C{i % 10}')
        ax.set_title(f'M = {m}')
        ax.set_xticks(posicoes, [f'{n}\n({contagem.loc[n]}/{n_esperado})' for n in itens])
        ax.set_ylim(0, teto)
        eixos(ax, 'Itens (N) / amostras válidas', 'Gap médio (%)')
        if not contagem.any():
            ax.text(.5, .5, 'Sem pares válidos', transform=ax.transAxes,
                    ha='center', va='center')
    for ax in list(axs.flat)[len(recursos):]:
        ax.set_visible(False)
    salvar(fig, '01_gap_integralidade')

    # 2 e 3. Linhas contínuas, sem marcadores: uma média por combinação N, M.
    # Incluem o esforço observado nas execuções interrompidas pelo limite.
    def linhas_por_m(coluna, ylabel, titulo, nome, mostrar_limite=False):
        fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
        for m in recursos:
            dados = df[df['M'] == m].dropna(subset=[coluna])
            dados = dados[np.isfinite(dados[coluna])]
            medias = dados.groupby('N')[coluna].mean().reindex(itens)
            ax.plot(itens, medias, linewidth=2, label=f'M = {m}')
        if mostrar_limite:
            ax.axhline(limite, color='gray', linestyle='--', label='Limite do solver')
        ax.set_xticks(itens)
        ax.set_ylim(bottom=0)
        ax.set_title(f'{titulo}\n{nota}', fontsize=12)
        eixos(ax, 'Número de itens (N)', ylabel)
        ax.legend(ncol=2, fontsize=9)
        salvar(fig, nome)

    linhas_por_m('tempo_milp_s', 'Tempo médio do MILP (s)',
                 'Tempo computacional por dimensão', '02_tempo_por_dimensao', True)
    linhas_por_m('nos_milp', 'Número médio de nós',
                 'Nós explorados por dimensão', '03_nos_por_dimensao')

    # 4. Barras: tempo médio do MILP por faixa de nós explorados.
    # As faixas menores são usadas se todos os valores forem inferiores a 1000.
    # O rótulo n indica o número de instâncias, inclusive quando n = 0.
    g = df.dropna(subset=['nos_milp', 'tempo_milp_s']).copy()
    g = g[np.isfinite(g['nos_milp']) & np.isfinite(g['tempo_milp_s']) &
          (g['nos_milp'] >= 0) & (g['tempo_milp_s'] >= 0)].copy()
    if not g.empty and g['nos_milp'].max() < 1000:
        limites = [-1, 0, 10, 100, np.inf]
        rotulos = ['0', '1–10', '11–100', '>100']
    else:
        limites = [-1, 100, 1000, 10000, np.inf]
        rotulos = ['0–100', '101–1.000', '1.001–10.000', '>10.000']
    g['faixa'] = pd.cut(g['nos_milp'], bins=limites, labels=rotulos)
    grupos = g.groupby('faixa', observed=False)['tempo_milp_s']
    medias = grupos.mean().reindex(rotulos)
    contagem = grupos.size().reindex(rotulos, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    x = np.arange(len(rotulos))
    ax.bar(x, medias, width=.62, color='#4477AA')
    ax.set_xticks(x, [f'{r}\n(n={contagem.loc[r]})' for r in rotulos])
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.25)
    ax.set_title(f'Tempo computacional por faixa de nós explorados\n{nota}', fontsize=12)
    ax.set(xlabel='Faixa de número de nós explorados', ylabel='Tempo médio do MILP (s)')
    if g.empty:
        ax.text(.5, .5, 'Sem dados disponíveis', transform=ax.transAxes,
                ha='center', va='center')
    salvar(fig, '04_tempo_vs_nos')

    # 5. Taxa de otimalidade comprovada: ótimo / execuções registradas.
    # Em execução parcial, a célula informa também executadas/previstas.
    # Cinza (—) significa configuração não executada ou fora da grade.
    taxas = resumo['taxa_otimalidade_pct'].unstack('N').reindex(index=recursos, columns=itens)
    executadas = resumo['n_executadas'].unstack('N').reindex(index=recursos, columns=itens)
    otimos = resumo['n_otimos'].unstack('N').reindex(index=recursos, columns=itens)
    fig, ax = plt.subplots(figsize=(9, 5), layout='constrained')
    cmap = plt.get_cmap('YlGn').copy()
    cmap.set_bad('#e4e4e4')
    mapa = ax.imshow(np.ma.masked_invalid(taxas.to_numpy(dtype=float)),
                     cmap=cmap, vmin=0, vmax=100, aspect='auto')
    for i, m in enumerate(recursos):
        for j, n in enumerate(itens):
            taxa = taxas.loc[m, n]
            if not np.isfinite(taxa):
                texto, cor = '—', '#555555'
            else:
                feitas = int(executadas.loc[m, n])
                qtd = int(otimos.loc[m, n])
                texto = f'{taxa:.0f}%\n{qtd}/{feitas}'
                if feitas < n_esperado:
                    texto += f'\n({feitas}/{n_esperado} exec.)'
                cor = 'white' if taxa >= 75 else '#222222'
            ax.text(j, i, texto, ha='center', va='center', color=cor, fontsize=9)
    ax.set_xticks(range(len(itens)), itens)
    ax.set_yticks(range(len(recursos)), recursos)
    ax.set(xlabel='Número de itens (N)', ylabel='Número de recursos (M)')
    ax.set_title(f'Taxa de otimalidade comprovada\n{nota}', fontsize=12)
    fig.colorbar(mapa, ax=ax, label='Instâncias com ótimo comprovado (%)')
    salvar(fig, '05_taxa_otimalidade')

    # 6. Complemento: distância do melhor incumbente ao limite LP.
    # Para casos interrompidos, NÃO é o gap de integralidade exato nem o mip_gap.
    # A média usa somente instâncias com LP ótimo positivo e incumbente válido.
    validos = df.dropna(subset=['valor_lp', 'valor_inteiro']).copy()
    validos = validos[np.isfinite(validos['valor_lp']) &
                      np.isfinite(validos['valor_inteiro']) & (validos['valor_lp'] > 0)].copy()
    validos['distancia_lp_pct'] = 100 * (validos['valor_lp'] - validos['valor_inteiro']) / validos['valor_lp']
    if (validos['distancia_lp_pct'] < -1e-6).any():
        raise ValueError('Incumbente superior ao ótimo da relaxação.')
    validos['distancia_lp_pct'] = validos['distancia_lp_pct'].clip(lower=0)
    fig, axs = plt.subplots(linhas, colunas, figsize=(5.2 * colunas, 3.6 * linhas),
                            sharey=True, squeeze=False, layout='constrained')
    fig.suptitle(f'Distância média entre incumbente e limite LP\n{nota}', fontsize=13)
    maior_gap = validos.groupby(['N', 'M', 'otimo'])['distancia_lp_pct'].mean().max()
    teto = max(0.01, float(maior_gap) * 1.10) if np.isfinite(maior_gap) else 1.0
    for i, m in enumerate(recursos):
        ax = axs.flat[i]
        for status, rotulo, cor in [(True, 'Ótimo comprovado', '#4477AA'),
                                     (False, 'Sem prova de ótimo', '#EE9944')]:
            g = validos[(validos['M'] == m) & (validos['otimo'] == status)].groupby('N')['distancia_lp_pct']
            medias = g.mean().reindex(itens)
            ax.plot(posicoes, medias, marker='o', linewidth=2, color=cor, label=rotulo)
        contagem = validos[validos['M'] == m].groupby('N').size().reindex(itens, fill_value=0)
        ax.set_title(f'M = {m}')
        ax.set_xticks(posicoes, [f'{n}\n({contagem.loc[n]}/{n_esperado})' for n in itens])
        ax.set_ylim(0, teto)
        eixos(ax, 'Itens (N) / amostras válidas', 'Distância média ao LP (%)')
        if i == 0:
            ax.legend(fontsize=8)
    for ax in list(axs.flat)[len(recursos):]:
        ax.set_visible(False)
    salvar(fig, '06_distancia_incumbente_lp')

    print(f'Instâncias registradas: {len(df)} | Ótimos comprovados: {df.otimo.sum()} | '
          f'Pares LP/IP utilizados no gráfico 1: {len(pares)}')
    print(f'Gráficos em {pasta}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--piloto', action='store_true', help='Uma semente por dimensão e limite de 0,1 s')
    parser.add_argument('--sementes', type=int, help=f'Sementes por dimensão (padrão: {SEMENTES_PADRAO})')
    parser.add_argument('--limite', type=float, help='Limite por chamada ao solver em segundos (padrão: 60)')
    parser.add_argument('--processos', type=int, default=PROCESSOS, help=f'Processos simultâneos (padrão: {PROCESSOS})')
    parser.add_argument('--saida', type=Path)
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument('--graficos', action='store_true')
    modos.add_argument('--retomar', action='store_true', help='Continua uma execução com a mesma configuração')
    args = parser.parse_args()
    sementes = args.sementes if args.sementes is not None else (1 if args.piloto else SEMENTES_PADRAO)
    limite = args.limite if args.limite is not None else (.1 if args.piloto else LIMITE)
    if not 1 <= sementes <= NUM_SEMENTES or not np.isfinite(limite) or limite <= 0 or args.processos < 1:
        parser.error('Sementes, limite ou número de processos inválidos.')
    total = sum(m <= n for n in ITENS for m in RECURSOS) * sementes
    if not total:
        parser.error('Nenhuma combinação de dimensões disponível.')
    processos = min(args.processos, total)
    if os.name == 'nt' and processos > 61:
        parser.error('No Windows, utilize no máximo 61 processos.')
    nome = f'paralelo_p{processos}_s{sementes}_t{limite:g}'
    if args.piloto:
        nome = 'piloto_' + nome
    saida = args.saida or BASE / 'resultados_e' / nome
    try:
        df = (pd.read_csv(saida / 'resultados.csv') if args.graficos
              else executar(sementes, limite, saida, processos, args.retomar))
        graficos(df, saida)
    except KeyboardInterrupt:
        print('Para continuar, repita o comando com --retomar. Saída:', saida)
        return 130
    return 0

if __name__ == '__main__':
    mp.freeze_support()
    raise SystemExit(main())
