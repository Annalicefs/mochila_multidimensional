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
from letra_d import ITENS, RECURSOS, FOLGA, NUM_SEMENTES, PASTA

BASE = Path(__file__).resolve().parent
LIMITE = 60.0  # segundos por chamada ao solver
PROCESSOS = 4
SEMENTES_PADRAO = min(5, NUM_SEMENTES)

# 1) LEITURA DAS INSTÂNCIAS DA LETRA D
def carregar(N, M, semente):
    arquivo = PASTA / f'N{N}_M{M}' / f'folga_{FOLGA}_seed_{semente:02d}.json'
    if not arquivo.exists():
        raise FileNotFoundError(f'{arquivo}\nExecute letra_d.py antes.')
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

# 3) EXPERIMENTO PARALELO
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

# 4) QUATRO GRÁFICOS DE DISPERSÃO
def graficos(df, saida):
    pasta = saida / 'graficos'
    pasta.mkdir(parents=True, exist_ok=True)

    # Permite também ler CSV com resultados de uma execução interrompida.
    df = df.copy()
    if df.empty:
        raise ValueError('Não há resultados para gerar gráficos.')
    df['otimo'] = df['otimo'].astype(str).str.lower().eq('true')
    limite = float(df['limite_s'].iloc[0])
    if df['limite_s'].nunique() != 1:
        raise ValueError('Não misture resultados com limites diferentes.')
    metadados = json.loads((saida / 'metadados.json').read_text(encoding='utf-8'))
    nota = ('Parcial · ' if len(df) < metadados['total'] else '')
    nota += (f'{len(df)} instâncias · limite {limite:g} s · '
             f'{metadados["processos"]} processos / 1 thread')
    plt.rcParams.update({'font.size': 11, 'axes.titleweight': 'semibold',
                         'figure.facecolor': 'white', 'axes.facecolor': 'white'})

    def dispersao(x, y, xlabel, ylabel, titulo, nome, xscale=None, yscale=None,
                  diagonal=False):
        g = df.dropna(subset=[x, y]).copy()
        g = g[np.isfinite(g[x]) & np.isfinite(g[y])]
        if xscale == 'log': g = g[g[x] > 0]
        if yscale == 'log': g = g[g[y] > 0]
        fig, ax = plt.subplots(figsize=(7.6, 6.4 if diagonal else 4.8), layout='constrained')
        for otimo, cor, marcador, rotulo in [
            (True, '#0072B2', 'o', 'Ótimo (tolerâncias do solver)'),
            (False, '#D55E00', 'x', 'Sem otimalidade comprovada'),
        ]:
            h = g[g.otimo == otimo]
            if not h.empty:
                ax.scatter(h[x], h[y], color=cor, marker=marcador, alpha=.65,
                           s=26, label=f'{rotulo} (n={len(h)})')
        if diagonal and not g.empty:
            vmax = max(g[x].max(), g[y].max()) * 1.04
            if vmax > 0:
                ax.plot([0, vmax], [0, vmax], '--', lw=1.1, color='#666', label='LP = inteiro')
                ax.set(xlim=(0, vmax), ylim=(0, vmax), aspect='equal')
        if xscale == 'symlog': ax.set_xscale('symlog', linthresh=1)
        elif xscale: ax.set_xscale(xscale)
        if yscale == 'symlog': ax.set_yscale('symlog', linthresh=1)
        elif yscale: ax.set_yscale(yscale)
        if y == 'tempo_milp_s':
            ax.axhline(limite, ls=':', lw=1.2, color='#666', label='Limite do solver')
        if g.empty:
            ax.text(.5, .5, 'Sem dados disponíveis', ha='center', transform=ax.transAxes)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.20)
        ax.spines[['top', 'right']].set_visible(False)
        if ax.get_legend_handles_labels()[0]: ax.legend(frameon=False, fontsize=9)
        ax.set_title(f'{titulo}\n{nota} · {len(g)} pontos', fontsize=12)
        fig.savefig(pasta / f'{nome}.png', dpi=300, bbox_inches='tight')
        fig.savefig(pasta / f'{nome}.svg', bbox_inches='tight')
        plt.close(fig)

    dispersao('valor_lp', 'valor_inteiro', 'Valor ótimo da relaxação linear',
              'Valor da solução inteira', 'Relaxação linear × solução inteira',
              '01_relaxacao_vs_inteiro', diagonal=True)
    dispersao('nos_milp', 'tempo_milp_s', 'Nós explorados pelo MILP (escala symlog)',
              'Tempo MILP (s, escala log)', 'Tempo computacional × nós explorados',
              '02_tempo_vs_nos', xscale='symlog', yscale='log')
    dispersao('gap_lp_pct', 'tempo_milp_s', 'Distância à relaxação LP (%)',
              'Tempo MILP (s, escala log)', 'Tempo computacional × distância à relaxação',
              '03_tempo_vs_gap', yscale='log')
    dispersao('gap_lp_pct', 'nos_milp', 'Distância à relaxação LP (%)',
              'Nós explorados pelo MILP (escala symlog)', 'Nós explorados × distância à relaxação',
              '04_nos_vs_gap', yscale='symlog')
    print(f'\nInstâncias registradas: {len(df)} | Ótimos comprovados: {df.otimo.sum()} | '
          f'Sem incumbente: {df.valor_inteiro.isna().sum()}')
    print(f'CSV e gráficos em {saida}')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--piloto', action='store_true', help='Uma semente por dimensão e limite de 0,1 s')
    parser.add_argument('--sementes', type=int, help='Sementes por dimensão (padrão: 5)')
    parser.add_argument('--limite', type=float, help='Limite por chamada ao solver em segundos (padrão: 60)')
    parser.add_argument('--processos', type=int, default=PROCESSOS, help='Processos simultâneos (padrão: 4)')
    parser.add_argument('--saida', type=Path)
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument('--somente-graficos', action='store_true')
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
        df = (pd.read_csv(saida / 'resultados.csv') if args.somente_graficos
              else executar(sementes, limite, saida, processos, args.retomar))
        graficos(df, saida)
    except KeyboardInterrupt:
        print('Para continuar, repita o comando com --retomar. Saída:', saida)
        return 130
    return 0

if __name__ == '__main__':
    mp.freeze_support()
    raise SystemExit(main())
