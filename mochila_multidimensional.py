"""
Mochila Multidimensional (Problema 4) - Programação Linear Inteira

    max   sum_i p_i x_i
    s.a.  sum_i a_ki x_i <= C_k     k = 1..M
          x_i in {0, 1}             i = 1..N

Resolve com scipy.optimize.milp (como no material da aula) e também
com um Branch and Bound didático próprio, que usa linprog nas relaxações.
"""

import time
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds


# =====================================================================
# 1) DADOS DE ENTRADA  -> altere apenas esta seção
# =====================================================================
# Valor de cada item (coeficientes da função objetivo), tamanho N
valores = [8, 7, 10, 9]

# Consumo de recursos: uma LINHA por recurso k, uma COLUNA por item i
# (matriz M x N)
consumo = [
    [2, 3, 4, 5],   # recurso 1
    [3, 2, 5, 4],   # recurso 2
]

# Capacidade de cada recurso, tamanho M
capacidades = [8, 8]


# =====================================================================
# 2) VALIDAÇÃO DOS DADOS
# =====================================================================
def preparar_dados(valores, consumo, capacidades):
    p = np.asarray(valores, dtype=float)
    A = np.atleast_2d(np.asarray(consumo, dtype=float))
    C = np.asarray(capacidades, dtype=float)
    M, N = A.shape
    if p.size != N:
        raise ValueError(f"{p.size} valores, mas a matriz tem {N} colunas (itens).")
    if C.size != M:
        raise ValueError(f"{C.size} capacidades, mas a matriz tem {M} linhas (recursos).")
    return p, A, C


# =====================================================================
# 3) SOLUÇÃO COM O SOLVER (scipy.optimize.milp)
# =====================================================================
def resolver_milp(p, A, C, inteiro=True):
    """inteiro=True -> problema binário; inteiro=False -> relaxação linear."""
    N = p.size
    restricoes = LinearConstraint(A, -np.inf, C)        # A x <= C
    limites = Bounds(np.zeros(N), np.ones(N))           # 0 <= x <= 1
    integralidade = np.ones(N) if inteiro else np.zeros(N)

    inicio = time.perf_counter()
    res = milp(c=-p,                                    # milp minimiza -> usa -p
               constraints=restricoes,
               bounds=limites,
               integrality=integralidade)
    tempo = time.perf_counter() - inicio

    if not res.success:
        return {"sucesso": False, "mensagem": res.message, "tempo": tempo}

    return {
        "sucesso": True,
        "x": res.x,
        "valor": -res.fun,
        "tempo": tempo,
        "nos": getattr(res, "mip_node_count", None),
        "gap": getattr(res, "mip_gap", None),
    }


# =====================================================================
# 4) BRANCH AND BOUND DIDÁTICO (opcional, para comparar e contar nós)
# =====================================================================
def branch_and_bound(p, A, C, tol=1e-6, mostrar_arvore=False):
    """Busca em profundidade; ramifica na primeira variável fracionária,
    explorando primeiro o ramo x_i = 1."""
    N = p.size
    melhor = {"valor": -np.inf, "x": None}
    nos = 0
    inteiros = np.allclose(p, np.round(p))   # se p é inteiro, poda com floor(z)

    def resolver_no(limites, profundidade, rotulo):
        nonlocal nos
        nos += 1
        lp = linprog(-p, A_ub=A, b_ub=C, bounds=limites, method="highs")
        recuo = "  " * profundidade
        if lp.status != 0:
            if mostrar_arvore:
                print(f"{recuo}{rotulo}: inviável -> poda")
            return
        z, x = -lp.fun, lp.x
        limite_no = np.floor(z + tol) if inteiros else z
        if mostrar_arvore:
            print(f"{recuo}{rotulo}: z_LP = {z:.4f}  x = {np.round(x, 3) + 0.0}")
        if limite_no <= melhor["valor"] + tol:
            if mostrar_arvore:
                print(f"{recuo}  poda por limite")
            return
        fracionarias = [i for i in range(N) if abs(x[i] - round(x[i])) > tol]
        if not fracionarias:
            melhor["valor"], melhor["x"] = z, np.round(x)
            if mostrar_arvore:
                print(f"{recuo}  solução inteira -> novo incumbente = {z:.4f}")
            return
        j = fracionarias[0]
        for v in (1, 0):
            novos = list(limites)
            novos[j] = (v, v)
            resolver_no(novos, profundidade + 1, f"x{j + 1}={v}")

    inicio = time.perf_counter()
    resolver_no([(0, 1)] * N, 0, "raiz")
    tempo = time.perf_counter() - inicio
    return {"x": melhor["x"], "valor": melhor["valor"], "nos": nos, "tempo": tempo}


# =====================================================================
# 5) GERADOR DE INSTÂNCIAS ALEATÓRIAS (útil para os itens d e e)
# =====================================================================
def gerar_instancia(N, M, folga=0.5, semente=None):
    """folga = fração da soma dos consumos usada como capacidade
    (menor folga -> capacidades mais restritivas)."""
    rng = np.random.default_rng(semente)
    A = rng.integers(1, 21, size=(M, N))
    p = rng.integers(1, 31, size=N)
    C = np.floor(folga * A.sum(axis=1))
    return p, A, C


# =====================================================================
# 6) RELATÓRIO
# =====================================================================
def relatorio(p, A, C, mostrar_arvore=False):
    M, N = A.shape
    print(f"Instância: N = {N} itens, M = {M} recursos")

    ip = resolver_milp(p, A, C, inteiro=True)
    lp = resolver_milp(p, A, C, inteiro=False)
    if not ip["sucesso"]:
        print("O solver não encontrou solução ótima:", ip["mensagem"])
        return

    # Arredondar só para exibir, depois que o solver declarou solução inteira
    x = np.rint(ip["x"]).astype(int)
    print("\n--- Solução inteira (milp) ---")
    print("Itens selecionados:", [i + 1 for i in range(N) if x[i] == 1])
    print("x =", x)
    print(f"Valor ótimo: {ip['valor']:.4f}")
    for k in range(M):
        print(f"  Recurso {k + 1}: usado {A[k] @ x:.0f} de {C[k]:.0f}")
    print(f"Tempo: {ip['tempo']:.4f} s | nós explorados pelo solver: {ip['nos']}")

    print("\n--- Relaxação linear ---")
    print("x_LP =", np.round(lp["x"], 4))
    print(f"z_LP = {lp['valor']:.4f}")
    gap = (lp["valor"] - ip["valor"]) / ip["valor"] if ip["valor"] else float("nan")
    print(f"Gap de integralidade: {100 * gap:.2f}%")

    print("\n--- Branch and Bound próprio ---")
    bb = branch_and_bound(p, A, C, mostrar_arvore=mostrar_arvore)
    print(f"Valor: {bb['valor']:.4f} | nós: {bb['nos']} | tempo: {bb['tempo']:.4f} s")


# =====================================================================
# 7) EXECUÇÃO
# =====================================================================
if __name__ == "__main__":
    p, A, C = preparar_dados(valores, consumo, capacidades)
    relatorio(p, A, C, mostrar_arvore=True)

     # Exemplo de instância maior (descomente para testar):
     #p, A, C = gerar_instancia(N=30, M=5, folga=0.4, semente=1)

     #Cₖ = [ folga × (soma dos consumos de todos os itens no recurso k) ]
     # ou seja, folga entre 0.25 e 0.5 aumentam MUITO a região viável do problema

     # relatorio(p, A, C)
