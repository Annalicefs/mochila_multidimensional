"""
Mochila Multidimensional (Problema 4) - Programação Linear Inteira

    max   sum_i p_i x_i
    s.a.  sum_i a_ki x_i <= C_k     k = 1..M
          x_i in {0, 1}             i = 1..N

Resolve com scipy.optimize.milp (como no material da aula) e também
com um Branch and Bound didático próprio, que usa linprog nas relaxações.
"""

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds


# 1 - PREPARAÇÃO E VALIDAÇÃO DOS DADOS
def preparar_dados(valores, consumo, capacidades):
    p = np.asarray(valores, dtype=float)
    A = np.atleast_2d(np.asarray(consumo, dtype=float))
    C = np.asarray(capacidades, dtype=float)

    # Verifica se os vetores e a matriz possuem dimensões válidas
    if p.ndim != 1 or C.ndim != 1 or A.ndim != 2 or not p.size or not C.size:
        raise ValueError('Use vetores p e C não vazios e uma matriz A.')

    # A deve possuir M linhas (recursos) e N colunas (itens)
    if A.shape != (C.size, p.size):
        raise ValueError('Dimensões incompatíveis entre p, A e C.')

    # Verifica a validade dos valores de entrada
    if not all(np.all(np.isfinite(v)) for v in (p, A, C)) or np.any(A < 0) or np.any(C < 0):
        raise ValueError('Dados devem ser finitos; consumos e capacidades não negativos.')

    return p, A, C


# 2- RESOLUÇÃO DO PROBLEMA INTEIRO
def resolver_milp(p, A, C, limite=60.0, exibir=False):
    N = p.size  # Número de itens

    # Restrições de capacidade: A @ x <= C
    restricoes = LinearConstraint(A, -np.inf, C)

    # Limites das variáveis: 0 <= x_i <= 1
    limites = Bounds(np.zeros(N), np.ones(N))
    integralidade = np.ones(N)

    # Resolução do problema de programação inteira
    resultado = milp(
        c=-p,                       # Negativo pois o milp minimiza
        constraints=restricoes,     # Restrições de capacidade
        bounds=limites,             # Limites das variáveis
        integrality=integralidade,  # Integralidade das variáveis
        options={
            'time_limit': limite, 
            'mip_rel_gap': 0.0,     
            'threads': 1          
        }
    )

    # Exibição dos resultados, quando solicitada
    if resultado.success:
        # Arredondamento para eliminar imprecisões numéricas
        x = np.rint(resultado.x).astype(int)

        print('Itens selecionados:', (np.flatnonzero(x) + 1).tolist())
        print('x =', x)
        print('Valor ótimo:', p @ x)
        print('Recursos utilizados:', A @ x, 'de', C)

    else:
        print('Ótimo não comprovado:', resultado.message)

        # Mesmo sem comprovar o ótimo, o solver pode encontrar
        # uma solução inteira viável (incumbente)
        if resultado.x is not None:
            x = np.rint(resultado.x).astype(int)

            # Verifica a integralidade e a viabilidade da solução
            if (np.all(np.abs(resultado.x - x) <= 1e-5)
                    and np.all((x == 0) | (x == 1))
                    and np.all(A @ x <= C + 1e-5)):

                print('Melhor solução inteira encontrada:', x)
                print('Valor:', p @ x)

    return resultado

# 3- EXEMPLO DO ENUNCIADO
if __name__ == '__main__':
    valores = [8, 7, 10, 9]

    consumo = [
        [2, 3, 4, 5], #recurso 1 
        [3, 2, 5, 4]  #recurso 2
    ]

    capacidades = [8, 8]
    p, A, C = preparar_dados(valores, consumo, capacidades)

    resolver_milp(p, A, C)
