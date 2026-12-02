# geração de instâncias da mochila multidimensional.

import argparse
import json
from pathlib import Path
import numpy as np

# 1) CONFIGURAÇÃO DOS TESTES
ITENS = [50, 100, 200, 300, 500]
RECURSOS = [1, 2, 5, 10, 20, 30]
FOLGA = 0.5
NUM_SEMENTES = 20
PASTA = Path(__file__).resolve().parent / "instancias" 

# 2) GERADOR DE INSTÂNCIAS CORRELACIONADAS
def gerar_instancia(N, M, folga=0.5, semente=0):
    """Retorna p (N,), A (M, N) e C (M,), como no código original."""
    if N <= 0 or M <= 0 or not 0 < folga < 1 or semente < 0:
        raise ValueError("N e M positivos, 0 < folga < 1 e semente >= 0.")

    # Fluxos distintos por dimensão e semente, reproduzíveis.
    rng = np.random.default_rng(np.random.SeedSequence([N, M, semente]))

    # Consumos inteiros de 0 a 1000
    A = rng.integers(0, 1001, size=(M, N))

    # Valores correlacionados: média dos consumos + ruído uniforme.
    p = A.mean(axis=0) + 500 * rng.random(N)

    # Capacidade = fração da soma dos consumos de cada recurso.
    C = folga * A.sum(axis=1)

    # Validação: a solução nula deve ser viável.
    if not np.all(C >= 0):
        raise ValueError(f"Capacidade negativa: N={N}, M={M}, semente={semente}.")

    # Validação adicional: todo item deve caber individualmente.
    if not np.all(A <= C[:, None]):
        raise ValueError(
            f"Há item que não cabe individualmente: N={N}, M={M}, "
            f"folga={folga}, semente={semente}."
        )

    return p, A, C

# 3) GERAÇÃO E ARMAZENAMENTO DA GRADE
def gerar_lote(pasta=PASTA):
    total = 0
    for N in ITENS:
        for M in RECURSOS:
            if M > N:
                continue

            destino = Path(pasta) / f"N{N}_M{M}"
            destino.mkdir(parents=True, exist_ok=True)

            for semente in range(NUM_SEMENTES):
                p, A, C = gerar_instancia(N, M, FOLGA, semente)
                dados = {
                    "N": N,
                    "M": M,
                    "folga": FOLGA,
                    "semente": semente,
                    "valores": p.tolist(),
                    "consumo": A.tolist(),
                    "capacidades": C.tolist(),
                }
                arquivo = destino / f"folga_{FOLGA}_seed_{semente:02d}.json"
                with arquivo.open("w", encoding="utf-8") as f:
                    json.dump(dados, f)
                total += 1

            print(f"N={N:3d}, M={M:2d}: {NUM_SEMENTES} instâncias geradas")

    print(f"\nTotal: {total} instâncias em {pasta}")
    return total


# 4) TESTE OPCIONAL DE UMA INSTÂNCIA COM O SOLVER ORIGINAL
def testar_instancia(N, M):
    from mochila_multidimensional import preparar_dados, resolver_milp

    p, A, C = gerar_instancia(N, M, FOLGA, semente=0)
    p, A, C = preparar_dados(p, A, C)
    resultado = resolver_milp(p, A, C, inteiro=True)

    print(f"Teste do solver: N={N}, M={M}, semente=0")
    if resultado["sucesso"]:
        x = np.rint(resultado["x"]).astype(int)
        viavel = np.all(A @ x <= C + 1e-6)
        print(f"Valor inteiro: {resultado['valor']:.4f}")
        print(f"Solução viável: {viavel}")
        print(f"Tempo: {resultado['tempo']:.4f} s")
    else:
        print(resultado["mensagem"])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testar", nargs=2, type=int, metavar=("N", "M"),
                        help="Resolve apenas uma instância com o solver original.")
    args = parser.parse_args()

    if args.testar is None:
        gerar_lote()
    else:
        testar_instancia(*args.testar)
