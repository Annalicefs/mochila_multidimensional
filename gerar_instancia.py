# Geração de instâncias da mochila multidimensional.

import json
from pathlib import Path
import numpy as np

# 1- CONFIGURAÇÃO DOS TESTES
ITENS = [50, 100, 200, 300, 500]
RECURSOS = [1, 2, 5, 10, 20, 30]
FOLGA = 0.5
NUM_SEMENTES = 10

PASTA = Path(__file__).resolve().parent / "instancias"

# 2- GERADOR DE INSTÂNCIAS CORRELACIONADAS
def gerar_instancia(N, M, folga=0.5, semente=0):
    if N <= 0 or M <= 0 or not 0 < folga < 1 or semente < 0:
        raise ValueError("N e M positivos, 0 < folga < 1 e semente >= 0.")

    # Geração aleatória reproduzível
    rng = np.random.default_rng(
        np.random.SeedSequence([N, M, semente])
    )

    # Consumo dos recursos: inteiros entre 0 e 1000
    A = rng.integers(0, 1001, size=(M, N))

    # Valores correlacionados aos consumos
    p = A.mean(axis=0) + 500 * rng.random(N)

    # Capacidade de cada recurso
    C = folga * A.sum(axis=1)

    # Validação das capacidades
    if not np.all(C >= 0):
        raise ValueError(f"Capacidade negativa: N={N}, M={M}, semente={semente}.")

    # Verifica se cada item cabe individualmente
    if not np.all(A <= C[:, None]):
        raise ValueError(
            f"Há item que não cabe individualmente: N={N}, M={M}, "
            f"folga={folga}, semente={semente}."
        )

    return p, A, C

# 3- GERAÇÃO E ARMAZENAMENTO DAS INSTÂNCIAS
def gerar_inst(pasta=PASTA):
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

            print(f"N={N:3d}, M={M:2d}: ", f"{NUM_SEMENTES} instâncias geradas")
    print(f"\nTotal: {total} instâncias em {pasta}")

    return total

if __name__ == "__main__":
    gerar_inst()
