"""Mede a qualidade da busca: em quantas perguntas o item certo aparece
entre os k primeiros resultados (hit@k) e em que posição (MRR).

Uso: uv run python avaliacao/avaliar.py [-k 5] [--modo vetorial|palavras|hibrido]
"""

import argparse
import json
from pathlib import Path

from assistente_nr import PASTA_INDICE
from assistente_nr.index import Indice

PERGUNTAS = Path(__file__).parent / "perguntas.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--modo", default="hibrido", choices=["vetorial", "palavras", "hibrido"])
    args = parser.parse_args()

    indice = Indice.carregar(PASTA_INDICE)
    casos = json.loads(PERGUNTAS.read_text(encoding="utf-8"))

    acertos, soma_rr = 0, 0.0
    for caso in casos:
        resultados = indice.buscar(caso["pergunta"], k=args.k, modo=args.modo)
        posicao = next(
            (
                i
                for i, r in enumerate(resultados, start=1)
                if r.trecho.nr == caso["nr"] and caso["item"] in r.trecho.itens
            ),
            None,
        )
        if posicao:
            acertos += 1
            soma_rr += 1 / posicao
        marca = f"#{posicao}" if posicao else "--"
        print(f"{marca:>3}  {caso['nr']} {caso['item']:<10} {caso['pergunta']}")

    n = len(casos)
    print(f"\nmodo={args.modo}  hit@{args.k} = {acertos}/{n} ({acertos / n:.0%})  MRR = {soma_rr / n:.2f}")


if __name__ == "__main__":
    main()
