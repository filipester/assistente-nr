"""Assistente de NRs: perguntas sobre Normas Regulamentadoras com RAG."""

import argparse
from pathlib import Path

PASTA_PDFS = Path("data/raw")
PASTA_INDICE = Path("data/index")


def main() -> None:
    parser = argparse.ArgumentParser(prog="assistente-nr")
    sub = parser.add_subparsers(dest="comando", required=True)

    sub.add_parser("indexar", help="lê os PDFs e monta o índice vetorial")

    buscar = sub.add_parser("buscar", help="mostra os trechos mais parecidos (sem IA)")
    buscar.add_argument("pergunta")
    buscar.add_argument("-k", type=int, default=5)
    buscar.add_argument("--nr", help="filtra por NR, ex.: NR-12")

    perguntar = sub.add_parser("perguntar", help="responde com o Claude, citando as NRs")
    perguntar.add_argument("pergunta")
    perguntar.add_argument("--nr", help="filtra por NR, ex.: NR-12")

    args = parser.parse_args()

    # Imports aqui para o --help não esperar o carregamento do modelo.
    from assistente_nr.index import Indice
    from assistente_nr.ingest import processar_pasta

    if args.comando == "indexar":
        trechos = processar_pasta(PASTA_PDFS)
        Indice.construir(trechos).salvar(PASTA_INDICE)
        print(f"Índice salvo em {PASTA_INDICE} ({len(trechos)} trechos)")
        return

    indice = Indice.carregar(PASTA_INDICE)

    if args.comando == "buscar":
        for r in indice.buscar(args.pergunta, k=args.k, nr=args.nr):
            print(f"\n[{r.score:.3f}] {r.trecho.titulo}")
            print(r.trecho.texto[:300].replace("\n", " ") + "...")

    elif args.comando == "perguntar":
        from assistente_nr.rag import perguntar as responder

        resposta = responder(args.pergunta, indice, nr=args.nr)
        print(resposta.texto)
        if resposta.fontes:
            print("\nFontes:")
            for i, f in enumerate(resposta.fontes, start=1):
                print(f"[{i}] {f.titulo}")
