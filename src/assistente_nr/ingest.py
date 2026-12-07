"""Leitura dos PDFs das NRs e divisão do texto em trechos por item da norma.

Cada NR é organizada em itens numerados ("12.3.4 Os condutores...").
Cortar o texto nesses pontos faz cada trecho ter um significado completo
e permite citar o item exato na resposta.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pdfplumber

# Início de item: número com pelo menos um ponto ("12.3", "12.3.4", "18.1")
# seguido de texto que começa com maiúscula. A maiúscula evita confundir
# referências quebradas no meio da frase ("...subitem\n12.4.3 desta NR").
ITEM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,3})+)\.?\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ])")
# Cabeçalho de anexo no corpo do texto: "ANEXO VIII - PRENSAS E SIMILARES".
# Só maiúsculas, para não pegar o sumário ("Anexo VIII - Prensas...").
ANEXO_RE = re.compile(r"^ANEXO\s+([IVXL]+)\b")

TAMANHO_MAX = 1500  # caracteres por trecho


@dataclass
class Item:
    nr: str
    item: str
    anexo: str | None
    pagina: int
    texto: str


@dataclass
class Trecho:
    id: str
    nr: str
    titulo_nr: str
    anexo: str | None
    pagina: int
    itens: list[str]
    blocos: list[str] = field(default_factory=list)

    @property
    def texto(self) -> str:
        return "\n".join(self.blocos)

    @property
    def titulo(self) -> str:
        numerados = [i for i in self.itens if not i.startswith("Anexo")]
        if not numerados:
            ref = ""
        elif len(numerados) == 1:
            ref = f", item {numerados[0]}"
        else:
            ref = f", itens {numerados[0]} a {numerados[-1]}"
        anexo = f", Anexo {self.anexo}" if self.anexo else ""
        return f"{self.nr}{anexo}{ref} (p. {self.pagina})"

    def texto_para_embedding(self) -> str:
        # O título da norma entra no vetor para a busca saber o assunto
        # mesmo quando o trecho não repete o tema ("máquinas", "altura"...).
        return f"{self.nr} - {self.titulo_nr}\n{self.texto}"


def nome_da_nr(caminho: Path) -> str:
    """'NR-12.pdf' -> 'NR-12'."""
    return caminho.stem.upper()


def extrair_itens(caminho: Path) -> tuple[str, list[Item]]:
    """Lê o PDF e devolve o título da NR e a lista de itens na ordem."""
    nr = nome_da_nr(caminho)
    itens: list[Item] = []
    anexo: str | None = None
    atual: Item | None = None
    titulo_nr = ""

    with pdfplumber.open(caminho) as pdf:
        for num_pagina, pagina in enumerate(pdf.pages, start=1):
            texto = pagina.extract_text() or ""
            for linha in texto.splitlines():
                linha = linha.strip()
                if not linha:
                    continue
                if not titulo_nr and num_pagina == 1:
                    titulo_nr = _limpar_titulo(linha, nr)

                if m := ANEXO_RE.match(linha):
                    # O cabeçalho do anexo vira um item próprio: guarda o
                    # título e o texto sem numeração que vem antes do
                    # primeiro item (glossários, por exemplo).
                    anexo = m.group(1)
                    atual = Item(nr, f"Anexo {anexo}", anexo, num_pagina, linha)
                    itens.append(atual)
                    continue

                if m := ITEM_RE.match(linha):
                    atual = Item(nr, m.group(1), anexo, num_pagina, linha)
                    itens.append(atual)
                elif atual is not None:
                    atual.texto += "\n" + linha
                # Texto antes do primeiro item (histórico de portarias)
                # não é norma: é descartado.

    return titulo_nr, _remover_sumario(itens)


def _remover_sumario(itens: list[Item]) -> list[Item]:
    """Remove as entradas do sumário.

    O sumário repete os números dos itens ("1.1 Objetivo"). No texto da
    norma cada número aparece uma vez só por anexo, então quando um número
    se repete, a primeira ocorrência é a do sumário.
    """
    ultima = {(i.anexo, i.item): pos for pos, i in enumerate(itens)}
    return [i for pos, i in enumerate(itens) if ultima[(i.anexo, i.item)] == pos]


def _limpar_titulo(linha: str, nr: str) -> str:
    """'NR 12 - SEGURANÇA NO TRABALHO...' -> 'Segurança no trabalho...'."""
    titulo = re.sub(r"^NR[\s-]*\d+\s*[-–]\s*", "", linha)
    return titulo.capitalize() if titulo != linha else nr


def agrupar_em_trechos(nr: str, titulo_nr: str, itens: list[Item]) -> list[Trecho]:
    """Junta itens vizinhos até TAMANHO_MAX; quebra itens muito longos.

    Cada item vira um bloco separado dentro do trecho, para o Claude poder
    citar o item exato e não o trecho inteiro.
    """
    trechos: list[Trecho] = []
    atual: Trecho | None = None

    for item in itens:
        for parte in _dividir_texto(item.texto):
            mudou_anexo = atual is not None and atual.anexo != item.anexo
            estourou = atual is not None and len(atual.texto) + len(parte) > TAMANHO_MAX
            if atual is None or mudou_anexo or estourou:
                atual = Trecho(
                    id=f"{nr}-{len(trechos):04d}",
                    nr=nr,
                    titulo_nr=titulo_nr,
                    anexo=item.anexo,
                    pagina=item.pagina,
                    itens=[],
                )
                trechos.append(atual)
            if not atual.itens or atual.itens[-1] != item.item:
                atual.itens.append(item.item)
            atual.blocos.append(parte)

    return trechos


def _dividir_texto(texto: str) -> list[str]:
    """Divide um item longo em partes de até TAMANHO_MAX, nas quebras de linha."""
    if len(texto) <= TAMANHO_MAX:
        return [texto]
    partes, atual = [], ""
    for linha in texto.splitlines():
        if atual and len(atual) + len(linha) + 1 > TAMANHO_MAX:
            partes.append(atual)
            atual = linha
        else:
            atual = f"{atual}\n{linha}" if atual else linha
    if atual:
        partes.append(atual)
    return partes


def processar_pasta(pasta: Path) -> list[Trecho]:
    trechos: list[Trecho] = []
    for pdf in sorted(pasta.glob("*.pdf")):
        titulo_nr, itens = extrair_itens(pdf)
        novos = agrupar_em_trechos(nome_da_nr(pdf), titulo_nr, itens)
        print(f"{pdf.name}: {len(itens)} itens -> {len(novos)} trechos")
        trechos.extend(novos)
    return trechos


def salvar(trechos: list[Trecho], destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", encoding="utf-8") as f:
        for t in trechos:
            f.write(json.dumps(asdict(t), ensure_ascii=False) + "\n")


def carregar(origem: Path) -> list[Trecho]:
    with origem.open(encoding="utf-8") as f:
        return [Trecho(**json.loads(linha)) for linha in f]
