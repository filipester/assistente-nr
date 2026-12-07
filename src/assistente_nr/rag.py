"""Geração da resposta: os trechos encontrados vão para o Claude como
blocos `search_result`, e a API devolve a resposta já com citações
apontando para o trecho exato usado em cada frase.
"""

from dataclasses import dataclass, field

import anthropic

from assistente_nr.index import Indice, Resultado

MODELO = "claude-opus-5-5"

SYSTEM = """Você é um assistente que responde dúvidas sobre as Normas \
Regulamentadoras (NRs) brasileiras de segurança e saúde no trabalho.

Responda apenas com base nos trechos das NRs fornecidos na mensagem. \
Se os trechos não trazem a resposta, diga isso claramente em vez de \
completar com conhecimento próprio, e sugira qual NR consultar.

Escreva em português, de forma direta, para alguém do chão de fábrica: \
primeiro a resposta, depois os detalhes. Sempre mencione o número da NR \
e do item que fundamenta cada afirmação."""


class SemCredenciais(RuntimeError):
    """Nenhuma chave da API da Anthropic configurada."""


@dataclass
class Fonte:
    titulo: str
    trecho: str


@dataclass
class Resposta:
    texto: str
    fontes: list[Fonte] = field(default_factory=list)
    recusada: bool = False


def _como_search_result(r: Resultado) -> dict:
    t = r.trecho
    return {
        "type": "search_result",
        "source": f"{t.nr}#{t.id}",
        "title": t.titulo,
        # Um bloco por item: o Claude cita blocos inteiros, então blocos
        # menores dão citações mais precisas.
        "content": [{"type": "text", "text": b} for b in t.blocos],
        "citations": {"enabled": True},
    }


def perguntar(
    pergunta: str,
    indice: Indice,
    cliente: anthropic.Anthropic | None = None,
    k: int = 6,
    nr: str | None = None,
) -> Resposta:
    cliente = cliente or anthropic.Anthropic()
    resultados = indice.buscar(pergunta, k=k, nr=nr)

    try:
        resposta = _chamar_claude(cliente, pergunta, resultados)
    except TypeError as e:
        # O SDK acusa a falta de credencial com TypeError, antes de enviar.
        if "authentication" in str(e):
            raise SemCredenciais("Defina ANTHROPIC_API_KEY para usar o Claude.") from e
        raise

    if resposta.stop_reason == "refusal":
        return Resposta("Não foi possível responder essa pergunta.", recusada=True)

    return _montar_resposta(resposta.content)


def _chamar_claude(cliente: anthropic.Anthropic, pergunta: str, resultados: list[Resultado]):
    return cliente.beta.messages.create(
        model=MODELO,
        max_tokens=4096,
        system=SYSTEM,
        output_config={"effort": "medium"},
        # Se o filtro de segurança recusar a pergunta, a API tenta de novo
        # com outro modelo na mesma chamada.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[
            {
                "role": "user",
                "content": [
                    *[_como_search_result(r) for r in resultados],
                    {"type": "text", "text": pergunta},
                ],
            }
        ],
    )


def _montar_resposta(blocos) -> Resposta:
    """Junta o texto e numera as citações: '... [1]' + lista de fontes."""
    partes: list[str] = []
    fontes: list[Fonte] = []
    indice_fonte: dict[tuple[str, str], int] = {}

    for bloco in blocos:
        if bloco.type != "text":
            continue
        partes.append(bloco.text)
        marcas = []
        for c in bloco.citations or []:
            if c.type != "search_result_location":
                continue
            chave = (c.title, c.cited_text)
            if chave not in indice_fonte:
                fontes.append(Fonte(c.title, c.cited_text))
                indice_fonte[chave] = len(fontes)
            marca = f"[{indice_fonte[chave]}]"
            if marca not in marcas:
                marcas.append(marca)
        if marcas:
            partes.append("".join(marcas))

    return Resposta("".join(partes).strip(), fontes)
