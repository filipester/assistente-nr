"""API REST do assistente.

Rodar local:  uv run uvicorn assistente_nr.api:app --reload
Documentação interativa em http://localhost:8000/docs
"""

from contextlib import asynccontextmanager
from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from assistente_nr import PASTA_INDICE
from assistente_nr.index import Indice
from assistente_nr.rag import SemCredenciais, perguntar

estado: dict = {}

PAGINA = Path(__file__).parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Carrega o índice e o modelo de embeddings uma vez só, na subida.
    estado["indice"] = Indice.carregar(PASTA_INDICE)
    yield
    estado.clear()


app = FastAPI(
    title="Assistente de NRs",
    description="Perguntas sobre Normas Regulamentadoras, com resposta citando o item da norma.",
    lifespan=lifespan,
)


class TrechoOut(BaseModel):
    titulo: str
    nr: str
    pagina: int
    score: float
    texto: str


class PerguntaIn(BaseModel):
    pergunta: str = Field(
        min_length=3, max_length=1000, examples=["Qual a altura mínima para trabalho em altura?"]
    )
    nr: str | None = Field(default=None, examples=["NR-35"])


class FonteOut(BaseModel):
    titulo: str
    trecho: str


class RespostaOut(BaseModel):
    resposta: str
    fontes: list[FonteOut]


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def pagina() -> str:
    """Página de perguntas para o usuário final. Ela só chama /busca e /perguntas."""
    return PAGINA.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "trechos": len(estado["indice"].trechos)}


@app.get("/busca", response_model=list[TrechoOut])
def busca(
    q: str = Query(min_length=3, description="Texto da busca"),
    k: int = Query(5, ge=1, le=20),
    nr: str | None = Query(None, description="Filtra por NR, ex.: NR-12"),
):
    """Busca híbrida (vetorial + palavras-chave), sem IA generativa."""
    return [
        TrechoOut(
            titulo=r.trecho.titulo,
            nr=r.trecho.nr,
            pagina=r.trecho.pagina,
            score=round(r.score, 4),
            texto=r.trecho.texto,
        )
        for r in estado["indice"].buscar(q, k=k, nr=nr)
    ]


@app.post("/perguntas", response_model=RespostaOut)
def perguntas(body: PerguntaIn):
    """Responde com o Claude, usando os trechos encontrados como fonte."""
    try:
        r = perguntar(body.pergunta, estado["indice"], nr=body.nr)
    except (SemCredenciais, anthropic.AuthenticationError):
        raise HTTPException(503, "Chave da API da Anthropic ausente ou inválida.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Limite de requisições atingido. Tente de novo em instantes.")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "Não foi possível conectar à API da Anthropic.")
    if r.recusada:
        raise HTTPException(422, r.texto)
    return RespostaOut(
        resposta=r.texto, fontes=[FonteOut(titulo=f.titulo, trecho=f.trecho) for f in r.fontes]
    )
