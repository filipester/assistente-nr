"""Índice de busca: vetorial (embeddings) + palavras-chave (BM25), combinados.

Os vetores ficam numa matriz numpy. Para algumas centenas de trechos, uma
multiplicação de matriz é mais rápida que qualquer banco vetorial e não
precisa de servidor. Com dezenas de milhares de trechos, a troca natural
seria pgvector ou um serviço gerenciado.

Por que híbrido: o modelo de embeddings capta o sentido ("desligada" ~
"desenergizada"), mas dá pouco peso a termos técnicos raros como
"caldeira" ou "bimanual". O BM25 faz o contrário. Juntar os dois rankings
(Reciprocal Rank Fusion) pega o melhor de cada um.
"""

import math
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from assistente_nr.ingest import Trecho, carregar, salvar

MODELO = os.environ.get("MODELO_EMBEDDING", "sentence-transformers/paraphrase-multilingual-mpnet-base-v2")
CACHE_MODELO = Path.home() / ".cache" / "fastembed"

# Número de item citado na pergunta: "item 12.6.1.1", "o 35.2.1"
REF_ITEM_RE = re.compile(r"\b(\d{1,2}(?:\.\d{1,3})+)\b")
# NR citada na pergunta: "NR-10", "NR 10", "nr10"
REF_NR_RE = re.compile(r"\bNR[\s-]?(\d{1,2})\b", re.IGNORECASE)

STOPWORDS = set(
    "a o e de da do das dos em no na nos nas um uma uns umas para por com "
    "sem que qual quais como quando onde se ser ter deve devem pode podem "
    "ao aos as os ou mais menos esta este essa esse isso nao sim sua seu "
    "suas seus pelo pela pelos pelas precisa preciso".split()
)

RRF_K = 60  # constante padrão do Reciprocal Rank Fusion


@dataclass
class Resultado:
    trecho: Trecho
    score: float


def tokenizar(texto: str) -> list[str]:
    """Minúsculas, sem acento, sem stopwords e com radical simples.

    O radical é só o prefixo de 5 letras: junta "caldeira"/"caldeiras" e
    "operar"/"operador" sem precisar de biblioteca de stemming.
    """
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return [p[:5] for p in re.findall(r"[a-z0-9]+", texto) if p not in STOPWORDS and len(p) > 1]


class BM25:
    def __init__(self, documentos: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(d) for d in documentos]
        self.tamanhos = np.array([len(d) for d in documentos])
        self.media = self.tamanhos.mean()
        n = len(documentos)
        df = Counter(t for d in documentos for t in set(d))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, consulta: list[str]) -> np.ndarray:
        s = np.zeros(len(self.docs))
        norma = self.k1 * (1 - self.b + self.b * self.tamanhos / self.media)
        for termo in set(consulta):
            if termo not in self.idf:
                continue
            tf = np.array([d[termo] for d in self.docs])
            s += self.idf[termo] * tf * (self.k1 + 1) / (tf + norma)
        return s


JANELA = 400  # caracteres por vetor; o modelo só lê ~128 tokens


def janelas(trecho: Trecho) -> list[str]:
    """Textos curtos que viram vetores: cada item, e itens longos em pedaços.

    O modelo de embeddings corta o texto em 128 tokens (~450 caracteres).
    Um vetor por trecho inteiro (~1500 caracteres) ignoraria quase tudo,
    então cada trecho vira vários vetores e vale a nota do melhor deles.
    """
    prefixo = f"{trecho.nr} - {trecho.titulo_nr}\n"
    saida = []
    for bloco in trecho.blocos:
        atual = ""
        for linha in bloco.splitlines():
            if atual and len(atual) + len(linha) > JANELA:
                saida.append(prefixo + atual)
                atual = linha
            else:
                atual = f"{atual} {linha}" if atual else linha
        if atual:
            saida.append(prefixo + atual)
    return saida


class Indice:
    def __init__(self, trechos: list[Trecho], vetores: np.ndarray, dono: np.ndarray, modelo: TextEmbedding):
        self.trechos = trechos
        self.vetores = vetores  # um vetor por janela
        self.dono = dono  # dono[j] = posição do trecho da janela j
        self.modelo = modelo
        self.bm25 = BM25([tokenizar(t.texto_para_embedding()) for t in trechos])

    @classmethod
    def construir(cls, trechos: list[Trecho]) -> "Indice":
        modelo = _carregar_modelo()
        textos, dono = [], []
        for pos, t in enumerate(trechos):
            for j in janelas(t):
                textos.append(j)
                dono.append(pos)
        vetores = _normalizar(np.array(list(modelo.embed(textos))))
        return cls(trechos, vetores, np.array(dono), modelo)

    def salvar(self, pasta: Path) -> None:
        pasta.mkdir(parents=True, exist_ok=True)
        salvar(self.trechos, pasta / "trechos.jsonl")
        np.savez(pasta / "vetores.npz", vetores=self.vetores, dono=self.dono)

    @classmethod
    def carregar(cls, pasta: Path) -> "Indice":
        trechos = carregar(pasta / "trechos.jsonl")
        dados = np.load(pasta / "vetores.npz")
        return cls(trechos, dados["vetores"], dados["dono"], _carregar_modelo())

    def buscar(
        self, pergunta: str, k: int = 6, nr: str | None = None, modo: str = "hibrido"
    ) -> list[Resultado]:
        """Devolve os k trechos mais relevantes para a pergunta.

        - nr: filtra por norma. Se não vier e a pergunta citar uma
          ("...na NR-10?"), a citação vira o filtro.
        - Se a pergunta cita um item ("o que diz o 12.6.1.1?"), esse trecho
          entra primeiro: nenhuma das duas buscas entende número de item.
        """
        if nr is None and (m := REF_NR_RE.search(pergunta)):
            nr = f"NR-{int(m.group(1)):02d}"
        permitido = np.array([nr is None or t.nr == nr.upper() for t in self.trechos])

        vetorial = self._scores_vetoriais(pergunta)
        palavras = self.bm25.scores(tokenizar(pergunta))
        if modo == "vetorial":
            scores = vetorial
        elif modo == "palavras":
            scores = palavras
        else:
            scores = _rrf(vetorial, palavras)
        scores = np.where(permitido, scores, -np.inf)

        citados = [
            i
            for item in REF_ITEM_RE.findall(pergunta)
            for i, t in enumerate(self.trechos)
            if item in t.itens and permitido[i]
        ]
        ordem = [int(i) for i in np.argsort(-scores) if np.isfinite(scores[i])]
        escolhidos = list(dict.fromkeys(citados + ordem))[:k]
        return [Resultado(self.trechos[i], float(scores[i])) for i in escolhidos]

    def _scores_vetoriais(self, pergunta: str) -> np.ndarray:
        q = _normalizar(np.array(list(self.modelo.embed([pergunta]))))[0]
        por_janela = self.vetores @ q
        # Nota do trecho = melhor nota entre as janelas dele.
        por_trecho = np.full(len(self.trechos), -1.0)
        np.maximum.at(por_trecho, self.dono, por_janela)
        return por_trecho


def _rrf(*scores: np.ndarray) -> np.ndarray:
    """Reciprocal Rank Fusion: soma 1/(60 + posição) de cada ranking.

    Usa só a posição, não o valor: assim não importa que cosseno e BM25
    estejam em escalas diferentes.
    """
    total = np.zeros(len(scores[0]))
    for s in scores:
        posicao = np.empty(len(s))
        posicao[np.argsort(-s)] = np.arange(1, len(s) + 1)
        total += 1 / (RRF_K + posicao)
    return total


def _carregar_modelo() -> TextEmbedding:
    return TextEmbedding(MODELO, cache_dir=str(CACHE_MODELO))


def _normalizar(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)
