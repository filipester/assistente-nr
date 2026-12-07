# Assistente de NRs

Faça perguntas sobre as Normas Regulamentadoras de segurança do trabalho em português comum e receba a resposta com o **item exato da norma** que a fundamenta.

```
$ assistente-nr buscar "Quem pode operar uma caldeira?" -k 3

[0.032] NR-13, Anexo I, itens 1.4 a 1.8 (p. 24)
1.4 Os responsáveis pelo treinamento de segurança na operação de caldeiras...

[0.032] NR-13, itens 13.4.2.5 a 13.4.4 (p. 9)
13.4.2.5 Quando o estabelecimento não puder atender ao disposto nos subitens...

[0.031] NR-13, Anexo I, itens 1.1 a 1.3.2 (p. 23)
ANEXO I DA NR-13 CAPACITAÇÃO E TREINAMENTO 1. Caldeiras 1.1 Para efeito da NR-13,
é considerado operador de caldeira aquele que cumprir uma das seguintes condições...
```

Com `perguntar` no lugar de `buscar`, esses trechos vão para o Claude, que escreve a resposta e cita o item de onde tirou cada frase.

## Por que

Na indústria, dúvidas sobre NR aparecem todo dia: "esse operador pode mexer na caldeira?", "essa prensa precisa de bimanual?". A resposta está em PDFs de dezenas de páginas, com itens, subitens e anexos. Um chatbot genérico responde de memória e pode inventar. Este assistente responde **só com base no texto oficial** e mostra de onde tirou cada frase.

Normas incluídas: NR-01, NR-10, NR-12, NR-13 e NR-35 (PDFs oficiais do gov.br, em `data/raw`).

## Como funciona (RAG)

```
PDFs das NRs ──► ingest ──► trechos por item ──► index ──► vetores + BM25
                                                              │
pergunta ──────────────────────────────────► busca híbrida ◄──┘
                                                   │ 6 trechos mais relevantes
                                                   ▼
                                Claude (blocos search_result) ──► resposta + citações
```

1. **Ingestão** (`ingest.py`): o `pdfplumber` extrai o texto e ele é cortado nos itens da norma (`12.4.3 ...`), guardando NR, anexo e página. Itens vizinhos são agrupados em trechos de até 1.500 caracteres. O sumário é descartado e o glossário dos anexos é preservado.
2. **Índice** (`index.py`): busca **híbrida**, que combina:
   - **vetorial**: embeddings multilíngues gerados localmente (`fastembed`, sem custo de API), comparados por similaridade de cosseno com numpy;
   - **palavras-chave**: BM25 implementado do zero, com normalização de acentos e radical simples;
   - os dois rankings são unidos por **Reciprocal Rank Fusion**. Se a pergunta cita uma NR ("...na NR-10?") ou um item ("o que diz o 12.6.1.1?"), isso vira filtro ou prioridade.
3. **Geração** (`rag.py`): os trechos vão para o Claude como blocos `search_result`, e a API devolve a resposta com citações apontando o trecho usado em cada frase. O prompt manda responder só com base nos trechos e dizer quando não encontrar a resposta.
4. **API** (`api.py`): FastAPI com documentação Swagger automática e uma página web simples que consome a própria API.

## Avaliação da busca

`avaliacao/perguntas.json` tem 12 perguntas escritas como alguém do chão de fábrica perguntaria, cada uma com o item da norma que a responde. A métrica é: o item certo aparece entre os 5 primeiros resultados?

| Versão | Acerto no top 5 | MRR |
|---|---|---|
| Vetorial, 1 vetor por trecho (MiniLM) | 25% | 0,19 |
| Só palavras-chave (BM25) | 58% | 0,36 |
| Vetorial, 1 vetor por item (MiniLM) | 58% | 0,37 |
| **Híbrida, 1 vetor por item (mpnet)** | **83%** | **0,54** |

O que mais pesou: o modelo de embeddings só lê os primeiros 128 tokens. Com um vetor por trecho inteiro, a maior parte do texto era ignorada. Gerar um vetor por item resolveu isso. O conjunto ainda é pequeno: o próximo passo é ampliá-lo antes de qualquer ajuste fino.

```
uv run python avaliacao/avaliar.py --modo hibrido   # ou vetorial / palavras
```

## Como rodar

Requisitos: Python 3.13 e [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run assistente-nr indexar                     # lê os PDFs e monta o índice (~2 min na 1ª vez)
uv run assistente-nr buscar "bimanual em prensa"  # só a busca, não precisa de chave
```

Para as respostas geradas pelo Claude, configure uma chave da [API da Anthropic](https://console.anthropic.com/):

```bash
export ANTHROPIC_API_KEY=...
uv run assistente-nr perguntar "Quem pode operar uma caldeira?"
```

API REST e página web:

```bash
uv run uvicorn assistente_nr.api:app --reload
# http://localhost:8000        página para fazer perguntas
# http://localhost:8000/docs   documentação interativa da API (Swagger)
```

A página (`src/assistente_nr/static/index.html`) é HTML e JavaScript puros, sem framework: ela consome as mesmas rotas `/busca` e `/perguntas` via `fetch`.

| Rota | Descrição |
|---|---|
| `GET /` | página web de perguntas |
| `GET /health` | status e número de trechos indexados |
| `GET /busca?q=...&k=5&nr=NR-12` | busca híbrida, sem IA generativa |
| `POST /perguntas` `{"pergunta": "...", "nr": "NR-35"}` | resposta do Claude com fontes |

Testes e lint:

```bash
uv run pytest
uv run ruff check .
```

## Próximos passos

- [ ] Deploy na AWS: API no **Lambda** + **API Gateway**, PDFs e índice no **S3**
- [ ] Histórico de perguntas e avaliações (útil / não útil) no **DynamoDB**
- [ ] Ampliar o conjunto de avaliação e medir também a qualidade das respostas
- [ ] Agente que, além de responder, monta um checklist de adequação de uma máquina à NR-12

## Aviso

Ferramenta de estudo e consulta. Não substitui o texto publicado no Diário Oficial nem a análise de um profissional habilitado em segurança do trabalho.
