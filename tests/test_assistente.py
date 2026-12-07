from types import SimpleNamespace

import anthropic
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from assistente_nr import api
from assistente_nr.index import BM25, Indice, Resultado, _rrf, janelas, tokenizar
from assistente_nr.ingest import ITEM_RE, Item, Trecho, _remover_sumario, agrupar_em_trechos
from assistente_nr.rag import SYSTEM, Fonte, Resposta, SemCredenciais, _montar_resposta, perguntar


def trecho(itens=("12.4.3",), blocos=("12.4.3 Texto do item.",), nr="NR-12", anexo=None):
    return Trecho(
        id=f"{nr}-0000",
        nr=nr,
        titulo_nr="Máquinas",
        anexo=anexo,
        pagina=10,
        itens=list(itens),
        blocos=list(blocos),
    )


# --- ingest -----------------------------------------------------------------


@pytest.mark.parametrize(
    "linha, esperado",
    [
        ("12.3.4 Os condutores de alimentação", "12.3.4"),
        ("35.2.1 Considera-se trabalho em altura", "35.2.1"),
        ("1.1 Para efeito da NR-13, é considerado", "1.1"),
        ("12.4.3 desta NR, que somente poderá", None),  # referência no meio da frase
        ("a) oferecer resistência mecânica", None),
    ],
)
def test_reconhece_inicio_de_item(linha, esperado):
    m = ITEM_RE.match(linha)
    assert (m.group(1) if m else None) == esperado


def test_remove_entradas_do_sumario():
    itens = [
        Item("NR-01", "1.1", None, 1, "1.1 Objetivo"),  # sumário
        Item("NR-01", "1.2", None, 1, "1.2 Campo de aplicação"),  # sumário
        Item("NR-01", "1.1", None, 2, "1.1 Objetivo"),
        Item("NR-01", "1.1.1", None, 2, "1.1.1 O objetivo desta Norma..."),
        Item("NR-01", "1.2", None, 2, "1.2 Campo de aplicação"),
    ]
    restantes = _remover_sumario(itens)
    assert [(i.item, i.pagina) for i in restantes] == [("1.1", 2), ("1.1.1", 2), ("1.2", 2)]


def test_agrupa_itens_sem_misturar_anexos():
    itens = [
        Item("NR-12", "12.1", None, 1, "12.1 Curto."),
        Item("NR-12", "12.2", None, 1, "12.2 Curto."),
        Item("NR-12", "1.1", "VIII", 50, "1.1 Do anexo."),
    ]
    trechos = agrupar_em_trechos("NR-12", "Máquinas", itens)
    assert [t.itens for t in trechos] == [["12.1", "12.2"], ["1.1"]]
    assert trechos[1].titulo == "NR-12, Anexo VIII, item 1.1 (p. 50)"


def test_divide_item_maior_que_o_limite():
    linhas = "\n".join(f"{c}) alínea com bastante texto para ocupar espaço" * 3 for c in "abcdefghijklmnop")
    item = Item("NR-12", "12.5", None, 3, "12.5 Requisitos:\n" + linhas)
    trechos = agrupar_em_trechos("NR-12", "Máquinas", [item])
    assert len(trechos) > 1
    assert all(len(t.texto) <= 1500 for t in trechos)
    assert all(t.itens == ["12.5"] for t in trechos)


# --- busca: peças ---------------------------------------------------------------


def test_tokenizar_tira_acento_stopword_e_reduz_radical():
    assert tokenizar("Quem pode operar as caldeiras?") == ["quem", "opera", "calde"]
    assert tokenizar("Caldeira") == tokenizar("caldeiras")
    assert tokenizar("Elétrica") == tokenizar("eletrica") == ["eletr"]


def test_bm25_prefere_documento_com_termo_raro():
    docs = [tokenizar("caldeira operador"), tokenizar("máquina operador"), tokenizar("máquina proteção")]
    s = BM25(docs).scores(tokenizar("operador de caldeira"))
    assert s.argmax() == 0


def test_rrf_combina_pela_posicao():
    vetorial = np.array([0.9, 0.8, 0.1])
    palavras = np.array([0.0, 50.0, 40.0])
    assert _rrf(vetorial, palavras).argmax() == 1  # 2º num ranking, 1º no outro


def test_rrf_usa_so_a_posicao_nao_o_valor():
    # Cosseno (0 a 1) e BM25 (0 a dezenas) têm escalas diferentes: multiplicar
    # um dos rankings por 1000 não pode mudar nada.
    vetorial = np.array([0.9, 0.8, 0.1])
    palavras = np.array([0.0, 1.0, 50.0])
    assert np.allclose(_rrf(vetorial, palavras), _rrf(vetorial, palavras * 1000))


def test_janelas_dividem_itens_longos_e_levam_o_titulo():
    longo = "\n".join(["linha de texto da norma " * 4] * 10)
    js = janelas(trecho(blocos=("12.1 Curto.", longo)))
    assert js[0] == "NR-12 - Máquinas\n12.1 Curto."
    assert len(js) > 2
    assert all(j.startswith("NR-12 - Máquinas\n") for j in js)


# --- busca: Indice.buscar ------------------------------------------------------


class ModeloFalso:
    """Substitui o modelo de embeddings: devolve sempre o mesmo vetor para a
    pergunta, então a nota vetorial de cada trecho é decidida pelos vetores
    que o próprio teste monta. Não baixa modelo nenhum."""

    def __init__(self, vetor):
        self.vetor = np.array(vetor, dtype=float)

    def embed(self, textos):
        return [self.vetor for _ in textos]


def indice_de_teste(trechos, vetores, consulta=(1.0, 0.0), dono=None):
    vetores = np.array(vetores, dtype=float)
    vetores /= np.linalg.norm(vetores, axis=1, keepdims=True)
    dono = np.arange(len(trechos)) if dono is None else np.array(dono)
    return Indice(trechos, vetores, dono, ModeloFalso(consulta))


def tres_normas():
    trechos = [
        trecho(itens=("12.4.3",), blocos=("12.4.3 Comando bimanual.",), nr="NR-12"),
        trecho(itens=("13.4.1",), blocos=("13.4.1 Operador de caldeira.",), nr="NR-13"),
        trecho(itens=("35.2.1",), blocos=("35.2.1 Trabalho em altura.",), nr="NR-35"),
    ]
    # Nota vetorial: NR-12 > NR-13 > NR-35.
    return indice_de_teste(trechos, [[1, 0], [0.9, 0.4], [0.5, 0.9]])


def nrs(resultados):
    return [r.trecho.nr for r in resultados]


def test_buscar_respeita_k():
    assert len(tres_normas().buscar("qualquer coisa", k=2)) == 2


@pytest.mark.parametrize("nr", ["NR-13", "nr-13"])
def test_buscar_filtra_pela_nr_informada(nr):
    assert nrs(tres_normas().buscar("qualquer coisa", nr=nr)) == ["NR-13"]


@pytest.mark.parametrize("pergunta", ["Quem opera caldeira na NR-13?", "e na nr 13?", "segundo a NR13"])
def test_nr_citada_na_pergunta_vira_filtro(pergunta):
    assert nrs(tres_normas().buscar(pergunta)) == ["NR-13"]


def test_nr_citada_com_um_digito_vira_nr_com_zero():
    trechos = [trecho(nr="NR-01"), trecho(nr="NR-12")]
    idx = indice_de_teste(trechos, [[0, 1], [1, 0]])
    assert nrs(idx.buscar("o que diz a NR 1?")) == ["NR-01"]


def test_item_citado_na_pergunta_vem_primeiro():
    # Sem a citação, o NR-12 viria primeiro (melhor nota vetorial).
    assert tres_normas().buscar("o que diz o 35.2.1?")[0].trecho.itens == ["35.2.1"]


def test_item_citado_nao_fura_o_filtro_de_nr():
    assert nrs(tres_normas().buscar("o 35.2.1 vale na NR-12?")) == ["NR-12"]


def test_hibrido_combina_as_duas_buscas():
    # Vetorial: A > B > C > D.  Palavras ("caldeira"): B > C > D > A.
    # O híbrido deve premiar quem vai bem nas duas (B) e manter A em 2º.
    textos = {
        "A": "Texto sobre andaime.",
        "B": "caldeira caldeira caldeira",
        "C": "caldeira caldeira outra palavra",
        "D": "caldeira outra palavra texto aqui",
    }
    trechos = [trecho(itens=(nome,), blocos=(texto,)) for nome, texto in textos.items()]
    idx = indice_de_teste(trechos, [[1, 0], [0.9, 0.44], [0.7, 0.71], [0.2, 0.98]])

    def ordem(modo):
        return "".join(r.trecho.itens[0] for r in idx.buscar("caldeira", k=4, modo=modo))

    assert ordem("vetorial") == "ABCD"
    assert ordem("palavras") == "BCDA"
    assert ordem("hibrido") == "BACD"


def test_nota_do_trecho_e_a_da_melhor_janela():
    # Trecho 1.1 tem duas janelas: uma idêntica à pergunta e uma oposta.
    # Vale a melhor (1.0), e não a soma (0.0), então ele ganha do 1.2 (0.8).
    trechos = [trecho(itens=("1.1",)), trecho(itens=("1.2",))]
    idx = indice_de_teste(trechos, [[1, 0], [-1, 0], [0.8, 0.6]], dono=[0, 0, 1])
    resultados = idx.buscar("x", k=2, modo="vetorial")
    assert [r.trecho.itens for r in resultados] == [["1.1"], ["1.2"]]


# --- geração ------------------------------------------------------------------


def citacao(titulo, texto):
    return SimpleNamespace(type="search_result_location", title=titulo, cited_text=texto)


def test_monta_resposta_numerando_fontes_sem_repetir():
    blocos = [
        SimpleNamespace(type="thinking"),
        SimpleNamespace(
            type="text",
            text="Precisa de comando bimanual",
            citations=[citacao("NR-12, item 12.4.3", "12.4.3 ...")],
        ),
        SimpleNamespace(
            type="text",
            text=" e de parada de emergência",
            citations=[citacao("NR-12, item 12.6.1", "12.6.1 ...")],
        ),
        SimpleNamespace(
            type="text",
            text=", posicionado perto do operador.",
            citations=[citacao("NR-12, item 12.4.3", "12.4.3 ...")],
        ),
    ]
    r = _montar_resposta(blocos)
    assert (
        r.texto
        == "Precisa de comando bimanual[1] e de parada de emergência[2], posicionado perto do operador.[1]"
    )
    assert [f.titulo for f in r.fontes] == ["NR-12, item 12.4.3", "NR-12, item 12.6.1"]


class IndiceFalso:
    """Índice de mentira que anota com que argumentos foi chamado."""

    def __init__(self):
        self.trechos = [trecho()]
        self.chamadas = []

    def buscar(self, pergunta, k=6, nr=None, modo="hibrido"):
        self.chamadas.append({"pergunta": pergunta, "k": k, "nr": nr})
        return [Resultado(t, 1.0) for t in self.trechos]


class ClienteFalso:
    def __init__(self):
        self.chamadas = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.chamadas.append(kwargs)
        bloco = SimpleNamespace(type="text", text="Resposta.", citations=[citacao("NR-12, item 12.4.3", "x")])
        return SimpleNamespace(stop_reason="end_turn", content=[bloco])


def test_envia_trechos_como_search_result_com_citacoes():
    cliente = ClienteFalso()
    indice = IndiceFalso()
    r = perguntar("Prensa precisa de bimanual?", indice, cliente=cliente, nr="NR-12")

    assert indice.chamadas == [{"pergunta": "Prensa precisa de bimanual?", "k": 6, "nr": "NR-12"}]
    chamada = cliente.chamadas[0]
    assert chamada["system"] == SYSTEM
    conteudo = chamada["messages"][0]["content"]
    assert conteudo[0] == {
        "type": "search_result",
        "source": "NR-12#NR-12-0000",
        "title": "NR-12, item 12.4.3 (p. 10)",
        "content": [{"type": "text", "text": "12.4.3 Texto do item."}],
        "citations": {"enabled": True},
    }
    assert conteudo[-1] == {"type": "text", "text": "Prensa precisa de bimanual?"}
    assert r.texto == "Resposta.[1]"


def test_recusa_vira_resposta_marcada():
    cliente = ClienteFalso()
    cliente.beta.messages.create = lambda **kw: SimpleNamespace(stop_reason="refusal", content=[])
    assert perguntar("?", IndiceFalso(), cliente=cliente).recusada


def test_sem_chave_levanta_erro_claro():
    cliente = ClienteFalso()

    def sem_chave(**kw):
        raise TypeError('"Could not resolve authentication method. Expected one of api_key..."')

    cliente.beta.messages.create = sem_chave
    with pytest.raises(SemCredenciais):
        perguntar("?", IndiceFalso(), cliente=cliente)


# --- API ----------------------------------------------------------------------


@pytest.fixture
def indice_api(monkeypatch):
    # Sem o "with" no TestClient, o lifespan não roda e o índice real não é carregado.
    indice = IndiceFalso()
    monkeypatch.setitem(api.estado, "indice", indice)
    return indice


@pytest.fixture
def cliente_api(indice_api):
    return TestClient(api.app)


def test_pagina_inicial_e_html_que_usa_a_api(cliente_api):
    r = cliente_api.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert 'id="pergunta"' in r.text
    assert '"/busca?"' in r.text and '"/perguntas"' in r.text


def test_health(cliente_api):
    r = cliente_api.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "trechos": 1}


def test_busca_repassa_parametros_e_devolve_trechos(cliente_api, indice_api):
    r = cliente_api.get("/busca", params={"q": "bimanual", "k": 3, "nr": "NR-12"})
    assert r.status_code == 200
    assert indice_api.chamadas == [{"pergunta": "bimanual", "k": 3, "nr": "NR-12"}]
    assert r.json() == [
        {
            "titulo": "NR-12, item 12.4.3 (p. 10)",
            "nr": "NR-12",
            "pagina": 10,
            "score": 1.0,
            "texto": "12.4.3 Texto do item.",
        }
    ]


def test_busca_sem_k_nem_nr_usa_padroes(cliente_api, indice_api):
    cliente_api.get("/busca", params={"q": "bimanual"})
    assert indice_api.chamadas == [{"pergunta": "bimanual", "k": 5, "nr": None}]


@pytest.mark.parametrize(
    "params",
    [
        {},  # sem q
        {"q": "ab"},  # q curto demais
        {"q": "bimanual", "k": 0},
        {"q": "bimanual", "k": 21},
        {"q": "bimanual", "k": "cinco"},
    ],
)
def test_busca_rejeita_parametros_invalidos(cliente_api, indice_api, params):
    assert cliente_api.get("/busca", params=params).status_code == 422
    assert indice_api.chamadas == []  # a validação barra antes de chegar na busca


def test_pergunta_devolve_resposta_com_fontes(cliente_api, monkeypatch):
    recebido = {}

    def perguntar_falso(pergunta, indice, nr=None):
        recebido.update(pergunta=pergunta, nr=nr)
        return Resposta("Precisa de bimanual.[1]", [Fonte("NR-12, item 12.4.3", "12.4.3 ...")])

    monkeypatch.setattr(api, "perguntar", perguntar_falso)
    r = cliente_api.post("/perguntas", json={"pergunta": "Prensa precisa de bimanual?", "nr": "NR-12"})

    assert r.status_code == 200
    assert recebido == {"pergunta": "Prensa precisa de bimanual?", "nr": "NR-12"}
    assert r.json() == {
        "resposta": "Precisa de bimanual.[1]",
        "fontes": [{"titulo": "NR-12, item 12.4.3", "trecho": "12.4.3 ..."}],
    }


def _requisicao():
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _resposta_http(status):
    return httpx.Response(status, request=_requisicao())


@pytest.mark.parametrize(
    "erro, status",
    [
        (SemCredenciais("sem chave"), 503),
        (anthropic.AuthenticationError("chave inválida", response=_resposta_http(401), body=None), 503),
        (anthropic.RateLimitError("limite", response=_resposta_http(429), body=None), 429),
        (anthropic.APIConnectionError(request=_requisicao()), 502),
    ],
    ids=["sem-chave", "chave-invalida", "limite", "sem-conexao"],
)
def test_erros_da_anthropic_viram_status_http(cliente_api, monkeypatch, erro, status):
    def falha(*a, **kw):
        raise erro

    monkeypatch.setattr(api, "perguntar", falha)
    r = cliente_api.post("/perguntas", json={"pergunta": "Quem opera caldeira?"})
    assert r.status_code == status
    assert r.json()["detail"]  # sempre explica o erro


def test_pergunta_recusada_devolve_422(cliente_api, monkeypatch):
    recusa = Resposta("Não foi possível responder essa pergunta.", recusada=True)
    monkeypatch.setattr(api, "perguntar", lambda *a, **kw: recusa)
    r = cliente_api.post("/perguntas", json={"pergunta": "Quem opera caldeira?"})
    assert r.status_code == 422
    assert r.json() == {"detail": "Não foi possível responder essa pergunta."}


@pytest.mark.parametrize(
    "corpo",
    [{"pergunta": "?"}, {"pergunta": "x" * 1001}, {}, {"nr": "NR-12"}],
    ids=["curta", "longa", "vazio", "sem-pergunta"],
)
def test_pergunta_valida_corpo(cliente_api, corpo):
    assert cliente_api.post("/perguntas", json=corpo).status_code == 422
