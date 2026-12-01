from fastapi.testclient import TestClient

from app.main import criar_app
from app.servicos.inspecao import ServicoInspecao

from .conftest import placa_sintetica, png


def criar_cliente(config_teste, detector):
    return TestClient(criar_app(config_teste, ServicoInspecao(config_teste, detector=detector)))


def autenticar(cliente_http, perfil, **credenciais):
    return cliente_http.post("/login", data={"perfil": perfil, **credenciais}, follow_redirects=False)


def test_fluxo_completo_e_perfis(config_teste, detector_padrao):
    cliente_http = criar_cliente(config_teste, detector_padrao)
    assert cliente_http.get("/api/status").status_code == 401
    assert autenticar(cliente_http, "inspetor", codigo="INSP-07").status_code == 303
    assert cliente_http.get("/inspetor").status_code == 200
    assert cliente_http.get("/api/painel").status_code == 403       # inspetor não vê painel
    metadados = cliente_http.get("/api/metadados/simulados").json()
    assert metadados["simulado"] is True
    resposta_inspecao = cliente_http.post(
        "/api/inspecoes",
        files={"imagem": ("p.png", png(placa_sintetica()), "image/png")},
        data={"lote": "L1", "modelo_placa": "HRIPCB", "turno": "A", "posto": "P01", "etapa_origem": "Furação"},
    )
    assert resposta_inspecao.status_code == 200, resposta_inspecao.text
    dados_inspecao = resposta_inspecao.json()
    assert dados_inspecao["sugestao"] == "REPROVAR" and len(dados_inspecao["marcacoes"]) == 2
    assert cliente_http.get(f"/api/inspecoes/{dados_inspecao['id']}/imagem/anotada").headers["content-type"] == "image/png"
    assert cliente_http.post(f"/api/inspecoes/{dados_inspecao['id']}/reprocessar").status_code == 200
    assert cliente_http.post(f"/api/inspecoes/{dados_inspecao['id']}/reprocessar").status_code == 409
    resposta_decisao = cliente_http.post(
        f"/api/inspecoes/{dados_inspecao['id']}/decisao",
        json={"decisao": "REPROVAR", "descartadas": [1]},
    )
    assert resposta_decisao.status_code == 200 and resposta_decisao.json()["correcoes"] == 1
    assert "inspetor_pseudonimo" not in cliente_http.get(f"/api/inspecoes/{dados_inspecao['id']}").json()

    autenticar(cliente_http, "supervisor", pin="errado")
    assert cliente_http.get("/api/painel").status_code == 401
    autenticar(cliente_http, "supervisor", pin=config_teste.pin_supervisor)
    resumo_painel = cliente_http.get("/api/painel").json()
    assert resumo_painel["total_inspecoes"] == 1
    assert cliente_http.get("/curadoria").status_code == 403

    autenticar(cliente_http, "tecnico", pin=config_teste.pin_tecnico)
    fila_curadoria = cliente_http.get("/api/curadoria").json()
    assert len(fila_curadoria) == 1
    assert cliente_http.post(f"/api/curadoria/{fila_curadoria[0]['id']}", json={"aprovar": True}).status_code == 200
    assert cliente_http.post("/api/curadoria/exportar").json()["imagens"] == 1


def test_imagem_invalida(config_teste, detector_padrao):
    cliente_http = criar_cliente(config_teste, detector_padrao)
    autenticar(cliente_http, "inspetor", codigo="INSP-07")
    resposta = cliente_http.post(
        "/api/inspecoes",
        files={"imagem": ("x.png", b"nao e imagem", "image/png")},
        data={"lote": "L1", "modelo_placa": "HRIPCB", "turno": "A", "posto": "P01"},
    )
    assert resposta.status_code == 422
