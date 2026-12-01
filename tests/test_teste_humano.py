import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from app.main import criar_app
from app.servicos.inspecao import ServicoInspecao

from .conftest import DetectorFalso, placa_sintetica

RAIZ = Path(__file__).resolve().parent.parent


def _carregar_analisador():
    spec = importlib.util.spec_from_file_location("analisar", RAIZ / "scripts/teste_humano/analisar_resultados.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def test_sessao_ponta_a_ponta(config_teste, tmp_path):
    pasta_imagens, pasta_rotulos = tmp_path / "ds/images", tmp_path / "ds/labels"
    pasta_imagens.mkdir(parents=True)
    pasta_rotulos.mkdir(parents=True)
    for indice in range(22):
        cv2.imwrite(str(pasta_imagens / f"{indice:02d}.png"), placa_sintetica(indice))
        (pasta_rotulos / f"{indice:02d}.txt").write_text("3 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.05 0.05\n")
    config_teste.pasta_teste = tmp_path / "teste"
    subprocess.run(
        [
            sys.executable,
            str(RAIZ / "scripts/teste_humano/gerar_sessao.py"),
            "--imagens", str(pasta_imagens),
            "--rotulos", str(pasta_rotulos),
            "--sessao", "S1",
            "--sugestoes-do-gabarito",
            "--exibicao", "600",
            "--saida", str(config_teste.pasta_teste),
        ],
        check=True,
        cwd=RAIZ,
    )
    plano = json.loads((config_teste.pasta_teste / "S1/sessao.json").read_text())
    assert len(plano["placas"]) == 20
    assert sum(placa["erro_proposital"] is not None for placa in plano["placas"]) == 2

    cliente_http = TestClient(criar_app(config_teste, ServicoInspecao(config_teste, detector=DetectorFalso())))
    cliente_http.post("/login", data={"perfil": "tecnico", "pin": config_teste.pin_tecnico})
    assert cliente_http.get("/teste/S1").status_code == 200
    placas_por_id = {placa["id"]: placa for placa in plano["placas"]}
    for participante in ("V01", "V02"):
        plano_publico = cliente_http.get("/api/teste/S1/plano", params={"participante": participante}).json()
        assert "gabarito" not in json.dumps(plano_publico)                  # gabarito nunca vai ao navegador
        assert sum(placa["com_assistente"] for placa in plano_publico["placas"]) == 10
        assert cliente_http.get(f"/api/teste/S1/img/{plano_publico['placas'][0]['arquivo']}").status_code == 200
        respostas = []
        for placa in plano_publico["placas"]:
            gabarito = placas_por_id[placa["id"]]["gabarito"]
            # simula: sem assistente acha só o 1º defeito; com assistente clica nas sugestões
            alvos = placa["sugestoes"] if placa["com_assistente"] else gabarito[:1]
            respostas.append({
                "id": placa["id"],
                "tempo_s": 12,
                "cliques": [[(caixa["x1"] + caixa["x2"]) / 2, (caixa["y1"] + caixa["y2"]) / 2] for caixa in alvos],
            })
        resposta_envio = cliente_http.post(
            "/api/teste/S1/resultado",
            json={
                "participante": participante,
                "usabilidade": 4,
                "notou_sugestao_errada": "nao",
                "respostas": respostas,
            },
        )
        assert resposta_envio.status_code == 200, resposta_envio.text
    assert cliente_http.post(
        "/api/teste/S1/resultado",
        json={"participante": "V03", "usabilidade": 9, "respostas": []},
    ).status_code == 422

    analisador = _carregar_analisador()
    resultados_salvos = [
        json.loads(caminho.read_text()) for caminho in sorted((config_teste.pasta_teste / "S1/resultados").glob("*.json"))
    ]
    analise = analisador.analisar(plano, resultados_salvos)
    assert analise["participantes"] == 2
    assert analise["escape"]["sem_assistente"]["taxa"] > analise["escape"]["com_assistente"]["taxa"]
    assert analise["C4_menos_escapes_com_assistente"] is True
    # quem clica em tudo o que o assistente sugere cai no erro proposital → viés de automação
    assert analise["vies_automacao"]["perceberam_ao_menos_um_erro"] == 0
    assert analise["C5_maioria_percebe_e_usabilidade_>=_3"] is False
