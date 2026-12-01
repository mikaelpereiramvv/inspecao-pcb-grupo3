import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import criar_app
from app.servicos.inspecao import ServicoInspecao
from app.servicos.treinamento import (
    ErroTreinamento,
    GerenciadorTreinamento,
    importar_zip_dataset,
    inspecionar_dataset,
    preparar_dataset_yolo,
)

from .conftest import DetectorFalso, placa_sintetica, png


def _autenticar(cliente_http, perfil, **credenciais):
    return cliente_http.post("/login", data={"perfil": perfil, **credenciais}, follow_redirects=False)


def _zip_dataset(qtd_imagens: int = 10, formato_voc: bool = False) -> bytes:
    buffer_zip = io.BytesIO()
    with zipfile.ZipFile(buffer_zip, "w") as arquivo_zip:
        imagem_png = png(placa_sintetica(defeito=True))
        for indice in range(qtd_imagens):
            numero_placa = (indice // 2) + 1
            identificador = f"{numero_placa:02d}_short_01_crop{indice % 2}"
            arquivo_zip.writestr(f"images/{identificador}.png", imagem_png)
            if formato_voc:
                arquivo_zip.writestr(
                    f"Annotations/{identificador}.xml",
                    "<annotation><size><width>600</width><height>600</height></size>"
                    "<object><name>Short</name><bndbox><xmin>100</xmin><ymin>100</ymin>"
                    "<xmax>160</xmax><ymax>160</ymax></bndbox></object></annotation>",
                )
            else:
                arquivo_zip.writestr(f"labels/{identificador}.txt", "3 0.500000 0.500000 0.100000 0.100000\n")
    return buffer_zip.getvalue()


def test_importar_zip_voc_e_limpeza_rotulos(tmp_path):
    resumo_importacao = importar_zip_dataset(_zip_dataset(6, formato_voc=True), tmp_path, "meu_voc")
    assert resumo_importacao["total_imagens"] == 6
    assert resumo_importacao["total_caixas"] == 6
    assert resumo_importacao["convertidos_voc"] == 6
    assert resumo_importacao["por_classe"]["short"] == 6

    # Rótulo inválido é descartado durante inspeção/limpeza
    caminho_rotulo = tmp_path / "meu_voc" / "labels" / "01_short_01_crop0.txt"
    caminho_rotulo.write_text("99 0.5 0.5 0.1 0.1\n3 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    info_dataset = inspecionar_dataset(tmp_path / "meu_voc")
    assert info_dataset["caixas_invalidas"] == 1
    assert info_dataset["por_classe"]["short"] == 6

    dataset_limpo = preparar_dataset_yolo(
        fontes=[tmp_path / "meu_voc"],
        pasta_saida=tmp_path / "limpo",
        estrategia="80_10_10",
        agrupamento="aleatorio",
        incluir_curadoria=False,
    )
    assert dataset_limpo["caixas_invalidas_descartadas"] == 1


def test_zip_slip_ignorado_ou_rejeitado(tmp_path):
    buffer_zip = io.BytesIO()
    with zipfile.ZipFile(buffer_zip, "w") as arquivo_zip:
        arquivo_zip.writestr("../../fora.png", png(placa_sintetica()))
    with pytest.raises(ErroTreinamento):
        importar_zip_dataset(buffer_zip.getvalue(), tmp_path, "malicioso")


def test_preparar_80_10_10_mitoso_e_melo_e_agrupado(config_teste):
    importar_zip_dataset(_zip_dataset(20, formato_voc=False), config_teste.pasta_datasets, "ampliado")
    # Cria uma amostra na curadoria para testar mesclagem
    (config_teste.pasta_curadoria / "images").mkdir(parents=True)
    (config_teste.pasta_curadoria / "labels").mkdir(parents=True)
    (config_teste.pasta_curadoria / "images" / "cur_01.png").write_bytes(png(placa_sintetica()))
    (config_teste.pasta_curadoria / "labels" / "cur_01.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    # 1) Divisão aleatória 80/10/10 (replicação Mitoso e Melo)
    divisao_aleatoria = preparar_dataset_yolo(
        fontes=[config_teste.pasta_datasets / "ampliado"],
        pasta_saida=config_teste.pasta_datasets / "pcb_80_10_10_rand",
        estrategia="80_10_10",
        agrupamento="aleatorio",
        incluir_curadoria=True,
        pasta_curadoria=config_teste.pasta_curadoria,
    )
    assert divisao_aleatoria["treino"] + divisao_aleatoria["validacao"] + divisao_aleatoria["teste"] == 21
    assert divisao_aleatoria["validacao"] == 2 and divisao_aleatoria["teste"] == 2
    assert divisao_aleatoria["imagens_da_curadoria"] == 1
    assert Path(divisao_aleatoria["pcb_yaml"]).exists()

    # 2) Divisão 80/10/10 agrupada por placa (sem vazamento entre recortes)
    divisao_agrupada = preparar_dataset_yolo(
        fontes=[config_teste.pasta_datasets / "ampliado"],
        pasta_saida=config_teste.pasta_datasets / "pcb_80_10_10_grp",
        estrategia="80_10_10",
        agrupamento="imagem",
        incluir_curadoria=False,
    )
    assert divisao_agrupada["treino"] + divisao_agrupada["validacao"] + divisao_agrupada["teste"] == 20
    placas_treino = {
        caminho.stem.rsplit("_crop", 1)[0]
        for caminho in (config_teste.pasta_datasets / "pcb_80_10_10_grp" / "train" / "images").glob("*")
    }
    placas_teste = {
        caminho.stem.rsplit("_crop", 1)[0]
        for caminho in (config_teste.pasta_datasets / "pcb_80_10_10_grp" / "test" / "images").glob("*")
    }
    assert not (placas_treino & placas_teste)


def test_rbac_treinamento_e_fluxo_completo_api(config_teste, tmp_path):
    config_teste.pesos_yolo.parent.mkdir(parents=True, exist_ok=True)
    config_teste.pesos_yolo.write_bytes(b"PESOS-ANTIGOS")

    chamadas_treino = []

    def treinador_simulado(parametros, _configuracao, registrar_log):
        chamadas_treino.append(parametros)
        registrar_log("Treino simulado em execução")
        caminho_saida = tmp_path / "best.pt"
        caminho_saida.write_bytes(b"PESOS-NOVOS")
        return caminho_saida

    class DetectorRecarregavel(DetectorFalso):
        def recarregar(self):
            self.recarregar_chamado = True
            return True

    detector_recarregavel = DetectorRecarregavel()
    detector_recarregavel.recarregar_chamado = False
    servico = ServicoInspecao(config_teste, detector=detector_recarregavel)
    gerenciador_treinamento = GerenciadorTreinamento(config_teste, servico=servico, trainer_fn=treinador_simulado)
    cliente_http = TestClient(criar_app(config_teste, servico, gerenciador_treinamento))

    # Sem login → 401; inspetor/supervisor → 403
    assert cliente_http.get("/api/treinamento/estado").status_code == 401
    _autenticar(cliente_http, "inspetor", codigo="INSP-01")
    assert cliente_http.get("/treinamento").status_code == 403
    assert cliente_http.get("/api/treinamento/estado").status_code == 403
    _autenticar(cliente_http, "supervisor", pin=config_teste.pin_supervisor)
    assert cliente_http.get("/api/treinamento/estado").status_code == 403

    # Técnico acessa /treinamento e executa fluxo completo
    _autenticar(cliente_http, "tecnico", pin=config_teste.pin_tecnico)
    assert cliente_http.get("/treinamento").status_code == 200

    # 1) Gera dataset sintético e prepara 80/10/10
    resposta_sintetico = cliente_http.post(
        "/api/treinamento/datasets/sintetico",
        json={"nome": "sint", "templates": 2, "por_classe": 2, "normais": 8},
    )
    assert resposta_sintetico.status_code == 200
    resposta_preparacao = cliente_http.post(
        "/api/treinamento/datasets/preparar",
        json={"fontes": ["sint"], "nome_saida": "pcb_80_10_10", "estrategia": "80_10_10", "agrupamento": "aleatorio"},
    )
    assert resposta_preparacao.status_code == 200, resposta_preparacao.text
    assert resposta_preparacao.json()["teste"] >= 1

    # 2) Inicia treino YOLO com preset Mitoso e Melo (sem avaliação YOLO real no mock)
    resposta_job = cliente_http.post(
        "/api/treinamento/yolo/iniciar",
        json={"dataset": "pcb_80_10_10", "preset": "mitoso_melo", "epocas": 2, "avaliar_teste": False},
    )
    assert resposta_job.status_code == 200, resposta_job.text
    job_id = resposta_job.json()["id"]

    estado_job = {}
    for _ in range(40):
        estado_job = cliente_http.get(f"/api/treinamento/jobs/{job_id}").json()
        if estado_job["status"] in ("concluido", "erro"):
            break
        time.sleep(0.05)
    assert estado_job["status"] == "concluido", estado_job
    assert config_teste.pesos_yolo.read_bytes() == b"PESOS-NOVOS"
    assert config_teste.pesos_yolo.with_suffix(".pt.bak").read_bytes() == b"PESOS-ANTIGOS"
    assert detector_recarregavel.recarregar_chamado is True
    assert chamadas_treino[0]["epocas"] == 2

    # 3) Restaura backup
    resposta_backup = cliente_http.post("/api/treinamento/yolo/restaurar")
    assert resposta_backup.status_code == 200
    assert config_teste.pesos_yolo.read_bytes() == b"PESOS-ANTIGOS"

    # 4) Treino do detector de anomalias via upload + treino pela API
    arquivos_upload = [("arquivos", (f"ok_{indice}.png", png(placa_sintetica(indice)), "image/png")) for indice in range(6)]
    resposta_importacao = cliente_http.post(
        "/api/treinamento/anomalia/importar",
        data={"modelo_placa": "PLACA_X"},
        files=arquivos_upload,
    )
    assert resposta_importacao.status_code == 200 and resposta_importacao.json()["total_disponivel"] == 6

    resposta_anomalia = cliente_http.post("/api/treinamento/anomalia/treinar", json={"modelo_placa": "PLACA_X"})
    assert resposta_anomalia.status_code == 200
    assert (config_teste.pasta_anomalia / "placa_x.npz").exists()
    assert "placa_x" in servico.status()["modelos_anomalia"]


def test_cli_dividir_por_placa_modo_80_10_10(tmp_path):
    pasta_origem = tmp_path / "ampliado"
    importar_zip_dataset(_zip_dataset(10, formato_voc=False), tmp_path, "ampliado")
    pasta_saida = tmp_path / "pcb_out"
    comando = [
        sys.executable,
        "scripts/dados/dividir_por_placa.py",
        "--modo", "80_10_10",
        "--origem", str(pasta_origem),
        "--agrupar", "aleatorio",
        "--saida", str(pasta_saida),
    ]
    processo = subprocess.run(
        comando,
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "pcb.yaml" in processo.stdout
    divisao = json.loads((pasta_saida / "divisao.json").read_text(encoding="utf-8"))
    assert divisao["treino"] == 8 and divisao["validacao"] == 1 and divisao["teste"] == 1
