import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from app.dados import lgpd
from app.dados.metadata import Metadados
from app.servicos import curadoria, painel
from app.servicos.inspecao import ErroFluxo, ServicoInspecao
from app.visao.anomaly import DetectorAnomalias, RepositorioAnomalias
from app.visao.detector import Deteccao
from app.visao.suggestion import sugerir

from .conftest import DetectorFalso, placa_sintetica, png


def criar_metadados(lote: str = "L1", turno: str = "A", etapa: str = "Furação") -> Metadados:
    return Metadados(lote, "HRIPCB", turno, "P01", etapa)


def test_regra_sugestao():
    deteccao_forte = Deteccao("short", 0.9, 0, 0, 10, 10)
    deteccao_fraca = Deteccao("spur", 0.5, 0, 0, 10, 10)
    assert sugerir([deteccao_forte, deteccao_fraca], None, 0.7).codigo == "REPROVAR"
    assert sugerir([deteccao_fraca], None, 0.7).codigo == "REVISAR"
    assert sugerir([], None, 0.7).codigo == "APROVAR"


def test_inspecao_registra_e_nao_decide_sozinho(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    assert resultado.sugestao == "REPROVAR" and resultado.modo == "assistido"
    registro = servico.con.execute("SELECT * FROM inspecoes").fetchone()
    assert registro["decisao"] is None                       # sistema nunca decide
    assert registro["inspetor_pseudonimo"] != "INSP-01"      # LGPD: código não é gravado em claro
    assert servico.storage.caminho(resultado.id, "original").exists() and servico.storage.caminho(resultado.id, "anotada").exists()


def test_contingencia_quando_detector_indisponivel(config_teste):
    servico = ServicoInspecao(config_teste, detector=DetectorFalso(disponivel=False))
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    assert resultado.modo == "contingencia" and resultado.sugestao is None
    servico.decidir(resultado.id, "APROVAR", "INSP-01")                 # a linha não para
    with pytest.raises(ErroFluxo):
        servico.reprocessar(resultado.id)


def test_revisar_1_no_maximo_uma_vez(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    resultado_reproc = servico.reprocessar(resultado.id)
    assert resultado_reproc.reprocessamentos == 1
    assert detector_padrao.chamadas[-1] < config_teste.conf_minima_deteccao  # modo "ambos" reduz o limiar
    with pytest.raises(ErroFluxo):
        servico.reprocessar(resultado.id)
    with pytest.raises(ErroFluxo):
        servico.decidir(resultado.id, "REVISAR_1", "INSP-01")


def test_decisao_gera_correcoes_e_e_imutavel(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    saida = servico.decidir(
        resultado.id,
        "REPROVAR",
        "INSP-01",
        descartadas=[1],
        reclassificadas={0: "mouse_bite"},
        adicionadas=[{"x1": 10, "y1": 10, "x2": 40, "y2": 40, "classe": "open_circuit"}],
    )
    assert saida == {"id": resultado.id, "decisao": "REPROVAR", "defeitos_registrados": 2, "correcoes": 3}
    tipos = sorted(registro[0] for registro in servico.con.execute("SELECT tipo FROM defeitos"))
    assert tipos == ["mouse_bite", "open_circuit"]
    with pytest.raises(ErroFluxo):
        servico.decidir(resultado.id, "APROVAR", "INSP-01")


def test_indice_invalido_rejeitado(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    with pytest.raises(ErroFluxo):
        servico.decidir(resultado.id, "REPROVAR", "INSP-01", descartadas=[9])


def test_banco_disco_sem_orfaos(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    servico.con.execute("DROP TABLE eventos")   # força falha no meio da transação
    with pytest.raises(sqlite3.OperationalError):
        servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    assert servico.con.execute("SELECT COUNT(*) FROM inspecoes").fetchone()[0] == 0
    assert not list(config_teste.pasta_imagens.rglob("*.png"))


def test_anonimizacao_90_dias(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    data_futura = datetime.now(timezone.utc) + timedelta(days=91)
    assert lgpd.anonimizar_vencidos(servico.con, 90, agora=data_futura) == 1
    assert servico.con.execute("SELECT inspetor_pseudonimo FROM inspecoes WHERE id=?", (resultado.id,)).fetchone()[0] is None


def test_codigo_com_dado_pessoal_rejeitado():
    with pytest.raises(ValueError):
        lgpd.validar_codigo("João da Silva")


def test_painel_sem_inspetor_e_alerta_reincidencia(config_teste):
    detector = DetectorFalso([Deteccao("short", 0.95, 100, 100, 140, 130)])
    servico = ServicoInspecao(config_teste, detector=detector)
    for _ in range(4):
        resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(lote="L7", etapa="Corrosão/gravação"), "INSP-01")
        servico.decidir(resultado.id, "REPROVAR", "INSP-01")
    resumo_painel = painel.resumo(servico.con)
    assert resumo_painel["total_inspecoes"] == 4 and resumo_painel["taxa_reprovacao"] == 1.0
    assert "inspetor" not in str(resumo_painel).lower()
    alertas = painel.alertas_reincidencia(servico.con, 3, 0.2)
    assert alertas and alertas[0]["lote"] == "L7" and alertas[0]["etapa_origem"] == "Corrosão/gravação"


def test_curadoria_exporta_somente_aprovadas(config_teste, detector_padrao):
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    resultado = servico.inspecionar(png(placa_sintetica()), criar_metadados(), "INSP-01")
    servico.decidir(
        resultado.id,
        "REPROVAR",
        "INSP-01",
        descartadas=[1],
        adicionadas=[{"x1": 10, "y1": 10, "x2": 40, "y2": 40, "classe": "open_circuit"}],
    )
    pendentes = curadoria.listar(servico.con)
    assert len(pendentes) == 2
    # com pendência, nada é exportado
    curadoria.curar(servico.con, pendentes[0]["id"], True)
    assert curadoria.exportar_yolo(servico.con, servico.storage, config_teste.pasta_curadoria)["imagens"] == 0
    curadoria.curar(servico.con, pendentes[1]["id"], False)
    exportacao = curadoria.exportar_yolo(servico.con, servico.storage, config_teste.pasta_curadoria)
    assert exportacao["imagens"] == 1
    linhas = (config_teste.pasta_curadoria / "labels" / f"{resultado.id}.txt").read_text().split()
    assert linhas  # contém a caixa do YOLO mantida conforme a curadoria
    with pytest.raises(curadoria.ErroCuradoria):
        curadoria.curar(servico.con, pendentes[0]["id"], True)


def test_detector_anomalias(config_teste):
    imagens_normais = [placa_sintetica(indice) for indice in range(12)]
    detector_anomalias = DetectorAnomalias.ajustar(imagens_normais, "sint")
    assert not detector_anomalias.pontuar(placa_sintetica(99)).anomala
    resultado_anomalia = detector_anomalias.pontuar(placa_sintetica(99, defeito=True))
    assert resultado_anomalia.anomala
    x1, y1, x2, y2 = resultado_anomalia.regioes[0]
    assert x1 <= 330 <= x2 and y1 <= 300 <= y2
    detector_anomalias.salvar(config_teste.pasta_anomalia / "sint.npz")
    servico = ServicoInspecao(
        config_teste,
        detector=DetectorFalso([]),
        anomalias=RepositorioAnomalias(config_teste.pasta_anomalia),
    )
    metadados = criar_metadados()
    metadados.modelo_placa = "sint"
    resultado_inspecao = servico.inspecionar(png(placa_sintetica(5, defeito=True)), metadados, "INSP-01")
    assert resultado_inspecao.sugestao == "REVISAR" and resultado_inspecao.regioes_anomalia


def test_fora_do_contexto(config_teste, detector_padrao):
    config_teste.modelos_placa_validados = ("HRIPCB",)
    servico = ServicoInspecao(config_teste, detector=detector_padrao)
    metadados = criar_metadados()
    metadados.modelo_placa = "OUTRA"
    resultado = servico.inspecionar(png(placa_sintetica()), metadados, "INSP-01")
    assert resultado.fora_contexto and resultado.avisos


def test_placa_grande_usa_blocos(config_teste):
    import numpy as np
    from app.visao.detector import detectar_em_blocos

    class DetectorBloco(DetectorFalso):
        def detectar(self, bgr, conf_minima):
            self.chamadas.append(bgr.shape)
            return [Deteccao("short", 0.9, 10, 10, 30, 30)]

    detector_bloco = DetectorBloco()
    imagem_grande = np.zeros((1600, 3000, 3), np.uint8)
    deteccoes_blocos = detectar_em_blocos(detector_bloco, imagem_grande, 0.25, 600)
    assert all(shape[:2] == (600, 600) for shape in detector_bloco.chamadas) and len(detector_bloco.chamadas) > 10
    assert len(deteccoes_blocos) == len(detector_bloco.chamadas)  # caixas em posições distintas não são fundidas

    servico = ServicoInspecao(config_teste, detector=DetectorBloco())
    import cv2
    imagem_redimensionada = cv2.resize(placa_sintetica(), (3000, 1600))
    resultado = servico.inspecionar(png(imagem_redimensionada), criar_metadados(), "INSP-01")
    assert all(0 <= deteccao.x2 <= 600 and 0 <= deteccao.y2 <= 600 for deteccao in resultado.deteccoes)
    assert servico.storage.caminho(resultado.id, "exibicao").exists()
