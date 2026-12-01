import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Config  # noqa: E402
from app.visao.detector import Deteccao, DetectorIndisponivel  # noqa: E402

TAMANHO_PLACA_TESTE_PX = 600


def placa_sintetica(semente: int = 0, defeito: bool = False, tamanho: int = TAMANHO_PLACA_TESTE_PX) -> np.ndarray:
    """Placa verde com trilhas e furos regulares; o 'defeito' é uma mancha de cobre espúrio."""
    gerador_aleatorio = np.random.default_rng(semente)
    imagem_bgr = np.full((tamanho, tamanho, 3), (40, 110, 30), np.uint8)
    for pos_y in range(60, tamanho, 80):
        cv2.line(imagem_bgr, (30, pos_y), (tamanho - 30, pos_y), (60, 170, 200), 6)
    for pos_x in range(60, tamanho, 80):
        for pos_y in range(60, tamanho, 80):
            cv2.circle(imagem_bgr, (pos_x, pos_y), 9, (200, 200, 200), -1)
            cv2.circle(imagem_bgr, (pos_x, pos_y), 4, (20, 20, 20), -1)
    imagem_bgr = np.clip(imagem_bgr.astype(np.int16) + gerador_aleatorio.integers(-3, 4, imagem_bgr.shape), 0, 255).astype(np.uint8)
    if defeito:
        cv2.ellipse(imagem_bgr, (330, 300), (25, 14), 30, 0, 360, (60, 170, 200), -1)
    return imagem_bgr


def png(imagem_bgr: np.ndarray) -> bytes:
    return cv2.imencode(".png", imagem_bgr)[1].tobytes()


class DetectorFalso:
    def __init__(self, deteccoes=None, disponivel: bool = True):
        self._deteccoes = deteccoes if deteccoes is not None else []
        self._disponivel = disponivel
        self.chamadas = []

    @property
    def disponivel(self) -> bool:
        return self._disponivel

    motivo_indisponivel = "modelo de teste indisponível"

    def detectar(self, bgr, conf_minima):
        self.chamadas.append(conf_minima)
        if not self._disponivel:
            raise DetectorIndisponivel(self.motivo_indisponivel)
        return [deteccao for deteccao in self._deteccoes if deteccao.confianca >= conf_minima]


@pytest.fixture
def config_teste(tmp_path):
    configuracao = Config()
    configuracao.banco = tmp_path / "t.db"
    configuracao.pasta_imagens = tmp_path / "img"
    configuracao.pasta_anomalia = tmp_path / "anom"
    configuracao.pasta_curadoria = tmp_path / "cur"
    configuracao.pasta_datasets = tmp_path / "datasets"
    configuracao.pasta_treino_runs = tmp_path / "runs"
    configuracao.pasta_normais_treino = tmp_path / "normais"
    configuracao.pasta_resultados = tmp_path / "resultados"
    configuracao.pesos_yolo = tmp_path / "modelos" / "yolo_pcb.pt"
    configuracao.segredo_pseudonimo = "segredo-teste"
    configuracao.modelos_placa_validados = ()
    return configuracao


@pytest.fixture
def detector_padrao():
    return DetectorFalso([
        Deteccao("short", 0.91, 100, 100, 140, 130),
        Deteccao("spur", 0.45, 300, 300, 330, 320),
    ])
