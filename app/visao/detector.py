"""Bloco 2 – Detector de Defeitos Conhecidos (YOLO).

Localiza (bounding boxes) e classifica os 6 tipos de defeito do HRIPCB e
calcula o nível de confiança. Entrada: imagem pré-processada. Saída: caixas,
classe e confiança (Seção 8, componente 2).

A variante exata do YOLO é decisão aberta (Seção 9.1): qualquer peso treinado
com a biblioteca Ultralytics (YOLOv10s, YOLOv8n, YOLO11s...) é aceito. O
script `scripts/treino/treinar_yolo.py` gera esse peso.
"""
from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from ..config import CLASSES

TAMANHO_BLOCO_PADRAO_PX = 600
ARREDONDAMENTO_COORDENADAS = 1
ARREDONDAMENTO_CONFIANCA = 4
IOU_MAXIMO_NMS_PADRAO = 0.5
SOBREPOSICAO_BLOCOS_PADRAO = 0.2


class DetectorIndisponivel(RuntimeError):
    """Modelo ausente ou falhou. A interface entra em contingência manual (Seção 12)."""


@dataclass
class Deteccao:
    classe: str
    confianca: float
    x1: float
    y1: float
    x2: float
    y2: float
    origem: str = "yolo"  # "yolo", "anomalia" ou "inspetor" (correção humana)

    @property
    def centro(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def to_dict(self) -> dict:
        dados = asdict(self)
        dados["confianca"] = round(float(self.confianca), ARREDONDAMENTO_CONFIANCA)
        for chave in ("x1", "y1", "x2", "y2"):
            dados[chave] = round(float(dados[chave]), ARREDONDAMENTO_COORDENADAS)
        return dados

    @classmethod
    def from_dict(cls, dados: dict) -> "Deteccao":
        return cls(
            classe=str(dados["classe"]),
            confianca=float(dados.get("confianca", 1.0)),
            x1=float(dados["x1"]),
            y1=float(dados["y1"]),
            x2=float(dados["x2"]),
            y2=float(dados["y2"]),
            origem=str(dados.get("origem", "yolo")),
        )


class DetectorDefeitos(Protocol):
    def detectar(self, bgr: np.ndarray, conf_minima: float) -> list[Deteccao]: ...

    @property
    def disponivel(self) -> bool: ...


class DetectorYOLO:
    """Adaptador para modelos Ultralytics. Carregamento preguiçoso e thread-safe."""

    def __init__(self, pesos: Path, tamanho: int = TAMANHO_BLOCO_PADRAO_PX, dispositivo: str | None = None):
        self.pesos = Path(pesos)
        self.tamanho = tamanho
        self.dispositivo = dispositivo
        self._modelo = None
        self._erro: str | None = None
        self._lock = threading.Lock()

    def _carregar(self):
        if self._modelo is not None:
            return self._modelo
        with self._lock:
            if self._modelo is not None:
                return self._modelo
            if not self.pesos.exists():
                self._erro = f"Pesos do modelo não encontrados em {self.pesos}"
                raise DetectorIndisponivel(self._erro)
            try:
                from ultralytics import YOLO  # import tardio: dependência pesada
            except ImportError as erro_import:  # pragma: no cover - depende do ambiente
                self._erro = "Biblioteca 'ultralytics' não instalada (veja requirements-ml.txt)"
                raise DetectorIndisponivel(self._erro) from erro_import
            self._modelo = YOLO(str(self.pesos))
            return self._modelo

    @property
    def disponivel(self) -> bool:
        try:
            self._carregar()
            return True
        except DetectorIndisponivel:
            return False

    @property
    def motivo_indisponivel(self) -> str | None:
        return self._erro

    def recarregar(self) -> bool:
        """Descarta o modelo em memória e tenta carregar os pesos novamente do disco."""
        with self._lock:
            self._modelo = None
            self._erro = None
        return self.disponivel

    def detectar(self, bgr: np.ndarray, conf_minima: float) -> list[Deteccao]:
        modelo = self._carregar()
        try:
            resultados = modelo.predict(
                bgr, imgsz=self.tamanho, conf=conf_minima, verbose=False, device=self.dispositivo
            )
        except Exception as erro_inferencia:  # pragma: no cover
            raise DetectorIndisponivel(f"Falha na inferência: {erro_inferencia}") from erro_inferencia
        deteccoes: list[Deteccao] = []
        nomes_classes = getattr(modelo, "names", None) or dict(enumerate(CLASSES))
        for resultado in resultados:
            if resultado.boxes is None:
                continue
            caixas_xyxy = resultado.boxes.xyxy.cpu().numpy()
            confiancas = resultado.boxes.conf.cpu().numpy()
            indices_classe = resultado.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), confianca, indice_classe in zip(caixas_xyxy, confiancas, indices_classe):
                nome_classe = (
                    str(nomes_classes.get(int(indice_classe), indice_classe))
                    if isinstance(nomes_classes, dict)
                    else str(nomes_classes[int(indice_classe)])
                )
                deteccoes.append(Deteccao(nome_classe, float(confianca), float(x1), float(y1), float(x2), float(y2)))
        deteccoes.sort(key=lambda deteccao: deteccao.confianca, reverse=True)
        return deteccoes


# ---------------------------------------------------------------------------
# Inferência em blocos (placas inteiras de alta resolução)
# ---------------------------------------------------------------------------
# As placas inteiras do HRIPCB têm ~3000×1600 px e defeitos de poucos pixels.
# Reduzir a placa inteira para 600×600 apagaria esses defeitos, então a placa
# é percorrida em blocos de 600×600 na resolução original (mesmo tamanho dos
# recortes de treino de Mitoso e Melo, 2025) e as caixas são unidas por NMS.

def _iou(primeira: Deteccao, segunda: Deteccao) -> float:
    x1, y1 = max(primeira.x1, segunda.x1), max(primeira.y1, segunda.y1)
    x2, y2 = min(primeira.x2, segunda.x2), min(primeira.y2, segunda.y2)
    intersecao = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_primeira = (primeira.x2 - primeira.x1) * (primeira.y2 - primeira.y1)
    area_segunda = (segunda.x2 - segunda.x1) * (segunda.y2 - segunda.y1)
    area_uniao = area_primeira + area_segunda - intersecao
    return intersecao / area_uniao if area_uniao > 0 else 0.0


def nms(deteccoes: list[Deteccao], iou_max: float = IOU_MAXIMO_NMS_PADRAO) -> list[Deteccao]:
    mantidas: list[Deteccao] = []
    for deteccao in sorted(deteccoes, key=lambda item: item.confianca, reverse=True):
        if all(deteccao.classe != mantida.classe or _iou(deteccao, mantida) < iou_max for mantida in mantidas):
            mantidas.append(deteccao)
    return mantidas


def posicoes_blocos(total: int, bloco: int, passo: int) -> list[int]:
    if total <= bloco:
        return [0]
    posicoes = list(range(0, total - bloco + 1, passo))
    if posicoes[-1] != total - bloco:
        posicoes.append(total - bloco)
    return posicoes


def detectar_em_blocos(
    detector: DetectorDefeitos,
    bgr: np.ndarray,
    conf_minima: float,
    bloco: int = TAMANHO_BLOCO_PADRAO_PX,
    sobreposicao: float = SOBREPOSICAO_BLOCOS_PADRAO,
) -> list[Deteccao]:
    """Detecta na resolução original, em blocos com sobreposição. Coordenadas na imagem original."""
    altura, largura = bgr.shape[:2]
    if altura <= bloco and largura <= bloco:
        return detector.detectar(bgr, conf_minima)
    passo = max(1, int(bloco * (1 - sobreposicao)))
    deteccoes_acumuladas: list[Deteccao] = []
    for origem_y in posicoes_blocos(altura, bloco, passo):
        for origem_x in posicoes_blocos(largura, bloco, passo):
            recorte = bgr[origem_y:origem_y + bloco, origem_x:origem_x + bloco]
            for deteccao in detector.detectar(np.ascontiguousarray(recorte), conf_minima):
                deteccoes_acumuladas.append(
                    Deteccao(
                        deteccao.classe,
                        deteccao.confianca,
                        deteccao.x1 + origem_x,
                        deteccao.y1 + origem_y,
                        deteccao.x2 + origem_x,
                        deteccao.y2 + origem_y,
                        deteccao.origem,
                    )
                )
    return nms(deteccoes_acumuladas)
