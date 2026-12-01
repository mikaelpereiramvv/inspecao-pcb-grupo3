"""Bloco 2 – Pré-processamento (Figura 1 / Arquitetura v1).

- Redimensionamento para 600×600 px (padronização da Seção 8, componente 1)
- Normalização
- Verificação de integridade da imagem
- Ajuste de contraste usado no "Revisar – 1ª vez" (Decisão aberta 9.1)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

QUANTIDADE_CANAIS_BGR = 3
DIMENSAO_MINIMA_PX = 64
DESVIO_PADRAO_MINIMO_CONTEUDO = 2.0
ESCALA_NORMALIZACAO_8BITS = 255.0
CLAHE_LIMITE_CONTRASTE = 2.5
CLAHE_GRADE_BLOCOS = (8, 8)
TAMANHO_PADRAO_EXIBICAO_PX = 600


class ImagemInvalida(ValueError):
    """A imagem recebida não pode ser usada na inspeção."""


@dataclass
class ImagemPreparada:
    bgr: np.ndarray            # imagem 600×600 em BGR (uint8) usada pelos modelos e pela anotação
    escala_x: float            # fator para voltar as coordenadas à imagem original
    escala_y: float
    largura_original: int
    altura_original: int


def decodificar(conteudo: bytes) -> np.ndarray:
    """Decodifica bytes (JPEG/PNG/BMP) em matriz BGR, validando a integridade."""
    if not conteudo:
        raise ImagemInvalida("Arquivo vazio.")
    buffer_bytes = np.frombuffer(conteudo, dtype=np.uint8)
    imagem_bgr = cv2.imdecode(buffer_bytes, cv2.IMREAD_COLOR)
    if imagem_bgr is None:
        raise ImagemInvalida("Arquivo não é uma imagem válida ou está corrompido.")
    return imagem_bgr


def verificar_integridade(imagem_bgr: np.ndarray) -> None:
    if imagem_bgr.ndim != QUANTIDADE_CANAIS_BGR or imagem_bgr.shape[2] != QUANTIDADE_CANAIS_BGR:
        raise ImagemInvalida("A imagem deve ter 3 canais de cor.")
    altura, largura = imagem_bgr.shape[:2]
    if altura < DIMENSAO_MINIMA_PX or largura < DIMENSAO_MINIMA_PX:
        raise ImagemInvalida(f"Resolução muito baixa ({largura}×{altura}).")
    # Imagem praticamente uniforme (câmera tampada, quadro preto/branco)
    if float(imagem_bgr.std()) < DESVIO_PADRAO_MINIMO_CONTEUDO:
        raise ImagemInvalida("Imagem sem conteúdo (uniforme). Verifique câmera e iluminação.")


def preparar(imagem_bgr: np.ndarray, tamanho: int = TAMANHO_PADRAO_EXIBICAO_PX) -> ImagemPreparada:
    verificar_integridade(imagem_bgr)
    altura, largura = imagem_bgr.shape[:2]
    imagem_redimensionada = cv2.resize(imagem_bgr, (tamanho, tamanho), interpolation=cv2.INTER_AREA)
    return ImagemPreparada(
        bgr=imagem_redimensionada,
        escala_x=largura / tamanho,
        escala_y=altura / tamanho,
        largura_original=largura,
        altura_original=altura,
    )


def normalizar(imagem_bgr: np.ndarray) -> np.ndarray:
    """Retorna float32 em [0, 1] (usado pelo detector de anomalias)."""
    return imagem_bgr.astype(np.float32) / ESCALA_NORMALIZACAO_8BITS


def ajustar_contraste(imagem_bgr: np.ndarray) -> np.ndarray:
    """CLAHE no canal L (Lab). Usado no reprocessamento do 'Revisar – 1ª vez'."""
    imagem_lab = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2LAB)
    canal_luminancia, canal_a, canal_b = cv2.split(imagem_lab)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_LIMITE_CONTRASTE, tileGridSize=CLAHE_GRADE_BLOCOS)
    luminancia_equalizada = clahe.apply(canal_luminancia)
    return cv2.cvtColor(cv2.merge((luminancia_equalizada, canal_a, canal_b)), cv2.COLOR_LAB2BGR)


def codificar_png(imagem_bgr: np.ndarray) -> bytes:
    sucesso, buffer_png = cv2.imencode(".png", imagem_bgr)
    if not sucesso:
        raise RuntimeError("Falha ao codificar imagem.")
    return buffer_png.tobytes()
