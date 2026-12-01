"""Imagem anotada para o inspetor (Seção 7a).

Acessibilidade (Seção 12, risco daltonismo/baixa visão): cada marcação usa
CONTORNO GEOMÉTRICO + RÓTULO TEXTUAL numerado, nunca apenas cor:
  - defeito conhecido com confiança >= limiar: retângulo com linha contínua grossa;
  - defeito com confiança < limiar: retângulo tracejado;
  - anomalia: retângulo com cantos em "L" e rótulo "ANOMALIA".
O texto é desenhado sobre fundo sólido para manter contraste.
"""
from __future__ import annotations

import cv2
import numpy as np

from ..config import ROTULOS_PT
from .detector import Deteccao

PRETO = (0, 0, 0)
BRANCO = (255, 255, 255)
# Cores apenas como reforço; a informação está na forma e no texto.
COR_FORTE = (40, 40, 220)     # vermelho (BGR)
COR_FRACA = (0, 170, 255)     # laranja
COR_ANOM = (200, 60, 160)     # roxo

COMPRIMENTO_TRACO_PADRAO_PX = 8
COMPRIMENTO_MINIMO_CANTO_PX = 6
ESCALA_FONTE_ROTULO = 0.45
ESPESSURA_FONTE_ROTULO = 1
MARGEM_FUNDO_ROTULO_PX = 4
DESLOCAMENTO_VERTICAL_ROTULO_PX = 3
ESPESSURA_BORDA_CONTRASTE_DETECCAO = 4
ESPESSURA_BORDA_DETECCAO = 2
ESPESSURA_BORDA_CONTRASTE_ANOMALIA = 5
ESPESSURA_BORDA_ANOMALIA = 3


def _tracejado(
    imagem_bgr: np.ndarray,
    canto_superior_esquerdo: tuple[int, int],
    canto_inferior_direito: tuple[int, int],
    cor: tuple[int, int, int],
    espessura: int,
    comprimento_traco: int = COMPRIMENTO_TRACO_PADRAO_PX,
) -> None:
    x1, y1 = canto_superior_esquerdo
    x2, y2 = canto_inferior_direito
    arestas = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for inicio, fim in arestas:
        distancia = int(np.hypot(fim[0] - inicio[0], fim[1] - inicio[1]))
        for deslocamento in range(0, distancia, comprimento_traco * 2):
            fator_inicio = deslocamento / max(distancia, 1)
            fator_fim = min(deslocamento + comprimento_traco, distancia) / max(distancia, 1)
            ponto_inicio = (
                int(inicio[0] + (fim[0] - inicio[0]) * fator_inicio),
                int(inicio[1] + (fim[1] - inicio[1]) * fator_inicio),
            )
            ponto_fim = (
                int(inicio[0] + (fim[0] - inicio[0]) * fator_fim),
                int(inicio[1] + (fim[1] - inicio[1]) * fator_fim),
            )
            cv2.line(imagem_bgr, ponto_inicio, ponto_fim, cor, espessura, cv2.LINE_AA)


def _cantos(
    imagem_bgr: np.ndarray,
    canto_superior_esquerdo: tuple[int, int],
    canto_inferior_direito: tuple[int, int],
    cor: tuple[int, int, int],
    espessura: int,
) -> None:
    x1, y1 = canto_superior_esquerdo
    x2, y2 = canto_inferior_direito
    comprimento_canto = max(COMPRIMENTO_MINIMO_CANTO_PX, min(x2 - x1, y2 - y1) // 3)
    vertices = [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]
    for canto_x, canto_y, dir_x, dir_y in vertices:
        cv2.line(imagem_bgr, (canto_x, canto_y), (canto_x + dir_x * comprimento_canto, canto_y), cor, espessura, cv2.LINE_AA)
        cv2.line(imagem_bgr, (canto_x, canto_y), (canto_x, canto_y + dir_y * comprimento_canto), cor, espessura, cv2.LINE_AA)


def _rotulo(imagem_bgr: np.ndarray, texto: str, pos_x: int, pos_y: int, cor: tuple[int, int, int]) -> None:
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    (largura_texto, altura_texto), linha_base = cv2.getTextSize(
        texto, fonte, ESCALA_FONTE_ROTULO, ESPESSURA_FONTE_ROTULO
    )
    pos_y = max(pos_y, altura_texto + MARGEM_FUNDO_ROTULO_PX)
    pos_x = min(max(pos_x, 0), imagem_bgr.shape[1] - largura_texto - MARGEM_FUNDO_ROTULO_PX)
    cv2.rectangle(
        imagem_bgr,
        (pos_x, pos_y - altura_texto - MARGEM_FUNDO_ROTULO_PX),
        (pos_x + largura_texto + MARGEM_FUNDO_ROTULO_PX, pos_y + linha_base - 2),
        cor,
        -1,
    )
    cv2.putText(
        imagem_bgr,
        texto,
        (pos_x + 2, pos_y - 2),
        fonte,
        ESCALA_FONTE_ROTULO,
        BRANCO,
        ESPESSURA_FONTE_ROTULO,
        cv2.LINE_AA,
    )


def anotar(
    bgr: np.ndarray,
    deteccoes: list[Deteccao],
    regioes_anomalia: list[tuple[int, int, int, int]],
    limiar_revisar: float,
) -> np.ndarray:
    imagem_anotada = bgr.copy()
    indice_marcacao = 0
    for deteccao in deteccoes:
        indice_marcacao += 1
        canto_sup_esq = (int(deteccao.x1), int(deteccao.y1))
        canto_inf_dir = (int(deteccao.x2), int(deteccao.y2))
        alta_confianca = deteccao.confianca >= limiar_revisar
        cor_caixa = COR_FORTE if alta_confianca else COR_FRACA
        # borda preta por baixo garante contraste em qualquer fundo
        if alta_confianca:
            cv2.rectangle(imagem_anotada, canto_sup_esq, canto_inf_dir, PRETO, ESPESSURA_BORDA_CONTRASTE_DETECCAO, cv2.LINE_AA)
            cv2.rectangle(imagem_anotada, canto_sup_esq, canto_inf_dir, cor_caixa, ESPESSURA_BORDA_DETECCAO, cv2.LINE_AA)
        else:
            _tracejado(imagem_anotada, canto_sup_esq, canto_inf_dir, PRETO, ESPESSURA_BORDA_CONTRASTE_DETECCAO)
            _tracejado(imagem_anotada, canto_sup_esq, canto_inf_dir, cor_caixa, ESPESSURA_BORDA_DETECCAO)
        nome_legivel = ROTULOS_PT.get(deteccao.classe, deteccao.classe)
        _rotulo(
            imagem_anotada,
            f"{indice_marcacao}. {nome_legivel} {deteccao.confianca:.0%}",
            canto_sup_esq[0],
            canto_sup_esq[1] - DESLOCAMENTO_VERTICAL_ROTULO_PX,
            cor_caixa,
        )
    for x1, y1, x2, y2 in regioes_anomalia:
        indice_marcacao += 1
        _cantos(imagem_anotada, (x1, y1), (x2, y2), PRETO, ESPESSURA_BORDA_CONTRASTE_ANOMALIA)
        _cantos(imagem_anotada, (x1, y1), (x2, y2), COR_ANOM, ESPESSURA_BORDA_ANOMALIA)
        _rotulo(imagem_anotada, f"{indice_marcacao}. ANOMALIA", x1, y1 - DESLOCAMENTO_VERTICAL_ROTULO_PX, COR_ANOM)
    return imagem_anotada
