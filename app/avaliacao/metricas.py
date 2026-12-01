"""Métricas da Estratégia de Avaliação (Seção 10, aspecto 1 e 2).

Sensibilidade (recall), precisão, mAP@50 e mAP@50:95 por classe.
Obs.: o documento escreve "mAP@50-90"; a métrica padrão da literatura (COCO e
Ultralytics, usada por Mitoso e Melo, 2025) é mAP@50:95, adotada aqui.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LIMIARES_IOU = np.round(np.arange(0.5, 0.96, 0.05), 2)
NUM_PONTOS_INTERPOLACAO_COCO = 101
IOU_OPERACAO_PADRAO = 0.5
EPSILON_DIVISAO = 1e-9
META_RECALL_TECNICO = 0.90
META_PRECISAO_TECNICA = 0.70
META_LATENCIA_MAX_S = 5.0


@dataclass
class Caixa:
    classe: str
    x1: float
    y1: float
    x2: float
    y2: float
    confianca: float = 1.0


def iou(primeira: Caixa, segunda: Caixa) -> float:
    x1, y1 = max(primeira.x1, segunda.x1), max(primeira.y1, segunda.y1)
    x2, y2 = min(primeira.x2, segunda.x2), min(primeira.y2, segunda.y2)
    intersecao = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_primeira = (primeira.x2 - primeira.x1) * (primeira.y2 - primeira.y1)
    area_segunda = (segunda.x2 - segunda.x1) * (segunda.y2 - segunda.y1)
    area_uniao = area_primeira + area_segunda - intersecao
    return intersecao / area_uniao if area_uniao > 0 else 0.0


def ler_rotulos_yolo(caminho, largura: int, altura: int, classes: list[str]) -> list[Caixa]:
    caixas: list[Caixa] = []
    try:
        texto = open(caminho, encoding="utf-8").read()
    except FileNotFoundError:
        return caixas
    for linha in texto.splitlines():
        partes = linha.split()
        if len(partes) < 5:
            continue
        indice_classe = int(partes[0])
        centro_x, centro_y, largura_norm, altura_norm = map(float, partes[1:5])
        caixas.append(
            Caixa(
                classes[indice_classe],
                (centro_x - largura_norm / 2) * largura,
                (centro_y - altura_norm / 2) * altura,
                (centro_x + largura_norm / 2) * largura,
                (centro_y + altura_norm / 2) * altura,
            )
        )
    return caixas


def _casar(caixas_gabarito: list[Caixa], caixas_preditas: list[Caixa], limiar_iou: float) -> tuple[list[bool], int]:
    """Casamento guloso por confiança (mesma classe). Retorna acerto de cada predição e nº de GTs."""
    gabaritos_usados = [False] * len(caixas_gabarito)
    acertos: list[bool] = []
    for predicao in sorted(caixas_preditas, key=lambda caixa: caixa.confianca, reverse=True):
        melhor_iou, melhor_indice = 0.0, -1
        for indice, gabarito in enumerate(caixas_gabarito):
            if gabaritos_usados[indice] or gabarito.classe != predicao.classe:
                continue
            valor_iou = iou(predicao, gabarito)
            if valor_iou > melhor_iou:
                melhor_iou, melhor_indice = valor_iou, indice
        if melhor_indice >= 0 and melhor_iou >= limiar_iou:
            gabaritos_usados[melhor_indice] = True
            acertos.append(True)
        else:
            acertos.append(False)
    return acertos, len(caixas_gabarito)


def average_precision(confs: list[float], acertos: list[bool], n_gt: int) -> float:
    """AP com interpolação de 101 pontos (COCO)."""
    if n_gt == 0:
        return float("nan")
    if not confs:
        return 0.0
    ordem_decrescente = np.argsort(-np.asarray(confs))
    verdadeiros_positivos = np.asarray(acertos, dtype=float)[ordem_decrescente]
    vp_acumulados = np.cumsum(verdadeiros_positivos)
    fp_acumulados = np.cumsum(1 - verdadeiros_positivos)
    curva_recall = vp_acumulados / n_gt
    curva_precisao = vp_acumulados / np.maximum(vp_acumulados + fp_acumulados, EPSILON_DIVISAO)
    curva_precisao = np.maximum.accumulate(curva_precisao[::-1])[::-1]
    pontos_recall = np.linspace(0, 1, NUM_PONTOS_INTERPOLACAO_COCO)
    indices_interpolacao = np.searchsorted(curva_recall, pontos_recall, side="left")
    return float(
        np.mean([curva_precisao[indice] if indice < len(curva_precisao) else 0.0 for indice in indices_interpolacao])
    )


def avaliar(amostras: list[tuple[list[Caixa], list[Caixa]]], classes: list[str], conf_operacao: float) -> dict:
    """amostras = [(gabarito, predições), ...] por imagem.

    - recall/precisão: no limiar de confiança de operação, IoU ≥ 0,5
    - AP50 / AP50:95: sobre todas as predições (curva completa)
    """
    resultado: dict = {"por_classe": {}, "conf_operacao": conf_operacao}
    total_vp = total_fp = total_gabarito = 0
    lista_ap50: list[float] = []
    lista_ap50_95: list[float] = []
    for classe in classes:
        confs_por_iou: dict[float, tuple[list[float], list[bool]]] = {limiar: ([], []) for limiar in LIMIARES_IOU}
        qtd_gabarito = 0
        verdadeiros_positivos = falsos_positivos = 0
        for caixas_gabarito, caixas_preditas in amostras:
            gabarito_classe = [caixa for caixa in caixas_gabarito if caixa.classe == classe]
            predicoes_classe = [caixa for caixa in caixas_preditas if caixa.classe == classe]
            qtd_gabarito += len(gabarito_classe)
            for limiar in LIMIARES_IOU:
                acertos, _ = _casar(gabarito_classe, predicoes_classe, float(limiar))
                predicoes_ordenadas = sorted(predicoes_classe, key=lambda caixa: caixa.confianca, reverse=True)
                confs_por_iou[limiar][0].extend(caixa.confianca for caixa in predicoes_ordenadas)
                confs_por_iou[limiar][1].extend(acertos)
            predicoes_operacao = [caixa for caixa in predicoes_classe if caixa.confianca >= conf_operacao]
            acertos_operacao, _ = _casar(gabarito_classe, predicoes_operacao, IOU_OPERACAO_PADRAO)
            verdadeiros_positivos += sum(acertos_operacao)
            falsos_positivos += len(acertos_operacao) - sum(acertos_operacao)
        aps_por_iou = [average_precision(*confs_por_iou[limiar], qtd_gabarito) for limiar in LIMIARES_IOU]
        ap50 = aps_por_iou[0]
        ap50_95 = float(np.nanmean(aps_por_iou)) if qtd_gabarito else float("nan")
        resultado["por_classe"][classe] = {
            "gabarito": qtd_gabarito,
            "vp": verdadeiros_positivos,
            "fp": falsos_positivos,
            "fn": qtd_gabarito - verdadeiros_positivos,
            "recall": verdadeiros_positivos / qtd_gabarito if qtd_gabarito else None,
            "precisao": (
                verdadeiros_positivos / (verdadeiros_positivos + falsos_positivos)
                if (verdadeiros_positivos + falsos_positivos)
                else None
            ),
            "ap50": ap50,
            "ap50_95": ap50_95,
        }
        if qtd_gabarito:
            lista_ap50.append(ap50)
            lista_ap50_95.append(ap50_95)
        total_vp += verdadeiros_positivos
        total_fp += falsos_positivos
        total_gabarito += qtd_gabarito
    resultado["geral"] = {
        "gabarito": total_gabarito,
        "vp": total_vp,
        "fp": total_fp,
        "fn": total_gabarito - total_vp,
        "recall": total_vp / total_gabarito if total_gabarito else None,
        "precisao": total_vp / (total_vp + total_fp) if (total_vp + total_fp) else None,
        "map50": float(np.mean(lista_ap50)) if lista_ap50 else None,
        "map50_95": float(np.mean(lista_ap50_95)) if lista_ap50_95 else None,
    }
    return resultado


def criterios(res: dict, latencia_media_s: float | None = None) -> dict:
    """Critérios de sucesso 1–3 propostos pelo grupo (Seção 11)."""
    metricas_gerais = res["geral"]
    saida = {
        "C1_recall_>=_90%": None if metricas_gerais["recall"] is None else metricas_gerais["recall"] >= META_RECALL_TECNICO,
        "C2_precisao_>=_70%": None if metricas_gerais["precisao"] is None else metricas_gerais["precisao"] >= META_PRECISAO_TECNICA,
    }
    if latencia_media_s is not None:
        saida["C3_latencia_<_5s"] = latencia_media_s < META_LATENCIA_MAX_S
    return saida
