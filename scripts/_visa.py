"""Leitura do dataset VisA (Zou et al., 2022), categorias PCB1–PCB4."""
from __future__ import annotations

import csv
import random
from pathlib import Path

PROPORCAO_TREINO_NORMAIS_VISA = 0.8
PESO_EMPATE_AUROC = 0.5


def particao(visa: Path, categoria: str, semente: int = 0) -> dict[str, list[tuple[Path, int, Path | None]]]:
    """Retorna {'train': [(img, rotulo, mascara)], 'test': [...]}; rótulo 1 = anomalia.

    Usa VisA/split_csv/1cls.csv (divisão oficial) quando existir; senão 80% das normais para treino.
    """
    visa = Path(visa)
    csv_oficial = visa / "split_csv" / "1cls.csv"
    particoes: dict[str, list[tuple[Path, int, Path | None]]] = {"train": [], "test": []}
    if csv_oficial.exists():
        with open(csv_oficial, newline="") as arquivo_csv:
            for registro in csv.DictReader(arquivo_csv):
                if registro["object"].lower() != categoria.lower():
                    continue
                caminho_mascara = visa / registro["mask"] if registro.get("mask") else None
                particoes[registro["split"]].append(
                    (visa / registro["image"], int(registro["label"] == "anomaly"), caminho_mascara)
                )
        return particoes
    pasta_dados = visa / categoria / "Data"
    imagens_normais = sorted((pasta_dados / "Images" / "Normal").glob("*"))
    imagens_anomalas = sorted((pasta_dados / "Images" / "Anomaly").glob("*"))
    random.Random(semente).shuffle(imagens_normais)
    indice_corte = int(len(imagens_normais) * PROPORCAO_TREINO_NORMAIS_VISA)
    particoes["train"] = [(caminho, 0, None) for caminho in imagens_normais[:indice_corte]]
    particoes["test"] = [(caminho, 0, None) for caminho in imagens_normais[indice_corte:]]
    for caminho_anomala in imagens_anomalas:
        caminho_mascara = pasta_dados / "Masks" / "Anomaly" / (caminho_anomala.stem + ".png")
        particoes["test"].append((caminho_anomala, 1, caminho_mascara if caminho_mascara.exists() else None))
    return particoes


def auroc(scores: list[float], rotulos: list[int]) -> float | None:
    scores_positivos = [score for score, rotulo in zip(scores, rotulos) if rotulo == 1]
    scores_negativos = [score for score, rotulo in zip(scores, rotulos) if rotulo == 0]
    if not scores_positivos or not scores_negativos:
        return None
    pares_ordenados_corretos = sum(
        (positivo > negativo) + PESO_EMPATE_AUROC * (positivo == negativo)
        for positivo in scores_positivos
        for negativo in scores_negativos
    )
    return pares_ordenados_corretos / (len(scores_positivos) * len(scores_negativos))
