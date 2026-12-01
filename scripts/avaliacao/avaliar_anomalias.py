"""Seção 10, aspecto 2 – Taxa de detecção de anomalias nas categorias PCB1–PCB4 do VisA.

Para cada categoria: AUROC (nível de imagem), taxa de detecção das placas anômalas no limiar
calibrado, taxa de falso alarme nas placas normais de teste e acerto de região (a região apontada
toca a máscara do defeito). Também pode repetir com ruído (--ruido).

Uso:
  python scripts/avaliacao/avaliar_anomalias.py --visa datasets/VisA --categorias pcb1 pcb2 pcb3 pcb4
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import INTENSIDADE_RUIDO_PADRAO, RAIZ, aplicar_ruido, formatar_percentual, salvar_json  # noqa: E402
from _visa import auroc, particao  # noqa: E402

from app.config import carregar  # noqa: E402
from app.visao.anomaly import DetectorAnomalias, LIMIAR_SCORE_ANOMALO  # noqa: E402
from app.visao.preprocess import preparar  # noqa: E402


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visa", type=Path, required=True)
    parser.add_argument("--categorias", nargs="+", default=["pcb1", "pcb2", "pcb3", "pcb4"])
    parser.add_argument("--ruido", choices=("nenhum", "gaussiano", "sal_pimenta"), default="nenhum")
    parser.add_argument("--intensidade", type=float, default=INTENSIDADE_RUIDO_PADRAO)
    parser.add_argument("--limite", type=int, default=None, help="máx. de imagens de teste por categoria")
    parser.add_argument("--saida", type=Path, default=RAIZ / "resultados" / "anomalias.json")
    argumentos = parser.parse_args()

    resultados_por_categoria: dict = {}
    for categoria in argumentos.categorias:
        detector = DetectorAnomalias.carregar(configuracao.pasta_anomalia / f"{categoria.lower()}.npz")
        amostras_teste = (
            particao(argumentos.visa, categoria)["test"][: argumentos.limite]
            if argumentos.limite
            else particao(argumentos.visa, categoria)["test"]
        )
        scores, rotulos, acertos_regiao, anomalas_detectadas = [], [], 0, 0
        for indice, (caminho_imagem, rotulo, caminho_mascara) in enumerate(amostras_teste):
            imagem_bgr = cv2.imread(str(caminho_imagem))
            if imagem_bgr is None:
                continue
            if argumentos.ruido != "nenhum":
                imagem_bgr = aplicar_ruido(imagem_bgr, argumentos.ruido, argumentos.intensidade, semente=indice)
            resultado_anomalia = detector.pontuar(preparar(imagem_bgr, configuracao.tamanho_imagem).bgr)
            scores.append(resultado_anomalia.score)
            rotulos.append(rotulo)
            if rotulo == 1 and resultado_anomalia.anomala:
                anomalas_detectadas += 1
                if caminho_mascara is not None and Path(caminho_mascara).exists():
                    mascara_gray = cv2.imread(str(caminho_mascara), cv2.IMREAD_GRAYSCALE)
                    mascara_binaria = (
                        cv2.resize(
                            mascara_gray,
                            (configuracao.tamanho_imagem, configuracao.tamanho_imagem),
                            interpolation=cv2.INTER_NEAREST,
                        ) > 0
                    )
                    if any(mascara_binaria[y1:y2, x1:x2].any() for x1, y1, x2, y2 in resultado_anomalia.regioes):
                        acertos_regiao += 1
        vetor_scores, vetor_rotulos = np.array(scores), np.array(rotulos)
        total_anomalas, total_normais = int((vetor_rotulos == 1).sum()), int((vetor_rotulos == 0).sum())
        metricas_cat = {
            "imagens_teste": len(scores),
            "anomalas": total_anomalas,
            "normais": total_normais,
            "auroc": auroc(scores, rotulos),
            "taxa_deteccao": (
                float(((vetor_scores > LIMIAR_SCORE_ANOMALO) & (vetor_rotulos == 1)).sum() / total_anomalas)
                if total_anomalas
                else None
            ),
            "taxa_falso_alarme": (
                float(((vetor_scores > LIMIAR_SCORE_ANOMALO) & (vetor_rotulos == 0)).sum() / total_normais)
                if total_normais
                else None
            ),
            "acerto_regiao_entre_detectadas": acertos_regiao / anomalas_detectadas if anomalas_detectadas else None,
        }
        resultados_por_categoria[categoria] = metricas_cat
        print(
            f"[{categoria}] AUROC={formatar_percentual(metricas_cat['auroc'])} "
            f"detecção={formatar_percentual(metricas_cat['taxa_deteccao'])} "
            f"falso alarme={formatar_percentual(metricas_cat['taxa_falso_alarme'])} "
            f"região correta={formatar_percentual(metricas_cat['acerto_regiao_entre_detectadas'])}"
        )
    salvar_json(
        {"ruido": argumentos.ruido, "intensidade": argumentos.intensidade, "categorias": resultados_por_categoria},
        argumentos.saida,
    )


if __name__ == "__main__":
    main()
