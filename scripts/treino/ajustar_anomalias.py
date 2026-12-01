"""Ajusta o detector de anomalias com placas CONFORMES (Seção 8, componente 3).

Protótipo: imagens normais de treino das categorias PCB1–PCB4 do VisA.
Fábrica: amostras de placas aprovadas e validadas pelo Técnico de Qualidade (risco de contaminação, Seção 5).

Uso:
  python scripts/treino/ajustar_anomalias.py --visa datasets/VisA --categorias pcb1 pcb2 pcb3 pcb4
  python scripts/treino/ajustar_anomalias.py --pasta-normais fotos_aprovadas/ --modelo-placa MINHA_PLACA
Gera modelos/anomalia/<modelo>.npz (o nome deve coincidir com o "modelo da placa" informado na inspeção).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import listar_imagens  # noqa: E402
from _visa import particao  # noqa: E402

from app.config import carregar  # noqa: E402
from app.visao.anomaly import DetectorAnomalias  # noqa: E402
from app.visao.preprocess import preparar  # noqa: E402

MAX_NORMAIS_PADRAO = 200


def carregar_imgs(caminhos: list[Path], tamanho: int):
    imagens_preparadas = []
    for caminho in caminhos:
        imagem_bgr = cv2.imread(str(caminho))
        if imagem_bgr is not None:
            imagens_preparadas.append(preparar(imagem_bgr, tamanho).bgr)
    return imagens_preparadas


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--visa", type=Path)
    parser.add_argument("--categorias", nargs="+", default=["pcb1", "pcb2", "pcb3", "pcb4"])
    parser.add_argument("--pasta-normais", type=Path)
    parser.add_argument("--modelo-placa")
    parser.add_argument("--max-normais", type=int, default=MAX_NORMAIS_PADRAO, help="limita a memória/tempo de inferência")
    parser.add_argument("--saida", type=Path, default=configuracao.pasta_anomalia)
    argumentos = parser.parse_args()

    trabalhos: list[tuple[str, list[Path]]] = []
    if argumentos.visa:
        for categoria in argumentos.categorias:
            imagens_normais = [
                caminho for caminho, rotulo, _ in particao(argumentos.visa, categoria)["train"] if rotulo == 0
            ]
            trabalhos.append((categoria, imagens_normais))
    elif argumentos.pasta_normais and argumentos.modelo_placa:
        trabalhos.append((argumentos.modelo_placa, listar_imagens(argumentos.pasta_normais)))
    else:
        parser.error("informe --visa ou (--pasta-normais e --modelo-placa)")

    for nome_modelo, caminhos in trabalhos:
        random.Random(0).shuffle(caminhos)
        imagens_treino = carregar_imgs(caminhos[: argumentos.max_normais], configuracao.tamanho_imagem)
        print(f"[{nome_modelo}] ajustando com {len(imagens_treino)} placas conformes…")
        detector_anomalias = DetectorAnomalias.ajustar(imagens_treino, nome_modelo)
        destino = argumentos.saida / f"{nome_modelo.lower()}.npz"
        detector_anomalias.salvar(destino)
        print(f"[{nome_modelo}] limiar calibrado={detector_anomalias.limiar:.3f} → {destino}")


if __name__ == "__main__":
    main()
