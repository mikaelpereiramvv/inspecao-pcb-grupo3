"""Gera um mini-dataset SINTÉTICO no mesmo formato do HRIPCB (imagens + XML Pascal VOC).

SERVE APENAS PARA ENSAIAR O PIPELINE (conversão → divisão → treino → avaliação → teste com
voluntários) sem baixar os conjuntos reais. Métricas obtidas com ele NÃO valem como resultado
do projeto: a avaliação oficial usa HRIPCB e VisA (Seção 5).

Uso:  python scripts/demo/gerar_dados_sinteticos.py --saida datasets/sintetico
Gera: <saida>/inteiras/{images,Annotations}  (placas inteiras, nomes 01_short_01.jpg)
      <saida>/recortes/{images,Annotations}  (recortes 600×600, nomes 01_short_01_crop0.jpg)
      <saida>/normais/                       (placas sem defeito, p/ detector de anomalias)
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

CLASSES_HRIPCB = ["Missing_hole", "Mouse_bite", "Open_circuit", "Short", "Spur", "Spurious_copper"]
LARGURA_PLACA_PX = 1200
ALTURA_PLACA_PX = 900
TAMANHO_RECORTE_PX = 600
METADE_RECORTE_PX = TAMANHO_RECORTE_PX // 2
QUALIDADE_JPEG_PADRAO = 95
COR_COBRE_BGR = (70, 175, 205)
COR_SOLDA_BGR = (205, 205, 205)
COR_FURO_BGR = (25, 25, 25)
RAIO_ANEL_FURO_PX = 11
RAIO_CENTRO_FURO_PX = 5


def placa_base(
    gerador_aleatorio: random.Random,
    largura: int,
    altura: int,
    template: int,
):
    rng_template = random.Random(template)
    cor_fundo = (35 + rng_template.randint(0, 15), 105 + rng_template.randint(0, 20), 30)
    imagem_bgr = np.full((altura, largura, 3), cor_fundo, np.uint8)
    trilhas, furos = [], []
    for pos_y in range(50 + rng_template.randint(0, 20), altura - 40, 70 + rng_template.randint(0, 20)):
        inicio_x = rng_template.randint(20, 120)
        fim_x = largura - rng_template.randint(20, 120)
        cv2.line(imagem_bgr, (inicio_x, pos_y), (fim_x, pos_y), COR_COBRE_BGR, 8)
        trilhas.append((inicio_x, pos_y, fim_x))
    for pos_x in range(70, largura - 40, 90):
        for pos_y in range(85, altura - 40, 140):
            cv2.circle(imagem_bgr, (pos_x, pos_y), RAIO_ANEL_FURO_PX, COR_SOLDA_BGR, -1)
            cv2.circle(imagem_bgr, (pos_x, pos_y), RAIO_CENTRO_FURO_PX, COR_FURO_BGR, -1)
            furos.append((pos_x, pos_y))
    ruido = np.random.default_rng(gerador_aleatorio.randint(0, 10**6)).integers(-4, 5, imagem_bgr.shape)
    return np.clip(imagem_bgr.astype(np.int16) + ruido, 0, 255).astype(np.uint8), trilhas, furos


def inserir_defeito(imagem_bgr, classe: str, trilhas, furos, gerador_aleatorio: random.Random):
    cor_fundo = tuple(int(canal) for canal in imagem_bgr[5, 5])
    if classe == "Missing_hole":
        pos_x, pos_y = gerador_aleatorio.choice(furos)
        cv2.circle(imagem_bgr, (pos_x, pos_y), RAIO_CENTRO_FURO_PX, COR_SOLDA_BGR, -1)
        return pos_x - 13, pos_y - 13, pos_x + 13, pos_y + 13
    inicio_x, pos_y, fim_x = gerador_aleatorio.choice(trilhas)
    pos_x = gerador_aleatorio.randint(inicio_x + 40, fim_x - 40)
    if classe == "Open_circuit":
        cv2.rectangle(imagem_bgr, (pos_x, pos_y - 5), (pos_x + 7, pos_y + 5), cor_fundo, -1)
        return pos_x - 6, pos_y - 10, pos_x + 13, pos_y + 10
    if classe == "Mouse_bite":
        for passo in range(3):
            cv2.circle(imagem_bgr, (pos_x + 5 * passo, pos_y - 4), 2, cor_fundo, -1)
        return pos_x - 6, pos_y - 10, pos_x + 18, pos_y + 6
    if classe == "Spur":
        cv2.line(imagem_bgr, (pos_x, pos_y), (pos_x + 6, pos_y - 14), COR_COBRE_BGR, 3)
        return pos_x - 5, pos_y - 19, pos_x + 11, pos_y + 4
    if classe == "Spurious_copper":
        cv2.circle(imagem_bgr, (pos_x, pos_y - 24), 6, COR_COBRE_BGR, -1)
        return pos_x - 9, pos_y - 33, pos_x + 9, pos_y - 15
    if classe == "Short":
        cv2.line(imagem_bgr, (pos_x, pos_y), (pos_x, pos_y + 30), COR_COBRE_BGR, 4)
        return pos_x - 7, pos_y - 4, pos_x + 7, pos_y + 34
    raise ValueError(classe)


def xml_voc(nome: str, largura: int, altura: int, objetos: list) -> str:
    xml_conteudo = f"<annotation><filename>{nome}</filename><size><width>{largura}</width><height>{altura}</height><depth>3</depth></size>"
    for classe, (x1, y1, x2, y2) in objetos:
        xml_conteudo += (
            f"<object><name>{classe}</name><bndbox><xmin>{int(x1)}</xmin><ymin>{int(y1)}</ymin>"
            f"<xmax>{int(x2)}</xmax><ymax>{int(y2)}</ymax></bndbox></object>"
        )
    return xml_conteudo + "</annotation>"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--templates", type=int, default=4)
    parser.add_argument("--por-classe", type=int, default=4, help="placas por (template, classe)")
    parser.add_argument("--normais", type=int, default=30)
    parser.add_argument("--semente", type=int, default=0)
    argumentos = parser.parse_args()
    gerador_aleatorio = random.Random(argumentos.semente)

    for subpasta in ("inteiras/images", "inteiras/Annotations", "recortes/images", "recortes/Annotations", "normais"):
        (argumentos.saida / subpasta).mkdir(parents=True, exist_ok=True)
    total_inteiras = total_recortes = 0
    for indice_template in range(1, argumentos.templates + 1):
        for classe in CLASSES_HRIPCB:
            for indice_amostra in range(1, argumentos.por_classe + 1):
                imagem_bgr, trilhas, furos = placa_base(
                    gerador_aleatorio, LARGURA_PLACA_PX, ALTURA_PLACA_PX, indice_template
                )
                objetos = [
                    (classe, inserir_defeito(imagem_bgr, classe, trilhas, furos, gerador_aleatorio))
                    for _ in range(gerador_aleatorio.randint(2, 4))
                ]
                nome_placa = f"{indice_template:02d}_{classe.lower()}_{indice_amostra:02d}"
                cv2.imwrite(
                    str(argumentos.saida / "inteiras/images" / f"{nome_placa}.jpg"),
                    imagem_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG_PADRAO],
                )
                (argumentos.saida / "inteiras/Annotations" / f"{nome_placa}.xml").write_text(
                    xml_voc(nome_placa, LARGURA_PLACA_PX, ALTURA_PLACA_PX, objetos), encoding="utf-8"
                )
                total_inteiras += 1
                for indice_recorte, (_, (x1, y1, x2, y2)) in enumerate(objetos):
                    centro_x = int(
                        min(
                            max((x1 + x2) / 2 + gerador_aleatorio.randint(-150, 150), METADE_RECORTE_PX),
                            LARGURA_PLACA_PX - METADE_RECORTE_PX,
                        )
                    )
                    centro_y = int(
                        min(
                            max((y1 + y2) / 2 + gerador_aleatorio.randint(-150, 150), METADE_RECORTE_PX),
                            ALTURA_PLACA_PX - METADE_RECORTE_PX,
                        )
                    )
                    origem_x, origem_y = centro_x - METADE_RECORTE_PX, centro_y - METADE_RECORTE_PX
                    recorte = imagem_bgr[origem_y:origem_y + TAMANHO_RECORTE_PX, origem_x:origem_x + TAMANHO_RECORTE_PX]
                    objetos_no_recorte = [
                        (cls_obj, (bx1 - origem_x, by1 - origem_y, bx2 - origem_x, by2 - origem_y))
                        for cls_obj, (bx1, by1, bx2, by2) in objetos
                        if bx1 >= origem_x
                        and by1 >= origem_y
                        and bx2 <= origem_x + TAMANHO_RECORTE_PX
                        and by2 <= origem_y + TAMANHO_RECORTE_PX
                    ]
                    nome_recorte = f"{nome_placa}_crop{indice_recorte}"
                    cv2.imwrite(
                        str(argumentos.saida / "recortes/images" / f"{nome_recorte}.jpg"),
                        recorte,
                        [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG_PADRAO],
                    )
                    (argumentos.saida / "recortes/Annotations" / f"{nome_recorte}.xml").write_text(
                        xml_voc(nome_recorte, TAMANHO_RECORTE_PX, TAMANHO_RECORTE_PX, objetos_no_recorte),
                        encoding="utf-8",
                    )
                    total_recortes += 1
    for indice_normal in range(argumentos.normais):
        imagem_normal, _, _ = placa_base(gerador_aleatorio, LARGURA_PLACA_PX, ALTURA_PLACA_PX, 1)
        cv2.imwrite(str(argumentos.saida / "normais" / f"normal_{indice_normal:03d}.png"), imagem_normal)
    print(
        f"{total_inteiras} placas inteiras, {total_recortes} recortes e {argumentos.normais} placas normais "
        f"em {argumentos.saida} (DADOS SINTÉTICOS)"
    )


if __name__ == "__main__":
    main()
