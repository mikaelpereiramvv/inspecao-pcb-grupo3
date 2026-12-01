"""Converte anotações Pascal VOC (HRIPCB / conjunto ampliado de Mitoso e Melo, 2025) para o formato YOLO.

Seção 5: "caixas delimitadoras já presentes nos conjuntos públicos (convertidas de Pascal VOC para formato YOLO)".

Uso:
  python scripts/dados/converter_voc_para_yolo.py --imagens PCB_DATASET/images --anotacoes PCB_DATASET/Annotations \
         --saida datasets/hripcb_yolo/todas
Cria <saida>/images/... e <saida>/labels/... preservando a estrutura de subpastas.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import listar_imagens  # noqa: E402

from app.servicos.treinamento import _vincular_ou_copiar, converter_voc_xml  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagens", required=True, type=Path)
    parser.add_argument("--anotacoes", required=True, type=Path)
    parser.add_argument("--saida", required=True, type=Path)
    parser.add_argument("--mover", action="store_true", help="cria hardlink/vínculo em vez de duplicar as imagens")
    argumentos = parser.parse_args()

    xmls_por_nome = {caminho_xml.stem: caminho_xml for caminho_xml in argumentos.anotacoes.rglob("*.xml")}
    sem_xml, total_caixas, total_imagens = 0, 0, 0
    for caminho_imagem in listar_imagens(argumentos.imagens):
        caminho_xml = xmls_por_nome.get(caminho_imagem.stem)
        if caminho_xml is None:
            sem_xml += 1
            continue
        linhas_yolo, _, _ = converter_voc_xml(caminho_xml)
        caminho_relativo = caminho_imagem.relative_to(argumentos.imagens)
        destino_imagem = argumentos.saida / "images" / caminho_relativo
        destino_rotulo = (argumentos.saida / "labels" / caminho_relativo).with_suffix(".txt")
        destino_imagem.parent.mkdir(parents=True, exist_ok=True)
        destino_rotulo.parent.mkdir(parents=True, exist_ok=True)
        if argumentos.mover:
            _vincular_ou_copiar(caminho_imagem, destino_imagem)
        else:
            shutil.copy2(caminho_imagem, destino_imagem)
        destino_rotulo.write_text("\n".join(linhas_yolo) + ("\n" if linhas_yolo else ""), encoding="utf-8")
        total_imagens += 1
        total_caixas += len(linhas_yolo)
    print(f"{total_imagens} imagens convertidas, {total_caixas} caixas. Imagens sem XML ignoradas: {sem_xml}")


if __name__ == "__main__":
    main()
