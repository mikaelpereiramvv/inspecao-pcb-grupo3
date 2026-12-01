"""Seção 10, aspecto 1 – Desempenho técnico (Critérios 1 e 2 da Seção 11).

Executa o modelo sobre as placas inteiras de teste (não vistas no treino) e compara com o gabarito:
recall, precisão, mAP@50 e mAP@50:95 por classe. Placas grandes são analisadas em blocos 600×600.

Uso:
  python scripts/avaliacao/avaliar_deteccao.py --imagens datasets/pcb/test/images --rotulos datasets/pcb/test/labels
  (opcional) --ruido gaussiano|sal_pimenta --intensidade 0.02   → usado por avaliar_robustez.py
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import (  # noqa: E402
    INTENSIDADE_RUIDO_PADRAO,
    RAIZ,
    aplicar_ruido,
    formatar_percentual,
    listar_imagens,
    rotulo_de,
    salvar_json,
)

from app.avaliacao.metricas import Caixa, avaliar, criterios, ler_rotulos_yolo  # noqa: E402
from app.config import CLASSES, ROTULOS_PT, carregar  # noqa: E402
from app.visao.detector import DetectorYOLO, detectar_em_blocos  # noqa: E402

CONFIANCA_MINIMA_CURVA_MAP = 0.001


def rodar(
    imagens: Path,
    rotulos: Path,
    pesos: Path,
    conf_operacao: float,
    ruido: str = "nenhum",
    intensidade: float = INTENSIDADE_RUIDO_PADRAO,
    limite: int | None = None,
    dispositivo: str | None = None,
) -> dict:
    detector = DetectorYOLO(pesos, dispositivo=dispositivo)
    amostras, tempos_s = [], []
    lista_imagens = listar_imagens(imagens)[:limite] if limite else listar_imagens(imagens)
    if not lista_imagens:
        raise SystemExit(f"Nenhuma imagem em {imagens}")
    for indice, caminho_imagem in enumerate(lista_imagens):
        imagem_bgr = cv2.imread(str(caminho_imagem))
        if imagem_bgr is None:
            continue
        if ruido != "nenhum":
            imagem_bgr = aplicar_ruido(imagem_bgr, ruido, intensidade, semente=indice)
        altura, largura = imagem_bgr.shape[:2]
        gabaritos = ler_rotulos_yolo(rotulo_de(caminho_imagem, imagens, rotulos), largura, altura, CLASSES)
        inicio_s = time.perf_counter()
        predicoes = detectar_em_blocos(detector, imagem_bgr, conf_minima=CONFIANCA_MINIMA_CURVA_MAP)
        tempos_s.append(time.perf_counter() - inicio_s)
        caixas_preditas = [
            Caixa(deteccao.classe, deteccao.x1, deteccao.y1, deteccao.x2, deteccao.y2, deteccao.confianca)
            for deteccao in predicoes
        ]
        amostras.append((gabaritos, caixas_preditas))
    resultado = avaliar(amostras, CLASSES, conf_operacao)
    resultado["imagens"] = len(amostras)
    resultado["ruido"] = {"tipo": ruido, "intensidade": intensidade}
    resultado["tempo_medio_inferencia_s"] = sum(tempos_s) / len(tempos_s)
    resultado["criterios"] = criterios(resultado)
    return resultado


def imprimir(resultado: dict) -> None:
    print(f"\nImagens: {resultado['imagens']} | ruído: {resultado['ruido']['tipo']} | conf. de operação: {resultado['conf_operacao']}")
    print(f"{'Classe':<22}{'GT':>6}{'Recall':>9}{'Precisão':>10}{'AP50':>8}{'AP50:95':>9}")
    for classe, metricas_classe in resultado["por_classe"].items():
        print(
            f"{ROTULOS_PT[classe]:<22}{metricas_classe['gabarito']:>6}"
            f"{formatar_percentual(metricas_classe['recall']):>9}"
            f"{formatar_percentual(metricas_classe['precisao']):>10}"
            f"{formatar_percentual(metricas_classe['ap50']):>8}"
            f"{formatar_percentual(metricas_classe['ap50_95']):>9}"
        )
    gerais = resultado["geral"]
    print(
        f"{'GERAL':<22}{gerais['gabarito']:>6}{formatar_percentual(gerais['recall']):>9}"
        f"{formatar_percentual(gerais['precisao']):>10}{formatar_percentual(gerais['map50']):>8}"
        f"{formatar_percentual(gerais['map50_95']):>9}"
    )
    for criterio, atendido in resultado["criterios"].items():
        status_texto = "ATENDIDO" if atendido else "NÃO atendido" if atendido is not None else "sem dados"
        print(f"  {criterio}: {status_texto}")


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagens", required=True, type=Path)
    parser.add_argument("--rotulos", required=True, type=Path)
    parser.add_argument("--pesos", type=Path, default=configuracao.pesos_yolo)
    parser.add_argument("--conf-operacao", type=float, default=configuracao.conf_minima_deteccao)
    parser.add_argument("--ruido", choices=("nenhum", "gaussiano", "sal_pimenta"), default="nenhum")
    parser.add_argument("--intensidade", type=float, default=INTENSIDADE_RUIDO_PADRAO)
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--dispositivo", default=None)
    parser.add_argument("--saida", type=Path, default=RAIZ / "resultados" / "deteccao.json")
    argumentos = parser.parse_args()
    resultado = rodar(
        argumentos.imagens,
        argumentos.rotulos,
        argumentos.pesos,
        argumentos.conf_operacao,
        argumentos.ruido,
        argumentos.intensidade,
        argumentos.limite,
        argumentos.dispositivo,
    )
    imprimir(resultado)
    salvar_json(resultado, argumentos.saida)


if __name__ == "__main__":
    main()
