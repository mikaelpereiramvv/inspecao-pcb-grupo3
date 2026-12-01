"""Seção 10, aspecto 2 – Robustez sob ruído (protocolo de Dias et al., 2025).

Roda a avaliação de detecção nas placas de teste: limpa, com ruído gaussiano e com ruído sal e pimenta
(intensidade 0,02), e compara o recall. A parte de anomalias (VisA PCB1–PCB4) está em avaliar_anomalias.py.

Uso:
  python scripts/avaliacao/avaliar_robustez.py --imagens datasets/pcb/test/images --rotulos datasets/pcb/test/labels
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import INTENSIDADE_RUIDO_PADRAO, RAIZ, formatar_percentual, salvar_json  # noqa: E402
from avaliar_deteccao import rodar  # noqa: E402

from app.config import carregar  # noqa: E402


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagens", required=True, type=Path)
    parser.add_argument("--rotulos", required=True, type=Path)
    parser.add_argument("--pesos", type=Path, default=configuracao.pesos_yolo)
    parser.add_argument("--intensidade", type=float, default=INTENSIDADE_RUIDO_PADRAO)
    parser.add_argument("--limite", type=int, default=None)
    parser.add_argument("--saida", type=Path, default=RAIZ / "resultados" / "robustez.json")
    argumentos = parser.parse_args()

    resultados: dict = {}
    for tipo_ruido in ("nenhum", "gaussiano", "sal_pimenta"):
        avaliacao = rodar(
            argumentos.imagens,
            argumentos.rotulos,
            argumentos.pesos,
            configuracao.conf_minima_deteccao,
            tipo_ruido,
            argumentos.intensidade,
            argumentos.limite,
        )
        resultados[tipo_ruido] = {
            "recall": avaliacao["geral"]["recall"],
            "precisao": avaliacao["geral"]["precisao"],
            "map50": avaliacao["geral"]["map50"],
        }
    recall_referencia = resultados["nenhum"]["recall"] or 0
    print(f"\n{'Condição':<14}{'Recall':>9}{'Precisão':>10}{'mAP50':>8}{'Queda recall':>14}")
    for condicao, metricas in resultados.items():
        queda_recall = None if metricas["recall"] is None or not recall_referencia else (recall_referencia - metricas["recall"])
        metricas["queda_recall_pp"] = queda_recall
        print(
            f"{condicao:<14}{formatar_percentual(metricas['recall']):>9}"
            f"{formatar_percentual(metricas['precisao']):>10}"
            f"{formatar_percentual(metricas['map50']):>8}"
            f"{formatar_percentual(queda_recall):>14}"
        )
    salvar_json({"intensidade": argumentos.intensidade, "resultados": resultados}, argumentos.saida)


if __name__ == "__main__":
    main()
