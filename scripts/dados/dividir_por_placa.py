"""Monta o dataset YOLO de treino/validação/teste (Seção 5 e replicação Mitoso e Melo, 2025).

Modos disponíveis:
  1) Padrão (--treino + --teste): divisão POR PLACA sem vazamento. As placas inteiras
     de --teste formam o conjunto de teste e recortes derivados delas são removidos de --treino.
  2) Replicação 80/10/10 (--modo 80_10_10 --origem ...): divide o conjunto em 80% treino,
     10% validação e 10% teste (com --agrupar aleatorio como em Mitoso e Melo, 2025, ou
     --agrupar imagem|template para eliminar vazamento entre recortes). Pode incluir as
     correções aprovadas pela Curadoria via --curadoria.

Uso:
  python scripts/dados/dividir_por_placa.py --treino datasets/ampliado_yolo --teste datasets/hripcb_yolo --saida datasets/pcb
  python scripts/dados/dividir_por_placa.py --modo 80_10_10 --origem datasets/ampliado_yolo --agrupar aleatorio --saida datasets/pcb_80_10_10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import RAIZ  # noqa: F401,E402

from app.config import carregar  # noqa: E402
from app.servicos.treinamento import preparar_dataset_yolo  # noqa: E402

FRACAO_TREINO_PADRAO = 0.8
FRACAO_TESTE_POR_PLACA_PADRAO = 0.2
FRACAO_TESTE_80_10_10 = 0.1
FRACAO_VALIDACAO_PADRAO = 0.1
SEMENTE_PADRAO = 42


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modo", choices=("por_placa", "80_10_10"), default="por_placa")
    parser.add_argument("--origem", type=Path, nargs="+", help="pastas YOLO de origem (usado no modo 80_10_10)")
    parser.add_argument("--treino", type=Path, help="pasta YOLO com imagens de treino (modo por_placa)")
    parser.add_argument("--teste", type=Path, help="pasta YOLO com placas inteiras de teste (modo por_placa)")
    parser.add_argument("--curadoria", type=Path, default=None, help="pasta YOLO exportada da curadoria para incorporar")
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--frac-treino", type=float, default=FRACAO_TREINO_PADRAO)
    parser.add_argument("--frac-teste", type=float, default=FRACAO_TESTE_POR_PLACA_PADRAO)
    parser.add_argument("--frac-val", type=float, default=FRACAO_VALIDACAO_PADRAO)
    parser.add_argument("--nivel", choices=("imagem", "template"), default="imagem",
                        help="nível de agrupamento no modo por_placa")
    parser.add_argument("--agrupar", choices=("aleatorio", "imagem", "template"), default="aleatorio",
                        help="agrupamento no modo 80_10_10 (aleatorio = Mitoso e Melo, 2025)")
    parser.add_argument("--semente", type=int, default=SEMENTE_PADRAO)
    argumentos = parser.parse_args()

    if argumentos.modo == "80_10_10":
        fontes = argumentos.origem or ([argumentos.treino] if argumentos.treino else [])
        if not fontes:
            parser.error("No modo 80_10_10 informe --origem (ou --treino).")
        fracao_teste = (
            FRACAO_TESTE_80_10_10
            if argumentos.frac_teste == FRACAO_TESTE_POR_PLACA_PADRAO and argumentos.frac_treino == FRACAO_TREINO_PADRAO
            else argumentos.frac_teste
        )
        resumo = preparar_dataset_yolo(
            fontes=fontes,
            pasta_saida=argumentos.saida,
            estrategia="80_10_10",
            agrupamento=argumentos.agrupar,
            frac_treino=argumentos.frac_treino,
            frac_val=argumentos.frac_val,
            frac_teste=fracao_teste,
            incluir_curadoria=argumentos.curadoria is not None,
            pasta_curadoria=argumentos.curadoria or configuracao.pasta_curadoria,
            semente=argumentos.semente,
        )
    else:
        if not argumentos.treino or not argumentos.teste:
            parser.error("No modo por_placa informe --treino e --teste.")
        fracao_treino = max(0.0, 1.0 - argumentos.frac_val - argumentos.frac_teste)
        resumo = preparar_dataset_yolo(
            fontes=[argumentos.treino],
            pasta_saida=argumentos.saida,
            estrategia="por_placa",
            agrupamento=argumentos.nivel,
            frac_treino=fracao_treino,
            frac_val=argumentos.frac_val,
            frac_teste=argumentos.frac_teste,
            incluir_curadoria=argumentos.curadoria is not None,
            pasta_curadoria=argumentos.curadoria,
            fonte_teste=argumentos.teste,
            semente=argumentos.semente,
        )
    print(resumo)
    for aviso in resumo.get("avisos", []):
        print(f"AVISO: {aviso}")


if __name__ == "__main__":
    main()
