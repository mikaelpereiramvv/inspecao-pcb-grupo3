"""Rotina LGPD: apaga o pseudônimo do inspetor de registros com mais de 90 dias (art. 16).

Agende diariamente, ex. (cron):  0 2 * * *  cd /caminho/projeto && python scripts/operacao/anonimizar.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _comum  # noqa: F401,E402

from app.config import carregar  # noqa: E402
from app.dados.db import conectar  # noqa: E402
from app.dados.lgpd import anonimizar_vencidos  # noqa: E402


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banco", type=Path, default=configuracao.banco)
    parser.add_argument("--dias", type=int, default=configuracao.dias_anonimizacao)
    argumentos = parser.parse_args()
    total_anonimizadas = anonimizar_vencidos(conectar(argumentos.banco), argumentos.dias)
    print(f"{total_anonimizadas} inspeção(ões) anonimizada(s) (corte: {argumentos.dias} dias).")


if __name__ == "__main__":
    main()
