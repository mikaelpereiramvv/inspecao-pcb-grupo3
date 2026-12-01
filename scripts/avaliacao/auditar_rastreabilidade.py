"""Seção 10, aspecto 6 – Rastreabilidade do registro.

Auditoria direta nas tabelas do banco: porcentagem de inspeções DECIDIDAS salvas com lote, tipo,
posição e decisão. Regras:
  - toda inspeção decidida precisa de lote, turno, posto e decisão;
  - inspeção REPROVADA precisa de ao menos um defeito com tipo e posição (caixa válida);
  - todo defeito registrado precisa de tipo e posição válidos.

Uso:  python scripts/avaliacao/auditar_rastreabilidade.py [--banco data/inspecoes.db]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import RAIZ, salvar_json  # noqa: E402

from app.config import carregar  # noqa: E402
from app.dados.db import conectar  # noqa: E402


def auditar(conexao) -> dict:
    total_decididas = conexao.execute("SELECT COUNT(*) FROM inspecoes WHERE decisao IS NOT NULL").fetchone()[0]
    falhas = {
        "sem_metadados": conexao.execute(
            """SELECT COUNT(*) FROM inspecoes WHERE decisao IS NOT NULL AND
               (TRIM(COALESCE(lote,''))='' OR TRIM(COALESCE(turno,''))='' OR TRIM(COALESCE(posto,''))='')"""
        ).fetchone()[0],
        "reprovada_sem_defeito_localizado": conexao.execute(
            """SELECT COUNT(*) FROM inspecoes i WHERE decisao='REPROVAR' AND NOT EXISTS
               (SELECT 1 FROM defeitos d WHERE d.inspecao_id=i.id AND TRIM(d.tipo)<>'' AND d.x2>d.x1 AND d.y2>d.y1)"""
        ).fetchone()[0],
        "defeito_sem_tipo_ou_posicao": conexao.execute(
            """SELECT COUNT(DISTINCT inspecao_id) FROM defeitos WHERE TRIM(COALESCE(tipo,''))='' OR
               x1 IS NULL OR y1 IS NULL OR x2<=x1 OR y2<=y1"""
        ).fetchone()[0],
    }
    incompletas = conexao.execute(
        """SELECT COUNT(*) FROM inspecoes i WHERE decisao IS NOT NULL AND (
             TRIM(COALESCE(lote,''))='' OR TRIM(COALESCE(turno,''))='' OR TRIM(COALESCE(posto,''))=''
             OR (decisao='REPROVAR' AND NOT EXISTS (SELECT 1 FROM defeitos d WHERE d.inspecao_id=i.id
                 AND TRIM(d.tipo)<>'' AND d.x2>d.x1 AND d.y2>d.y1))
             OR EXISTS (SELECT 1 FROM defeitos d WHERE d.inspecao_id=i.id AND (TRIM(COALESCE(d.tipo,''))=''
                 OR d.x2<=d.x1 OR d.y2<=d.y1)))"""
    ).fetchone()[0]
    pendentes = conexao.execute("SELECT COUNT(*) FROM inspecoes WHERE decisao IS NULL").fetchone()[0]
    return {
        "inspecoes_decididas": total_decididas,
        "completas": total_decididas - incompletas,
        "percentual_rastreavel": (total_decididas - incompletas) / total_decididas if total_decididas else None,
        "falhas": falhas,
        "inspecoes_sem_decisao": pendentes,
    }


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--banco", type=Path, default=configuracao.banco)
    parser.add_argument("--saida", type=Path, default=RAIZ / "resultados" / "rastreabilidade.json")
    argumentos = parser.parse_args()
    resultado = auditar(conectar(argumentos.banco))
    percentual_texto = "—" if resultado["percentual_rastreavel"] is None else f"{resultado['percentual_rastreavel']:.1%}"
    print(f"{resultado['completas']}/{resultado['inspecoes_decididas']} inspeções com lote, tipo, posição e decisão ({percentual_texto}).")
    print("Falhas:", resultado["falhas"], "| sem decisão:", resultado["inspecoes_sem_decisao"])
    salvar_json(resultado, argumentos.saida)


if __name__ == "__main__":
    main()
