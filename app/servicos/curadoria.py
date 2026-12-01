"""Retorno à Origem & Curadoria (Bloco 5 da Figura 1).

Risco "Contaminação do retreinamento" (Seção 12): nenhuma correção do inspetor
entra na base de treino sem aprovação do Técnico de Qualidade. Só inspeções
com TODAS as correções curadas (e ao menos uma aprovada) são exportadas, no
formato YOLO, para retreinar o detector (laço de realimentação da Figura 1).
O mesmo diretório pode ser importado no Label Studio/CVAT para revisão visual.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ..config import CLASSES
from ..dados.storage import Storage

LIMITE_LISTAGEM_PADRAO = 200
LIMITE_CARACTERES_OBS_CURADORIA = 500
TOLERANCIA_COORDENADA_CAIXA_PX = 0.5
TAMANHO_EXIBICAO_PADRAO_PX = 600


class ErroCuradoria(ValueError):
    pass


def listar(conexao: sqlite3.Connection, status: str = "pendente", limite: int = LIMITE_LISTAGEM_PADRAO) -> list[dict]:
    registros = conexao.execute(
        """SELECT c.id, c.inspecao_id, c.criado_em, c.tipo_correcao, c.classe, c.classe_original,
                  c.x1, c.y1, c.x2, c.y2, c.status, c.obs_curadoria, i.lote, i.modelo_placa, i.turno, i.posto
           FROM correcoes c JOIN inspecoes i ON i.id = c.inspecao_id
           WHERE c.status = ? ORDER BY c.criado_em LIMIT ?""",
        (status, limite),
    ).fetchall()
    return [dict(registro) for registro in registros]


def curar(conexao: sqlite3.Connection, id_correcao: int, aprovar: bool, obs: str | None = None) -> None:
    observacao_limpa = (obs or "").strip()[:LIMITE_CARACTERES_OBS_CURADORIA] or None
    with conexao:
        cursor = conexao.execute(
            "UPDATE correcoes SET status = ?, curado_em = ?, obs_curadoria = ? WHERE id = ? AND status = 'pendente'",
            ("aprovada" if aprovar else "rejeitada", datetime.now(timezone.utc).isoformat(), observacao_limpa, id_correcao),
        )
    if cursor.rowcount == 0:
        raise ErroCuradoria("Correção inexistente ou já curada.")


def _mesma_caixa(primeira: dict, segunda: dict, tolerancia: float = TOLERANCIA_COORDENADA_CAIXA_PX) -> bool:
    return all(abs(float(primeira[eixo]) - float(segunda[eixo])) <= tolerancia for eixo in ("x1", "y1", "x2", "y2"))


def rotulos_curados(conexao: sqlite3.Connection, id_insp: str) -> list[dict]:
    """Detecções do sistema + apenas as correções APROVADAS pelo técnico."""
    ultima_rodada = conexao.execute(
        "SELECT COALESCE(MAX(rodada),0) FROM deteccoes WHERE inspecao_id=?", (id_insp,)
    ).fetchone()[0]
    caixas_yolo = [
        dict(registro)
        for registro in conexao.execute(
            "SELECT tipo, x1, y1, x2, y2 FROM deteccoes WHERE inspecao_id=? AND rodada=? AND origem='yolo'",
            (id_insp, ultima_rodada),
        )
    ]
    correcoes_aprovadas = [
        dict(registro)
        for registro in conexao.execute(
            "SELECT * FROM correcoes WHERE inspecao_id=? AND status='aprovada'", (id_insp,)
        )
    ]
    for correcao in correcoes_aprovadas:
        if correcao["tipo_correcao"] == "falso_positivo":
            caixas_yolo = [caixa for caixa in caixas_yolo if not _mesma_caixa(caixa, correcao)]
        elif correcao["tipo_correcao"] == "classe_errada":
            for caixa in caixas_yolo:
                if _mesma_caixa(caixa, correcao):
                    caixa["tipo"] = correcao["classe"]
        elif correcao["tipo_correcao"] == "defeito_nao_apontado":
            caixas_yolo.append({
                "tipo": correcao["classe"],
                "x1": correcao["x1"],
                "y1": correcao["y1"],
                "x2": correcao["x2"],
                "y2": correcao["y2"],
            })
    return caixas_yolo


def exportar_yolo(
    conexao: sqlite3.Connection,
    storage: Storage,
    pasta: Path,
    tamanho: int = TAMANHO_EXIBICAO_PADRAO_PX,
) -> dict:
    pasta = Path(pasta)
    (pasta / "images").mkdir(parents=True, exist_ok=True)
    (pasta / "labels").mkdir(parents=True, exist_ok=True)
    ids_prontos = [
        registro[0]
        for registro in conexao.execute(
            """SELECT inspecao_id FROM correcoes GROUP BY inspecao_id
               HAVING SUM(status='pendente') = 0 AND SUM(status='aprovada') > 0 AND SUM(exportado=0) > 0"""
        )
    ]
    total_caixas, caixas_ignoradas = 0, 0
    for id_insp in ids_prontos:
        linhas_yolo: list[str] = []
        for caixa in rotulos_curados(conexao, id_insp):
            if caixa["tipo"] not in CLASSES:
                caixas_ignoradas += 1  # "outro"/"anomalia": sem classe no YOLO → fica para nova classe futura
                continue
            centro_x_norm = (caixa["x1"] + caixa["x2"]) / 2 / tamanho
            centro_y_norm = (caixa["y1"] + caixa["y2"]) / 2 / tamanho
            largura_norm = (caixa["x2"] - caixa["x1"]) / tamanho
            altura_norm = (caixa["y2"] - caixa["y1"]) / tamanho
            linhas_yolo.append(
                f"{CLASSES.index(caixa['tipo'])} {centro_x_norm:.6f} {centro_y_norm:.6f} "
                f"{largura_norm:.6f} {altura_norm:.6f}"
            )
        (pasta / "images" / f"{id_insp}.png").write_bytes(storage.ler(id_insp, "exibicao"))
        (pasta / "labels" / f"{id_insp}.txt").write_text("\n".join(linhas_yolo) + ("\n" if linhas_yolo else ""))
        total_caixas += len(linhas_yolo)
        with conexao:
            conexao.execute("UPDATE correcoes SET exportado = 1 WHERE inspecao_id = ?", (id_insp,))
    (pasta / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    return {
        "imagens": len(ids_prontos),
        "caixas": total_caixas,
        "caixas_sem_classe_yolo": caixas_ignoradas,
        "pasta": str(pasta),
    }
