"""Painel de Indicadores (Bloco 5 da Figura 1) – Supervisor e Técnico de Qualidade.

Somente TOTAIS AGREGADOS por tipo, lote, turno, posto e etapa de origem.
Por desenho (LGPD e risco de vigilância punitiva, Seção 12), não existe
 nenhuma consulta agrupada por inspetor.
"""
from __future__ import annotations

import sqlite3
from collections import Counter

from ..config import ROTULOS_PT

CASAS_ARREDONDAMENTO_TAXA = 3
CASAS_ARREDONDAMENTO_SEGUNDOS = 2
MS_POR_SEGUNDO = 1000


def _filtro(lote: str | None, turno: str | None, desde: str | None, ate: str | None, alias: str = "i"):
    condicoes, argumentos = [f"{alias}.decisao IS NOT NULL"], []
    if lote:
        condicoes.append(f"{alias}.lote = ?")
        argumentos.append(lote)
    if turno:
        condicoes.append(f"{alias}.turno = ?")
        argumentos.append(turno)
    if desde:
        condicoes.append(f"{alias}.criado_em >= ?")
        argumentos.append(desde)
    if ate:
        condicoes.append(f"{alias}.criado_em <= ?")
        argumentos.append(ate)
    return " AND ".join(condicoes), argumentos


def _consultar(conexao: sqlite3.Connection, sql: str, argumentos: list) -> list[sqlite3.Row]:
    return conexao.execute(sql, tuple(argumentos)).fetchall()


def resumo(conexao: sqlite3.Connection, lote=None, turno=None, desde=None, ate=None) -> dict:
    clausula_where, argumentos = _filtro(lote, turno, desde, ate)

    totais_gerais = _consultar(
        conexao,
        f"""SELECT COUNT(*) total_inspecoes,
              SUM(decisao='APROVAR') aprovadas, SUM(decisao='REPROVAR') reprovadas,
              SUM(decisao='REVISAR_2') revisar2, SUM(reprocessamentos>0) revisar1,
              SUM(modo='contingencia') contingencia,
              SUM(CASE WHEN sugestao IN ('APROVAR','REPROVAR') THEN 1 ELSE 0 END) sugestoes_diretas,
              SUM(CASE WHEN sugestao=decisao THEN 1 ELSE 0 END) concordantes,
              AVG(CASE WHEN modo='assistido' THEN latencia_ms END) latencia_media_ms
            FROM inspecoes i WHERE {clausula_where}""",
        argumentos,
    )[0]
    total_inspecoes = totais_gerais["total_inspecoes"] or 0

    registros_por_tipo = _consultar(
        conexao,
        f"""SELECT d.tipo, COUNT(*) ocorrencias, COUNT(DISTINCT d.inspecao_id) placas
            FROM defeitos d JOIN inspecoes i ON i.id = d.inspecao_id
            WHERE {clausula_where} GROUP BY d.tipo ORDER BY ocorrencias DESC""",
        argumentos,
    )

    def agrupar_por(campo: str) -> list[dict]:
        registros = _consultar(
            conexao,
            f"""SELECT i.{campo} chave, COUNT(*) inspecoes,
                   SUM(i.decisao='REPROVAR') reprovadas,
                   SUM(EXISTS(SELECT 1 FROM defeitos d WHERE d.inspecao_id=i.id)) com_defeito
                 FROM inspecoes i WHERE {clausula_where} GROUP BY i.{campo} ORDER BY i.{campo}""",
            argumentos,
        )
        return [
            {
                "chave": registro["chave"] or "—",
                "inspecoes": registro["inspecoes"],
                "reprovadas": registro["reprovadas"] or 0,
                "com_defeito": registro["com_defeito"] or 0,
                "taxa_defeito": (
                    round((registro["com_defeito"] or 0) / registro["inspecoes"], CASAS_ARREDONDAMENTO_TAXA)
                    if registro["inspecoes"]
                    else 0.0
                ),
            }
            for registro in registros
        ]

    registros_correcoes = _consultar(
        conexao,
        f"""SELECT c.tipo_correcao, COUNT(*) total FROM correcoes c JOIN inspecoes i ON i.id=c.inspecao_id
            WHERE {clausula_where} GROUP BY c.tipo_correcao""",
        argumentos,
    )
    total_alertas_sistema = _consultar(
        conexao,
        f"""SELECT COUNT(*) FROM deteccoes d JOIN inspecoes i ON i.id=d.inspecao_id
            WHERE {clausula_where} AND d.rodada = (SELECT MAX(rodada) FROM deteccoes x WHERE x.inspecao_id=i.id)""",
        argumentos,
    )[0][0]
    contagem_correcoes = {registro["tipo_correcao"]: registro["total"] for registro in registros_correcoes}

    return {
        "total_inspecoes": total_inspecoes,
        "aprovadas": totais_gerais["aprovadas"] or 0,
        "reprovadas": totais_gerais["reprovadas"] or 0,
        "revisar_2": totais_gerais["revisar2"] or 0,
        "passaram_por_revisar_1": totais_gerais["revisar1"] or 0,
        "em_contingencia": totais_gerais["contingencia"] or 0,
        "taxa_reprovacao": (
            round((totais_gerais["reprovadas"] or 0) / total_inspecoes, CASAS_ARREDONDAMENTO_TAXA)
            if total_inspecoes
            else 0.0
        ),
        # entre as sugestões diretas (Aprovar/Reprovar), fração em que o inspetor decidiu igual
        "concordancia_sugestao_decisao": (
            round((totais_gerais["concordantes"] or 0) / totais_gerais["sugestoes_diretas"], CASAS_ARREDONDAMENTO_TAXA)
            if totais_gerais["sugestoes_diretas"]
            else None
        ),
        "latencia_media_s": (
            round(totais_gerais["latencia_media_ms"] / MS_POR_SEGUNDO, CASAS_ARREDONDAMENTO_SEGUNDOS)
            if totais_gerais["latencia_media_ms"]
            else None
        ),
        "por_tipo": [
            {
                "tipo": registro["tipo"],
                "rotulo": ROTULOS_PT.get(registro["tipo"], registro["tipo"]),
                "ocorrencias": registro["ocorrencias"],
                "placas": registro["placas"],
            }
            for registro in registros_por_tipo
        ],
        "por_lote": agrupar_por("lote"),
        "por_turno": agrupar_por("turno"),
        "por_posto": agrupar_por("posto"),
        "por_etapa_origem": agrupar_por("etapa_origem"),
        # Monitoramento de falso positivo (Seção 12): fração dos alertas do sistema descartados pelo inspetor
        "alertas_sistema": total_alertas_sistema,
        "correcoes": contagem_correcoes,
        "taxa_alertas_descartados": (
            round(contagem_correcoes.get("falso_positivo", 0) / total_alertas_sistema, CASAS_ARREDONDAMENTO_TAXA)
            if total_alertas_sistema
            else None
        ),
    }


def alertas_reincidencia(
    conexao: sqlite3.Connection,
    min_ocorrencias: int,
    taxa_minima: float,
    desde: str | None = None,
) -> list[dict]:
    """Defeito do mesmo tipo reincidente em um lote → alerta para a etapa produtiva de origem."""
    condicoes, argumentos = ["i.decisao IS NOT NULL"], []
    if desde:
        condicoes.append("i.criado_em >= ?")
        argumentos.append(desde)
    clausula_where = " AND ".join(condicoes)
    totais_por_lote = {
        registro["lote"]: registro["total"]
        for registro in conexao.execute(
            f"SELECT lote, COUNT(*) total FROM inspecoes i WHERE {clausula_where} GROUP BY lote", argumentos
        )
    }
    registros = conexao.execute(
        f"""SELECT i.lote, d.tipo, COUNT(DISTINCT i.id) placas, GROUP_CONCAT(i.etapa_origem, '|') etapas,
                   GROUP_CONCAT(DISTINCT i.turno) turnos, MIN(i.criado_em) primeiro, MAX(i.criado_em) ultimo
            FROM defeitos d JOIN inspecoes i ON i.id = d.inspecao_id
            WHERE {clausula_where} GROUP BY i.lote, d.tipo""",
        argumentos,
    ).fetchall()
    alertas: list[dict] = []
    for registro in registros:
        total_lote = totais_por_lote.get(registro["lote"], 0)
        taxa = registro["placas"] / total_lote if total_lote else 0.0
        if registro["placas"] >= min_ocorrencias and taxa >= taxa_minima:
            contagem_etapas = Counter(etapa for etapa in (registro["etapas"] or "").split("|") if etapa)
            etapa_principal = contagem_etapas.most_common(1)[0][0] if contagem_etapas else None
            rotulo_defeito = ROTULOS_PT.get(registro["tipo"], registro["tipo"])
            alertas.append({
                "lote": registro["lote"],
                "tipo": registro["tipo"],
                "rotulo": rotulo_defeito,
                "placas_afetadas": registro["placas"],
                "placas_inspecionadas": total_lote,
                "taxa": round(taxa, CASAS_ARREDONDAMENTO_TAXA),
                "etapa_origem": etapa_principal,
                "turnos": registro["turnos"],
                "periodo": [registro["primeiro"], registro["ultimo"]],
                "mensagem": (
                    f"Lote {registro['lote']}: '{rotulo_defeito}' em {registro['placas']} de "
                    f"{total_lote} placas ({taxa:.0%}). Verificar etapa de origem"
                    + (f" '{etapa_principal}'." if etapa_principal else ".")
                ),
            })
    alertas.sort(key=lambda alerta: (-alerta["taxa"], -alerta["placas_afetadas"]))
    return alertas
