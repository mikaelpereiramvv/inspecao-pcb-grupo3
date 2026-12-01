"""Governança de dados pessoais (LGPD – Lei nº 13.709/2018), Seção 5.

- A decisão do inspetor é dado pessoal (art. 5º, I): registra desempenho humano.
- Nenhum nome, foto ou biometria é coletado.
- O código do inspetor é PSEUDONIMIZADO (HMAC-SHA256 com segredo do servidor)
  antes de chegar ao banco; o código em claro nunca é gravado.
- Após 90 dias o pseudônimo é apagado (anonimização, art. 16), deixando apenas
  o registro técnico da inspeção.
- O painel mostra apenas totais agregados por lote/turno/tipo; não existe
  consulta por inspetor (veja app/servicos/painel.py).
"""
from __future__ import annotations

import hashlib
import hmac
import re
import sqlite3
from datetime import datetime, timedelta, timezone

PSEUDONIMO_ANONIMIZADO = None  # o campo vira NULL
TAMANHO_HEX_PSEUDONIMO = 16

_PADRAO_CODIGO_FUNCIONAL = re.compile(r"^[A-Za-z0-9_-]{2,32}$")


def validar_codigo(codigo: str) -> str:
    codigo = (codigo or "").strip()
    if not _PADRAO_CODIGO_FUNCIONAL.match(codigo):
        raise ValueError(
            "Use apenas o código funcional do posto/inspetor (2 a 32 letras, números, '-' ou '_'). "
            "Não informe nome, CPF ou outro dado pessoal."
        )
    return codigo


def pseudonimizar(codigo: str, segredo: str) -> str:
    codigo = validar_codigo(codigo)
    return hmac.new(segredo.encode(), codigo.encode(), hashlib.sha256).hexdigest()[:TAMANHO_HEX_PSEUDONIMO]


def anonimizar_vencidos(conexao: sqlite3.Connection, dias: int, agora: datetime | None = None) -> int:
    """Apaga o pseudônimo de inspeções com mais de `dias` dias. Retorna quantas foram anonimizadas."""
    agora = agora or datetime.now(timezone.utc)
    data_limite_anonimizacao = (agora - timedelta(days=dias)).isoformat()
    with conexao:
        cursor = conexao.execute(
            "UPDATE inspecoes SET inspetor_pseudonimo = NULL, anonimizado_em = ? "
            "WHERE inspetor_pseudonimo IS NOT NULL AND criado_em < ?",
            (agora.isoformat(), data_limite_anonimizacao),
        )
        conexao.execute(
            "UPDATE correcoes SET inspetor_pseudonimo = NULL "
            "WHERE inspetor_pseudonimo IS NOT NULL AND criado_em < ?",
            (data_limite_anonimizacao,),
        )
    return cursor.rowcount
