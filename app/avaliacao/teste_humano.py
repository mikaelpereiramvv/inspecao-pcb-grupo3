"""Teste controlado com voluntários (Seção 10, aspectos 4 e 5; Critérios 4 e 5).

O participante (identificado só por código, ex.: V01) clica onde vê defeitos em cada placa,
com limite de 30 s. Na condição COM assistente, as sugestões aparecem como caixas.
O gabarito nunca é enviado ao navegador.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

_PADRAO_IDENTIFICADOR = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_PADRAO_ARQUIVO_IMAGEM = re.compile(r"^\d{2}\.png$")
NOTA_USABILIDADE_MIN = 1
NOTA_USABILIDADE_MAX = 5
LIMIAR_REVISAR_PADRAO = 0.7
LIMITE_CARACTERES_COMENTARIO = 1000
LIMITE_CLIQUES_POR_PLACA = 50


class ErroTeste(ValueError):
    pass


def _validar(nome: str, valor: str) -> str:
    if not _PADRAO_IDENTIFICADOR.match(valor or ""):
        raise ErroTeste(f"{nome} inválido (use letras, números, '-' ou '_').")
    return valor


def carregar_sessao(pasta: Path, sessao: str) -> dict:
    caminho_sessao = Path(pasta) / _validar("Sessão", sessao) / "sessao.json"
    if not caminho_sessao.exists():
        raise ErroTeste("Sessão não encontrada. Gere-a com scripts/teste_humano/gerar_sessao.py")
    return json.loads(caminho_sessao.read_text(encoding="utf-8"))


def grupo_do_participante(participante: str) -> str:
    """Alterna A/B pelo número do código (V01→A, V02→B…), garantindo contrabalanceamento."""
    numeros = re.findall(r"\d+", participante)
    return "A" if not numeros or int(numeros[-1]) % 2 == 1 else "B"


def plano_publico(plano: dict, participante: str) -> dict:
    _validar("Participante", participante)
    grupo = grupo_do_participante(participante)
    placas_por_id = {placa["id"]: placa for placa in plano["placas"]}
    itens_publicos: list[dict] = []
    for id_placa, com_assistente in plano["grupos"][grupo]:
        placa = placas_por_id[id_placa]
        itens_publicos.append({
            "id": id_placa,
            "arquivo": placa["arquivo"],
            "largura": placa["largura"],
            "altura": placa["altura"],
            "com_assistente": com_assistente,
            "sugestoes": placa["sugestoes"] if com_assistente else [],
        })
    return {
        "sessao": plano["sessao"],
        "participante": participante,
        "grupo": grupo,
        "limite_s": plano["limite_s"],
        "limiar_revisar": plano.get("limiar_revisar", LIMIAR_REVISAR_PADRAO),
        "placas": itens_publicos,
    }


def caminho_imagem(pasta: Path, sessao: str, arquivo: str) -> Path:
    _validar("Sessão", sessao)
    if not _PADRAO_ARQUIVO_IMAGEM.match(arquivo):
        raise ErroTeste("Arquivo inválido.")
    return Path(pasta) / sessao / "img" / arquivo


def salvar_resultado(pasta: Path, sessao: str, dados: dict) -> Path:
    plano = carregar_sessao(pasta, sessao)
    participante = _validar("Participante", str(dados.get("participante", "")))
    nota_usabilidade = dados.get("usabilidade")
    if not isinstance(nota_usabilidade, int) or not NOTA_USABILIDADE_MIN <= nota_usabilidade <= NOTA_USABILIDADE_MAX:
        raise ErroTeste("Nota de usabilidade deve ser de 1 a 5.")
    ids_validos = {placa["id"] for placa in plano["placas"]}
    respostas = dados.get("respostas") or []
    for resposta in respostas:
        if resposta.get("id") not in ids_validos or not isinstance(resposta.get("cliques"), list):
            raise ErroTeste("Resposta malformada.")
    destino = Path(pasta) / sessao / "resultados" / f"{participante}.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    registro = {
        "participante": participante,
        "grupo": grupo_do_participante(participante),
        "concluido_em": datetime.now(timezone.utc).isoformat(),
        "usabilidade": nota_usabilidade,
        "notou_sugestao_errada": dados.get("notou_sugestao_errada"),
        "comentario": (dados.get("comentario") or "")[:LIMITE_CARACTERES_COMENTARIO],
        "respostas": [
            {
                "id": resposta["id"],
                "tempo_s": float(resposta.get("tempo_s", 0)),
                "esgotou": bool(resposta.get("esgotou")),
                "cliques": [[float(x), float(y)] for x, y in resposta["cliques"]][:LIMITE_CLIQUES_POR_PLACA],
            }
            for resposta in respostas
        ],
    }
    destino.write_text(json.dumps(registro, ensure_ascii=False, indent=2), encoding="utf-8")
    return destino
