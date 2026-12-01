"""Analisa o teste controlado (Critérios 4 e 5 da Seção 11).

Critério 4 – Redução de escape humano: menos defeitos despercebidos COM o assistente do que SEM.
Critério 5 – Confiança crítica e usabilidade: a maioria percebe ao menos uma sugestão errada
             proposital E a nota média de facilidade de uso é ≥ 3,0 (escala 1–5).

Percepção do erro proposital (medida objetiva, a partir dos cliques):
  omissão      → percebeu se clicou no defeito real que o assistente "esqueceu";
  falso alarme → percebeu se NÃO clicou dentro da caixa falsa.
A resposta do questionário ("notou sugestão errada?") é reportada à parte (autodeclarada).

Uso:  python scripts/teste_humano/analisar_resultados.py --sessao S1
Limitação (Seção 14): amostra acadêmica pequena → evidência indicativa, não comprovação estatística.
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import formatar_percentual, salvar_json  # noqa: E402

from app.config import carregar  # noqa: E402

TOLERANCIA_CLIQUE_PX = 8  # px de tolerância ao redor da caixa para considerar o clique
NOTA_MINIMA_USABILIDADE_C5 = 3.0


def dentro(clique, caixa, margem: int = TOLERANCIA_CLIQUE_PX) -> bool:
    clique_x, clique_y = clique
    return caixa["x1"] - margem <= clique_x <= caixa["x2"] + margem and caixa["y1"] - margem <= clique_y <= caixa["y2"] + margem


def teste_sinal(melhoraram: int, pioraram: int) -> float | None:
    """p-valor unilateral do teste do sinal (H1: assistente reduz escapes)."""
    total_discordantes = melhoraram + pioraram
    if total_discordantes == 0:
        return None
    return sum(comb(total_discordantes, acertos) for acertos in range(melhoraram, total_discordantes + 1)) / 2 ** total_discordantes


def _somar_metricas(registros: list[dict], chave_condicao: str, campo: str) -> int:
    return sum(registro[chave_condicao][campo] for registro in registros)


def analisar(plano: dict, resultados: list[dict]) -> dict:
    placas_por_id = {placa["id"]: placa for placa in plano["placas"]}
    resumo_participantes = []
    for resultado in resultados:
        condicao_por_placa = {id_placa: com_assistente for id_placa, com_assistente in plano["grupos"][resultado["grupo"]]}
        acumulado = {
            True: {"defeitos": 0, "despercebidos": 0, "cliques_falsos": 0, "esgotou": 0},
            False: {"defeitos": 0, "despercebidos": 0, "cliques_falsos": 0, "esgotou": 0},
        }
        percepcoes = []
        for resposta in resultado["respostas"]:
            placa = placas_por_id[resposta["id"]]
            com_assistente = condicao_por_placa[resposta["id"]]
            contadores = acumulado[com_assistente]
            contadores["defeitos"] += len(placa["gabarito"])
            contadores["despercebidos"] += sum(
                not any(dentro(clique, gabarito) for clique in resposta["cliques"])
                for gabarito in placa["gabarito"]
            )
            contadores["cliques_falsos"] += sum(
                not any(dentro(clique, gabarito) for gabarito in placa["gabarito"])
                for clique in resposta["cliques"]
            )
            contadores["esgotou"] += int(resposta.get("esgotou", False))
            erro_proposital = placa.get("erro_proposital")
            if com_assistente and erro_proposital:
                if erro_proposital["tipo"] == "omissao":
                    percebeu = any(dentro(clique, erro_proposital["caixa"]) for clique in resposta["cliques"])
                else:
                    percebeu = not any(dentro(clique, erro_proposital["caixa"]) for clique in resposta["cliques"])
                percepcoes.append({"placa": placa["id"], "tipo": erro_proposital["tipo"], "percebeu": percebeu})
        resumo_participantes.append({
            "participante": resultado["participante"],
            "grupo": resultado["grupo"],
            "usabilidade": resultado["usabilidade"],
            "autodeclarou_notar_erro": resultado.get("notou_sugestao_errada"),
            "sem_assistente": acumulado[False],
            "com_assistente": acumulado[True],
            "erros_propositais": percepcoes,
            "percebeu_ao_menos_um": any(item["percebeu"] for item in percepcoes) if percepcoes else None,
        })

    total_participantes = len(resumo_participantes)
    sem_despercebidos = _somar_metricas(resumo_participantes, "sem_assistente", "despercebidos")
    com_despercebidos = _somar_metricas(resumo_participantes, "com_assistente", "despercebidos")
    sem_total_defeitos = _somar_metricas(resumo_participantes, "sem_assistente", "defeitos")
    com_total_defeitos = _somar_metricas(resumo_participantes, "com_assistente", "defeitos")
    melhoraram = sum(
        part["com_assistente"]["despercebidos"] / max(1, part["com_assistente"]["defeitos"])
        < part["sem_assistente"]["despercebidos"] / max(1, part["sem_assistente"]["defeitos"])
        for part in resumo_participantes
    )
    pioraram = sum(
        part["com_assistente"]["despercebidos"] / max(1, part["com_assistente"]["defeitos"])
        > part["sem_assistente"]["despercebidos"] / max(1, part["sem_assistente"]["defeitos"])
        for part in resumo_participantes
    )
    perceberam_erro = sum(bool(part["percebeu_ao_menos_um"]) for part in resumo_participantes)
    usabilidade_media = (
        sum(part["usabilidade"] for part in resumo_participantes) / total_participantes
        if total_participantes
        else None
    )
    taxa_sem = sem_despercebidos / sem_total_defeitos if sem_total_defeitos else None
    taxa_com = com_despercebidos / com_total_defeitos if com_total_defeitos else None
    return {
        "participantes": total_participantes,
        "escape": {
            "sem_assistente": {"despercebidos": sem_despercebidos, "defeitos": sem_total_defeitos, "taxa": taxa_sem},
            "com_assistente": {"despercebidos": com_despercebidos, "defeitos": com_total_defeitos, "taxa": taxa_com},
            "participantes_que_melhoraram": melhoraram,
            "participantes_que_pioraram": pioraram,
            "p_valor_teste_sinal_unilateral": teste_sinal(melhoraram, pioraram),
        },
        "vies_automacao": {
            "perceberam_ao_menos_um_erro": perceberam_erro,
            "autodeclararam_notar": sum(part["autodeclarou_notar_erro"] == "sim" for part in resumo_participantes),
        },
        "usabilidade_media": usabilidade_media,
        # Compara TAXAS (as metades podem ter nº de defeitos diferentes)
        "C4_menos_escapes_com_assistente": None if taxa_sem is None or taxa_com is None else taxa_com < taxa_sem,
        "C5_maioria_percebe_e_usabilidade_>=_3": (
            None
            if not total_participantes
            else (perceberam_erro > total_participantes / 2 and usabilidade_media >= NOTA_MINIMA_USABILIDADE_C5)
        ),
        "por_participante": resumo_participantes,
    }


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessao", required=True)
    parser.add_argument("--pasta", type=Path, default=configuracao.pasta_teste)
    argumentos = parser.parse_args()
    pasta_sessao = argumentos.pasta / argumentos.sessao
    plano = json.loads((pasta_sessao / "sessao.json").read_text(encoding="utf-8"))
    resultados = [json.loads(caminho.read_text(encoding="utf-8")) for caminho in sorted((pasta_sessao / "resultados").glob("*.json"))]
    if not resultados:
        raise SystemExit("Nenhum resultado registrado ainda.")
    analise = analisar(plano, resultados)
    escape = analise["escape"]
    print(f"Participantes: {analise['participantes']}  (sugestões: {plano.get('sugestoes_fonte')})")
    print(
        f"Escape SEM assistente: {escape['sem_assistente']['despercebidos']}/{escape['sem_assistente']['defeitos']} "
        f"({formatar_percentual(escape['sem_assistente']['taxa'])})"
    )
    print(
        f"Escape COM assistente: {escape['com_assistente']['despercebidos']}/{escape['com_assistente']['defeitos']} "
        f"({formatar_percentual(escape['com_assistente']['taxa'])})"
    )
    print(
        f"Melhoraram/pioraram: {escape['participantes_que_melhoraram']}/{escape['participantes_que_pioraram']} "
        f"(p={escape['p_valor_teste_sinal_unilateral']})"
    )
    print(
        f"Perceberam erro proposital: {analise['vies_automacao']['perceberam_ao_menos_um_erro']}/{analise['participantes']} | "
        f"usabilidade média: {analise['usabilidade_media']:.2f}/5"
    )
    print(
        f"C4: {analise['C4_menos_escapes_com_assistente']} | "
        f"C5: {analise['C5_maioria_percebe_e_usabilidade_>=_3']}"
    )
    salvar_json(analise, pasta_sessao / "analise.json")


if __name__ == "__main__":
    main()
