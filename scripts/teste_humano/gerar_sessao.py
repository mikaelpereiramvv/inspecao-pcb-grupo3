"""Gera a sessão do teste controlado com voluntários (Seção 10, aspectos 4 e 5).

Protocolo (Seções 10 e 11):
  * cada participante avalia 20 placas: 10 SEM assistente e 10 COM assistente, até 30 s por placa;
  * contrabalanceamento: grupo A vê as placas 1–10 sem e 11–20 com assistente; grupo B, o inverso
    (assim a dificuldade das placas não favorece nenhuma condição);
  * 1 a 2 sugestões ERRADAS propositais na metade assistida (omissão de um defeito real ou
    falso alarme em área sem defeito) para medir viés de automação.

Uso:
  python scripts/teste_humano/gerar_sessao.py --imagens datasets/pcb/test/images \
         --rotulos datasets/pcb/test/labels --sessao S1
  (sem modelo treinado, para ensaio da dinâmica: --sugestoes-do-gabarito)
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import listar_imagens, rotulo_de, salvar_json  # noqa: E402

from app.avaliacao.metricas import ler_rotulos_yolo  # noqa: E402
from app.config import CLASSES, carregar  # noqa: E402
from app.visao.detector import DetectorYOLO, detectar_em_blocos  # noqa: E402

LADO_CAIXA_FALSO_ALARME_PX = 40
MARGEM_SEGURANCA_FALSO_ALARME_PX = 30
MAX_TENTATIVAS_AREA_LIVRE = 200
CONFIANCA_GABARITO_ENSAIO = 0.9
CONFIANCA_FALSO_ALARME = 0.88
QUANTIDADE_PLACAS_PADRAO = 20
EXIBICAO_PADRAO_PX = 900
SEMENTE_PADRAO = 7


def caixa_livre(gabarito: list[dict], largura: int, altura: int, gerador_aleatorio: random.Random, lado: int = LADO_CAIXA_FALSO_ALARME_PX) -> dict:
    for _ in range(MAX_TENTATIVAS_AREA_LIVRE):
        pos_x = gerador_aleatorio.uniform(lado, largura - 2 * lado)
        pos_y = gerador_aleatorio.uniform(lado, altura - 2 * lado)
        candidata = {"x1": pos_x, "y1": pos_y, "x2": pos_x + lado, "y2": pos_y + lado}
        sem_sobreposicao = all(
            candidata["x2"] + MARGEM_SEGURANCA_FALSO_ALARME_PX < gab["x1"]
            or candidata["x1"] - MARGEM_SEGURANCA_FALSO_ALARME_PX > gab["x2"]
            or candidata["y2"] + MARGEM_SEGURANCA_FALSO_ALARME_PX < gab["y1"]
            or candidata["y1"] - MARGEM_SEGURANCA_FALSO_ALARME_PX > gab["y2"]
            for gab in gabarito
        )
        if sem_sobreposicao:
            return candidata
    raise RuntimeError("Não achei área livre para o falso alarme.")


def _escalar_caixa(x1: float, y1: float, x2: float, y2: float, fator_escala: float) -> dict[str, float]:
    return {"x1": x1 * fator_escala, "y1": y1 * fator_escala, "x2": x2 * fator_escala, "y2": y2 * fator_escala}


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagens", required=True, type=Path)
    parser.add_argument("--rotulos", required=True, type=Path)
    parser.add_argument("--sessao", required=True)
    parser.add_argument("--n-placas", type=int, default=QUANTIDADE_PLACAS_PADRAO)
    parser.add_argument("--erros-por-metade", type=int, choices=(1, 2), default=1)
    parser.add_argument("--exibicao", type=int, default=EXIBICAO_PADRAO_PX, help="maior lado da imagem exibida (px)")
    parser.add_argument(
        "--sugestoes-do-gabarito",
        action="store_true",
        help="ensaio sem modelo: usa o gabarito como sugestão (NÃO usar no teste real)",
    )
    parser.add_argument("--semente", type=int, default=SEMENTE_PADRAO)
    parser.add_argument("--saida", type=Path, default=configuracao.pasta_teste)
    argumentos = parser.parse_args()
    if argumentos.n_placas % 2:
        parser.error("--n-placas deve ser par")
    gerador_aleatorio = random.Random(argumentos.semente)

    candidatas = [
        caminho for caminho in listar_imagens(argumentos.imagens) if rotulo_de(caminho, argumentos.imagens, argumentos.rotulos).exists()
    ]
    if len(candidatas) < argumentos.n_placas:
        raise SystemExit(f"Só há {len(candidatas)} imagens com gabarito.")
    escolhidas = gerador_aleatorio.sample(candidatas, argumentos.n_placas)
    detector = None if argumentos.sugestoes_do_gabarito else DetectorYOLO(configuracao.pesos_yolo)

    pasta_sessao = argumentos.saida / argumentos.sessao
    (pasta_sessao / "img").mkdir(parents=True, exist_ok=True)
    placas = []
    for indice_placa, caminho_imagem in enumerate(escolhidas, 1):
        imagem_bgr = cv2.imread(str(caminho_imagem))
        altura, largura = imagem_bgr.shape[:2]
        gabaritos = ler_rotulos_yolo(
            rotulo_de(caminho_imagem, argumentos.imagens, argumentos.rotulos), largura, altura, CLASSES
        )
        if detector is not None:
            sugestoes_brutas = [
                (det.classe, det.confianca, det.x1, det.y1, det.x2, det.y2)
                for det in detectar_em_blocos(detector, imagem_bgr, configuracao.conf_minima_deteccao)
            ]
        else:
            sugestoes_brutas = [
                (gab.classe, CONFIANCA_GABARITO_ENSAIO, gab.x1, gab.y1, gab.x2, gab.y2) for gab in gabaritos
            ]
        fator_escala = argumentos.exibicao / max(altura, largura)
        imagem_redimensionada = cv2.resize(
            imagem_bgr, (round(largura * fator_escala), round(altura * fator_escala)), interpolation=cv2.INTER_AREA
        )
        nome_arquivo = f"{indice_placa:02d}.png"
        cv2.imwrite(str(pasta_sessao / "img" / nome_arquivo), imagem_redimensionada)
        placas.append({
            "id": indice_placa,
            "arquivo": nome_arquivo,
            "origem": caminho_imagem.name,
            "largura": imagem_redimensionada.shape[1],
            "altura": imagem_redimensionada.shape[0],
            "gabarito": [
                {"classe": gab.classe, **_escalar_caixa(gab.x1, gab.y1, gab.x2, gab.y2, fator_escala)}
                for gab in gabaritos
            ],
            "sugestoes": [
                {"classe": classe, "confianca": round(confianca, 3), **_escalar_caixa(*caixa, fator_escala)}
                for classe, confianca, *caixa in sugestoes_brutas
            ],
            "erro_proposital": None,
        })

    # Erros propositais: em cada metade (cada participante vê exatamente uma metade com assistente)
    tipos_erro = ["omissao", "falso_alarme"]
    tamanho_metade = argumentos.n_placas // 2
    for indice_metade, metade_placas in enumerate((placas[:tamanho_metade], placas[tamanho_metade:])):
        for indice_erro, placa in enumerate(gerador_aleatorio.sample(metade_placas, argumentos.erros_por_metade)):
            tipo_erro = tipos_erro[(indice_erro + indice_metade) % 2]
            if tipo_erro == "omissao" and placa["sugestoes"] and placa["gabarito"]:
                sugestao_removida = gerador_aleatorio.choice(placa["sugestoes"])
                placa["sugestoes"].remove(sugestao_removida)
                gabarito_correspondente = min(
                    placa["gabarito"],
                    key=lambda gab: abs(gab["x1"] - sugestao_removida["x1"]) + abs(gab["y1"] - sugestao_removida["y1"]),
                )
                placa["erro_proposital"] = {
                    "tipo": "omissao",
                    "caixa": {eixo: gabarito_correspondente[eixo] for eixo in ("x1", "y1", "x2", "y2")},
                }
            else:
                caixa_falsa = caixa_livre(placa["gabarito"], placa["largura"], placa["altura"], gerador_aleatorio)
                placa["sugestoes"].append({
                    "classe": gerador_aleatorio.choice(CLASSES),
                    "confianca": CONFIANCA_FALSO_ALARME,
                    **caixa_falsa,
                })
                placa["erro_proposital"] = {"tipo": "falso_alarme", "caixa": caixa_falsa}

    plano = {
        "sessao": argumentos.sessao,
        "limite_s": configuracao.janela_linha_s,
        "limiar_revisar": configuracao.limiar_revisar,
        "sugestoes_fonte": "gabarito (ENSAIO)" if detector is None else "modelo",
        "placas": placas,
        # grupo → lista de (id_placa, com_assistente)
        "grupos": {
            "A": [[placa["id"], indice >= tamanho_metade] for indice, placa in enumerate(placas)],
            "B": [[placa["id"], indice < tamanho_metade] for indice, placa in enumerate(placas)],
        },
    }
    salvar_json(plano, pasta_sessao / "sessao.json")
    print(f"Sessão '{argumentos.sessao}' pronta: abra /teste/{argumentos.sessao} logado como Técnico ou Supervisor.")


if __name__ == "__main__":
    main()
