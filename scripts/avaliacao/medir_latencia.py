"""Seção 10, aspecto 3 – Velocidade de processamento (Critério 3: média < 5 s por placa).

Mede a latência PONTA A PONTA do serviço (decodificação, pré-processamento, YOLO, anomalias,
anotação e gravação em banco/disco) no computador de teste do grupo, frente à janela de ~30 s.
Usa um banco temporário: não polui o banco do posto.

Uso:
  python scripts/avaliacao/medir_latencia.py --imagens datasets/pcb/test/images --n 50 --modelo-placa HRIPCB
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import RAIZ, listar_imagens, salvar_json  # noqa: E402

from app.config import carregar  # noqa: E402
from app.dados.metadata import simular  # noqa: E402
from app.servicos.inspecao import ServicoInspecao  # noqa: E402

PERCENTIL_ALTO_LATENCIA = 95
QUANTIDADE_PADRAO_AMOSTRAS = 50


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imagens", required=True, type=Path)
    parser.add_argument("--n", type=int, default=QUANTIDADE_PADRAO_AMOSTRAS)
    parser.add_argument("--modelo-placa", default="HRIPCB")
    parser.add_argument("--saida", type=Path, default=RAIZ / "resultados" / "latencia.json")
    argumentos = parser.parse_args()

    with tempfile.TemporaryDirectory() as pasta_temporaria:
        configuracao.banco = Path(pasta_temporaria) / "lat.db"
        configuracao.pasta_imagens = Path(pasta_temporaria) / "img"
        servico = ServicoInspecao(configuracao)
        if not servico.detector.disponivel:
            raise SystemExit(f"Detector indisponível: {servico.detector.motivo_indisponivel}")
        imagens = listar_imagens(argumentos.imagens)[: argumentos.n + 1]
        servico.inspecionar(imagens[0].read_bytes(), simular(argumentos.modelo_placa), "BENCH")  # aquecimento
        tempos_s = []
        for caminho_imagem in imagens[1:]:
            inicio_s = time.perf_counter()
            servico.inspecionar(caminho_imagem.read_bytes(), simular(argumentos.modelo_placa), "BENCH")
            tempos_s.append(time.perf_counter() - inicio_s)
    vetor_tempos = np.array(tempos_s)
    resumo = {
        "n": len(vetor_tempos),
        "media_s": float(vetor_tempos.mean()),
        "mediana_s": float(np.median(vetor_tempos)),
        "p95_s": float(np.percentile(vetor_tempos, PERCENTIL_ALTO_LATENCIA)),
        "max_s": float(vetor_tempos.max()),
        "janela_linha_s": configuracao.janela_linha_s,
        "C3_latencia_<_5s": bool(vetor_tempos.mean() < configuracao.latencia_alvo_s),
    }
    print(
        f"Latência ponta a ponta: média {resumo['media_s']:.2f}s · p95 {resumo['p95_s']:.2f}s · máx {resumo['max_s']:.2f}s "
        f"→ Critério 3 {'ATENDIDO' if resumo['C3_latencia_<_5s'] else 'NÃO atendido'}"
    )
    salvar_json(resumo, argumentos.saida)


if __name__ == "__main__":
    main()
