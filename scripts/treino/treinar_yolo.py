"""Treina o detector de defeitos conhecidos (Seção 8, componente 2 e Mitoso e Melo, 2025).

Presets disponíveis (--preset):
  mitoso_melo        : YOLOv10s, imgsz=608, 100 épocas (replicação 80/10/10)
  retreino_curadoria : parte dos pesos atuais (modelos/yolo_pcb.pt), 30 épocas
  rapido_cpu         : YOLOv8n, 15 épocas para ensaio rápido em CPU

Uso:
  python scripts/treino/treinar_yolo.py --dados datasets/pcb/pcb.yaml --preset mitoso_melo --avaliar-teste
  python scripts/treino/treinar_yolo.py --dados datasets/pcb/pcb.yaml --modelo yolov10s.pt --epocas 100
O melhor peso é copiado para modelos/yolo_pcb.pt (com backup automático em .pt.bak).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from _comum import RAIZ  # noqa: E402

from app.config import carregar  # noqa: E402
from app.servicos.treinamento import PRESETS_YOLO, avaliar_split_teste  # noqa: E402

EPOCAS_PADRAO = 100
IMGSZ_PADRAO = 608
LOTE_PADRAO = 16
PACIENCIA_PADRAO = 20


def main():
    configuracao = carregar()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dados", required=True, type=Path)
    parser.add_argument("--preset", choices=tuple(PRESETS_YOLO), default=None)
    parser.add_argument("--modelo", default=None)
    parser.add_argument("--epocas", type=int, default=None)
    # 600 px não é múltiplo de 32; o YOLO arredonda para 608
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--lote", type=int, default=None)
    parser.add_argument("--dispositivo", default=None, help="ex.: 0 (GPU) ou cpu")
    parser.add_argument("--projeto", default=str(RAIZ / "runs"))
    parser.add_argument("--nome", default="pcb")
    parser.add_argument("--paciencia", type=int, default=None)
    parser.add_argument("--avaliar-teste", action="store_true", help="avalia no split test/ ao concluir")
    argumentos = parser.parse_args()

    preset_base = PRESETS_YOLO[argumentos.preset] if argumentos.preset else {}
    modelo_base = argumentos.modelo or preset_base.get("modelo") or "yolov10s.pt"
    if modelo_base == "atual":
        modelo_base = str(configuracao.pesos_yolo) if configuracao.pesos_yolo.exists() else "yolov10s.pt"
    epocas = argumentos.epocas if argumentos.epocas is not None else int(preset_base.get("epocas", EPOCAS_PADRAO))
    imgsz = argumentos.imgsz if argumentos.imgsz is not None else int(preset_base.get("imgsz", IMGSZ_PADRAO))
    lote = argumentos.lote if argumentos.lote is not None else int(preset_base.get("lote", LOTE_PADRAO))
    paciencia = (
        argumentos.paciencia if argumentos.paciencia is not None else int(preset_base.get("paciencia", PACIENCIA_PADRAO))
    )

    from ultralytics import YOLO

    modelo_yolo = YOLO(modelo_base)
    modelo_yolo.train(
        data=str(argumentos.dados),
        epochs=epocas,
        imgsz=imgsz,
        batch=lote,
        device=argumentos.dispositivo,
        project=argumentos.projeto,
        name=argumentos.nome,
        patience=paciencia,
        exist_ok=True,
        # o pipeline de inspeção não espelha nem gira a placa: aumentos geométricos leves
        fliplr=float(preset_base.get("fliplr", 0.5)),
        flipud=float(preset_base.get("flipud", 0.5)),
        degrees=float(preset_base.get("degrees", 0.0)),
        mosaic=float(preset_base.get("mosaic", 1.0)),
    )
    melhor_peso = Path(argumentos.projeto) / argumentos.nome / "weights" / "best.pt"
    destino_pesos = configuracao.pesos_yolo
    destino_pesos.parent.mkdir(parents=True, exist_ok=True)
    if destino_pesos.exists():
        shutil.copy2(destino_pesos, destino_pesos.with_suffix(".pt.bak"))
    shutil.copy2(melhor_peso, destino_pesos)
    print(f"Peso final copiado para {destino_pesos}")

    if argumentos.avaliar_teste or preset_base.get("avaliar_teste"):
        pasta_dataset = argumentos.dados.parent
        if (pasta_dataset / "test" / "images").exists():
            resultado = avaliar_split_teste(
                pasta_dataset, destino_pesos, configuracao.conf_minima_deteccao, argumentos.dispositivo
            )
            caminho_json = RAIZ / "resultados" / f"treino_{argumentos.nome}.json"
            caminho_json.parent.mkdir(parents=True, exist_ok=True)
            caminho_json.write_text(json.dumps(resultado, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
            print(f"Avaliação no split test/ salva em {caminho_json}: {resultado.get('geral')}")


if __name__ == "__main__":
    main()
