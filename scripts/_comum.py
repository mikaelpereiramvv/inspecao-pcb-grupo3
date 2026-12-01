"""Utilidades compartilhadas pelos scripts (permite rodar `python scripts/.../x.py` da raiz)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp"}
ESCALA_PIXEL_8BITS = 255.0
INTENSIDADE_RUIDO_PADRAO = 0.02


def listar_imagens(pasta: Path) -> list[Path]:
    return sorted(caminho for caminho in Path(pasta).rglob("*") if caminho.suffix.lower() in EXTENSOES_IMAGEM)


def rotulo_de(imagem: Path, pasta_imagens: Path, pasta_rotulos: Path) -> Path:
    return (Path(pasta_rotulos) / imagem.relative_to(pasta_imagens)).with_suffix(".txt")


def salvar_json(objeto, caminho: Path) -> None:
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(objeto, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"Resultado salvo em {caminho}")


def formatar_percentual(valor) -> str:
    return "—" if valor is None or valor != valor else f"{valor * 100:.1f}%"


def aplicar_ruido(bgr, tipo: str, intensidade: float = INTENSIDADE_RUIDO_PADRAO, semente: int = 0):
    """Protocolo de robustez de Dias et al. (2025), parâmetro 0,02.

    gaussiano   : ruído aditivo N(0, σ²) com variância = intensidade, na escala [0, 1]
                  (mesma convenção de skimage.util.random_noise(mode='gaussian', var=...))
    sal_pimenta : fração `intensidade` dos pixels vira preto ou branco (amount=...)
    """
    import numpy as np

    gerador_aleatorio = np.random.default_rng(semente)
    imagem_normalizada = bgr.astype(np.float32) / ESCALA_PIXEL_8BITS
    if tipo == "gaussiano":
        ruido_gaussiano = gerador_aleatorio.normal(0.0, intensidade ** 0.5, imagem_normalizada.shape).astype(np.float32)
        imagem_normalizada = imagem_normalizada + ruido_gaussiano
    elif tipo == "sal_pimenta":
        mascara_ruido = gerador_aleatorio.random(imagem_normalizada.shape[:2])
        metade_intensidade = intensidade / 2
        imagem_normalizada[mascara_ruido < metade_intensidade] = 0.0
        imagem_normalizada[(mascara_ruido >= metade_intensidade) & (mascara_ruido < intensidade)] = 1.0
    elif tipo != "nenhum":
        raise ValueError(tipo)
    return (np.clip(imagem_normalizada, 0, 1) * ESCALA_PIXEL_8BITS).round().astype(np.uint8)
