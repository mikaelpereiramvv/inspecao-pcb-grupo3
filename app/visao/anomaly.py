"""Bloco 2 – Detector de Anomalias (não supervisionado).

Compara a placa inspecionada com placas conformes do mesmo modelo e sinaliza
desvios inéditos ou raros que não constam nas 6 classes do YOLO
(Seção 8, componente 3). Treinado APENAS com imagens normais, como em
Bergmann et al. (2019) e Zou et al. (2022); validado nas categorias PCB1–PCB4
do VisA (scripts/treino/ajustar_anomalias.py e scripts/avaliacao/avaliar_robustez.py).

Método (baseline leve, roda em CPU, sem GPU):
  1. A imagem 600×600 é dividida em patches (janela 32 px, passo 16 px).
  2. Cada patch vira um vetor de características: média e desvio no espaço Lab,
     histograma de orientação de gradiente (8 bins) e densidade de bordas.
  3. "Memory bank" posicional: para cada célula guardam-se as características
     das placas conformes na mesma célula e nas 8 vizinhas (tolera pequeno
     desalinhamento).
  4. Score de cada célula = distância ao vizinho mais próximo no banco.
     Score da imagem = maior score de célula. Região = células acima do limiar.
  5. O limiar é calibrado nas próprias normais (quantil alto, validação cruzada
     simples), sem precisar de exemplos rotulados de cada falha.

A troca por um método profundo (ex.: PatchCore via anomalib) é possível sem
mudar o restante do sistema, pois a interface é `pontuar(bgr) -> ResultadoAnomalia`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TAMANHO_JANELA_PATCH_PX = 32
PASSO_GRADE_PATCH_PX = 16
QUANTIDADE_BINS_ORIENTACAO = 8
QUANTIDADE_CANAIS_LAB = 3
ESCALA_PIXEL_8BITS = 255.0
LIMIAR_MAGNITUDE_BORDA = 0.25
SOBEL_KERNEL_SIZE = 3
MINIMO_IMAGENS_NORMAIS = 5
FRACAO_CALIBRACAO_PADRAO = 0.2
QUANTIL_CALIBRACAO_PADRAO = 0.99
FATOR_MARGEM_LIMIAR = 1.05
EPSILON_ESTABILIDADE = 1e-6
LIMIAR_SCORE_ANOMALO = 1.0


@dataclass
class ResultadoAnomalia:
    score: float                 # score da imagem (maior célula), normalizado pelo limiar (>1 = anômalo)
    anomala: bool
    regioes: list[tuple[int, int, int, int]]  # caixas (x1, y1, x2, y2) em px da imagem 600×600
    mapa: np.ndarray             # mapa de scores por célula (normalizado pelo limiar)


def _grade(tamanho: int) -> list[int]:
    return list(range(0, tamanho - TAMANHO_JANELA_PATCH_PX + 1, PASSO_GRADE_PATCH_PX))


def _imagem_integral(matriz: np.ndarray) -> np.ndarray:
    return cv2.integral(matriz.astype(np.float64))


def _soma_janela(integral: np.ndarray, topo_y: int, esquerda_x: int) -> float:
    base_y = topo_y + TAMANHO_JANELA_PATCH_PX
    direita_x = esquerda_x + TAMANHO_JANELA_PATCH_PX
    return (
        integral[base_y, direita_x]
        - integral[topo_y, direita_x]
        - integral[base_y, esquerda_x]
        + integral[topo_y, esquerda_x]
    )


def extrair_caracteristicas(bgr: np.ndarray) -> np.ndarray:
    """Retorna tensor (linhas, colunas, d) com as características de cada patch."""
    altura, largura = bgr.shape[:2]
    imagem_lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32) / ESCALA_PIXEL_8BITS
    imagem_cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / ESCALA_PIXEL_8BITS
    gradiente_x = cv2.Sobel(imagem_cinza, cv2.CV_32F, 1, 0, ksize=SOBEL_KERNEL_SIZE)
    gradiente_y = cv2.Sobel(imagem_cinza, cv2.CV_32F, 0, 1, ksize=SOBEL_KERNEL_SIZE)
    magnitude = np.sqrt(gradiente_x * gradiente_x + gradiente_y * gradiente_y)
    angulo_normalizado = (np.arctan2(gradiente_y, gradiente_x) + np.pi) / (2 * np.pi)
    bins_orientacao = np.minimum(
        (angulo_normalizado * QUANTIDADE_BINS_ORIENTACAO).astype(np.int32),
        QUANTIDADE_BINS_ORIENTACAO - 1,
    )
    mapa_bordas = (magnitude > LIMIAR_MAGNITUDE_BORDA).astype(np.float32)

    canais_lab = [imagem_lab[:, :, canal] for canal in range(QUANTIDADE_CANAIS_LAB)]
    integrais_media = [_imagem_integral(canal) for canal in canais_lab]
    integrais_quadrado = [_imagem_integral(canal * canal) for canal in canais_lab]
    integrais_orientacao = [
        _imagem_integral(magnitude * (bins_orientacao == indice_bin))
        for indice_bin in range(QUANTIDADE_BINS_ORIENTACAO)
    ]
    integral_bordas = _imagem_integral(mapa_bordas)
    area_janela = float(TAMANHO_JANELA_PATCH_PX * TAMANHO_JANELA_PATCH_PX)

    coordenadas_y, coordenadas_x = _grade(altura), _grade(largura)
    dimensao_vetor = QUANTIDADE_CANAIS_LAB * 2 + QUANTIDADE_BINS_ORIENTACAO + 1
    tensor_caracteristicas = np.zeros((len(coordenadas_y), len(coordenadas_x), dimensao_vetor), dtype=np.float32)
    for idx_linha, coord_y in enumerate(coordenadas_y):
        for idx_coluna, coord_x in enumerate(coordenadas_x):
            vetor_patch: list[float] = []
            for canal in range(QUANTIDADE_CANAIS_LAB):
                media_canal = _soma_janela(integrais_media[canal], coord_y, coord_x) / area_janela
                media_quadrado = _soma_janela(integrais_quadrado[canal], coord_y, coord_x) / area_janela
                desvio_canal = float(np.sqrt(max(media_quadrado - media_canal * media_canal, 0.0)))
                vetor_patch.extend([media_canal, desvio_canal])
            histograma = np.array(
                [_soma_janela(integrais_orientacao[indice_bin], coord_y, coord_x) for indice_bin in range(QUANTIDADE_BINS_ORIENTACAO)],
                dtype=np.float64,
            )
            soma_histograma = histograma.sum()
            vetor_patch.extend(list(histograma / soma_histograma if soma_histograma > EPSILON_ESTABILIDADE else histograma))
            vetor_patch.append(_soma_janela(integral_bordas, coord_y, coord_x) / area_janela)
            tensor_caracteristicas[idx_linha, idx_coluna] = vetor_patch
    return tensor_caracteristicas


class DetectorAnomalias:
    def __init__(self, banco: np.ndarray, media: np.ndarray, desvio: np.ndarray, limiar: float, modelo_placa: str):
        self.banco = banco            # (N_imgs, linhas, colunas, d) já padronizado
        self.media = media
        self.desvio = desvio
        self.limiar = float(limiar)
        self.modelo_placa = modelo_placa

    # ------------------------------------------------------------------ treino
    @classmethod
    def ajustar(
        cls,
        imagens_normais: list[np.ndarray],
        modelo_placa: str,
        frac_calibracao: float = FRACAO_CALIBRACAO_PADRAO,
        quantil: float = QUANTIL_CALIBRACAO_PADRAO,
        semente: int = 0,
    ) -> "DetectorAnomalias":
        if len(imagens_normais) < MINIMO_IMAGENS_NORMAIS:
            raise ValueError(f"São necessárias ao menos {MINIMO_IMAGENS_NORMAIS} imagens conformes.")
        gerador_aleatorio = np.random.default_rng(semente)
        indices_embaralhados = gerador_aleatorio.permutation(len(imagens_normais))
        qtd_calibracao = max(1, int(len(indices_embaralhados) * frac_calibracao))
        indices_calibracao = indices_embaralhados[:qtd_calibracao]
        indices_memoria = indices_embaralhados[qtd_calibracao:]

        caracteristicas_memoria = np.stack([extrair_caracteristicas(imagens_normais[indice]) for indice in indices_memoria])
        media = caracteristicas_memoria.reshape(-1, caracteristicas_memoria.shape[-1]).mean(0)
        desvio = caracteristicas_memoria.reshape(-1, caracteristicas_memoria.shape[-1]).std(0) + EPSILON_ESTABILIDADE
        banco = (caracteristicas_memoria - media) / desvio

        modelo = cls(banco, media, desvio, limiar=LIMIAR_SCORE_ANOMALO, modelo_placa=modelo_placa)
        # Calibração: limiar = quantil dos scores máximos das normais separadas
        scores_maximos_normais = [modelo._mapa_bruto(imagens_normais[indice]).max() for indice in indices_calibracao]
        modelo.limiar = (
            float(np.quantile(scores_maximos_normais, quantil)) * FATOR_MARGEM_LIMIAR
            if scores_maximos_normais
            else LIMIAR_SCORE_ANOMALO
        )
        return modelo

    # --------------------------------------------------------------- inferência
    def _mapa_bruto(self, bgr: np.ndarray) -> np.ndarray:
        caracteristicas = (extrair_caracteristicas(bgr) - self.media) / self.desvio
        num_linhas_grade, num_colunas_grade, dimensao = caracteristicas.shape
        mapa_distancias = np.zeros((num_linhas_grade, num_colunas_grade), dtype=np.float32)
        for linha in range(num_linhas_grade):
            linha_inicio, linha_fim = max(0, linha - 1), min(num_linhas_grade, linha + 2)
            for coluna in range(num_colunas_grade):
                coluna_inicio, coluna_fim = max(0, coluna - 1), min(num_colunas_grade, coluna + 2)
                patches_vizinhos = self.banco[:, linha_inicio:linha_fim, coluna_inicio:coluna_fim, :].reshape(-1, dimensao)
                diferencas = patches_vizinhos - caracteristicas[linha, coluna]
                mapa_distancias[linha, coluna] = float(np.sqrt(np.min(np.einsum("nd,nd->n", diferencas, diferencas))))
        return mapa_distancias

    def pontuar(self, bgr: np.ndarray) -> ResultadoAnomalia:
        mapa_normalizado = self._mapa_bruto(bgr) / self.limiar
        score = float(mapa_normalizado.max())
        regioes = _regioes(mapa_normalizado > LIMIAR_SCORE_ANOMALO)
        return ResultadoAnomalia(score=score, anomala=score > LIMIAR_SCORE_ANOMALO, regioes=regioes, mapa=mapa_normalizado)

    # -------------------------------------------------------------- persistência
    def salvar(self, caminho: Path) -> None:
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            caminho,
            banco=self.banco.astype(np.float16),
            media=self.media,
            desvio=self.desvio,
            limiar=self.limiar,
            modelo_placa=self.modelo_placa,
        )

    @classmethod
    def carregar(cls, caminho: Path) -> "DetectorAnomalias":
        arquivo_npz = np.load(caminho, allow_pickle=False)
        return cls(
            arquivo_npz["banco"].astype(np.float32),
            arquivo_npz["media"],
            arquivo_npz["desvio"],
            float(arquivo_npz["limiar"]),
            str(arquivo_npz["modelo_placa"]),
        )


def _regioes(mascara: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Converte a máscara de células anômalas em caixas na imagem."""
    if not mascara.any():
        return []
    num_componentes, mapa_componentes = cv2.connectedComponents(mascara.astype(np.uint8), connectivity=8)
    caixas: list[tuple[int, int, int, int]] = []
    for componente in range(1, num_componentes):
        indices_linha, indices_coluna = np.where(mapa_componentes == componente)
        y1 = int(indices_linha.min()) * PASSO_GRADE_PATCH_PX
        x1 = int(indices_coluna.min()) * PASSO_GRADE_PATCH_PX
        y2 = int(indices_linha.max()) * PASSO_GRADE_PATCH_PX + TAMANHO_JANELA_PATCH_PX
        x2 = int(indices_coluna.max()) * PASSO_GRADE_PATCH_PX + TAMANHO_JANELA_PATCH_PX
        caixas.append((x1, y1, x2, y2))
    return caixas


class RepositorioAnomalias:
    """Carrega o detector de anomalias do modelo de placa informado nos metadados."""

    def __init__(self, pasta: Path):
        self.pasta = Path(pasta)
        self._cache: dict[str, DetectorAnomalias] = {}

    def modelos_disponiveis(self) -> list[str]:
        if not self.pasta.exists():
            return []
        return sorted(caminho.stem for caminho in self.pasta.glob("*.npz"))

    def obter(self, modelo_placa: str) -> DetectorAnomalias | None:
        chave = modelo_placa.lower()
        if chave in self._cache:
            return self._cache[chave]
        caminho = self.pasta / f"{chave}.npz"
        if not caminho.exists():
            return None
        detector = DetectorAnomalias.carregar(caminho)
        self._cache[chave] = detector
        return detector

    def invalidar(self, modelo_placa: str | None = None) -> None:
        """Limpa o cache para recarregar modelos recém-treinados do disco."""
        if modelo_placa is None:
            self._cache.clear()
        else:
            self._cache.pop(modelo_placa.lower(), None)
