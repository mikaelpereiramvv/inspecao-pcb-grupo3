"""Módulo de Treinamento de Dados (YOLO + Detector de Anomalias).

Implementa na aplicação web e via API o laço completo de preparação,
validação, treino/retreino e recarga de modelos previstos na Arquitetura v1:
  - Importação e validação/limpeza de conjuntos de dados (YOLO ou Pascal VOC);
  - Divisão 80/10/10 (replicação do protocolo de Mitoso e Melo, 2025) — com opção
    aleatória ou agrupada por placa/template para evitar vazamento (Seção 6.2);
  - Incorporação opcional das correções aprovadas pela Curadoria (`curadoria_yolo`);
  - Execução em segundo plano do treino/retreino YOLO com presets configuráveis,
    backup automático dos pesos anteriores e recarga a quente no `ServicoInspecao`;
  - Ajuste do detector de anomalias não supervisionado a partir de placas conformes.
"""
from __future__ import annotations

import io
import json
import os
import random
import re
import shutil
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from ..avaliacao.metricas import Caixa, avaliar, criterios, ler_rotulos_yolo
from ..config import CLASSES, Config
from ..visao import preprocess
from ..visao.anomaly import DetectorAnomalias
from ..visao.detector import DetectorYOLO, detectar_em_blocos

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp"}
PADRAO_PLACA = re.compile(r"^(?P<template>\d+)_(?P<classe>[a-z_]+?)_(?P<idx>\d+)", re.IGNORECASE)
PADRAO_SLUG = re.compile(r"[^a-zA-Z0-9_-]+")
TAMANHO_MAX_SLUG = 64
TAMANHO_SUFIXO_UUID = 4
TAMANHO_PREFIXO_UUID = 8
TAMANHO_ID_JOB = 10

TOLERANCIA_SOMA_FRACOES = 1e-3
TAMANHO_MIN_CAIXA_NORM = 1e-5
TAMANHO_MIN_CAIXA_PX = 1.0
MINIMO_IMAGENS_DIVISAO = 3
MINIMO_IMAGENS_ANOMALIA = 5
LIMITE_HISTORICO_JOBS = 30
INTERVALO_CONFIANCA_AVALIACAO = 0.001
TAMANHO_MINIMO_IMGSZ_YOLO = 32
TAMANHO_RECORTE_SINTETICO_PX = 600
METADE_RECORTE_SINTETICO_PX = TAMANHO_RECORTE_SINTETICO_PX // 2
DESLOCAMENTO_ALEATORIO_RECORTE_PX = 150
LARGURA_PLACA_SINTETICA_PX = 1200
ALTURA_PLACA_SINTETICA_PX = 900
QUALIDADE_JPEG_SINTETICO = 95

SINONIMOS_VOC = {classe: classe for classe in CLASSES}

PRESETS_YOLO: dict[str, dict] = {
    "mitoso_melo": {
        "titulo": "Replicação Mitoso e Melo (2025) – YOLOv10s 80/10/10",
        "descricao": "YOLOv10 Small com divisão 80% treino / 10% validação / 10% teste e aumentos geométricos leves.",
        "modelo": "yolov10s.pt",
        "epocas": 100,
        "imgsz": 608,
        "lote": 16,
        "paciencia": 20,
        "fliplr": 0.5,
        "flipud": 0.5,
        "degrees": 0.0,
        "mosaic": 1.0,
        "avaliar_teste": True,
    },
    "retreino_curadoria": {
        "titulo": "Retreino incremental com Curadoria",
        "descricao": "Parte dos pesos atuais (modelos/yolo_pcb.pt) incorporando correções aprovadas pelo Técnico.",
        "modelo": "atual",
        "epocas": 30,
        "imgsz": 608,
        "lote": 16,
        "paciencia": 10,
        "fliplr": 0.5,
        "flipud": 0.5,
        "degrees": 0.0,
        "mosaic": 1.0,
        "avaliar_teste": True,
    },
    "rapido_cpu": {
        "titulo": "Ensaio rápido (YOLOv8n / CPU)",
        "descricao": "Treino curto com arquitetura leve para validar o pipeline de ponta a ponta.",
        "modelo": "yolov8n.pt",
        "epocas": 15,
        "imgsz": 608,
        "lote": 8,
        "paciencia": 10,
        "fliplr": 0.5,
        "flipud": 0.5,
        "degrees": 0.0,
        "mosaic": 0.5,
        "avaliar_teste": True,
    },
}


class ErroTreinamento(ValueError):
    """Erro de validação ou operação no fluxo de treinamento."""


def _agora() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitizar_nome(nome: str, padrao: str = "dataset") -> str:
    nome_limpo = PADRAO_SLUG.sub("_", (nome or "").strip()).strip("_")
    return nome_limpo[:TAMANHO_MAX_SLUG] or padrao


def chave_placa(nome: str, nivel: str) -> str:
    """Extrai identificador de agrupamento (imagem original ou template) no padrão HRIPCB."""
    correspondencia = PADRAO_PLACA.match(nome)
    if not correspondencia:
        return nome
    if nivel == "template":
        return correspondencia.group("template")
    return (
        f"{correspondencia.group('template')}_"
        f"{correspondencia.group('classe').lower()}_"
        f"{correspondencia.group('idx')}"
    )


def listar_imagens(pasta: Path) -> list[Path]:
    diretorio = Path(pasta)
    if not diretorio.exists():
        return []
    return sorted(
        caminho
        for caminho in diretorio.rglob("*")
        if caminho.is_file() and caminho.suffix.lower() in EXTENSOES_IMAGEM
    )


def _vincular_ou_copiar(origem: Path, destino: Path) -> None:
    """Cria hardlink ou copia arquivo (evita falha de symlink sem privilégio no Windows)."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() or destino.is_symlink():
        destino.unlink()
    try:
        os.link(origem.resolve(), destino)
    except OSError:
        shutil.copy2(origem, destino)


def _normalizar_classe_voc(nome: str) -> str:
    nome_normalizado = (nome or "").strip().lower().replace(" ", "_").replace("-", "_")
    if nome_normalizado not in SINONIMOS_VOC:
        raise ErroTreinamento(f"Classe desconhecida no XML Pascal VOC: {nome!r}")
    return SINONIMOS_VOC[nome_normalizado]


def converter_voc_xml(xml_path: Path) -> tuple[list[str], int, int]:
    """Converte um arquivo XML Pascal VOC para linhas no formato YOLO."""
    raiz_xml = ET.parse(xml_path).getroot()
    largura = int(float(raiz_xml.findtext("size/width") or 0))
    altura = int(float(raiz_xml.findtext("size/height") or 0))
    if largura <= 0 or altura <= 0:
        raise ErroTreinamento(f"Dimensões inválidas no XML: {xml_path.name}")
    linhas_yolo: list[str] = []
    for objeto_xml in raiz_xml.iter("object"):
        classe = _normalizar_classe_voc(objeto_xml.findtext("name") or "")
        caixa_xml = objeto_xml.find("bndbox")
        if caixa_xml is None:
            continue
        x1, y1, x2, y2 = (float(caixa_xml.findtext(campo) or 0) for campo in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0.0, min(x1, x2)), min(float(largura), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(altura), max(y1, y2))
        if x2 - x1 < TAMANHO_MIN_CAIXA_PX or y2 - y1 < TAMANHO_MIN_CAIXA_PX:
            continue
        centro_x = (x1 + x2) / 2 / largura
        centro_y = (y1 + y2) / 2 / altura
        largura_norm = (x2 - x1) / largura
        altura_norm = (y2 - y1) / altura
        linhas_yolo.append(
            f"{CLASSES.index(classe)} {centro_x:.6f} {centro_y:.6f} {largura_norm:.6f} {altura_norm:.6f}"
        )
    return linhas_yolo, largura, altura


def _limpar_linhas_yolo(texto: str) -> tuple[list[str], int, Counter]:
    """Valida linhas YOLO, descartando entradas malformadas ou fora de [0, 1]."""
    linhas_validas: list[str] = []
    caixas_descartadas = 0
    contagem_classes: Counter = Counter()
    for linha_bruta in texto.splitlines():
        partes = linha_bruta.split()
        if not partes:
            continue
        if len(partes) < 5:
            caixas_descartadas += 1
            continue
        try:
            indice_classe = int(partes[0])
            centro_x, centro_y, largura_norm, altura_norm = map(float, partes[1:5])
        except ValueError:
            caixas_descartadas += 1
            continue
        if not (0 <= indice_classe < len(CLASSES)):
            caixas_descartadas += 1
            continue
        limites_validos = (
            0.0 <= centro_x <= 1.0
            and 0.0 <= centro_y <= 1.0
            and 0.0 < largura_norm <= 1.0
            and 0.0 < altura_norm <= 1.0
        )
        if not limites_validos:
            caixas_descartadas += 1
            continue
        x1 = max(0.0, centro_x - largura_norm / 2)
        y1 = max(0.0, centro_y - altura_norm / 2)
        x2 = min(1.0, centro_x + largura_norm / 2)
        y2 = min(1.0, centro_y + altura_norm / 2)
        largura_ajustada, altura_ajustada = x2 - x1, y2 - y1
        if largura_ajustada <= TAMANHO_MIN_CAIXA_NORM or altura_ajustada <= TAMANHO_MIN_CAIXA_NORM:
            caixas_descartadas += 1
            continue
        linhas_validas.append(
            f"{indice_classe} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {largura_ajustada:.6f} {altura_ajustada:.6f}"
        )
        contagem_classes[CLASSES[indice_classe]] += 1
    return linhas_validas, caixas_descartadas, contagem_classes


def _coletar_pares_yolo(pasta: Path) -> list[tuple[Path, Path | None, str]]:
    """Encontra pares (imagem, rotulo_txt) em uma pasta YOLO plana ou já particionada."""
    pasta = Path(pasta)
    if not pasta.exists():
        raise ErroTreinamento(f"Pasta de dataset não encontrada: {pasta}")
    pares: list[tuple[Path, Path | None, str]] = []
    sub_splits = [pasta / split for split in ("train", "val", "test") if (pasta / split / "images").exists()]
    if sub_splits:
        raizes = [(split / "images", split / "labels", split.name) for split in sub_splits]
    elif (pasta / "images").exists():
        raizes = [(pasta / "images", pasta / "labels", "root")]
    else:
        raizes = [(pasta, pasta, "root")]

    caminhos_vistos: set[Path] = set()
    for raiz_imagens, raiz_rotulos, origem in raizes:
        for caminho_imagem in listar_imagens(raiz_imagens):
            if caminho_imagem.resolve() in caminhos_vistos:
                continue
            caminhos_vistos.add(caminho_imagem.resolve())
            try:
                caminho_relativo = caminho_imagem.relative_to(raiz_imagens)
            except ValueError:
                caminho_relativo = Path(caminho_imagem.name)
            candidato_rotulo = (raiz_rotulos / caminho_relativo).with_suffix(".txt")
            if not candidato_rotulo.exists():
                candidato_plano = raiz_rotulos / f"{caminho_imagem.stem}.txt"
                candidato_rotulo = candidato_plano if candidato_plano.exists() else None
            pares.append((caminho_imagem, candidato_rotulo, origem))
    return pares


def inspecionar_dataset(pasta: Path) -> dict:
    """Analisa integridade, distribuição de classes e splits de um dataset YOLO."""
    pasta = Path(pasta)
    if not pasta.exists():
        raise ErroTreinamento(f"Dataset não encontrado em {pasta}")
    pares = _coletar_pares_yolo(pasta)
    por_classe: Counter = Counter({classe: 0 for classe in CLASSES})
    sem_rotulo = 0
    caixas_invalidas = 0
    imagens_por_split: Counter = Counter()
    templates_unicos: set[str] = set()
    placas_unicas: set[str] = set()

    for caminho_imagem, caminho_rotulo, origem in pares:
        imagens_por_split[origem] += 1
        correspondencia = PADRAO_PLACA.match(caminho_imagem.stem)
        if correspondencia:
            templates_unicos.add(correspondencia.group("template"))
            placas_unicas.add(chave_placa(caminho_imagem.stem, "imagem"))
        if caminho_rotulo is None or not caminho_rotulo.exists():
            sem_rotulo += 1
            continue
        _, descartadas, contagem = _limpar_linhas_yolo(caminho_rotulo.read_text(encoding="utf-8", errors="ignore"))
        caixas_invalidas += descartadas
        por_classe.update(contagem)

    divisao = None
    caminho_divisao = pasta / "divisao.json"
    if caminho_divisao.exists():
        try:
            divisao = json.loads(caminho_divisao.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            divisao = None

    avisos: list[str] = []
    if not pares:
        avisos.append("Nenhuma imagem encontrada neste diretório.")
    if sem_rotulo:
        avisos.append(f"{sem_rotulo} imagem(ns) sem arquivo de rótulo .txt (tratadas como fundo sem defeito).")
    if caixas_invalidas:
        avisos.append(f"{caixas_invalidas} caixa(s) fora dos limites ou malformada(s) detectada(s).")

    return {
        "nome": pasta.name,
        "pasta": str(pasta),
        "total_imagens": len(pares),
        "total_caixas": sum(por_classe.values()),
        "sem_rotulo": sem_rotulo,
        "caixas_invalidas": caixas_invalidas,
        "por_classe": {classe: por_classe[classe] for classe in CLASSES},
        "splits": dict(imagens_por_split),
        "templates_detectados": len(templates_unicos),
        "placas_detectadas": len(placas_unicas),
        "tem_yaml": (pasta / "pcb.yaml").exists(),
        "divisao": divisao,
        "avisos": avisos,
    }


def listar_datasets(pasta_datasets: Path, pasta_curadoria: Path | None = None) -> list[dict]:
    """Lista datasets disponíveis em `datasets/` e o conjunto exportado da curadoria."""
    itens: list[dict] = []
    if pasta_curadoria and Path(pasta_curadoria).exists() and listar_imagens(Path(pasta_curadoria)):
        info_curadoria = inspecionar_dataset(Path(pasta_curadoria))
        info_curadoria["origem"] = "curadoria"
        itens.append(info_curadoria)
    raiz = Path(pasta_datasets)
    if raiz.exists():
        for subpasta in sorted(raiz.iterdir()):
            if subpasta.is_dir():
                info_dataset = inspecionar_dataset(subpasta)
                info_dataset["origem"] = "datasets"
                itens.append(info_dataset)
    return itens


def importar_zip_dataset(conteudo_zip: bytes, pasta_datasets: Path, nome: str) -> dict:
    """Importa um arquivo ZIP contendo imagens e anotações (YOLO .txt ou Pascal VOC .xml)."""
    slug = sanitizar_nome(nome, "importado")
    destino = (Path(pasta_datasets) / slug).resolve()
    raiz_datasets = Path(pasta_datasets).resolve()
    if destino == raiz_datasets or raiz_datasets not in destino.parents:
        raise ErroTreinamento("Nome de dataset inválido.")

    try:
        arquivo_zip = zipfile.ZipFile(io.BytesIO(conteudo_zip))
    except zipfile.BadZipFile as erro_zip:
        raise ErroTreinamento("Arquivo ZIP inválido ou corrompido.") from erro_zip

    with arquivo_zip:
        membros = [membro for membro in arquivo_zip.infolist() if not membro.is_dir()]
        if not membros:
            raise ErroTreinamento("O arquivo ZIP está vazio.")

        pasta_imagens = destino / "images"
        pasta_rotulos = destino / "labels"
        pasta_imagens.mkdir(parents=True, exist_ok=True)
        pasta_rotulos.mkdir(parents=True, exist_ok=True)

        imagens_salvas: dict[str, Path] = {}
        rotulos_txt: dict[str, str] = {}
        rotulos_xml: dict[str, bytes] = {}

        for membro in membros:
            partes_caminho = Path(membro.filename).parts
            if any(parte in ("..", "__MACOSX") or parte.startswith(".") for parte in partes_caminho):
                continue
            if Path(membro.filename).is_absolute():
                raise ErroTreinamento("ZIP contém caminho absoluto não permitido.")
            caminho_membro = Path(membro.filename)
            sufixo = caminho_membro.suffix.lower()
            dados = arquivo_zip.read(membro)
            if sufixo in EXTENSOES_IMAGEM:
                buffer_imagem = np.frombuffer(dados, np.uint8)
                if cv2.imdecode(buffer_imagem, cv2.IMREAD_COLOR) is None:
                    continue
                destino_imagem = (pasta_imagens / caminho_membro.name).resolve()
                if pasta_imagens.resolve() not in destino_imagem.parents:
                    raise ErroTreinamento("Caminho inválido dentro do ZIP.")
                destino_imagem.write_bytes(dados)
                imagens_salvas[caminho_membro.stem] = destino_imagem
            elif sufixo == ".txt" and caminho_membro.name.lower() not in ("classes.txt", "readme.txt"):
                rotulos_txt[caminho_membro.stem] = dados.decode("utf-8", errors="ignore")
            elif sufixo == ".xml":
                rotulos_xml[caminho_membro.stem] = dados

        if not imagens_salvas:
            shutil.rmtree(destino, ignore_errors=True)
            raise ErroTreinamento("Nenhuma imagem válida encontrada no ZIP.")

        convertidos_voc = 0
        for identificador_imagem in imagens_salvas:
            if identificador_imagem in rotulos_txt:
                linhas, _, _ = _limpar_linhas_yolo(rotulos_txt[identificador_imagem])
                (pasta_rotulos / f"{identificador_imagem}.txt").write_text(
                    "\n".join(linhas) + ("\n" if linhas else ""), encoding="utf-8"
                )
            elif identificador_imagem in rotulos_xml:
                xml_temporario = pasta_rotulos / f"{identificador_imagem}.xml.tmp"
                xml_temporario.write_bytes(rotulos_xml[identificador_imagem])
                try:
                    linhas, _, _ = converter_voc_xml(xml_temporario)
                finally:
                    xml_temporario.unlink(missing_ok=True)
                (pasta_rotulos / f"{identificador_imagem}.txt").write_text(
                    "\n".join(linhas) + ("\n" if linhas else ""), encoding="utf-8"
                )
                convertidos_voc += 1

    resumo_dataset = inspecionar_dataset(destino)
    resumo_dataset["convertidos_voc"] = convertidos_voc
    return resumo_dataset


def _salvar_imagem_normal(destino: Path, nome_base: str, conteudo_imagem: bytes) -> bool:
    try:
        imagem_bgr = preprocess.decodificar(conteudo_imagem)
    except preprocess.ImagemInvalida:
        return False
    nome_arquivo = f"{uuid.uuid4().hex[:TAMANHO_PREFIXO_UUID]}_{sanitizar_nome(nome_base, 'normal')}.png"
    (destino / nome_arquivo).write_bytes(preprocess.codificar_png(imagem_bgr))
    return True


def importar_normais(arquivos: list[tuple[str, bytes]], pasta_normais: Path, modelo_placa: str) -> dict:
    """Salva imagens conformes (ou ZIP de imagens) para treino do detector de anomalias."""
    modelo = sanitizar_nome(modelo_placa, "")
    if not modelo:
        raise ErroTreinamento("Informe o modelo da placa (ex.: HRIPCB, pcb1, SINTETICA).")
    destino = Path(pasta_normais) / modelo.lower()
    destino.mkdir(parents=True, exist_ok=True)

    salvas = 0
    ignoradas = 0
    for nome_arquivo, conteudo in arquivos:
        if nome_arquivo.lower().endswith(".zip"):
            try:
                with zipfile.ZipFile(io.BytesIO(conteudo)) as arquivo_zip:
                    for membro in arquivo_zip.infolist():
                        caminho_membro = Path(membro.filename)
                        if membro.is_dir() or caminho_membro.suffix.lower() not in EXTENSOES_IMAGEM:
                            continue
                        if any(parte in ("..", "__MACOSX") for parte in caminho_membro.parts):
                            continue
                        if _salvar_imagem_normal(destino, caminho_membro.stem, arquivo_zip.read(membro)):
                            salvas += 1
                        else:
                            ignoradas += 1
            except zipfile.BadZipFile as erro_zip:
                raise ErroTreinamento(f"ZIP inválido: {nome_arquivo}") from erro_zip
        else:
            if _salvar_imagem_normal(destino, Path(nome_arquivo).stem, conteudo):
                salvas += 1
            else:
                ignoradas += 1

    total_disponivel = len(listar_imagens(destino))
    if salvas == 0 and total_disponivel == 0:
        raise ErroTreinamento("Nenhuma imagem válida foi importada.")
    return {
        "modelo_placa": modelo,
        "salvas_agora": salvas,
        "ignoradas": ignoradas,
        "total_disponivel": total_disponivel,
        "pasta": str(destino),
    }


def _escrever_split(itens: list[tuple[Path, list[str], str]], destino: Path) -> int:
    (destino / "images").mkdir(parents=True, exist_ok=True)
    (destino / "labels").mkdir(parents=True, exist_ok=True)
    total_caixas = 0
    for caminho_imagem, linhas_yolo, stem_saida in itens:
        _vincular_ou_copiar(caminho_imagem, destino / "images" / f"{stem_saida}{caminho_imagem.suffix.lower()}")
        (destino / "labels" / f"{stem_saida}.txt").write_text(
            "\n".join(linhas_yolo) + ("\n" if linhas_yolo else ""), encoding="utf-8"
        )
        total_caixas += len(linhas_yolo)
    return total_caixas


def preparar_dataset_yolo(
    fontes: list[Path],
    pasta_saida: Path,
    estrategia: str = "80_10_10",
    agrupamento: str = "aleatorio",
    frac_treino: float = 0.80,
    frac_val: float = 0.10,
    frac_teste: float = 0.10,
    incluir_curadoria: bool = True,
    pasta_curadoria: Path | None = None,
    fonte_teste: Path | None = None,
    limpar_rotulos: bool = True,
    semente: int = 42,
) -> dict:
    """Prepara e divide dataset YOLO para treino/validação/teste.

    Estratégias:
      - '80_10_10': divisão 80% treino, 10% validação, 10% teste (replicação de
        Mitoso e Melo, 2025 com agrupamento='aleatorio', ou sem vazamento com
        agrupamento='imagem'|'template').
      - 'por_placa': protocolo sem vazamento separando placas inteiras de `fonte_teste`
        e descartando recortes derivados delas no treino.
      - 'curadoria_incremental': junta as fontes e a curadoria aprovada na proporção configurada.
    """
    if estrategia not in ("80_10_10", "por_placa", "curadoria_incremental"):
        raise ErroTreinamento(f"Estratégia inválida: {estrategia}")
    if agrupamento not in ("aleatorio", "imagem", "template"):
        raise ErroTreinamento(f"Agrupamento inválido: {agrupamento}")
    if abs((frac_treino + frac_val + frac_teste) - 1.0) > TOLERANCIA_SOMA_FRACOES:
        raise ErroTreinamento("As frações de treino + validação + teste devem somar 1.0 (100%).")

    pasta_saida = Path(pasta_saida)
    if pasta_saida.exists():
        shutil.rmtree(pasta_saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)

    origens = [Path(fonte) for fonte in fontes]
    imagens_da_curadoria = 0
    if incluir_curadoria and pasta_curadoria and Path(pasta_curadoria).exists():
        if listar_imagens(Path(pasta_curadoria)):
            origens.append(Path(pasta_curadoria))

    if not origens:
        raise ErroTreinamento("Informe ao menos uma fonte de dados (dataset ou curadoria).")

    coletados: list[tuple[Path, list[str], str]] = []
    stems_usados: set[str] = set()
    contagem_pre_aumento: Counter = Counter({classe: 0 for classe in CLASSES})
    caixas_descartadas = 0
    sem_rotulo = 0

    for idx_fonte, pasta_fonte in enumerate(origens):
        eh_curadoria = pasta_curadoria is not None and Path(pasta_fonte).resolve() == Path(pasta_curadoria).resolve()
        for caminho_imagem, caminho_rotulo, _ in _coletar_pares_yolo(pasta_fonte):
            if caminho_rotulo is None or not caminho_rotulo.exists():
                linhas, descartadas, contagem = [], 0, Counter()
                sem_rotulo += 1
            else:
                texto = caminho_rotulo.read_text(encoding="utf-8", errors="ignore")
                linhas_validadas, descartadas, contagem = _limpar_linhas_yolo(texto)
                if limpar_rotulos:
                    linhas = linhas_validadas
                else:
                    linhas = [linha.strip() for linha in texto.splitlines() if linha.strip()]
            caixas_descartadas += descartadas
            contagem_pre_aumento.update(contagem)
            stem_unico = caminho_imagem.stem
            if stem_unico in stems_usados:
                stem_unico = f"cur_{stem_unico}" if eh_curadoria else f"f{idx_fonte}_{stem_unico}"
                while stem_unico in stems_usados:
                    stem_unico = f"{stem_unico}_{uuid.uuid4().hex[:TAMANHO_SUFIXO_UUID]}"
            stems_usados.add(stem_unico)
            if eh_curadoria:
                imagens_da_curadoria += 1
            coletados.append((caminho_imagem, linhas, stem_unico))

    if len(coletados) < MINIMO_IMAGENS_DIVISAO:
        raise ErroTreinamento("São necessárias pelo menos 3 imagens para dividir em treino/validação/teste.")

    gerador_aleatorio = random.Random(semente)
    descartadas_vazamento = 0
    avisos: list[str] = []

    if estrategia == "por_placa":
        if fonte_teste is None or not Path(fonte_teste).exists():
            raise ErroTreinamento("Estratégia 'por_placa' exige informar a pasta de placas inteiras de teste.")
        pares_teste = _coletar_pares_yolo(Path(fonte_teste))
        nivel_agrupamento = "template" if agrupamento == "template" else "imagem"
        grupos_originais = sorted({chave_placa(img.stem, nivel_agrupamento) for img, _, _ in pares_teste})
        gerador_aleatorio.shuffle(grupos_originais)
        qtd_grupos_teste = max(1, round(len(grupos_originais) * frac_teste))
        grupos_teste = set(grupos_originais[:qtd_grupos_teste])

        teste_itens = []
        for caminho_img, caminho_lbl, _ in pares_teste:
            if chave_placa(caminho_img.stem, nivel_agrupamento) in grupos_teste:
                linhas, descartadas, contagem = (
                    _limpar_linhas_yolo(caminho_lbl.read_text(encoding="utf-8"))
                    if caminho_lbl and caminho_lbl.exists()
                    else ([], 0, Counter())
                )
                caixas_descartadas += descartadas
                contagem_pre_aumento.update(contagem)
                teste_itens.append((caminho_img, linhas, caminho_img.stem))

        grupos_treino: dict[str, list[tuple[Path, list[str], str]]] = defaultdict(list)
        for caminho_img, linhas, stem_unico in coletados:
            chave_grupo = chave_placa(caminho_img.stem, nivel_agrupamento)
            if chave_grupo in grupos_teste:
                descartadas_vazamento += 1
                continue
            grupos_treino[chave_grupo].append((caminho_img, linhas, stem_unico))
        chaves_ordenadas = sorted(grupos_treino)
        gerador_aleatorio.shuffle(chaves_ordenadas)
        qtd_val = max(1, round(len(chaves_ordenadas) * (frac_val / max(1e-6, frac_treino + frac_val))))
        val_itens = [item for chave in chaves_ordenadas[:qtd_val] for item in grupos_treino[chave]]
        treino_itens = [item for chave in chaves_ordenadas[qtd_val:] for item in grupos_treino[chave]]
    else:
        if agrupamento == "aleatorio":
            gerador_aleatorio.shuffle(coletados)
            total_itens = len(coletados)
            qtd_teste = max(1, round(total_itens * frac_teste)) if frac_teste > 0 else 0
            qtd_val = max(1, round(total_itens * frac_val)) if frac_val > 0 else 0
            if qtd_teste + qtd_val >= total_itens:
                qtd_teste = 1 if frac_teste > 0 else 0
                qtd_val = 1 if frac_val > 0 and total_itens > 2 else 0
            teste_itens = coletados[:qtd_teste]
            val_itens = coletados[qtd_teste:qtd_teste + qtd_val]
            treino_itens = coletados[qtd_teste + qtd_val:]
            placas_treino = {
                chave_placa(img.stem, "imagem") for img, _, _ in treino_itens if PADRAO_PLACA.match(img.stem)
            }
            placas_teste = {
                chave_placa(img.stem, "imagem") for img, _, _ in teste_itens if PADRAO_PLACA.match(img.stem)
            }
            intersecao_placas = placas_treino & placas_teste
            if intersecao_placas:
                avisos.append(
                    f"Divisão aleatória 80/10/10 (como Mitoso e Melo, 2025): {len(intersecao_placas)} placa(s) "
                    "possuem recortes tanto no treino quanto no teste. Para avaliação sem vazamento, use agrupamento 'imagem' ou 'template'."
                )
        else:
            grupos: dict[str, list[tuple[Path, list[str], str]]] = defaultdict(list)
            for caminho_img, linhas, stem_unico in coletados:
                grupos[chave_placa(caminho_img.stem, agrupamento)].append((caminho_img, linhas, stem_unico))
            chaves_ordenadas = sorted(grupos)
            gerador_aleatorio.shuffle(chaves_ordenadas)
            total_grupos = len(chaves_ordenadas)
            if total_grupos < MINIMO_IMAGENS_DIVISAO:
                raise ErroTreinamento("Grupos de placas insuficientes (< 3) para dividir por grupo em 80/10/10.")
            qtd_teste = max(1, round(total_grupos * frac_teste)) if frac_teste > 0 else 0
            qtd_val = max(1, round(total_grupos * frac_val)) if frac_val > 0 else 0
            if qtd_teste + qtd_val >= total_grupos:
                qtd_teste, qtd_val = 1, 1
            teste_itens = [item for chave in chaves_ordenadas[:qtd_teste] for item in grupos[chave]]
            val_itens = [item for chave in chaves_ordenadas[qtd_teste:qtd_teste + qtd_val] for item in grupos[chave]]
            treino_itens = [item for chave in chaves_ordenadas[qtd_teste + qtd_val:] for item in grupos[chave]]

    if not treino_itens or not val_itens:
        raise ErroTreinamento("Divisão resultou em treino ou validação vazios; adicione mais imagens.")

    caixas_treino = _escrever_split(treino_itens, pasta_saida / "train")
    caixas_val = _escrever_split(val_itens, pasta_saida / "val")
    caixas_teste = _escrever_split(teste_itens, pasta_saida / "test") if teste_itens else 0

    conteudo_yaml = {
        "path": str(pasta_saida.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": {indice: classe for indice, classe in enumerate(CLASSES)},
    }
    if teste_itens:
        conteudo_yaml["test"] = "test/images"
    caminho_yaml = pasta_saida / "pcb.yaml"
    caminho_yaml.write_text(yaml.safe_dump(conteudo_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    resumo = {
        "estrategia": estrategia,
        "agrupamento": agrupamento,
        "proporcao": {"treino": frac_treino, "validacao": frac_val, "teste": frac_teste},
        "semente": semente,
        "treino": len(treino_itens),
        "validacao": len(val_itens),
        "teste": len(teste_itens),
        "caixas": {"treino": caixas_treino, "validacao": caixas_val, "teste": caixas_teste},
        "contagem_pre_aumento_por_classe": {classe: contagem_pre_aumento[classe] for classe in CLASSES},
        "caixas_invalidas_descartadas": caixas_descartadas,
        "imagens_sem_rotulo": sem_rotulo,
        "imagens_da_curadoria": imagens_da_curadoria,
        "recortes_descartados_por_vazamento": descartadas_vazamento,
        "pcb_yaml": str(caminho_yaml.resolve()),
        "pasta": str(pasta_saida.resolve()),
        "avisos": avisos,
    }
    (pasta_saida / "divisao.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    return resumo


@dataclass
class JobTreinamento:
    id: str
    tipo: str                  # "yolo"
    preset: str
    status: str                # "pendente" | "executando" | "concluido" | "erro"
    criado_em: str
    iniciado_em: str | None = None
    finalizado_em: str | None = None
    parametros: dict = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    metricas: dict | None = None
    erro: str | None = None
    caminho_pesos: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def avaliar_split_teste(
    pasta_dataset: Path,
    pesos: Path,
    conf_operacao: float = 0.25,
    dispositivo: str | None = None,
    limite: int | None = None,
) -> dict:
    """Avalia os pesos recém-treinados no split test/ usando app.avaliacao.metricas."""
    pasta_imagens = Path(pasta_dataset) / "test" / "images"
    pasta_rotulos = Path(pasta_dataset) / "test" / "labels"
    imagens_teste = listar_imagens(pasta_imagens)
    if limite:
        imagens_teste = imagens_teste[:limite]
    if not imagens_teste:
        return {"imagens": 0, "observacao": "Split de teste vazio."}

    detector = DetectorYOLO(pesos, dispositivo=dispositivo)
    amostras, tempos_s = [], []
    for caminho_imagem in imagens_teste:
        imagem_bgr = cv2.imread(str(caminho_imagem))
        if imagem_bgr is None:
            continue
        altura, largura = imagem_bgr.shape[:2]
        caminho_rotulo = (pasta_rotulos / caminho_imagem.relative_to(pasta_imagens)).with_suffix(".txt")
        gabaritos = ler_rotulos_yolo(caminho_rotulo, largura, altura, CLASSES)
        inicio_s = time.perf_counter()
        predicoes = detectar_em_blocos(detector, imagem_bgr, conf_minima=INTERVALO_CONFIANCA_AVALIACAO)
        tempos_s.append(time.perf_counter() - inicio_s)
        caixas_preditas = [
            Caixa(deteccao.classe, deteccao.x1, deteccao.y1, deteccao.x2, deteccao.y2, deteccao.confianca)
            for deteccao in predicoes
        ]
        amostras.append((gabaritos, caixas_preditas))

    resultado_avaliacao = avaliar(amostras, CLASSES, conf_operacao)
    latencia_media_s = sum(tempos_s) / len(tempos_s) if tempos_s else 0.0
    resultado_avaliacao["imagens"] = len(amostras)
    resultado_avaliacao["tempo_medio_inferencia_s"] = round(latencia_media_s, 4)
    resultado_avaliacao["criterios"] = criterios(resultado_avaliacao, latencia_media_s)
    return resultado_avaliacao


def _treinar_ultralytics(params: dict, cfg: Config, registrar_log: Callable[[str], None]) -> Path:
    """Executa o treinamento real usando Ultralytics YOLO."""
    try:
        from ultralytics import YOLO
    except ImportError as erro_import:
        raise ErroTreinamento(
            "Biblioteca 'ultralytics' não instalada. Instale requirements-ml.txt para treinar modelos YOLO."
        ) from erro_import

    modelo_base = params["modelo"]
    if modelo_base == "atual":
        modelo_base = str(cfg.pesos_yolo) if cfg.pesos_yolo.exists() else "yolov10s.pt"

    registrar_log(f"Carregando modelo base: {modelo_base}")
    modelo_yolo = YOLO(modelo_base)
    nome_execucao = params["nome"]
    pasta_projeto = str(cfg.pasta_treino_runs)

    registrar_log(f"Iniciando treino: épocas={params['epocas']}, imgsz={params['imgsz']}, lote={params['lote']}")
    modelo_yolo.train(
        data=str(params["dados_yaml"]),
        epochs=int(params["epocas"]),
        imgsz=int(params["imgsz"]),
        batch=int(params["lote"]),
        device=params.get("dispositivo") or None,
        project=pasta_projeto,
        name=nome_execucao,
        patience=int(params.get("paciencia", 20)),
        exist_ok=True,
        fliplr=float(params.get("fliplr", 0.5)),
        flipud=float(params.get("flipud", 0.5)),
        degrees=float(params.get("degrees", 0.0)),
        mosaic=float(params.get("mosaic", 1.0)),
    )
    melhor_peso = Path(pasta_projeto) / nome_execucao / "weights" / "best.pt"
    if not melhor_peso.exists():
        raise ErroTreinamento(f"Treinamento finalizado sem gerar pesos em {melhor_peso}")
    return melhor_peso


class GerenciadorTreinamento:
    """Coordena preparação de dados, fila de jobs YOLO, treino de anomalias e hot-reload."""

    def __init__(
        self,
        cfg: Config,
        servico=None,
        trainer_fn: Callable[[dict, Config, Callable[[str], None]], Path] | None = None,
    ):
        self.cfg = cfg
        self.servico = servico
        self._trainer_fn = trainer_fn or _treinar_ultralytics
        self._lock = threading.RLock()
        self._jobs: dict[str, JobTreinamento] = {}
        self._ordem: list[str] = []
        self._carregar_historico()

    @property
    def _arquivo_historico(self) -> Path:
        return Path(self.cfg.pasta_resultados) / "treinos.json"

    def _carregar_historico(self) -> None:
        if not self._arquivo_historico.exists():
            return
        try:
            registros = json.loads(self._arquivo_historico.read_text(encoding="utf-8"))
            for registro in registros:
                if registro.get("status") in ("pendente", "executando"):
                    registro["status"] = "erro"
                    registro["erro"] = "Execução interrompida pelo reinício do servidor."
                job = JobTreinamento(**registro)
                self._jobs[job.id] = job
                self._ordem.append(job.id)
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    def _salvar_historico(self) -> None:
        self._arquivo_historico.parent.mkdir(parents=True, exist_ok=True)
        caminho_tmp = self._arquivo_historico.with_suffix(".json.tmp")
        lista_recente = [self._jobs[job_id].to_dict() for job_id in self._ordem[-LIMITE_HISTORICO_JOBS:]]
        caminho_tmp.write_text(json.dumps(lista_recente, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        os.replace(caminho_tmp, self._arquivo_historico)

    def estado(self) -> dict:
        caminho_backup = self.cfg.pesos_yolo.with_suffix(".pt.bak")
        info_curadoria = None
        if self.cfg.pasta_curadoria.exists() and listar_imagens(self.cfg.pasta_curadoria):
            info_curadoria = inspecionar_dataset(self.cfg.pasta_curadoria)
        normais_disponiveis = {}
        if self.cfg.pasta_normais_treino.exists():
            for subpasta in sorted(self.cfg.pasta_normais_treino.iterdir()):
                if subpasta.is_dir():
                    normais_disponiveis[subpasta.name] = len(listar_imagens(subpasta))
        modelos_anomalia = (
            sorted(caminho.stem for caminho in self.cfg.pasta_anomalia.glob("*.npz"))
            if self.cfg.pasta_anomalia.exists()
            else []
        )
        return {
            "presets": PRESETS_YOLO,
            "pesos_yolo": str(self.cfg.pesos_yolo),
            "pesos_yolo_existe": self.cfg.pesos_yolo.exists(),
            "backup_existe": caminho_backup.exists(),
            "modelos_anomalia": modelos_anomalia,
            "normais_disponiveis": normais_disponiveis,
            "curadoria": info_curadoria,
            "datasets": listar_datasets(self.cfg.pasta_datasets, self.cfg.pasta_curadoria),
            "jobs": self.listar_jobs(),
        }

    def listar_jobs(self) -> list[dict]:
        with self._lock:
            return [self._jobs[job_id].to_dict() for job_id in reversed(self._ordem)]

    def obter_job(self, job_id: str) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ErroTreinamento("Job de treinamento não encontrado.")
            return job.to_dict()

    def iniciar_yolo(
        self,
        dataset: str,
        preset: str = "mitoso_melo",
        modelo: str | None = None,
        epocas: int | None = None,
        imgsz: int | None = None,
        lote: int | None = None,
        dispositivo: str | None = None,
        avaliar_teste: bool | None = None,
    ) -> dict:
        if preset not in PRESETS_YOLO and preset != "customizado":
            raise ErroTreinamento(f"Preset inválido: {preset}")

        pasta_dataset = Path(dataset)
        if not pasta_dataset.is_absolute():
            pasta_dataset = self.cfg.pasta_datasets / dataset
        caminho_yaml = pasta_dataset / "pcb.yaml"
        if not caminho_yaml.exists():
            raise ErroTreinamento(f"Arquivo pcb.yaml não encontrado em {pasta_dataset}. Prepare o dataset antes de treinar.")

        preset_base = PRESETS_YOLO.get(preset, PRESETS_YOLO["mitoso_melo"])
        parametros = {
            "dataset": str(pasta_dataset.resolve()),
            "dados_yaml": str(caminho_yaml.resolve()),
            "modelo": modelo or preset_base["modelo"],
            "epocas": int(epocas if epocas is not None else preset_base["epocas"]),
            "imgsz": int(imgsz if imgsz is not None else preset_base["imgsz"]),
            "lote": int(lote if lote is not None else preset_base["lote"]),
            "paciencia": int(preset_base.get("paciencia", 20)),
            "fliplr": float(preset_base.get("fliplr", 0.5)),
            "flipud": float(preset_base.get("flipud", 0.5)),
            "degrees": float(preset_base.get("degrees", 0.0)),
            "mosaic": float(preset_base.get("mosaic", 1.0)),
            "dispositivo": dispositivo,
            "avaliar_teste": preset_base["avaliar_teste"] if avaliar_teste is None else bool(avaliar_teste),
            "nome": f"{sanitizar_nome(preset)}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        }
        if parametros["epocas"] < 1 or parametros["lote"] < 1 or parametros["imgsz"] < TAMANHO_MINIMO_IMGSZ_YOLO:
            raise ErroTreinamento("Parâmetros inválidos: épocas, lote e imgsz devem ser positivos.")

        with self._lock:
            jobs_ativos = [job for job in self._jobs.values() if job.status in ("pendente", "executando")]
            if jobs_ativos:
                raise ErroTreinamento(f"Já existe um treinamento em andamento ({jobs_ativos[0].id}).")
            job = JobTreinamento(
                id=uuid.uuid4().hex[:TAMANHO_ID_JOB],
                tipo="yolo",
                preset=preset,
                status="pendente",
                criado_em=_agora(),
                parametros=parametros,
                logs=["Job criado na fila."],
            )
            self._jobs[job.id] = job
            self._ordem.append(job.id)
            self._salvar_historico()

        thread_treino = threading.Thread(target=self._executar_yolo, args=(job.id,), daemon=True)
        thread_treino.start()
        return job.to_dict()

    def _log(self, job_id: str, mensagem: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] {mensagem}")
            self._salvar_historico()

    def _executar_yolo(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job.status = "executando"
            job.iniciado_em = _agora()
            parametros = dict(job.parametros)
            self._salvar_historico()

        inicio_s = time.perf_counter()
        try:
            melhor_peso = Path(self._trainer_fn(parametros, self.cfg, lambda msg: self._log(job_id, msg)))
            if not melhor_peso.exists():
                raise ErroTreinamento(f"Pesos treinados não encontrados em {melhor_peso}")

            destino_pesos = Path(self.cfg.pesos_yolo)
            destino_pesos.parent.mkdir(parents=True, exist_ok=True)
            if destino_pesos.exists() and melhor_peso.resolve() != destino_pesos.resolve():
                caminho_backup = destino_pesos.with_suffix(".pt.bak")
                shutil.copy2(destino_pesos, caminho_backup)
                self._log(job_id, f"Backup dos pesos anteriores salvo em {caminho_backup.name}.")
            if melhor_peso.resolve() != destino_pesos.resolve():
                shutil.copy2(melhor_peso, destino_pesos)
            self._log(job_id, f"Pesos ativados em {destino_pesos}.")

            if self.servico is not None:
                self.servico.recarregar_modelos()
                self._log(job_id, "Detector recarregado na aplicação web.")

            metricas: dict = {"duracao_s": round(time.perf_counter() - inicio_s, 2)}
            if parametros.get("avaliar_teste"):
                pasta_dataset = Path(parametros["dataset"])
                if (pasta_dataset / "test" / "images").exists() and listar_imagens(pasta_dataset / "test" / "images"):
                    try:
                        self._log(job_id, "Avaliando pesos no split de teste...")
                        avaliacao = avaliar_split_teste(
                            pasta_dataset, destino_pesos, self.cfg.conf_minima_deteccao, parametros.get("dispositivo")
                        )
                        metricas["teste"] = avaliacao
                        caminho_relatorio = Path(self.cfg.pasta_resultados) / f"treino_{job_id}.json"
                        caminho_relatorio.parent.mkdir(parents=True, exist_ok=True)
                        caminho_relatorio.write_text(
                            json.dumps(avaliacao, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
                        )
                        self._log(job_id, f"Avaliação concluída e salva em {caminho_relatorio.name}.")
                    except Exception as erro_avaliacao:
                        self._log(job_id, f"Aviso na avaliação do teste: {erro_avaliacao}")

            with self._lock:
                job.status = "concluido"
                job.finalizado_em = _agora()
                job.metricas = metricas
                job.caminho_pesos = str(destino_pesos)
                self._salvar_historico()
        except Exception as erro_execucao:
            with self._lock:
                job.status = "erro"
                job.finalizado_em = _agora()
                job.erro = str(erro_execucao)
                job.logs.append(f"[{datetime.now().strftime('%H:%M:%S')}] ERRO: {erro_execucao}")
                self._salvar_historico()

    def restaurar_backup_yolo(self) -> dict:
        destino_pesos = Path(self.cfg.pesos_yolo)
        caminho_backup = destino_pesos.with_suffix(".pt.bak")
        if not caminho_backup.exists():
            raise ErroTreinamento("Não há arquivo de backup (.pt.bak) disponível para restaurar.")
        shutil.copy2(caminho_backup, destino_pesos)
        status = self.servico.recarregar_modelos() if self.servico is not None else {}
        return {"restaurado": str(destino_pesos), "status": status}

    def treinar_anomalia(
        self,
        modelo_placa: str,
        pasta_normais: Path | None = None,
        max_normais: int = 200,
        quantil: float = 0.99,
    ) -> dict:
        modelo = sanitizar_nome(modelo_placa, "")
        if not modelo:
            raise ErroTreinamento("Informe o nome do modelo da placa.")
        pasta_origem = Path(pasta_normais) if pasta_normais else (self.cfg.pasta_normais_treino / modelo.lower())
        caminhos = listar_imagens(pasta_origem)
        if len(caminhos) < MINIMO_IMAGENS_ANOMALIA:
            raise ErroTreinamento(
                f"São necessárias pelo menos {MINIMO_IMAGENS_ANOMALIA} imagens conformes em {pasta_origem} "
                f"(encontradas: {len(caminhos)})."
            )
        random.Random(0).shuffle(caminhos)
        imagens_preparadas = []
        for caminho in caminhos[:max_normais]:
            imagem_bgr = cv2.imread(str(caminho))
            if imagem_bgr is not None:
                imagens_preparadas.append(preprocess.preparar(imagem_bgr, self.cfg.tamanho_imagem).bgr)
        if len(imagens_preparadas) < MINIMO_IMAGENS_ANOMALIA:
            raise ErroTreinamento(
                f"Menos de {MINIMO_IMAGENS_ANOMALIA} imagens legíveis para ajustar o detector de anomalias."
            )

        detector_anomalias = DetectorAnomalias.ajustar(imagens_preparadas, modelo, quantil=quantil)
        destino_npz = Path(self.cfg.pasta_anomalia) / f"{modelo.lower()}.npz"
        detector_anomalias.salvar(destino_npz)
        if self.servico is not None:
            self.servico.recarregar_modelos()
        return {
            "modelo_placa": modelo,
            "imagens_usadas": len(imagens_preparadas),
            "limiar_calibrado": round(detector_anomalias.limiar, 4),
            "arquivo": str(destino_npz),
        }

    def gerar_sintetico(self, nome: str = "sintetico", templates: int = 4, por_classe: int = 4, normais: int = 20) -> dict:
        """Gera dataset sintético YOLO + placas conformes para ensaio rápido do pipeline."""
        from scripts.demo.gerar_dados_sinteticos import CLASSES_HRIPCB, inserir_defeito, placa_base

        slug = sanitizar_nome(nome, "sintetico")
        pasta_base_dataset = Path(self.cfg.pasta_datasets) / slug
        pasta_imagens = pasta_base_dataset / "images"
        pasta_rotulos = pasta_base_dataset / "labels"
        pasta_normais = Path(self.cfg.pasta_normais_treino) / "sintetica"
        pasta_imagens.mkdir(parents=True, exist_ok=True)
        pasta_rotulos.mkdir(parents=True, exist_ok=True)
        pasta_normais.mkdir(parents=True, exist_ok=True)

        gerador_aleatorio = random.Random(0)
        for indice_template in range(1, templates + 1):
            for classe_hripcb in CLASSES_HRIPCB:
                indice_classe = CLASSES.index(classe_hripcb.lower())
                for indice_amostra in range(1, por_classe + 1):
                    imagem_placa, trilhas, furos = placa_base(
                        gerador_aleatorio, LARGURA_PLACA_SINTETICA_PX, ALTURA_PLACA_SINTETICA_PX, indice_template
                    )
                    objetos_inseridos = [
                        (indice_classe, inserir_defeito(imagem_placa, classe_hripcb, trilhas, furos, gerador_aleatorio))
                        for _ in range(gerador_aleatorio.randint(2, 4))
                    ]
                    stem_placa = f"{indice_template:02d}_{classe_hripcb.lower()}_{indice_amostra:02d}"
                    for indice_recorte, (_, (x1, y1, x2, y2)) in enumerate(objetos_inseridos):
                        centro_recorte_x = int(
                            min(
                                max(
                                    (x1 + x2) / 2 + gerador_aleatorio.randint(-DESLOCAMENTO_ALEATORIO_RECORTE_PX, DESLOCAMENTO_ALEATORIO_RECORTE_PX),
                                    METADE_RECORTE_SINTETICO_PX,
                                ),
                                LARGURA_PLACA_SINTETICA_PX - METADE_RECORTE_SINTETICO_PX,
                            )
                        )
                        centro_recorte_y = int(
                            min(
                                max(
                                    (y1 + y2) / 2 + gerador_aleatorio.randint(-DESLOCAMENTO_ALEATORIO_RECORTE_PX, DESLOCAMENTO_ALEATORIO_RECORTE_PX),
                                    METADE_RECORTE_SINTETICO_PX,
                                ),
                                ALTURA_PLACA_SINTETICA_PX - METADE_RECORTE_SINTETICO_PX,
                            )
                        )
                        origem_x = centro_recorte_x - METADE_RECORTE_SINTETICO_PX
                        origem_y = centro_recorte_y - METADE_RECORTE_SINTETICO_PX
                        recorte = imagem_placa[
                            origem_y:origem_y + TAMANHO_RECORTE_SINTETICO_PX,
                            origem_x:origem_x + TAMANHO_RECORTE_SINTETICO_PX,
                        ]
                        linhas_yolo: list[str] = []
                        for cls_obj, (bx1, by1, bx2, by2) in objetos_inseridos:
                            dentro_do_recorte = (
                                bx1 >= origem_x
                                and by1 >= origem_y
                                and bx2 <= origem_x + TAMANHO_RECORTE_SINTETICO_PX
                                and by2 <= origem_y + TAMANHO_RECORTE_SINTETICO_PX
                            )
                            if dentro_do_recorte:
                                rx1, ry1 = bx1 - origem_x, by1 - origem_y
                                rx2, ry2 = bx2 - origem_x, by2 - origem_y
                                cx_norm = (rx1 + rx2) / 2 / TAMANHO_RECORTE_SINTETICO_PX
                                cy_norm = (ry1 + ry2) / 2 / TAMANHO_RECORTE_SINTETICO_PX
                                w_norm = (rx2 - rx1) / TAMANHO_RECORTE_SINTETICO_PX
                                h_norm = (ry2 - ry1) / TAMANHO_RECORTE_SINTETICO_PX
                                linhas_yolo.append(f"{cls_obj} {cx_norm:.6f} {cy_norm:.6f} {w_norm:.6f} {h_norm:.6f}")
                        nome_recorte = f"{stem_placa}_crop{indice_recorte}"
                        cv2.imwrite(
                            str(pasta_imagens / f"{nome_recorte}.jpg"),
                            recorte,
                            [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG_SINTETICO],
                        )
                        (pasta_rotulos / f"{nome_recorte}.txt").write_text(
                            "\n".join(linhas_yolo) + ("\n" if linhas_yolo else ""), encoding="utf-8"
                        )

        for indice_normal in range(normais):
            imagem_normal, _, _ = placa_base(
                gerador_aleatorio, LARGURA_PLACA_SINTETICA_PX, ALTURA_PLACA_SINTETICA_PX, 1
            )
            cv2.imwrite(str(pasta_normais / f"normal_{indice_normal:03d}.png"), imagem_normal)

        info_dataset = inspecionar_dataset(pasta_base_dataset)
        info_dataset["normais_geradas"] = normais
        info_dataset["modelo_anomalia_sugerido"] = "SINTETICA"
        return info_dataset
