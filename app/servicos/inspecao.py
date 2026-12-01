"""Orquestração do fluxo da Arquitetura v1:
Entrada → Pré-processamento → YOLO + Anomalias → Interface/Decisão Humana →
Banco + Storage → Painel e Curadoria.

Princípios garantidos aqui:
  * Nenhuma decisão é automatizada sem validação do inspetor (nota da Figura 1).
  * Contingência manual se o detector estiver indisponível (Seção 12).
  * "Revisar – 1ª vez": no máximo 1 reprocessamento, em < 3 s (Seção 12).
  * Imagem gravada com ID único antes do commit no banco (Seção 12).
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2
import numpy as np

from ..config import CLASSES, Config
from ..dados import lgpd
from ..dados.db import conectar
from ..dados.metadata import Metadados
from ..dados.storage import Storage
from ..visao import preprocess
from ..visao.annotate import anotar
from ..visao.anomaly import RepositorioAnomalias, ResultadoAnomalia
from ..visao.detector import Deteccao, DetectorDefeitos, DetectorIndisponivel, DetectorYOLO, detectar_em_blocos
from ..visao.suggestion import Sugestao, sugerir

DECISOES_FINAIS = ("APROVAR", "REVISAR_2", "REPROVAR")
AREA_MINIMA_SOBREPOSICAO = 1e-6
FATOR_ESCALA_BLOCOS = 1.5
LIMIAR_SOBREPOSICAO_ANOMALIA_CAIXA = 0.3
LIMIAR_SOBREPOSICAO_CAIXA_ANOMALIA = 0.5
CONFIANCA_MINIMA_REPROCESSAMENTO = 0.05
LIMITE_CARACTERES_OBSERVACAO = 500
MS_POR_SEGUNDO = 1000
CASAS_ARREDONDAMENTO_SCORE = 3
CASAS_ARREDONDAMENTO_MS = 1
MAX_WORKERS_REPROCESSAMENTO = 2


class ErroFluxo(ValueError):
    """Operação inválida no fluxo de inspeção (mensagem exibível ao usuário)."""


def _agora() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sobreposicao(caixa_alvo: tuple, caixa_referencia: tuple) -> float:
    """Fração da área de `caixa_alvo` coberta por `caixa_referencia`."""
    x1 = max(caixa_alvo[0], caixa_referencia[0])
    y1 = max(caixa_alvo[1], caixa_referencia[1])
    x2 = min(caixa_alvo[2], caixa_referencia[2])
    y2 = min(caixa_alvo[3], caixa_referencia[3])
    intersecao = max(0, x2 - x1) * max(0, y2 - y1)
    area_alvo = max(AREA_MINIMA_SOBREPOSICAO, (caixa_alvo[2] - caixa_alvo[0]) * (caixa_alvo[3] - caixa_alvo[1]))
    return intersecao / area_alvo


@dataclass
class ResultadoInspecao:
    id: str
    modo: str                                   # assistido | contingencia
    sugestao: str | None
    motivo: str
    deteccoes: list[Deteccao]
    regioes_anomalia: list[tuple[int, int, int, int]]
    anomalia_score: float | None
    latencia_ms: float
    reprocessamentos: int
    fora_contexto: bool
    avisos: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "modo": self.modo,
            "sugestao": self.sugestao,
            "motivo": self.motivo,
            "deteccoes": [deteccao.to_dict() for deteccao in self.deteccoes],
            "regioes_anomalia": [list(regiao) for regiao in self.regioes_anomalia],
            "anomalia_score": (
                None if self.anomalia_score is None else round(self.anomalia_score, CASAS_ARREDONDAMENTO_SCORE)
            ),
            "latencia_ms": round(self.latencia_ms, CASAS_ARREDONDAMENTO_MS),
            "reprocessamentos": self.reprocessamentos,
            "fora_contexto": self.fora_contexto,
            "avisos": self.avisos,
        }


class ServicoInspecao:
    def __init__(
        self,
        cfg: Config,
        detector: DetectorDefeitos | None = None,
        anomalias: RepositorioAnomalias | None = None,
        con=None,
        storage: Storage | None = None,
    ):
        self.cfg = cfg
        self.detector = detector if detector is not None else DetectorYOLO(cfg.pesos_yolo, cfg.tamanho_imagem)
        self.anomalias = anomalias if anomalias is not None else RepositorioAnomalias(cfg.pasta_anomalia)
        self.con = con if con is not None else conectar(cfg.banco)
        self.storage = storage if storage is not None else Storage(cfg.pasta_imagens)
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=MAX_WORKERS_REPROCESSAMENTO)

    # ---------------------------------------------------------------- estado
    def status(self) -> dict:
        disponivel = self.detector.disponivel
        return {
            "detector_disponivel": disponivel,
            "motivo_indisponivel": None if disponivel else getattr(self.detector, "motivo_indisponivel", None),
            "modelos_anomalia": self.anomalias.modelos_disponiveis(),
            "limiar_revisar": self.cfg.limiar_revisar,
            "reprocessamento_modo": self.cfg.reprocessamento_modo,
            "classes": CLASSES,
        }

    def recarregar_modelos(self) -> dict:
        """Recarrega pesos do YOLO e cache de anomalias após um treinamento."""
        with self._lock:
            recarregar_detector = getattr(self.detector, "recarregar", None)
            if callable(recarregar_detector):
                recarregar_detector()
            invalidar_anomalias = getattr(self.anomalias, "invalidar", None)
            if callable(invalidar_anomalias):
                invalidar_anomalias()
        return self.status()

    # ------------------------------------------------------------ análise
    def _analisar(
        self,
        original: np.ndarray,
        modelo_placa: str,
        limiar: float,
        conf_minima: float,
        contraste: bool = False,
    ):
        """Retorna (detecções no referencial 600×600, anomalia, sugestão, imagem de exibição)."""
        imagem_preparada = preprocess.preparar(original, self.cfg.tamanho_imagem)
        imagem_exibicao = imagem_preparada.bgr
        altura, largura = original.shape[:2]
        usa_blocos = self.cfg.inferencia_blocos and max(altura, largura) > FATOR_ESCALA_BLOCOS * self.cfg.tamanho_imagem
        if usa_blocos:
            imagem_entrada = preprocess.ajustar_contraste(original) if contraste else original
            deteccoes_brutas = detectar_em_blocos(self.detector, imagem_entrada, conf_minima, self.cfg.tamanho_imagem)
            deteccoes = [
                Deteccao(
                    deteccao.classe,
                    deteccao.confianca,
                    deteccao.x1 / imagem_preparada.escala_x,
                    deteccao.y1 / imagem_preparada.escala_y,
                    deteccao.x2 / imagem_preparada.escala_x,
                    deteccao.y2 / imagem_preparada.escala_y,
                )
                for deteccao in deteccoes_brutas
            ]
        else:
            imagem_entrada = preprocess.ajustar_contraste(imagem_exibicao) if contraste else imagem_exibicao
            deteccoes = self.detector.detectar(imagem_entrada, conf_minima)

        anomalia: ResultadoAnomalia | None = None
        detector_anomalia = self.anomalias.obter(modelo_placa)
        if detector_anomalia is not None:
            anomalia = detector_anomalia.pontuar(imagem_exibicao)
            # Regiões já explicadas por um defeito conhecido não são repetidas como anomalia
            caixas_conhecidas = [(deteccao.x1, deteccao.y1, deteccao.x2, deteccao.y2) for deteccao in deteccoes]
            anomalia.regioes = [
                regiao
                for regiao in anomalia.regioes
                if not any(
                    _sobreposicao(regiao, caixa) > LIMIAR_SOBREPOSICAO_ANOMALIA_CAIXA
                    or _sobreposicao(caixa, regiao) > LIMIAR_SOBREPOSICAO_CAIXA_ANOMALIA
                    for caixa in caixas_conhecidas
                )
            ]
            anomalia.anomala = bool(anomalia.regioes)
        sugestao = sugerir(deteccoes, anomalia, limiar)
        return deteccoes, anomalia, sugestao, imagem_exibicao

    def inspecionar(self, conteudo: bytes, meta: Metadados, codigo_inspetor: str) -> ResultadoInspecao:
        meta.validar()
        pseudonimo = lgpd.pseudonimizar(codigo_inspetor, self.cfg.segredo_pseudonimo)
        imagem_original = preprocess.decodificar(conteudo)
        imagem_exibicao = preprocess.preparar(imagem_original, self.cfg.tamanho_imagem).bgr

        avisos: list[str] = []
        modelos_validados = {modelo.lower() for modelo in self.cfg.modelos_placa_validados}
        fora_contexto = bool(self.cfg.modelos_placa_validados) and meta.modelo_placa.lower() not in modelos_validados
        if fora_contexto:
            avisos.append(
                f"Modelo de placa '{meta.modelo_placa}' não foi validado para este assistente. "
                "As marcações podem não ser confiáveis: faça a inspeção manual completa."
            )

        inicio_execucao_s = time.perf_counter()
        modo = "assistido"
        deteccoes: list[Deteccao] = []
        anomalia = None
        try:
            deteccoes, anomalia, sugestao, imagem_exibicao = self._analisar(
                imagem_original, meta.modelo_placa, self.cfg.limiar_revisar, self.cfg.conf_minima_deteccao
            )
        except DetectorIndisponivel as erro_detector:
            modo = "contingencia"
            sugestao = Sugestao(None, "Assistente indisponível – siga o procedimento de inspeção visual manual.")
            avisos.append(str(erro_detector))
        latencia_ms = (time.perf_counter() - inicio_execucao_s) * MS_POR_SEGUNDO
        if modo == "assistido" and latencia_ms > self.cfg.latencia_alvo_s * MS_POR_SEGUNDO:
            avisos.append(f"Processamento levou {latencia_ms / MS_POR_SEGUNDO:.1f}s (meta < {self.cfg.latencia_alvo_s:.0f}s).")
        if modo == "assistido" and anomalia is None:
            avisos.append("Sem detector de anomalias para este modelo de placa: apenas os 6 defeitos conhecidos são verificados.")

        regioes = anomalia.regioes if anomalia else []
        imagem_anotada = anotar(imagem_exibicao, deteccoes, regioes, self.cfg.limiar_revisar)

        id_insp = self.storage.novo_id()
        with self._lock, self.storage.transacao(id_insp):
            # 1º disco (com fsync), 2º banco – ver storage.py
            self.storage.gravar(id_insp, "original", preprocess.codificar_png(imagem_original))
            self.storage.gravar(id_insp, "exibicao", preprocess.codificar_png(imagem_exibicao))
            self.storage.gravar(id_insp, "anotada", preprocess.codificar_png(imagem_anotada))
            with self.con:
                self.con.execute(
                    """INSERT INTO inspecoes (id, criado_em, lote, modelo_placa, turno, posto, etapa_origem,
                       data_hora_producao, metadados_simulados, inspetor_pseudonimo, modo, fora_contexto,
                       sugestao, motivo_sugestao, limiar_usado, anomalia_score, latencia_ms)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        id_insp, _agora(), meta.lote, meta.modelo_placa, meta.turno, meta.posto, meta.etapa_origem,
                        meta.data_hora_producao, int(meta.simulado), pseudonimo, modo, int(fora_contexto),
                        sugestao.codigo, sugestao.motivo, self.cfg.limiar_revisar,
                        None if anomalia is None else anomalia.score, latencia_ms,
                    ),
                )
                self._gravar_deteccoes(id_insp, 0, deteccoes, regioes)
                self._evento(id_insp, "inspecao_criada", {"modo": modo, "avisos": avisos})

        return ResultadoInspecao(
            id_insp, modo, sugestao.codigo, sugestao.motivo, deteccoes, regioes,
            None if anomalia is None else anomalia.score, latencia_ms, 0, fora_contexto, avisos,
        )

    # -------------------------------------------------- Revisar – 1ª vez
    def reprocessar(self, id_insp: str) -> ResultadoInspecao:
        """Reanálise rápida (máx. 1x, < 3 s) com ajuste de contraste e/ou limiar (Decisão aberta 9.1)."""
        registro_inspecao = self._obter(id_insp)
        if registro_inspecao["decisao"] is not None:
            raise ErroFluxo("Esta inspeção já tem decisão final.")
        if registro_inspecao["modo"] != "assistido":
            raise ErroFluxo("Reprocessamento indisponível em modo de contingência.")
        if registro_inspecao["reprocessamentos"] >= self.cfg.reprocessamento_max:
            raise ErroFluxo("Limite de 1 reprocessamento atingido. Decida: Aprovar, Revisar 2ª vez ou Reprovar.")

        modo_reprocessamento = self.cfg.reprocessamento_modo
        imagem_original = cv2.imdecode(np.frombuffer(self.storage.ler(id_insp, "original"), np.uint8), cv2.IMREAD_COLOR)
        aplicar_contraste = modo_reprocessamento in ("contraste", "ambos")
        limiar = self.cfg.limiar_revisar
        confianca_minima = self.cfg.conf_minima_deteccao
        if modo_reprocessamento in ("limiar", "ambos"):
            confianca_minima = max(
                CONFIANCA_MINIMA_REPROCESSAMENTO,
                confianca_minima - self.cfg.reprocessamento_reducao_limiar,
            )

        inicio_execucao_s = time.perf_counter()
        tarefa_futura = self._executor.submit(
            self._analisar, imagem_original, registro_inspecao["modelo_placa"], limiar, confianca_minima, aplicar_contraste
        )
        try:
            deteccoes, anomalia, sugestao, imagem_exibicao = tarefa_futura.result(timeout=self.cfg.reprocessamento_timeout_s)
        except FuturesTimeout:
            with self._lock, self.con:
                self.con.execute("UPDATE inspecoes SET reprocessamentos = reprocessamentos + 1 WHERE id = ?", (id_insp,))
                self._evento(id_insp, "reprocessamento_timeout", {"limite_s": self.cfg.reprocessamento_timeout_s})
            raise ErroFluxo("Reanálise excedeu 3 s. Encaminhe para 'Revisar – 2ª vez' se a dúvida persistir.")
        except DetectorIndisponivel as erro_detector:
            raise ErroFluxo(f"Assistente indisponível: {erro_detector}")
        latencia_ms = (time.perf_counter() - inicio_execucao_s) * MS_POR_SEGUNDO

        regioes = anomalia.regioes if anomalia else []
        imagem_anotada = anotar(imagem_exibicao, deteccoes, regioes, limiar)
        with self._lock:
            self.storage.gravar(id_insp, "anotada", preprocess.codificar_png(imagem_anotada))
            with self.con:
                self.con.execute(
                    "UPDATE inspecoes SET reprocessamentos = reprocessamentos + 1, sugestao = ?, motivo_sugestao = ?, "
                    "anomalia_score = ? WHERE id = ?",
                    (sugestao.codigo, sugestao.motivo, None if anomalia is None else anomalia.score, id_insp),
                )
                self._gravar_deteccoes(id_insp, 1, deteccoes, regioes)
                self._evento(
                    id_insp,
                    "revisar_1_reprocessado",
                    {"modo": modo_reprocessamento, "latencia_ms": round(latencia_ms, CASAS_ARREDONDAMENTO_MS)},
                )
        return ResultadoInspecao(
            id_insp, "assistido", sugestao.codigo, sugestao.motivo, deteccoes, regioes,
            None if anomalia is None else anomalia.score, latencia_ms,
            registro_inspecao["reprocessamentos"] + 1, bool(registro_inspecao["fora_contexto"]), [],
        )

    # --------------------------------------------------------- decisão humana
    def decidir(
        self,
        id_insp: str,
        decisao: str,
        codigo_inspetor: str,
        descartadas: list[int] | None = None,
        reclassificadas: dict[int, str] | None = None,
        adicionadas: list[dict] | None = None,
        observacao: str | None = None,
    ) -> dict:
        """Registra a decisão FINAL do inspetor e as correções feitas sobre a sugestão.

        descartadas     : índices das detecções do sistema marcadas como "não é defeito" (falso positivo)
        reclassificadas : {índice: nova_classe} (classe errada)
        adicionadas     : caixas desenhadas pelo inspetor para defeitos não apontados
        """
        decisao = (decisao or "").upper()
        if decisao == "REVISAR_1":
            raise ErroFluxo("'Revisar – 1ª vez' solicita reprocessamento; use o botão de reanálise.")
        if decisao not in DECISOES_FINAIS:
            raise ErroFluxo(f"Decisão inválida: {decisao}")
        pseudonimo = lgpd.pseudonimizar(codigo_inspetor, self.cfg.segredo_pseudonimo)
        indices_descartados = set(descartadas or [])
        mapa_reclassificacoes = {int(chave): classe for chave, classe in (reclassificadas or {}).items()}
        caixas_adicionadas = adicionadas or []
        if observacao is not None:
            observacao = observacao.strip()[:LIMITE_CARACTERES_OBSERVACAO] or None

        registro_inspecao = self._obter(id_insp)
        if registro_inspecao["decisao"] is not None:
            raise ErroFluxo("Esta inspeção já foi decidida; o registro é imutável.")

        deteccoes_sistema = self.deteccoes_vigentes(id_insp)
        for indice in list(indices_descartados) + list(mapa_reclassificacoes):
            if not 0 <= indice < len(deteccoes_sistema):
                raise ErroFluxo(f"Índice de detecção inválido: {indice}")
        tipos_validos = set(CLASSES) | {"anomalia", "outro"}
        for indice, classe_corrigida in mapa_reclassificacoes.items():
            if classe_corrigida not in tipos_validos:
                raise ErroFluxo(f"Classe inválida: {classe_corrigida}")

        defeitos_finais: list[dict] = []
        correcoes: list[tuple] = []
        agora = _agora()
        for indice, deteccao_sistema in enumerate(deteccoes_sistema):
            if indice in indices_descartados:
                correcoes.append(("falso_positivo", deteccao_sistema["tipo"], deteccao_sistema["tipo"], deteccao_sistema))
                continue
            tipo_final = deteccao_sistema["tipo"]
            if indice in mapa_reclassificacoes and mapa_reclassificacoes[indice] != tipo_final:
                correcoes.append(("classe_errada", mapa_reclassificacoes[indice], tipo_final, deteccao_sistema))
                tipo_final = mapa_reclassificacoes[indice]
            defeitos_finais.append({**deteccao_sistema, "tipo": tipo_final})
        for item_adicionado in caixas_adicionadas:
            classe_adicionada = item_adicionado.get("classe", "outro")
            if classe_adicionada not in tipos_validos:
                raise ErroFluxo(f"Classe inválida: {classe_adicionada}")
            coordenadas = {eixo: float(item_adicionado[eixo]) for eixo in ("x1", "y1", "x2", "y2")}
            if coordenadas["x2"] <= coordenadas["x1"] or coordenadas["y2"] <= coordenadas["y1"]:
                raise ErroFluxo("Caixa desenhada inválida.")
            nova_marcacao = {"tipo": classe_adicionada, "origem": "inspetor", "confianca": None, **coordenadas}
            defeitos_finais.append(nova_marcacao)
            correcoes.append(("defeito_nao_apontado", classe_adicionada, None, nova_marcacao))

        if decisao == "APROVAR" and defeitos_finais:
            # Não bloqueia (a decisão é humana), mas fica registrado para auditoria.
            observacao = ((observacao + " | ") if observacao else "") + \
                f"Aprovada com {len(defeitos_finais)} marcação(ões) mantida(s) pelo inspetor."

        with self._lock, self.con:
            self.con.execute(
                "UPDATE inspecoes SET decisao = ?, decidido_em = ?, observacao = ? WHERE id = ? AND decisao IS NULL",
                (decisao, agora, observacao, id_insp),
            )
            for defeito in defeitos_finais:
                self.con.execute(
                    "INSERT INTO defeitos (inspecao_id, tipo, x1, y1, x2, y2, origem, confianca) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        id_insp,
                        defeito["tipo"],
                        defeito["x1"],
                        defeito["y1"],
                        defeito["x2"],
                        defeito["y2"],
                        defeito["origem"],
                        defeito.get("confianca"),
                    ),
                )
            for tipo_correcao, classe, classe_original, deteccao_corr in correcoes:
                self.con.execute(
                    """INSERT INTO correcoes (inspecao_id, criado_em, inspetor_pseudonimo, tipo_correcao, classe,
                       classe_original, x1, y1, x2, y2) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (
                        id_insp,
                        agora,
                        pseudonimo,
                        tipo_correcao,
                        classe,
                        classe_original,
                        deteccao_corr["x1"],
                        deteccao_corr["y1"],
                        deteccao_corr["x2"],
                        deteccao_corr["y2"],
                    ),
                )
            self._evento(
                id_insp,
                "decisao_final",
                {"decisao": decisao, "sugestao": registro_inspecao["sugestao"], "n_correcoes": len(correcoes)},
            )
        return {"id": id_insp, "decisao": decisao, "defeitos_registrados": len(defeitos_finais), "correcoes": len(correcoes)}

    # ----------------------------------------------------------- utilitários
    def deteccoes_vigentes(self, id_insp: str) -> list[dict]:
        """Detecções da última rodada (0 = original, 1 = após 'Revisar 1ª')."""
        ultima_rodada = self.con.execute(
            "SELECT COALESCE(MAX(rodada), 0) FROM deteccoes WHERE inspecao_id = ?", (id_insp,)
        ).fetchone()[0]
        registros = self.con.execute(
            "SELECT origem, tipo, confianca, x1, y1, x2, y2 FROM deteccoes WHERE inspecao_id = ? AND rodada = ? ORDER BY id",
            (id_insp, ultima_rodada),
        ).fetchall()
        return [dict(registro) for registro in registros]

    def _obter(self, id_insp: str):
        registro = self.con.execute("SELECT * FROM inspecoes WHERE id = ?", (id_insp,)).fetchone()
        if registro is None:
            raise ErroFluxo("Inspeção não encontrada.")
        return registro

    def obter(self, id_insp: str) -> dict:
        dados = dict(self._obter(id_insp))
        dados.pop("inspetor_pseudonimo", None)  # nunca exposto pela API
        dados["deteccoes"] = self.deteccoes_vigentes(id_insp)
        return dados

    def _gravar_deteccoes(self, id_insp: str, rodada: int, deteccoes: list[Deteccao], regioes) -> None:
        for deteccao in deteccoes:
            self.con.execute(
                "INSERT INTO deteccoes (inspecao_id, rodada, origem, tipo, confianca, x1, y1, x2, y2) VALUES (?,?,?,?,?,?,?,?,?)",
                (id_insp, rodada, "yolo", deteccao.classe, deteccao.confianca, deteccao.x1, deteccao.y1, deteccao.x2, deteccao.y2),
            )
        for x1, y1, x2, y2 in regioes:
            self.con.execute(
                "INSERT INTO deteccoes (inspecao_id, rodada, origem, tipo, confianca, x1, y1, x2, y2) VALUES (?,?,?,?,?,?,?,?,?)",
                (id_insp, rodada, "anomalia", "anomalia", None, x1, y1, x2, y2),
            )

    def _evento(self, id_insp: str | None, evento: str, detalhes: dict) -> None:
        self.con.execute(
            "INSERT INTO eventos (inspecao_id, em, evento, detalhes) VALUES (?,?,?,?)",
            (id_insp, _agora(), evento, json.dumps(detalhes, ensure_ascii=False)),
        )
