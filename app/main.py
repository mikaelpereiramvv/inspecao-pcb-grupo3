"""Aplicação web (FastAPI) – Interface do Inspetor, Painel, Curadoria e Treinamento.

Executar:  uvicorn app.main:app --reload   →  http://localhost:8000
"""
from __future__ import annotations

import hmac
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from .avaliacao import teste_humano
from .config import CLASSES, PERFIS, ROTULOS_PT, Config, carregar
from .dados import lgpd, metadata
from .servicos import curadoria, painel, treinamento
from .servicos.inspecao import ErroFluxo, ServicoInspecao
from .servicos.treinamento import ErroTreinamento, GerenciadorTreinamento
from .visao.preprocess import ImagemInvalida

DIRETORIO_APP = Path(__file__).parent
MEGABYTE_BYTES = 1024 * 1024
LIMITE_UPLOAD_IMAGEM_BYTES = 15 * MEGABYTE_BYTES
LIMITE_UPLOAD_ZIP_BYTES = 250 * MEGABYTE_BYTES
HTTP_UNAUTHORIZED = 401
HTTP_FORBIDDEN = 403
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_PAYLOAD_TOO_LARGE = 413
HTTP_UNPROCESSABLE_ENTITY = 422
HTTP_SEE_OTHER = 303


class Decisao(BaseModel):
    decisao: str
    descartadas: list[int] = Field(default_factory=list)
    reclassificadas: dict[int, str] = Field(default_factory=dict)
    adicionadas: list[dict] = Field(default_factory=list)
    observacao: str | None = None


class Curadoria(BaseModel):
    aprovar: bool
    obs: str | None = None


class PrepararDatasetReq(BaseModel):
    fontes: list[str] = Field(default_factory=list)
    nome_saida: str = "pcb_80_10_10"
    estrategia: str = "80_10_10"
    agrupamento: str = "aleatorio"
    incluir_curadoria: bool = True
    frac_treino: float = 0.80
    frac_val: float = 0.10
    frac_teste: float = 0.10
    fonte_teste: str | None = None
    limpar_rotulos: bool = True
    semente: int = 42


class IniciarYoloReq(BaseModel):
    dataset: str
    preset: str = "mitoso_melo"
    modelo: str | None = None
    epocas: int | None = None
    imgsz: int | None = None
    lote: int | None = None
    dispositivo: str | None = None
    avaliar_teste: bool | None = None


class TreinarAnomaliaReq(BaseModel):
    modelo_placa: str
    max_normais: int = 200
    quantil: float = 0.99


class SinteticoReq(BaseModel):
    nome: str = "sintetico"
    templates: int = 4
    por_classe: int = 4
    normais: int = 20


def criar_app(
    cfg: Config | None = None,
    servico: ServicoInspecao | None = None,
    treinamento_gerenciador: GerenciadorTreinamento | None = None,
) -> FastAPI:
    cfg = cfg or carregar()
    app = FastAPI(title="Assistente de Inspeção Visual de PCBs – Grupo 3")
    app.add_middleware(SessionMiddleware, secret_key=cfg.chave_sessao, same_site="strict")
    app.mount("/static", StaticFiles(directory=DIRETORIO_APP / "static"), name="static")
    templates_jinja = Jinja2Templates(directory=DIRETORIO_APP / "templates")
    app.state.servico = servico or ServicoInspecao(cfg)
    app.state.treinamento = treinamento_gerenciador or GerenciadorTreinamento(cfg, app.state.servico)
    app.state.cfg = cfg

    def obter_servico() -> ServicoInspecao:
        return app.state.servico

    def obter_treinamento() -> GerenciadorTreinamento:
        return app.state.treinamento

    # ------------------------------------------------------------ sessão/perfil
    def exigir_sessao(request: Request) -> dict:
        sessao_usuario = request.session
        if sessao_usuario.get("perfil") not in PERFIS:
            raise HTTPException(HTTP_UNAUTHORIZED, "Faça login.")
        return sessao_usuario

    def exigir_perfis(*perfis: str):
        def dependencia_perfil(request: Request) -> dict:
            sessao_usuario = exigir_sessao(request)
            if sessao_usuario["perfil"] not in perfis:
                raise HTTPException(HTTP_FORBIDDEN, "Seu perfil não tem acesso a esta área.")
            return sessao_usuario

        return dependencia_perfil

    @app.exception_handler(HTTPException)
    async def tratar_erro_http(request: Request, exc: HTTPException):
        if request.url.path.startswith("/api/"):
            return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
        if exc.status_code == HTTP_UNAUTHORIZED:
            return RedirectResponse("/", status_code=HTTP_SEE_OTHER)
        return HTMLResponse(
            f"<h1>{exc.status_code}</h1><p>{exc.detail}</p><a href='/'>Voltar</a>",
            status_code=exc.status_code,
        )

    @app.get("/", response_class=HTMLResponse)
    def pagina_login(request: Request, erro: str | None = None):
        return templates_jinja.TemplateResponse(request, "login.html", {"erro": erro})

    @app.post("/login")
    def login(request: Request, perfil: str = Form(...), codigo: str = Form(""), pin: str = Form("")):
        request.session.clear()  # tentativa de login sempre encerra a sessão anterior
        if perfil not in PERFIS:
            return RedirectResponse("/?erro=Perfil+inválido", status_code=HTTP_SEE_OTHER)
        if perfil == "inspetor":
            try:
                codigo_validado = lgpd.validar_codigo(codigo)
            except ValueError:
                return RedirectResponse("/?erro=Código+funcional+inválido", status_code=HTTP_SEE_OTHER)
            request.session.clear()
            request.session.update({"perfil": perfil, "codigo": codigo_validado})
            return RedirectResponse("/inspetor", status_code=HTTP_SEE_OTHER)
        pin_esperado = cfg.pin_supervisor if perfil == "supervisor" else cfg.pin_tecnico
        if not hmac.compare_digest(pin, pin_esperado):
            return RedirectResponse("/?erro=PIN+incorreto", status_code=HTTP_SEE_OTHER)
        request.session.clear()
        request.session.update({"perfil": perfil})
        destino = "/painel" if perfil == "supervisor" else "/curadoria"
        return RedirectResponse(destino, status_code=HTTP_SEE_OTHER)

    @app.get("/sair")
    def sair(request: Request):
        request.session.clear()
        return RedirectResponse("/", status_code=HTTP_SEE_OTHER)

    # ---------------------------------------------------------------- páginas
    def montar_contexto(sessao_usuario: dict, **extras) -> dict:
        return {"perfil": sessao_usuario["perfil"], "classes": CLASSES, "rotulos": ROTULOS_PT, **extras}

    @app.get("/inspetor", response_class=HTMLResponse)
    def pagina_inspetor(request: Request, sessao_usuario=Depends(exigir_perfis("inspetor"))):
        return templates_jinja.TemplateResponse(request, "inspetor.html", montar_contexto(sessao_usuario, cfg=cfg))

    @app.get("/painel", response_class=HTMLResponse)
    def pagina_painel(request: Request, sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico"))):
        return templates_jinja.TemplateResponse(request, "painel.html", montar_contexto(sessao_usuario))

    @app.get("/curadoria", response_class=HTMLResponse)
    def pagina_curadoria(request: Request, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        return templates_jinja.TemplateResponse(request, "curadoria.html", montar_contexto(sessao_usuario))

    # --------------------------------------------------------------- API
    @app.get("/api/status")
    def api_status(sessao_usuario=Depends(exigir_sessao)):
        return obter_servico().status()

    @app.get("/api/metadados/simulados")
    def api_meta_simulados(modelo_placa: str = "HRIPCB", sessao_usuario=Depends(exigir_perfis("inspetor"))):
        return metadata.simular(modelo_placa).to_dict()

    @app.post("/api/metadados/qr")
    def api_meta_qr(texto: str = Form(...), sessao_usuario=Depends(exigir_perfis("inspetor"))):
        try:
            return metadata.ler_codigo_qr(texto).to_dict()
        except ValueError as erro_qr:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_qr))

    @app.post("/api/inspecoes")
    async def api_inspecionar(
        imagem: UploadFile = File(...),
        lote: str = Form(...),
        modelo_placa: str = Form(...),
        turno: str = Form(...),
        posto: str = Form(...),
        etapa_origem: str | None = Form(None),
        data_hora_producao: str | None = Form(None),
        simulado: bool = Form(False),
        sessao_usuario=Depends(exigir_perfis("inspetor")),
    ):
        conteudo = await imagem.read(LIMITE_UPLOAD_IMAGEM_BYTES + 1)
        if len(conteudo) > LIMITE_UPLOAD_IMAGEM_BYTES:
            raise HTTPException(HTTP_PAYLOAD_TOO_LARGE, "Imagem maior que 15 MB.")
        metadados = metadata.Metadados(lote, modelo_placa, turno, posto, etapa_origem, data_hora_producao, simulado)
        try:
            resultado_inspecao = obter_servico().inspecionar(conteudo, metadados, sessao_usuario["codigo"])
        except (ImagemInvalida, ValueError) as erro_entrada:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_entrada))
        payload_resposta = resultado_inspecao.to_dict()
        payload_resposta["marcacoes"] = obter_servico().deteccoes_vigentes(resultado_inspecao.id)
        return payload_resposta

    @app.post("/api/inspecoes/{id_insp}/reprocessar")
    def api_reprocessar(id_insp: str, sessao_usuario=Depends(exigir_perfis("inspetor"))):
        try:
            resultado_inspecao = obter_servico().reprocessar(id_insp)
        except ErroFluxo as erro_fluxo:
            raise HTTPException(HTTP_CONFLICT, str(erro_fluxo))
        payload_resposta = resultado_inspecao.to_dict()
        payload_resposta["marcacoes"] = obter_servico().deteccoes_vigentes(id_insp)
        return payload_resposta

    @app.post("/api/inspecoes/{id_insp}/decisao")
    def api_decidir(id_insp: str, body: Decisao, sessao_usuario=Depends(exigir_perfis("inspetor"))):
        try:
            return obter_servico().decidir(
                id_insp,
                body.decisao,
                sessao_usuario["codigo"],
                body.descartadas,
                body.reclassificadas,
                body.adicionadas,
                body.observacao,
            )
        except ErroFluxo as erro_fluxo:
            raise HTTPException(HTTP_CONFLICT, str(erro_fluxo))
        except (KeyError, TypeError, ValueError) as erro_dados:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, f"Dados inválidos: {erro_dados}")

    @app.get("/api/inspecoes/{id_insp}")
    def api_obter(id_insp: str, sessao_usuario=Depends(exigir_sessao)):
        try:
            return obter_servico().obter(id_insp)
        except ErroFluxo as erro_fluxo:
            raise HTTPException(HTTP_NOT_FOUND, str(erro_fluxo))

    @app.get("/api/inspecoes/{id_insp}/imagem/{tipo}")
    def api_imagem(id_insp: str, tipo: str, sessao_usuario=Depends(exigir_sessao)):
        try:
            conteudo_png = obter_servico().storage.ler(id_insp, tipo)
        except (ValueError, FileNotFoundError):
            raise HTTPException(HTTP_NOT_FOUND, "Imagem não encontrada.")
        return Response(conteudo_png, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/painel")
    def api_painel(
        lote: str | None = None,
        turno: str | None = None,
        desde: str | None = None,
        ate: str | None = None,
        sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico")),
    ):
        return painel.resumo(obter_servico().con, lote or None, turno or None, desde or None, ate or None)

    @app.get("/api/alertas")
    def api_alertas(desde: str | None = None, sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico"))):
        return painel.alertas_reincidencia(
            obter_servico().con, cfg.alerta_min_ocorrencias, cfg.alerta_taxa_minima, desde or None
        )

    @app.get("/api/curadoria")
    def api_curadoria(status: str = "pendente", sessao_usuario=Depends(exigir_perfis("tecnico"))):
        if status not in ("pendente", "aprovada", "rejeitada"):
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, "Status inválido.")
        return curadoria.listar(obter_servico().con, status)

    @app.post("/api/curadoria/exportar")
    def api_exportar(sessao_usuario=Depends(exigir_perfis("tecnico"))):
        return curadoria.exportar_yolo(obter_servico().con, obter_servico().storage, cfg.pasta_curadoria, cfg.tamanho_imagem)

    @app.post("/api/curadoria/{id_corr}")
    def api_curar(id_corr: int, body: Curadoria, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        try:
            curadoria.curar(obter_servico().con, id_corr, body.aprovar, body.obs)
        except curadoria.ErroCuradoria as erro_curadoria:
            raise HTTPException(HTTP_CONFLICT, str(erro_curadoria))
        return {"ok": True}

    # ---------------------------------------------------- treinamento de dados
    def _resolver_caminho_dataset(nome: str, permitir_curadoria: bool = False) -> Path:
        if permitir_curadoria and nome == "curadoria":
            return cfg.pasta_curadoria
        slug = treinamento.sanitizar_nome(nome, "")
        if not slug:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, "Nome de dataset inválido.")
        caminho_dataset = (cfg.pasta_datasets / slug).resolve()
        if cfg.pasta_datasets.resolve() not in caminho_dataset.parents:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, "Caminho de dataset inválido.")
        return caminho_dataset

    @app.get("/treinamento", response_class=HTMLResponse)
    def pagina_treinamento(request: Request, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        return templates_jinja.TemplateResponse(request, "treinamento.html", montar_contexto(sessao_usuario))

    @app.get("/api/treinamento/estado")
    def api_treinamento_estado(sessao_usuario=Depends(exigir_perfis("tecnico"))):
        return obter_treinamento().estado()

    @app.get("/api/treinamento/datasets/inspecionar")
    def api_treinamento_inspecionar(dataset: str, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        try:
            return treinamento.inspecionar_dataset(_resolver_caminho_dataset(dataset, permitir_curadoria=True))
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_NOT_FOUND, str(erro_treino))

    @app.post("/api/treinamento/datasets/importar")
    async def api_treinamento_importar(
        nome: str = Form(...), arquivo: UploadFile = File(...), sessao_usuario=Depends(exigir_perfis("tecnico"))
    ):
        conteudo = await arquivo.read(LIMITE_UPLOAD_ZIP_BYTES + 1)
        if len(conteudo) > LIMITE_UPLOAD_ZIP_BYTES:
            raise HTTPException(HTTP_PAYLOAD_TOO_LARGE, "Arquivo ZIP maior que 250 MB.")
        try:
            return treinamento.importar_zip_dataset(conteudo, cfg.pasta_datasets, nome)
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_treino))

    @app.post("/api/treinamento/datasets/sintetico")
    def api_treinamento_sintetico(body: SinteticoReq, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        try:
            return obter_treinamento().gerar_sintetico(body.nome, body.templates, body.por_classe, body.normais)
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_treino))

    @app.post("/api/treinamento/datasets/preparar")
    def api_treinamento_preparar(body: PrepararDatasetReq, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        fontes = [_resolver_caminho_dataset(fonte, permitir_curadoria=True) for fonte in body.fontes]
        caminho_saida = _resolver_caminho_dataset(body.nome_saida)
        fonte_teste = _resolver_caminho_dataset(body.fonte_teste) if body.fonte_teste else None
        try:
            return treinamento.preparar_dataset_yolo(
                fontes=fontes,
                pasta_saida=caminho_saida,
                estrategia=body.estrategia,
                agrupamento=body.agrupamento,
                frac_treino=body.frac_treino,
                frac_val=body.frac_val,
                frac_teste=body.frac_teste,
                incluir_curadoria=body.incluir_curadoria,
                pasta_curadoria=cfg.pasta_curadoria,
                fonte_teste=fonte_teste,
                limpar_rotulos=body.limpar_rotulos,
                semente=body.semente,
            )
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_treino))

    @app.post("/api/treinamento/yolo/iniciar")
    def api_treinamento_yolo_iniciar(body: IniciarYoloReq, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        caminho_dataset = _resolver_caminho_dataset(body.dataset)
        try:
            return obter_treinamento().iniciar_yolo(
                dataset=str(caminho_dataset),
                preset=body.preset,
                modelo=body.modelo,
                epocas=body.epocas,
                imgsz=body.imgsz,
                lote=body.lote,
                dispositivo=body.dispositivo,
                avaliar_teste=body.avaliar_teste,
            )
        except ErroTreinamento as erro_treino:
            status_code = HTTP_CONFLICT if "em andamento" in str(erro_treino) else HTTP_UNPROCESSABLE_ENTITY
            raise HTTPException(status_code, str(erro_treino))

    @app.get("/api/treinamento/jobs")
    def api_treinamento_jobs(sessao_usuario=Depends(exigir_perfis("tecnico"))):
        return obter_treinamento().listar_jobs()

    @app.get("/api/treinamento/jobs/{job_id}")
    def api_treinamento_job(job_id: str, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        try:
            return obter_treinamento().obter_job(job_id)
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_NOT_FOUND, str(erro_treino))

    @app.post("/api/treinamento/yolo/recarregar")
    def api_treinamento_recarregar(sessao_usuario=Depends(exigir_perfis("tecnico"))):
        return obter_servico().recarregar_modelos()

    @app.post("/api/treinamento/yolo/restaurar")
    def api_treinamento_restaurar(sessao_usuario=Depends(exigir_perfis("tecnico"))):
        try:
            return obter_treinamento().restaurar_backup_yolo()
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_CONFLICT, str(erro_treino))

    @app.post("/api/treinamento/anomalia/importar")
    async def api_treinamento_anomalia_importar(
        modelo_placa: str = Form(...),
        arquivos: list[UploadFile] = File(...),
        sessao_usuario=Depends(exigir_perfis("tecnico")),
    ):
        arquivos_lidos: list[tuple[str, bytes]] = []
        for arquivo in arquivos:
            dados = await arquivo.read(LIMITE_UPLOAD_ZIP_BYTES + 1)
            if len(dados) > LIMITE_UPLOAD_ZIP_BYTES:
                raise HTTPException(HTTP_PAYLOAD_TOO_LARGE, f"Arquivo '{arquivo.filename}' maior que 250 MB.")
            arquivos_lidos.append((arquivo.filename or "img.png", dados))
        try:
            return treinamento.importar_normais(arquivos_lidos, cfg.pasta_normais_treino, modelo_placa)
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_treino))

    @app.post("/api/treinamento/anomalia/treinar")
    def api_treinamento_anomalia_treinar(body: TreinarAnomaliaReq, sessao_usuario=Depends(exigir_perfis("tecnico"))):
        try:
            return obter_treinamento().treinar_anomalia(
                body.modelo_placa, max_normais=body.max_normais, quantil=body.quantil
            )
        except ErroTreinamento as erro_treino:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_treino))

    # ------------------------------------------- teste controlado com voluntários
    @app.get("/teste/{sessao}", response_class=HTMLResponse)
    def pagina_teste(request: Request, sessao: str, sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico"))):
        try:
            teste_humano.carregar_sessao(cfg.pasta_teste, sessao)
        except teste_humano.ErroTeste as erro_teste:
            raise HTTPException(HTTP_NOT_FOUND, str(erro_teste))
        return templates_jinja.TemplateResponse(request, "teste.html", montar_contexto(sessao_usuario, sessao=sessao))

    @app.get("/api/teste/{sessao}/plano")
    def api_teste_plano(sessao: str, participante: str, sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico"))):
        try:
            return teste_humano.plano_publico(teste_humano.carregar_sessao(cfg.pasta_teste, sessao), participante)
        except teste_humano.ErroTeste as erro_teste:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_teste))

    @app.get("/api/teste/{sessao}/img/{arquivo}")
    def api_teste_img(sessao: str, arquivo: str, sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico"))):
        try:
            caminho_arquivo = teste_humano.caminho_imagem(cfg.pasta_teste, sessao, arquivo)
        except teste_humano.ErroTeste as erro_teste:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_teste))
        if not caminho_arquivo.exists():
            raise HTTPException(HTTP_NOT_FOUND, "Imagem não encontrada.")
        return Response(caminho_arquivo.read_bytes(), media_type="image/png")

    @app.post("/api/teste/{sessao}/resultado")
    async def api_teste_resultado(
        sessao: str, request: Request, sessao_usuario=Depends(exigir_perfis("supervisor", "tecnico"))
    ):
        try:
            teste_humano.salvar_resultado(cfg.pasta_teste, sessao, await request.json())
        except (teste_humano.ErroTeste, TypeError, ValueError) as erro_teste:
            raise HTTPException(HTTP_UNPROCESSABLE_ENTITY, str(erro_teste))
        return {"ok": True}

    return app


app = criar_app()
