// Interface Web do Inspetor (Bloco 3 da Figura 1)
const obterElemento = (id) => document.getElementById(id);
const canvasPlaca = obterElemento('tela');
const contextoCanvas = canvasPlaca.getContext('2d');
const TAMANHO_CANVAS_PX = 600;
const TEMPO_LIMITE_INSPECAO_S = 30;
const INTERVALO_CRONOMETRO_MS = 250;
const LADO_MINIMO_CAIXA_PX = 4;
const PRECISAO_COORDENADA = 10;
const ALTURA_ROTULO_PX = 18;
const DESLOCAMENTO_TEXTO_ROTULO_PX = 5;
const PADDING_ROTULO_PX = 8;
const INTERVALO_TRACEJADO_PX = 3;

let inspecaoAtual = null;            // resposta da inspeção
let marcacoesSistema = [];           // marcações do sistema (YOLO + anomalias), na ordem do servidor
let indicesDescartados = new Set();  // índices marcados como "não é defeito"
let reclassificacoes = {};           // índice -> nova classe
let caixasAdicionadas = [];          // caixas desenhadas pelo inspetor
let imagemAnotada = null;
let imagemOriginal = null;
let fatorZoom = 1;
let modoDesenhoAtivo = false;
let caixaEmDesenho = null;
let inicioCronometroMs = null;
let timerCronometro = null;

function nomeClasse(classe) { return ROTULOS[classe] || classe; }

function exibirMensagem(elementoId, texto, tipo = 'erro') {
  obterElemento(elementoId).innerHTML = texto
    ? `<p class="${tipo}" role="${tipo === 'erro' ? 'alert' : 'status'}">${texto}</p>`
    : '';
}

function escaparHtml(texto) {
  const mapaEscape = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(texto ?? '').replace(/[&<>"']/g, (caractere) => mapaEscape[caractere]);
}

// ---------------------------------------------------------------- metadados
function preencherMetadados(metadados) {
  for (const campo of ['lote', 'modelo_placa', 'turno', 'posto', 'etapa_origem', 'data_hora_producao']) {
    if (metadados[campo] != null) obterElemento(campo).value = metadados[campo];
  }
  obterElemento('simulado').value = metadados.simulado ? 'true' : 'false';
}

obterElemento('btn-simular').onclick = async () => {
  try {
    const modeloPlaca = encodeURIComponent(obterElemento('modelo_placa').value || 'HRIPCB');
    preencherMetadados(await api('/api/metadados/simulados?modelo_placa=' + modeloPlaca));
    exibirMensagem('msg-entrada', '');
  } catch (erro) {
    exibirMensagem('msg-entrada', erro.message);
  }
};

obterElemento('qr').addEventListener('change', async () => {
  if (!obterElemento('qr').value.trim()) return;
  const formularioDados = new FormData();
  formularioDados.append('texto', obterElemento('qr').value);
  try {
    preencherMetadados(await api('/api/metadados/qr', { method: 'POST', body: formularioDados }));
    exibirMensagem('msg-entrada', '');
  } catch (erro) {
    exibirMensagem('msg-entrada', erro.message);
  }
});

['lote', 'modelo_placa', 'turno', 'posto', 'etapa_origem'].forEach((campo) =>
  obterElemento(campo).addEventListener('input', () => { obterElemento('simulado').value = 'false'; })
);

// ---------------------------------------------------------------- inspeção
obterElemento('form-insp').onsubmit = async (evento) => {
  evento.preventDefault();
  const formularioDados = new FormData(obterElemento('form-insp'));
  const botaoInspecionar = obterElemento('btn-inspecionar');
  botaoInspecionar.disabled = true;
  botaoInspecionar.textContent = 'Processando…';
  exibirMensagem('msg-entrada', '');
  exibirMensagem('msg-decisao', '');
  try {
    await exibirResultadoInspecao(await api('/api/inspecoes', { method: 'POST', body: formularioDados }), true);
  } catch (erro) {
    exibirMensagem('msg-entrada', erro.message);
  } finally {
    botaoInspecionar.disabled = false;
    botaoInspecionar.textContent = 'Inspecionar';
  }
};

async function carregarImagem(url) {
  const imagem = new Image();
  imagem.src = url + '?t=' + Date.now();
  await imagem.decode();
  return imagem;
}

async function exibirResultadoInspecao(resultado, novaInspecao) {
  inspecaoAtual = resultado;
  marcacoesSistema = resultado.marcacoes || [];
  if (novaInspecao) {
    indicesDescartados = new Set();
    reclassificacoes = {};
    caixasAdicionadas = [];
    iniciarCronometro();
  } else {
    indicesDescartados = new Set();
    reclassificacoes = {};  // após reanálise as marcações mudam
  }
  [imagemAnotada, imagemOriginal] = await Promise.all([
    carregarImagem(`/api/inspecoes/${resultado.id}/imagem/anotada`),
    carregarImagem(`/api/inspecoes/${resultado.id}/imagem/exibicao`),
  ]);
  obterElemento('vazio').hidden = true;
  canvasPlaca.hidden = false;
  renderizarSugestao();
  renderizarListaMarcacoes();
  desenharCanvas();
  document.querySelectorAll('.decisoes button').forEach((botao) => { botao.disabled = false; });
  document.querySelector('[data-d=REVISAR_1]').disabled = resultado.modo !== 'assistido' || resultado.reprocessamentos >= 1;
  obterElemento('btn-desenhar').disabled = false;
}

function renderizarSugestao() {
  const resultado = inspecaoAtual;
  const classeCss = resultado.sugestao ? 'sug-' + resultado.sugestao : 'sug-CONTINGENCIA';
  const titulosSugestao = { APROVAR: 'APROVAR', REVISAR: 'REVISAR', REPROVAR: 'REPROVAR' };
  const titulo = resultado.sugestao ? titulosSugestao[resultado.sugestao] : 'MODO CONTINGÊNCIA';
  const textoAnomalia = resultado.anomalia_score != null
    ? ` · índice de anomalia: ${resultado.anomalia_score.toFixed(2)} (≥ 1 = fora do padrão)`
    : '';
  obterElemento('sugestao').innerHTML = `<div class="sugestao ${classeCss}"><div class="titulo">${titulo}</div>
    <div>${escaparHtml(resultado.motivo)}</div>
    <div class="lembrete">Tempo de análise: ${(resultado.latencia_ms / 1000).toFixed(2)} s${resultado.reprocessamentos ? ' · após reanálise' : ''}
    ${textoAnomalia}</div></div>`;
  obterElemento('avisos').innerHTML = (resultado.avisos || []).map((aviso) => `<p class="aviso">${escaparHtml(aviso)}</p>`).join('');
}

function gerarOpcoesClasse(selecionada) {
  return [...CLASSES, 'anomalia', 'outro'].map((classe) => {
    const rotulo = classe === 'outro' ? 'Outro defeito' : nomeClasse(classe);
    return `<option value="${classe}" ${classe === selecionada ? 'selected' : ''}>${escaparHtml(rotulo)}</option>`;
  }).join('');
}

function renderizarListaMarcacoes() {
  const itensSistema = marcacoesSistema.map((marcacao, indice) => {
    const descartada = indicesDescartados.has(indice);
    const classeAtual = reclassificacoes[indice] || marcacao.tipo;
    const confiancaTexto = marcacao.confianca != null ? `${Math.round(marcacao.confianca * 100)}%` : '';
    return `<li class="${descartada ? 'descartada' : ''}">
      <div class="linha"><span class="num">${indice + 1}.</span><span>${escaparHtml(nomeClasse(marcacao.tipo))}</span>
        <span class="tag">${marcacao.origem === 'anomalia' ? 'anomalia' : 'confiança ' + confiancaTexto}</span></div>
      <div class="acoes">
        <label class="sr" for="rc-${indice}">Classe da marcação ${indice + 1}</label>
        <select id="rc-${indice}" data-i="${indice}" ${descartada ? 'disabled' : ''}>${gerarOpcoesClasse(classeAtual)}</select>
        <button type="button" class="btn sec" data-desc="${indice}" aria-pressed="${descartada}">${descartada ? 'Desfazer' : 'Não é defeito'}</button>
      </div></li>`;
  });
  const itensExtras = caixasAdicionadas.map((caixa, indiceExtra) => `<li>
      <div class="linha"><span class="num">+${indiceExtra + 1}.</span><span>Marcado por você</span></div>
      <div class="acoes"><label class="sr" for="ad-${indiceExtra}">Classe</label>
        <select id="ad-${indiceExtra}" data-k="${indiceExtra}">${gerarOpcoesClasse(caixa.classe)}</select>
        <button type="button" class="btn sec" data-rm="${indiceExtra}">Remover</button></div></li>`);
  obterElemento('marcas').innerHTML = (itensSistema.concat(itensExtras).join('')) ||
    '<li>Nenhuma marcação. Faça a verificação visual completa antes de decidir.</li>';

  obterElemento('marcas').querySelectorAll('select[data-i]').forEach((seletor) => {
    seletor.onchange = () => {
      const indice = +seletor.dataset.i;
      if (seletor.value === marcacoesSistema[indice].tipo) delete reclassificacoes[indice];
      else reclassificacoes[indice] = seletor.value;
      desenharCanvas();
    };
  });
  obterElemento('marcas').querySelectorAll('[data-desc]').forEach((botao) => {
    botao.onclick = () => {
      const indice = +botao.dataset.desc;
      indicesDescartados.has(indice) ? indicesDescartados.delete(indice) : indicesDescartados.add(indice);
      renderizarListaMarcacoes();
      desenharCanvas();
    };
  });
  obterElemento('marcas').querySelectorAll('select[data-k]').forEach((seletor) => {
    seletor.onchange = () => {
      caixasAdicionadas[+seletor.dataset.k].classe = seletor.value;
      desenharCanvas();
    };
  });
  obterElemento('marcas').querySelectorAll('[data-rm]').forEach((botao) => {
    botao.onclick = () => {
      caixasAdicionadas.splice(+botao.dataset.rm, 1);
      renderizarListaMarcacoes();
      desenharCanvas();
    };
  });
}

// ---------------------------------------------------------------- desenho
function desenharRotulo(texto, posX, posY, corFundo) {
  contextoCanvas.font = 'bold 13px system-ui';
  const larguraTexto = contextoCanvas.measureText(texto).width + PADDING_ROTULO_PX;
  contextoCanvas.fillStyle = corFundo;
  contextoCanvas.fillRect(posX, Math.max(0, posY - ALTURA_ROTULO_PX), larguraTexto, ALTURA_ROTULO_PX);
  contextoCanvas.fillStyle = '#fff';
  contextoCanvas.fillText(texto, posX + 4, Math.max(13, posY - DESLOCAMENTO_TEXTO_ROTULO_PX));
}

function desenharCanvas() {
  if (!imagemAnotada) return;
  canvasPlaca.width = TAMANHO_CANVAS_PX * fatorZoom;
  canvasPlaca.height = TAMANHO_CANVAS_PX * fatorZoom;
  contextoCanvas.setTransform(fatorZoom, 0, 0, fatorZoom, 0, 0);
  const mostrarOriginal = obterElemento('ver-original').checked;
  contextoCanvas.drawImage(mostrarOriginal ? imagemOriginal : imagemAnotada, 0, 0, TAMANHO_CANVAS_PX, TAMANHO_CANVAS_PX);
  if (mostrarOriginal) return;

  marcacoesSistema.forEach((marcacao, indice) => {
    if (indicesDescartados.has(indice)) { // X sobre o falso positivo
      for (const [cor, espessura] of [['#000', 5], ['#fff', 2]]) {
        contextoCanvas.strokeStyle = cor;
        contextoCanvas.lineWidth = espessura / fatorZoom;
        contextoCanvas.beginPath();
        contextoCanvas.moveTo(marcacao.x1, marcacao.y1);
        contextoCanvas.lineTo(marcacao.x2, marcacao.y2);
        contextoCanvas.moveTo(marcacao.x2, marcacao.y1);
        contextoCanvas.lineTo(marcacao.x1, marcacao.y2);
        contextoCanvas.stroke();
      }
    } else if (reclassificacoes[indice]) {
      desenharRotulo(`${indice + 1} → ${nomeClasse(reclassificacoes[indice])}`, marcacao.x1, marcacao.y2 + ALTURA_ROTULO_PX, '#1d4e89');
    }
  });

  const caixasParaDesenhar = caixasAdicionadas.slice();
  if (caixaEmDesenho) caixasParaDesenhar.push(caixaEmDesenho);
  caixasParaDesenho.forEach((caixa, indiceExtra) => {
    contextoCanvas.setLineDash([INTERVALO_TRACEJADO_PX, INTERVALO_TRACEJADO_PX]);
    contextoCanvas.lineWidth = 4 / fatorZoom;
    contextoCanvas.strokeStyle = '#000';
    contextoCanvas.strokeRect(caixa.x1, caixa.y1, caixa.x2 - caixa.x1, caixa.y2 - caixa.y1);
    contextoCanvas.lineWidth = 2 / fatorZoom;
    contextoCanvas.strokeStyle = '#4aa3ff';
    contextoCanvas.strokeRect(caixa.x1, caixa.y1, caixa.x2 - caixa.x1, caixa.y2 - caixa.y1);
    contextoCanvas.setLineDash([]);
    if (caixa !== caixaEmDesenho) {
      const rotulo = caixa.classe === 'outro' ? 'Outro' : nomeClasse(caixa.classe);
      desenharRotulo(`+${indiceExtra + 1}. ${rotulo}`, caixa.x1, caixa.y1 - 2, '#1d4e89');
    }
  });
}

obterElemento('zoom').oninput = () => {
  fatorZoom = +obterElemento('zoom').value;
  obterElemento('zoom-v').textContent = Math.round(fatorZoom * 100) + '%';
  desenharCanvas();
};
obterElemento('ver-original').onchange = desenharCanvas;
obterElemento('btn-desenhar').onclick = () => {
  modoDesenhoAtivo = !modoDesenhoAtivo;
  obterElemento('btn-desenhar').setAttribute('aria-pressed', modoDesenhoAtivo);
  obterElemento('btn-desenhar').textContent = modoDesenhoAtivo
    ? 'Arraste na imagem… (clique para sair)'
    : '+ Marcar defeito não apontado';
};

function coordenadaNoCanvas(evento) {
  const retangulo = canvasPlaca.getBoundingClientRect();
  return [(evento.clientX - retangulo.left) / fatorZoom, (evento.clientY - retangulo.top) / fatorZoom];
}

canvasPlaca.addEventListener('mousedown', (evento) => {
  if (!modoDesenhoAtivo) return;
  const [coordX, coordY] = coordenadaNoCanvas(evento);
  caixaEmDesenho = { x0: coordX, y0: coordY, x1: coordX, y1: coordY, x2: coordX, y2: coordY, classe: 'outro' };
});

canvasPlaca.addEventListener('mousemove', (evento) => {
  if (!caixaEmDesenho) return;
  const [coordX, coordY] = coordenadaNoCanvas(evento);
  Object.assign(caixaEmDesenho, {
    x1: Math.min(caixaEmDesenho.x0, coordX),
    y1: Math.min(caixaEmDesenho.y0, coordY),
    x2: Math.max(caixaEmDesenho.x0, coordX),
    y2: Math.max(caixaEmDesenho.y0, coordY),
  });
  desenharCanvas();
});

window.addEventListener('mouseup', () => {
  if (!caixaEmDesenho) return;
  const caixaConcluida = caixaEmDesenho;
  caixaEmDesenho = null;
  if (caixaConcluida.x2 - caixaConcluida.x1 >= LADO_MINIMO_CAIXA_PX && caixaConcluida.y2 - caixaConcluida.y1 >= LADO_MINIMO_CAIXA_PX) {
    const limitar = (valor) => Math.max(0, Math.min(TAMANHO_CANVAS_PX, Math.round(valor * PRECISAO_COORDENADA) / PRECISAO_COORDENADA));
    caixasAdicionadas.push({
      x1: limitar(caixaConcluida.x1),
      y1: limitar(caixaConcluida.y1),
      x2: limitar(caixaConcluida.x2),
      y2: limitar(caixaConcluida.y2),
      classe: 'outro',
    });
    renderizarListaMarcacoes();
  }
  desenharCanvas();
});

// ---------------------------------------------------------------- cronômetro (janela ~30 s)
function iniciarCronometro() {
  clearInterval(timerCronometro);
  inicioCronometroMs = Date.now();
  timerCronometro = setInterval(() => {
    const segundosRestantes = TEMPO_LIMITE_INSPECAO_S - Math.floor((Date.now() - inicioCronometroMs) / 1000);
    obterElemento('crono').textContent = segundosRestantes >= 0 ? `${segundosRestantes}s` : `+${-segundosRestantes}s`;
    obterElemento('crono').classList.toggle('estourou', segundosRestantes < 0);
  }, INTERVALO_CRONOMETRO_MS);
}

// ---------------------------------------------------------------- decisão
async function registrarDecisao(codigoDecisao) {
  if (!inspecaoAtual) return;
  const botoesDecisao = document.querySelectorAll('.decisoes button');
  if (codigoDecisao === 'REVISAR_1') {
    botoesDecisao.forEach((botao) => { botao.disabled = true; });
    exibirMensagem('msg-decisao', 'Reanalisando (máx. 3 s)…', 'aviso');
    try {
      await exibirResultadoInspecao(await api(`/api/inspecoes/${inspecaoAtual.id}/reprocessar`, { method: 'POST' }), false);
      exibirMensagem('msg-decisao', 'Reanálise concluída. Confira e decida.', 'ok-msg');
    } catch (erro) {
      exibirMensagem('msg-decisao', erro.message);
      botoesDecisao.forEach((botao) => { botao.disabled = false; });
      document.querySelector('[data-d=REVISAR_1]').disabled = true;
    }
    return;
  }
  if (
    codigoDecisao === 'APROVAR' &&
    marcacoesSistema.some((_, indice) => !indicesDescartados.has(indice)) &&
    !confirm('Ainda há marcações não descartadas. Confirmar APROVAÇÃO mesmo assim?')
  ) {
    return;
  }
  botoesDecisao.forEach((botao) => { botao.disabled = true; });
  try {
    const resposta = await api(`/api/inspecoes/${inspecaoAtual.id}/decisao`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        decisao: codigoDecisao,
        descartadas: [...indicesDescartados],
        reclassificadas: reclassificacoes,
        adicionadas: caixasAdicionadas.map(({ x1, y1, x2, y2, classe }) => ({ x1, y1, x2, y2, classe })),
        observacao: obterElemento('obs').value || null,
      }),
    });
    clearInterval(timerCronometro);
    exibirMensagem(
      'msg-decisao',
      `Registrado: <b>${codigoDecisao.replace('_', ' ')}</b> · ${resposta.defeitos_registrados} defeito(s) · ${resposta.correcoes} correção(ões) enviada(s) à curadoria. Pronto para a próxima placa.`,
      'ok-msg'
    );
    inspecaoAtual = null;
    obterElemento('btn-desenhar').disabled = true;
    modoDesenhoAtivo = false;
    obterElemento('obs').value = '';
    obterElemento('imagem').value = '';
    obterElemento('imagem').focus();
  } catch (erro) {
    exibirMensagem('msg-decisao', erro.message);
    botoesDecisao.forEach((botao) => { botao.disabled = false; });
  }
}

document.querySelectorAll('.decisoes button').forEach((botao) => {
  botao.onclick = () => registrarDecisao(botao.dataset.d);
});

document.addEventListener('keydown', (evento) => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName) || !inspecaoAtual) return;
  const atalhosDecisao = { '1': 'APROVAR', '2': 'REVISAR_1', '3': 'REVISAR_2', '4': 'REPROVAR' };
  const codigoDecisao = atalhosDecisao[evento.key];
  if (!codigoDecisao) return;
  const botao = document.querySelector(`[data-d=${codigoDecisao}]`);
  if (botao && !botao.disabled) registrarDecisao(codigoDecisao);
});
