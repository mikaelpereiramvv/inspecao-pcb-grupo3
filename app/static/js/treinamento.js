// Página de Treinamento de Dados (Técnico de Qualidade)
const obterElemento = (id) => document.getElementById(id);
const INTERVALO_POLLING_JOBS_MS = 2500;

let estadoTreinamento = null;
let intervaloMonitoramentoJobs = null;

function escaparHtml(texto) {
  const mapaEscape = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(texto ?? '').replace(/[&<>"']/g, (caractere) => mapaEscape[caractere]);
}

function formatarPercentual(valor) {
  return (valor === null || valor === undefined || Number.isNaN(valor)) ? '—' : `${(valor * 100).toFixed(1)}%`;
}

function exibirMensagem(texto, ehErro = false) {
  obterElemento('msg').innerHTML = `<p class="${ehErro ? 'erro' : 'ok-msg'}">${escaparHtml(texto)}</p>`;
}

function renderizarEstado(estadoAtual) {
  estadoTreinamento = estadoAtual;
  const indicadores = [
    { valor: estadoAtual.pesos_yolo_existe ? 'Ativo' : 'Ausente', rotulo: 'Detector YOLO (yolo_pcb.pt)' },
    { valor: estadoAtual.modelos_anomalia.length ? estadoAtual.modelos_anomalia.join(', ') : 'Nenhum', rotulo: 'Detectores de anomalia (.npz)' },
    { valor: estadoAtual.curadoria ? `${estadoAtual.curadoria.total_imagens} img / ${estadoAtual.curadoria.total_caixas} cx` : '0', rotulo: 'Curadoria exportada' },
    { valor: estadoAtual.datasets.filter((dataset) => dataset.tem_yaml).length, rotulo: 'Datasets prontos (pcb.yaml)' },
  ];
  obterElemento('kpis-modelos').innerHTML = indicadores
    .map((item) => `<div class="kpi"><div class="v">${escaparHtml(item.valor)}</div><div class="r">${escaparHtml(item.rotulo)}</div></div>`)
    .join('');
  obterElemento('btn-restaurar').disabled = !estadoAtual.backup_existe;

  const fontesDatasets = estadoAtual.datasets.filter((dataset) => dataset.origem === 'datasets');
  obterElemento('lista-fontes').innerHTML = fontesDatasets.length
    ? fontesDatasets.map((dataset) =>
        `<label style="display:flex;align-items:center;gap:.4rem;margin:.2rem 0"><input type="checkbox" name="fonte" value="${escaparHtml(dataset.nome)}" style="width:auto"> ${escaparHtml(dataset.nome)} (${dataset.total_imagens} img, ${dataset.total_caixas} cx)</label>`
      ).join('')
    : '<p class="dica">Importe um ZIP ou gere o dataset sintético.</p>';

  obterElemento('prep-teste-src').innerHTML = '<option value="">—</option>' +
    fontesDatasets.map((dataset) => `<option value="${escaparHtml(dataset.nome)}">${escaparHtml(dataset.nome)}</option>`).join('');

  const datasetsProntos = estadoAtual.datasets.filter((dataset) => dataset.tem_yaml);
  obterElemento('yolo-ds').innerHTML = datasetsProntos.length
    ? datasetsProntos.map((dataset) =>
        `<option value="${escaparHtml(dataset.nome)}">${escaparHtml(dataset.nome)} (${dataset.splits.train || 0}/${dataset.splits.val || 0}/${dataset.splits.test || 0})</option>`
      ).join('')
    : '<option value="">Prepare um dataset primeiro</option>';

  obterElemento('tabela-datasets').innerHTML = estadoAtual.datasets.length
    ? `<table>
    <thead><tr><th>Dataset</th><th>Origem</th><th>Imagens</th><th>Caixas</th><th>Splits (tr/val/te)</th><th>Distribuição por classe</th><th>Avisos</th></tr></thead>
    <tbody>${estadoAtual.datasets.map((dataset) => `<tr>
      <td><b>${escaparHtml(dataset.nome)}</b>${dataset.tem_yaml ? ' <span class="tag">pcb.yaml</span>' : ''}</td>
      <td>${escaparHtml(dataset.origem)}</td>
      <td>${dataset.total_imagens}</td>
      <td>${dataset.total_caixas}</td>
      <td>${dataset.splits.train !== undefined ? `${dataset.splits.train}/${dataset.splits.val || 0}/${dataset.splits.test || 0}` : 'bruto'}</td>
      <td class="dica">${CLASSES.map((classe) => `${escaparHtml(ROTULOS[classe] || classe)}: <b>${dataset.por_classe[classe] || 0}</b>`).join(' · ')}</td>
      <td class="dica">${(dataset.avisos || []).concat(dataset.divisao?.avisos || []).map(escaparHtml).join('<br>') || '—'}</td>
    </tr>`).join('')}</tbody></table>`
    : '<p class="dica">Nenhum dataset em datasets/.</p>';

  const entradasNormais = Object.entries(estadoAtual.normais_disponiveis || {});
  obterElemento('lista-normais').innerHTML = entradasNormais.length
    ? 'Pastas com placas conformes: ' + entradasNormais.map(([modelo, quantidade]) => `<b>${escaparHtml(modelo)}</b> (${quantidade} img)`).join(' · ')
    : 'Nenhuma imagem conforme enviada ainda.';

  renderizarJobs(estadoAtual.jobs || []);
}

function renderizarJobs(jobs) {
  if (!jobs.length) {
    obterElemento('jobs').innerHTML = '<p class="dica">Nenhum treino executado ainda.</p>';
    return;
  }
  obterElemento('jobs').innerHTML = jobs.map((jobTreino) => {
    const avaliacaoTeste = jobTreino.metricas && jobTreino.metricas.teste;
    const metricasGerais = avaliacaoTeste && avaliacaoTeste.geral;
    const criteriosSucesso = avaliacaoTeste && avaliacaoTeste.criterios;
    const htmlMetricas = metricasGerais
      ? `<p style="margin:.4rem 0"><b>Métricas no teste (${avaliacaoTeste.imagens} img):</b> Recall=${formatarPercentual(metricasGerais.recall)} · Precisão=${formatarPercentual(metricasGerais.precisao)} · mAP@50=${formatarPercentual(metricasGerais.map50)} · mAP@50:95=${formatarPercentual(metricasGerais.map50_95)} · Latência=${avaliacaoTeste.tempo_medio_inferencia_s}s</p>
         <p class="dica">${Object.entries(criteriosSucesso || {}).map(([criterio, atendido]) => `${escaparHtml(criterio)}: <b>${atendido === true ? 'ATENDIDO' : atendido === false ? 'NÃO' : '—'}</b>`).join(' · ')}</p>`
      : '';
    return `<div style="border:1px solid var(--borda);border-radius:6px;padding:.7rem;margin-bottom:.6rem">
      <div style="display:flex;gap:.6rem;align-items:center;flex-wrap:wrap">
        <b>Job ${escaparHtml(jobTreino.id)}</b>
        <span class="tag">${escaparHtml(jobTreino.preset)}</span>
        <span class="tag">${escaparHtml(jobTreino.status)}</span>
        <span class="dica">${escaparHtml(jobTreino.parametros.modelo)} · ${jobTreino.parametros.epocas} épocas · imgsz ${jobTreino.parametros.imgsz}</span>
      </div>
      ${jobTreino.erro ? `<p class="erro" style="margin:.4rem 0">${escaparHtml(jobTreino.erro)}</p>` : ''}
      ${htmlMetricas}
      <pre style="background:#f7f9fc;border:1px solid var(--borda);padding:.5rem;border-radius:4px;max-height:130px;overflow:auto;font-size:.78rem;margin:.4rem 0 0">${escaparHtml((jobTreino.logs || []).join('\n'))}</pre>
    </div>`;
  }).join('');

  const existeJobAtivo = jobs.some((job) => job.status === 'pendente' || job.status === 'executando');
  if (existeJobAtivo && !intervaloMonitoramentoJobs) {
    intervaloMonitoramentoJobs = setInterval(atualizarEstadoTreinamento, INTERVALO_POLLING_JOBS_MS);
  }
  if (!existeJobAtivo && intervaloMonitoramentoJobs) {
    clearInterval(intervaloMonitoramentoJobs);
    intervaloMonitoramentoJobs = null;
  }
}

async function atualizarEstadoTreinamento() {
  try {
    renderizarEstado(await api('/api/treinamento/estado'));
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
}

obterElemento('yolo-preset').onchange = () => {
  const preset = estadoTreinamento && estadoTreinamento.presets && estadoTreinamento.presets[obterElemento('yolo-preset').value];
  if (!preset) return;
  obterElemento('yolo-modelo').value = preset.modelo;
  obterElemento('yolo-epocas').value = preset.epocas;
  obterElemento('yolo-imgsz').value = preset.imgsz;
  obterElemento('yolo-lote').value = preset.lote;
  obterElemento('yolo-eval').checked = !!preset.avaliar_teste;
};

obterElemento('form-zip').onsubmit = async (evento) => {
  evento.preventDefault();
  const formularioDados = new FormData(obterElemento('form-zip'));
  try {
    const respostaApi = await api('/api/treinamento/datasets/importar', { method: 'POST', body: formularioDados });
    const textoVoc = respostaApi.convertidos_voc ? ` (${respostaApi.convertidos_voc} XMLs VOC convertidos)` : '';
    exibirMensagem(`Dataset '${respostaApi.nome}' importado: ${respostaApi.total_imagens} imagem(ns), ${respostaApi.total_caixas} caixa(s)${textoVoc}.`);
    obterElemento('form-zip').reset();
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('btn-sintetico').onclick = async () => {
  try {
    const respostaApi = await api('/api/treinamento/datasets/sintetico', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}),
    });
    exibirMensagem(`Dataset sintético '${respostaApi.nome}' gerado (${respostaApi.total_imagens} recortes e ${respostaApi.normais_geradas} placas normais para SINTETICA).`);
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('form-prep').onsubmit = async (evento) => {
  evento.preventDefault();
  const fontesSelecionadas = [...document.querySelectorAll('input[name="fonte"]:checked')].map((el) => el.value);
  const corpoRequisicao = {
    fontes: fontesSelecionadas,
    nome_saida: obterElemento('prep-saida').value.trim(),
    estrategia: obterElemento('prep-est').value,
    agrupamento: obterElemento('prep-grp').value,
    incluir_curadoria: obterElemento('prep-cur').checked,
    frac_treino: parseFloat(obterElemento('prep-tr').value),
    frac_val: parseFloat(obterElemento('prep-val').value),
    frac_teste: parseFloat(obterElemento('prep-te').value),
    fonte_teste: obterElemento('prep-teste-src').value || null,
  };
  try {
    const respostaApi = await api('/api/treinamento/datasets/preparar', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpoRequisicao),
    });
    exibirMensagem(`Dataset preparado (${respostaApi.estrategia}/${respostaApi.agrupamento}): treino=${respostaApi.treino}, val=${respostaApi.validacao}, teste=${respostaApi.teste} (curadoria: ${respostaApi.imagens_da_curadoria}).`);
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('form-yolo').onsubmit = async (evento) => {
  evento.preventDefault();
  if (!obterElemento('yolo-ds').value) {
    exibirMensagem('Prepare um dataset antes de iniciar o treino.', true);
    return;
  }
  const corpoRequisicao = {
    dataset: obterElemento('yolo-ds').value,
    preset: obterElemento('yolo-preset').value,
    modelo: obterElemento('yolo-modelo').value.trim(),
    epocas: parseInt(obterElemento('yolo-epocas').value, 10),
    imgsz: parseInt(obterElemento('yolo-imgsz').value, 10),
    lote: parseInt(obterElemento('yolo-lote').value, 10),
    dispositivo: obterElemento('yolo-disp').value.trim() || null,
    avaliar_teste: obterElemento('yolo-eval').checked,
  };
  try {
    const jobCriado = await api('/api/treinamento/yolo/iniciar', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(corpoRequisicao),
    });
    exibirMensagem(`Treinamento YOLO iniciado (Job ${jobCriado.id}).`);
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('form-anom-imp').onsubmit = async (evento) => {
  evento.preventDefault();
  const formularioDados = new FormData();
  formularioDados.append('modelo_placa', obterElemento('anom-modelo').value.trim());
  for (const arquivo of obterElemento('anom-arqs').files) formularioDados.append('arquivos', arquivo);
  try {
    const respostaApi = await api('/api/treinamento/anomalia/importar', { method: 'POST', body: formularioDados });
    exibirMensagem(`Importadas ${respostaApi.salvas_agora} imagem(ns) para '${respostaApi.modelo_placa}' (total: ${respostaApi.total_disponivel}).`);
    obterElemento('anom-alvo').value = respostaApi.modelo_placa;
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('form-anom-trn').onsubmit = async (evento) => {
  evento.preventDefault();
  try {
    const respostaApi = await api('/api/treinamento/anomalia/treinar', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        modelo_placa: obterElemento('anom-alvo').value.trim(),
        max_normais: parseInt(obterElemento('anom-max').value, 10),
        quantil: parseFloat(obterElemento('anom-q').value),
      }),
    });
    exibirMensagem(`Detector de anomalias '${respostaApi.modelo_placa}' ajustado com ${respostaApi.imagens_usadas} placas (limiar=${respostaApi.limiar_calibrado}).`);
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('btn-recarregar').onclick = async () => {
  try {
    await api('/api/treinamento/yolo/recarregar', { method: 'POST' });
    exibirMensagem('Modelos recarregados em memória.');
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

obterElemento('btn-restaurar').onclick = async () => {
  try {
    await api('/api/treinamento/yolo/restaurar', { method: 'POST' });
    exibirMensagem('Backup YOLO restaurado.');
    await atualizarEstadoTreinamento();
  } catch (erro) {
    exibirMensagem(erro.message, true);
  }
};

atualizarEstadoTreinamento();
