// Fila de curadoria do Técnico de Qualidade (Bloco 5 da Figura 1)
const obterElemento = (id) => document.getElementById(id);
const MARGEM_RECORTE_PX = 40;
const TAMANHO_EXIBICAO_PX = 600;
const TIPOS_CORRECAO = {
  falso_positivo: 'Falso positivo (inspetor disse que não é defeito)',
  defeito_nao_apontado: 'Defeito não apontado pelo sistema',
  classe_errada: 'Classe corrigida',
};

function escaparHtml(texto) {
  const mapaEscape = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(texto ?? '').replace(/[&<>"']/g, (caractere) => mapaEscape[caractere]);
}

function nomeClasse(classe) {
  return classe === 'outro' ? 'Outro' : (ROTULOS[classe] || classe || '—');
}

async function desenharRecorte(canvasRecorte, correcao) {
  const imagemPlaca = new Image();
  imagemPlaca.src = `/api/inspecoes/${correcao.inspecao_id}/imagem/exibicao`;
  await imagemPlaca.decode();
  const contexto = canvasRecorte.getContext('2d');
  const origemX = Math.max(0, correcao.x1 - MARGEM_RECORTE_PX);
  const origemY = Math.max(0, correcao.y1 - MARGEM_RECORTE_PX);
  const larguraRecorte = Math.min(TAMANHO_EXIBICAO_PX, correcao.x2 + MARGEM_RECORTE_PX) - origemX;
  const alturaRecorte = Math.min(TAMANHO_EXIBICAO_PX, correcao.y2 + MARGEM_RECORTE_PX) - origemY;
  const escala = Math.min(canvasRecorte.width / larguraRecorte, canvasRecorte.height / alturaRecorte);

  contexto.drawImage(
    imagemPlaca,
    origemX, origemY, larguraRecorte, alturaRecorte,
    0, 0, larguraRecorte * escala, alturaRecorte * escala
  );
  contexto.lineWidth = 3;
  contexto.strokeStyle = '#000';
  contexto.strokeRect(
    (correcao.x1 - origemX) * escala,
    (correcao.y1 - origemY) * escala,
    (correcao.x2 - correcao.x1) * escala,
    (correcao.y2 - correcao.y1) * escala
  );
  contexto.lineWidth = 1.5;
  contexto.setLineDash([4, 3]);
  contexto.strokeStyle = '#ffd400';
  contexto.strokeRect(
    (correcao.x1 - origemX) * escala,
    (correcao.y1 - origemY) * escala,
    (correcao.x2 - correcao.x1) * escala,
    (correcao.y2 - correcao.y1) * escala
  );
}

async function carregarFilaCuradoria() {
  const statusSelecionado = obterElemento('st').value;
  try {
    const correcoes = await api('/api/curadoria?status=' + statusSelecionado);
    if (!correcoes.length) {
      obterElemento('lista').innerHTML = '<p class="dica">Nada aqui.</p>';
      return;
    }
    obterElemento('lista').innerHTML = correcoes.map((correcao) => {
      const textoClasseOriginal = correcao.classe_original && correcao.classe_original !== correcao.classe
        ? ` (sistema: ${escaparHtml(nomeClasse(correcao.classe_original))})`
        : '';
      const acoesCuradoria = statusSelecionado === 'pendente'
        ? `<label for="obs-${correcao.id}">Observação</label><input id="obs-${correcao.id}" maxlength="500">
           <div style="display:flex;gap:.5rem;margin-top:.5rem"><button class="btn" data-ap="${correcao.id}">Aprovar para treino</button>
           <button class="btn sec" data-rj="${correcao.id}">Rejeitar</button></div>`
        : `<p class="dica">${escaparHtml(correcao.obs_curadoria || '')}</p>`;
      return `<div class="cur-item">
        <canvas width="220" height="220" id="cv-${correcao.id}" aria-label="Recorte da região corrigida"></canvas>
        <div><b>${escaparHtml(TIPOS_CORRECAO[correcao.tipo_correcao])}</b>
          <p>Classe: <b>${escaparHtml(nomeClasse(correcao.classe))}</b>${textoClasseOriginal}</p>
          <p class="dica">Lote ${escaparHtml(correcao.lote)} · modelo ${escaparHtml(correcao.modelo_placa)} · turno ${escaparHtml(correcao.turno)} · posto ${escaparHtml(correcao.posto)} · ${escaparHtml(correcao.criado_em.slice(0, 16).replace('T', ' '))}</p>
          <p><a href="/api/inspecoes/${correcao.inspecao_id}/imagem/anotada" target="_blank">Abrir imagem anotada completa</a></p>
          ${acoesCuradoria}
        </div></div>`;
    }).join('');

    correcoes.forEach((correcao) => desenharRecorte(obterElemento('cv-' + correcao.id), correcao).catch(() => {}));

    const enviarDecisaoCuradoria = async (idCorrecao, aprovar) => {
      try {
        await api('/api/curadoria/' + idCorrecao, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ aprovar, obs: obterElemento('obs-' + idCorrecao).value || null }),
        });
        carregarFilaCuradoria();
      } catch (erro) {
        obterElemento('msg').innerHTML = `<p class="erro">${escaparHtml(erro.message)}</p>`;
      }
    };
    document.querySelectorAll('[data-ap]').forEach((botao) => {
      botao.onclick = () => enviarDecisaoCuradoria(+botao.dataset.ap, true);
    });
    document.querySelectorAll('[data-rj]').forEach((botao) => {
      botao.onclick = () => enviarDecisaoCuradoria(+botao.dataset.rj, false);
    });
  } catch (erro) {
    obterElemento('lista').innerHTML = `<p class="erro">${escaparHtml(erro.message)}</p>`;
  }
}

obterElemento('st').onchange = carregarFilaCuradoria;
obterElemento('exportar').onclick = async () => {
  try {
    const resultadoExportacao = await api('/api/curadoria/exportar', { method: 'POST' });
    const avisoSemClasse = resultadoExportacao.caixas_sem_classe_yolo
      ? ` (${resultadoExportacao.caixas_sem_classe_yolo} marcação(ões) "outro/anomalia" sem classe YOLO ficaram de fora)`
      : '';
    obterElemento('msg').innerHTML = `<p class="ok-msg">Exportadas ${resultadoExportacao.imagens} imagem(ns) com ${resultadoExportacao.caixas} caixa(s) para <code>${escaparHtml(resultadoExportacao.pasta)}</code>${avisoSemClasse}.</p>`;
  } catch (erro) {
    obterElemento('msg').innerHTML = `<p class="erro">${escaparHtml(erro.message)}</p>`;
  }
};
carregarFilaCuradoria();
