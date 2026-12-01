// Painel de Indicadores (Bloco 5 da Figura 1)
const obterElemento = (id) => document.getElementById(id);
const TAXA_MINIMA_ESCALA_BARRA = 0.0001;
const LARGURA_MAXIMA_BARRA_PX = 100;

function escaparHtml(texto) {
  const mapaEscape = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(texto ?? '').replace(/[&<>"']/g, (caractere) => mapaEscape[caractere]);
}

function formatarPercentual(valor) {
  return valor == null ? '—' : (valor * 100).toFixed(1).replace('.', ',') + '%';
}

function renderizarTabelaGrupo(linhas) {
  if (!linhas.length) return '<p class="dica">Sem dados.</p>';
  const maiorTaxa = Math.max(...linhas.map((linha) => linha.taxa_defeito), TAXA_MINIMA_ESCALA_BARRA);
  return `<table><thead><tr><th scope="col">Grupo</th><th scope="col">Inspeções</th><th scope="col">Com defeito</th><th scope="col">Reprovadas</th><th scope="col">Taxa de defeito</th></tr></thead><tbody>
  ${linhas.map((linha) => `<tr><td>${escaparHtml(linha.chave)}</td><td>${linha.inspecoes}</td><td>${linha.com_defeito}</td><td>${linha.reprovadas}</td>
    <td><div style="display:flex;gap:.4rem;align-items:center"><span style="min-width:3.5rem">${formatarPercentual(linha.taxa_defeito)}</span>
    <div class="barra" style="width:${(linha.taxa_defeito / maiorTaxa) * LARGURA_MAXIMA_BARRA_PX}px" aria-hidden="true"></div></div></td></tr>`).join('')}</tbody></table>`;
}

async function carregarPainel() {
  const parametrosFiltro = new URLSearchParams(new FormData(obterElemento('filtros')));
  if (parametrosFiltro.get('ate')) parametrosFiltro.set('ate', parametrosFiltro.get('ate') + 'T23:59:59');
  try {
    const queryDesde = parametrosFiltro.get('desde') ? '?desde=' + parametrosFiltro.get('desde') : '';
    const [resumoPainel, alertas] = await Promise.all([
      api('/api/painel?' + parametrosFiltro),
      api('/api/alertas' + queryDesde),
    ]);
    obterElemento('alertas').innerHTML = alertas.length
      ? alertas.map((alerta) => `<div class="alerta">${escaparHtml(alerta.mensagem)} <span class="dica">Turnos: ${escaparHtml(alerta.turnos)}</span></div>`).join('')
      : '<p class="dica">Nenhuma reincidência acima dos limites configurados.</p>';

    const indicadores = [
      ['Placas inspecionadas', resumoPainel.total_inspecoes, ''],
      ['Taxa de reprovação', formatarPercentual(resumoPainel.taxa_reprovacao), `${resumoPainel.reprovadas} reprovadas`],
      ['Aprovadas', resumoPainel.aprovadas, ''],
      ['Revisar 2ª vez', resumoPainel.revisar_2, `${resumoPainel.passaram_por_revisar_1} passaram por reanálise`],
      ['Em contingência manual', resumoPainel.em_contingencia, 'assistente indisponível'],
      ['Latência média', resumoPainel.latencia_media_s == null ? '—' : resumoPainel.latencia_media_s.toFixed(2).replace('.', ',') + ' s', 'meta < 5 s'],
      ['Concordância sugestão × decisão', formatarPercentual(resumoPainel.concordancia_sugestao_decisao), 'sugestões Aprovar/Reprovar'],
      ['Alertas descartados', formatarPercentual(resumoPainel.taxa_alertas_descartados), 'monitora falsos positivos'],
    ];
    obterElemento('kpis').innerHTML = indicadores
      .map(([titulo, valor, subtitulo]) => `<div class="kpi"><div class="r">${titulo}</div><div class="v">${valor}</div><div class="r">${subtitulo}</div></div>`)
      .join('');

    obterElemento('por-tipo').innerHTML = resumoPainel.por_tipo.length
      ? `<table><thead><tr><th scope="col">Tipo</th><th scope="col">Ocorrências</th><th scope="col">Placas</th></tr></thead><tbody>
      ${resumoPainel.por_tipo.map((itemTipo) => `<tr><td>${escaparHtml(itemTipo.rotulo)}</td><td>${itemTipo.ocorrencias}</td><td>${itemTipo.placas}</td></tr>`).join('')}</tbody></table>`
      : '<p class="dica">Sem defeitos registrados.</p>';
    obterElemento('por-lote').innerHTML = renderizarTabelaGrupo(resumoPainel.por_lote);
    obterElemento('por-turno').innerHTML = renderizarTabelaGrupo(resumoPainel.por_turno);
    obterElemento('por-etapa').innerHTML = renderizarTabelaGrupo(resumoPainel.por_etapa_origem);
    obterElemento('por-posto').innerHTML = renderizarTabelaGrupo(resumoPainel.por_posto);

    const contagemCorrecoes = resumoPainel.correcoes;
    obterElemento('correcoes').innerHTML = `<table><tbody>
      <tr><th scope="row">Falsos positivos descartados</th><td>${contagemCorrecoes.falso_positivo || 0}</td></tr>
      <tr><th scope="row">Defeitos não apontados (marcados pelo inspetor)</th><td>${contagemCorrecoes.defeito_nao_apontado || 0}</td></tr>
      <tr><th scope="row">Classe corrigida</th><td>${contagemCorrecoes.classe_errada || 0}</td></tr></tbody></table>
      <p class="dica">Alta taxa de descarte indica limiar baixo demais; muitos defeitos não apontados indicam necessidade de retreino.</p>`;
  } catch (erro) {
    obterElemento('alertas').innerHTML = `<p class="erro">${escaparHtml(erro.message)}</p>`;
  }
}

obterElemento('filtros').onsubmit = (evento) => {
  evento.preventDefault();
  carregarPainel();
};
carregarPainel();
