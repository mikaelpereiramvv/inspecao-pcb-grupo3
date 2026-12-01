// Teste controlado com voluntários (Seção 10, aspectos 4 e 5)
const obterElemento = (id) => document.getElementById(id);
const canvasTeste = obterElemento('tela-t');
const contextoCanvas = canvasTeste.getContext('2d');
const RAIO_MARCADOR_CLIQUE_PX = 9;
const DISTANCIA_REMOCAO_CLIQUE_PX = 10;
const ALERTA_TEMPO_RESTANTE_S = 5;
const INTERVALO_ATUALIZACAO_CRONOMETRO_MS = 200;
const PRECISAO_COORDENADA = 10;

let planoSessao = null;
let indicePlacaAtual = 0;
let cliquesRegistrados = [];
let respostasParticipante = [];
let imagemPlaca = null;
let inicioPlacaMs = 0;
let timerPlaca = null;
let fatorZoom = 1;

obterElemento('comecar').onclick = async () => {
  try {
    const participante = encodeURIComponent(obterElemento('participante').value.trim());
    planoSessao = await api(`/api/teste/${encodeURIComponent(SESSAO)}/plano?participante=${participante}`);
    obterElemento('inicio').hidden = true;
    obterElemento('tarefa').hidden = false;
    abrirPlaca(0);
  } catch (erro) {
    obterElemento('msg-ini').innerHTML = `<p class="erro">${erro.message}</p>`;
  }
};

async function abrirPlaca(indice) {
  indicePlacaAtual = indice;
  cliquesRegistrados = [];
  const placaAtual = planoSessao.placas[indice];
  obterElemento('titulo-placa').textContent = `Placa ${indice + 1} de ${planoSessao.placas.length}`;
  obterElemento('condicao').textContent = placaAtual.com_assistente ? 'COM assistente' : 'SEM assistente';
  imagemPlaca = new Image();
  imagemPlaca.src = `/api/teste/${encodeURIComponent(SESSAO)}/img/${placaAtual.arquivo}`;
  await imagemPlaca.decode();
  desenharCanvasTeste();
  inicioPlacaMs = Date.now();
  clearInterval(timerPlaca);
  timerPlaca = setInterval(() => {
    const segundosRestantes = planoSessao.limite_s - (Date.now() - inicioPlacaMs) / 1000;
    obterElemento('crono-t').textContent = Math.max(0, Math.ceil(segundosRestantes)) + 's';
    obterElemento('crono-t').classList.toggle('estourou', segundosRestantes <= ALERTA_TEMPO_RESTANTE_S);
    if (segundosRestantes <= 0) concluirPlaca(true);
  }, INTERVALO_ATUALIZACAO_CRONOMETRO_MS);
}

function desenharCanvasTeste() {
  const placaAtual = planoSessao.placas[indicePlacaAtual];
  canvasTeste.width = placaAtual.largura * fatorZoom;
  canvasTeste.height = placaAtual.altura * fatorZoom;
  contextoCanvas.setTransform(fatorZoom, 0, 0, fatorZoom, 0, 0);
  contextoCanvas.drawImage(imagemPlaca, 0, 0, placaAtual.largura, placaAtual.altura);

  for (const sugestao of placaAtual.sugestoes) {
    const altaConfianca = sugestao.confianca >= planoSessao.limiar_revisar;
    contextoCanvas.setLineDash(altaConfianca ? [] : [6, 4]);
    for (const [cor, espessura] of [['#000', 4], ['#e03030', 2]]) {
      contextoCanvas.strokeStyle = cor;
      contextoCanvas.lineWidth = espessura / fatorZoom;
      contextoCanvas.strokeRect(sugestao.x1, sugestao.y1, sugestao.x2 - sugestao.x1, sugestao.y2 - sugestao.y1);
    }
    contextoCanvas.setLineDash([]);
    contextoCanvas.font = 'bold 12px system-ui';
    const textoRotulo = `${ROTULOS[sugestao.classe] || sugestao.classe} ${Math.round(sugestao.confianca * 100)}%`;
    contextoCanvas.fillStyle = '#b3261e';
    contextoCanvas.fillRect(sugestao.x1, Math.max(0, sugestao.y1 - 16), contextoCanvas.measureText(textoRotulo).width + 6, 16);
    contextoCanvas.fillStyle = '#fff';
    contextoCanvas.fillText(textoRotulo, sugestao.x1 + 3, Math.max(12, sugestao.y1 - 4));
  }

  cliquesRegistrados.forEach(([cliqueX, cliqueY], indiceClique) => {
    contextoCanvas.beginPath();
    contextoCanvas.arc(cliqueX, cliqueY, RAIO_MARCADOR_CLIQUE_PX, 0, 2 * Math.PI);
    contextoCanvas.lineWidth = 4 / fatorZoom;
    contextoCanvas.strokeStyle = '#000';
    contextoCanvas.stroke();
    contextoCanvas.lineWidth = 2 / fatorZoom;
    contextoCanvas.strokeStyle = '#4aa3ff';
    contextoCanvas.stroke();
    contextoCanvas.fillStyle = '#fff';
    contextoCanvas.font = 'bold 11px system-ui';
    contextoCanvas.fillText(String(indiceClique + 1), cliqueX + 11, cliqueY - 9);
  });
  obterElemento('n-cliques').textContent = cliquesRegistrados.length;
}

canvasTeste.addEventListener('click', (evento) => {
  const retanguloCanvas = canvasTeste.getBoundingClientRect();
  const coordX = (evento.clientX - retanguloCanvas.left) / fatorZoom;
  const coordY = (evento.clientY - retanguloCanvas.top) / fatorZoom;
  const indiceExistente = cliquesRegistrados.findIndex(
    ([cx, cy]) => Math.hypot(cx - coordX, cy - coordY) < DISTANCIA_REMOCAO_CLIQUE_PX
  );
  if (indiceExistente >= 0) {
    cliquesRegistrados.splice(indiceExistente, 1);
  } else {
    cliquesRegistrados.push([
      Math.round(coordX * PRECISAO_COORDENADA) / PRECISAO_COORDENADA,
      Math.round(coordY * PRECISAO_COORDENADA) / PRECISAO_COORDENADA,
    ]);
  }
  desenharCanvasTeste();
});

obterElemento('zoom-t').oninput = () => {
  fatorZoom = +obterElemento('zoom-t').value;
  desenharCanvasTeste();
};

function concluirPlaca(esgotou = false) {
  clearInterval(timerPlaca);
  respostasParticipante.push({
    id: planoSessao.placas[indicePlacaAtual].id,
    cliques: cliquesRegistrados,
    tempo_s: (Date.now() - inicioPlacaMs) / 1000,
    esgotou,
  });
  if (indicePlacaAtual + 1 < planoSessao.placas.length) abrirPlaca(indicePlacaAtual + 1);
  else {
    obterElemento('tarefa').hidden = true;
    obterElemento('questionario').hidden = false;
  }
}

obterElemento('concluir').onclick = () => concluirPlaca(false);

obterElemento('enviar').onclick = async () => {
  const notaSelecionada = document.querySelector('input[name=usab]:checked');
  if (!notaSelecionada) {
    obterElemento('msg-q').innerHTML = '<p class="erro">Escolha uma nota de 1 a 5.</p>';
    return;
  }
  const percebeuErro = document.querySelector('input[name=notou]:checked');
  try {
    await api(`/api/teste/${encodeURIComponent(SESSAO)}/resultado`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        participante: planoSessao.participante,
        usabilidade: +notaSelecionada.value,
        notou_sugestao_errada: percebeuErro ? percebeuErro.value : null,
        comentario: obterElemento('coment').value,
        respostas: respostasParticipante,
      }),
    });
    obterElemento('questionario').innerHTML = '<h2>Obrigado!</h2><p>Resultado registrado. Chame o próximo participante.</p><a class="btn" href="">Novo participante</a>';
  } catch (erro) {
    obterElemento('msg-q').innerHTML = `<p class="erro">${erro.message}</p>`;
  }
};
