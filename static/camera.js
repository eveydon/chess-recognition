const webcam    = document.getElementById('camera');
const canvas    = document.getElementById('canvas');
const scanBtn   = document.getElementById('scan');
const statusEl  = document.getElementById('status');

const SCAN_INTERVAL_MS = 300;

let busy = false;
let scanTimer = null;

navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: 1920, height: 1080 } })
  .then(stream => {
    webcam.srcObject = stream;
    webcam.onloadedmetadata = () => {
      canvas.width  = webcam.videoWidth;
      canvas.height = webcam.videoHeight;
      scanBtn.disabled = false;
      statusEl.textContent = 'Camera ready. Press Start scanning.';
    };
  })
  .catch(err => {
    statusEl.textContent = 'Camera error: ' + err.message;
  });


  
function showStatus(data) {
  let text = data.message || 'Live';
  if (data.unsure && data.unsure.length) {
    text += '. Not sure about: ' + data.unsure.join(', ');
  }
  statusEl.textContent = text;
}

scanBtn.addEventListener('click', () => {
  if (scanTimer) {
    clearInterval(scanTimer);
    scanTimer = null;
    scanBtn.textContent = 'Start scanning';
    statusEl.textContent = 'Stopped';
    return;
  }
  scanBtn.textContent = 'Stop scanning';
  statusEl.textContent = 'Live';
  sendFrame();
  scanTimer = setInterval(sendFrame, SCAN_INTERVAL_MS);
});

function selectedEngine() {
  return document.querySelector('input[name="engine"]:checked').value;
}

function selectedRecognition() {
  return document.querySelector('input[name="recognition"]:checked').value;
}

function sendFrame() {
  if (busy) return;
  busy = true;

  const ctx = canvas.getContext('2d');
  ctx.drawImage(webcam, 0, 0, canvas.width, canvas.height);

  const dataURL = canvas.toDataURL('image/jpeg', 0.9);

  fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      image: dataURL,
      min_max: selectedEngine() === 'min_max',
      policy_network: selectedEngine() === 'policy_network',
      resnet: selectedRecognition() === 'resnet',
      vit: selectedRecognition() === 'vit',
    })
  })
  .then(r => r.json())
  .then(data => {
    if (data.error) {
      statusEl.textContent = data.error;
      return;
    }
    renderBoard(data.board);
    renderMoves(data.moves);
    showStatus(data);
  })
  .catch(err => {
    statusEl.textContent = 'Request failed: ' + err.message;
  })
  .finally(() => { busy = false; });
}

function renderBoard(board) {
  const cells = document.querySelectorAll('#board .square');
  board.forEach((square, i) => {
    const cell = cells[i];
    cell.classList.remove('white-from', 'white-to', 'black-from', 'black-to', 'unsure');
    if (square.highlight) cell.classList.add(square.highlight);
    if (square.confidence < 0.9) cell.classList.add('unsure');
    cell.replaceChildren();
    if (square.symbol) {
      const piece = document.createElement('span');
      if (square.is_white) { piece.className = 'piece white'; } 
      if (square.is_black) { piece.className = 'piece black'; }
      piece.textContent = square.symbol;
      cell.append(piece);
    }
  });
}

function renderMoves(moves) {
  for (const color of ['white', 'black']) {
    const card = document.getElementById('move-' + color);
    const text = card.querySelector('.move-text');
    const name = card.querySelector('.move-name');
    const move = moves[color];
    text.replaceChildren();
    text.classList.toggle('empty', !move);
    if (!move) {
      text.textContent = 'No move';
      name.textContent = '';
      continue;
    }
    if (move.symbol) {
      const piece = document.createElement('span');
      piece.className = 'move-piece';
      piece.textContent = move.symbol;
      text.append(piece, ' ');
    }
    text.append(move.text);
    name.textContent = move.name;
  }
}
