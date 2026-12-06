const $ = id => document.getElementById(id);
const examples = {
  purchase: 'A store charged my credit card twice for the same purchase. I contacted the merchant and my card issuer, but the duplicate charge is still on my statement. I am disputing that second charge and asking for it to be removed.',
  mixed: 'My automatic credit card payment failed even though there was enough money in my bank account. The card issuer charged a late fee and interest. Customer service told me to contact my bank, and the bank told me to contact the card issuer. I want the payment issue fixed and the fees reviewed.',
  closure: 'My credit card account was closed without advance notice. I had used the card for several years and my balance was paid. Customer service could not explain the closure or tell me whether I could reopen the account.'
};
let config, evidence;
const percent = value => (100 * value).toFixed(1) + '%';

function updateEvidence() {
  if (!evidence || !config) return;
  const body = $('metrics-table'); body.replaceChildren();
  for (const [key, model] of Object.entries(config.models)) {
    const result = evidence.models[key];
    const point = result.thresholds[$('target').value];
    const row = document.createElement('tr');
    for (const value of [model.title, result.macro_f1.toFixed(4), percent(point.coverage), percent(point.risk)]) {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    }
    body.append(row);
  }
}

function clearPrediction() {
  $('result').hidden = true; $('empty-result').hidden = false; $('message').textContent = '';
}
for (const button of document.querySelectorAll('[data-example]')) {
  button.addEventListener('click', () => { $('complaint').value = examples[button.dataset.example]; clearPrediction(); $('complaint').focus(); });
}
$('model').addEventListener('change', clearPrediction);
$('target').addEventListener('change', () => { clearPrediction(); updateEvidence(); });
$('complaint').addEventListener('input', clearPrediction);

function render(result) {
  $('empty-result').hidden = true; $('result').hidden = false;
  $('decision').textContent = result.decision;
  $('decision').className = 'decision-label' + (result.accepted ? '' : ' review');
  $('category').textContent = result.category;
  $('decision-description').textContent = result.accepted
    ? 'The model score meets this policy\'s cutoff. The category can be assigned automatically under the frozen rule.'
    : 'The model score falls below this policy\'s cutoff. Keep the predicted category as a suggestion for a reviewer.';
  $('confidence').textContent = percent(result.confidence);
  $('confidence-fill').style.width = percent(result.confidence);
  $('confidence-fill').style.background = result.accepted ? 'var(--teal)' : 'var(--amber)';
  $('cutoff-marker').style.left = percent(result.threshold);
  $('cutoff-label').textContent = `Frozen cutoff: ${percent(result.threshold)}. Policy target: ${percent(result.target)} automatic classification.`;
  $('truncation').hidden = !result.truncated;
  $('truncation').textContent = `This narrative has ${result.tokens} tokens. The frozen neural model uses the first 384 tokens, including special tokens.`;
  $('probabilities').replaceChildren();
  for (const item of result.probabilities) {
    const container = document.createElement('div'); container.className = 'probability';
    const line = document.createElement('div'); line.className = 'probability-label';
    const name = document.createElement('span'); name.textContent = item.label;
    const score = document.createElement('strong'); score.textContent = percent(item.probability);
    line.append(name, score);
    const bar = document.createElement('div'); bar.className = 'probability-bar';
    const fill = document.createElement('div'); fill.style.width = percent(item.probability); bar.append(fill);
    container.append(line, bar); $('probabilities').append(container);
  }
}

$('prediction-form').addEventListener('submit', async event => {
  event.preventDefault();
  clearPrediction();
  const request = {text: $('complaint').value, model: $('model').value, target: $('target').value};
  $('classify').disabled = true; $('classify').textContent = 'Classifying...';
  $('message').textContent = 'Loading the frozen model. The first prediction may take a moment.';
  try {
    const response = await fetch('/api/predict', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(request)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'Prediction failed.');
    // Do not attach a stale result to text or controls edited during inference.
    if (request.text !== $('complaint').value || request.model !== $('model').value || request.target !== $('target').value) {
      $('message').textContent = 'The input changed. Classify again to see a result for the current settings.';
    } else { render(result); $('message').textContent = ''; }
  } catch (error) { $('message').textContent = error.message; }
  finally { $('classify').disabled = false; $('classify').textContent = 'Classify complaint'; }
});

Promise.all([fetch('/api/config').then(r => r.json()), fetch('/api/results').then(r => r.json())])
  .then(([c, e]) => { config = c; evidence = e; updateEvidence();
    if (!Object.values(c.available).every(Boolean)) $('message').textContent = 'Some model assets are missing. Saved evaluation results are available; install the supplied model bundle for live predictions.';
  }).catch(() => { $('message').textContent = 'Could not load the project configuration. Restart the local server and refresh.'; });
