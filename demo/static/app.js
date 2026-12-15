const examples = {
  purchase: 'A store charged my credit card twice for the same purchase. I contacted the merchant and my card issuer, but the duplicate charge is still on my statement. I am disputing that second charge and asking for it to be removed.',
  mixed: 'My automatic credit card payment failed even though there was enough money in my bank account. The card issuer charged a late fee and interest. Customer service told me to contact my bank, and the bank told me to contact the card issuer. I want the payment issue fixed and the fees reviewed.',
  closure: 'My credit card account was closed without advance notice. I had used the card for several years and my balance was paid. Customer service could not explain the closure or tell me whether I could reopen the account.'
};

if (location.hash === '#evidence') location.replace('/results');
const target = () => document.querySelector('input[name=coverage]:checked').value;
let study, available, prediction, revision = 0, busy = false;
let research = false, modeRevision = 0;
const policyMonth = () => research ? 'March' : 'January';
const studyMonth = () => research ? 'April' : 'February';
const apiPrefix = () => research ? '/api/research' : '/api';

function buttons() {
  const blank = !$('complaint').value.trim();
  $('classify').disabled = busy || blank || !available?.[$('model').value];
  $('compare').disabled = busy || blank || !available || !Object.values(available).some(Boolean);
}

function preview() {
  const key = $('model').value;
  const rate = target();
  $('coverage-help').textContent = 'The ' + policyMonth() + ' cutoff targeted automatic classification for ' +
    Number(rate)*100 + ' in 100 complaints. Actual coverage varies.';
  $('evidence-link').href = '/results?' + (research ? 'study=april&' : '') + 'model=' + key + '&target=' + rate;
  if (!study || $('preview').hidden) return;
  const m = study.models[key], p = m.thresholds[rate];
  const chartKey = [key, rate, $('preview-chart').clientWidth].join('/');
  if ($('preview-chart').dataset.policy === chartKey) return;
  $('preview-chart').dataset.policy = chartKey;
  $('preview-caption').textContent = names[key] + ' · ' + studyMonth() + ' 2025 · Error among automatic decisions';
  drawRiskChart('preview-chart', {[key]:m}, p);
  $('preview-detail').textContent = 'In ' + studyMonth() + ', ' + p.accepted.toLocaleString('en-US') +
    ' complaints met the cutoff. Of these, ' + p.errors + ' differed from the recorded category.';
  $('preview-stats').replaceChildren();
  for (const [label, value] of [['Cutoff', p.threshold], ['Actual coverage', p.coverage], ['Error rate', p.risk]]) {
    const stat = node('div');
    stat.append(node('span', label), node('strong', percent(value, 2)));
    $('preview-stats').append(stat);
  }
}

function reset() {
  revision++;
  prediction = null;
  $('comparison').hidden = $('result').hidden = true;
  $('compare').setAttribute('aria-expanded', 'false');
  $('preview').hidden = false;
  $('message').textContent = '';
  $('source').textContent = $('example').value ? 'Synthetic example' :
    $('complaint').value.length.toLocaleString('en-US') + ' / 20,000 characters';
  buttons();
  preview();
}

function probabilities(all) {
  $('expand').textContent = all ? 'Show top 3' : 'Show all 8';
  $('expand').setAttribute('aria-expanded', String(all));
  $('probabilities').replaceChildren();
  for (const {label, probability} of prediction.probabilities.slice(0, all ? 8 : 3)) {
    const line = node('div', null, 'row');
    line.append(node('span', label), node('strong', percent(probability)));
    const bar = node('div', null, 'probability-bar');
    const fill = node('div');
    fill.style.width = percent(probability, 3);
    bar.append(fill);
    $('probabilities').append(line, bar);
  }
}

function showDecision(p) {
  prediction = p;
  $('preview').hidden = true;
  $('result').hidden = false;
  $('decision').replaceChildren(routeBadge(p.accepted));
  $('model-title').textContent = names[$('model').value];
  $('category').textContent = p.category;
  $('confidence').textContent = percent(p.confidence, 2);
  $('confidence-fill').style.width = percent(p.confidence, 3);
  $('confidence-fill').style.background = p.accepted ? 'var(--accent)' : 'var(--amber)';
  $('cutoff-marker').style.left = percent(p.threshold, 3);
  $('cutoff-label').textContent = 'Frozen cutoff ' + percent(p.threshold, 2) + ' · ' +
    (p.accepted ? 'Confidence meets the cutoff.' : 'A reviewer should check this suggestion.');
  $('truncation').hidden = !p.truncated;
  $('truncation').textContent = 'Only the first 384 of ' + p.tokens + ' tokens were used, including special tokens.';
  probabilities(false);
}

async function predict(compare) {
  if (busy) return;
  const current = revision;
  const model = $('model').value, rate = target(), text = $('complaint').value;
  const keys = compare ? Array.from($('model').options, option => option.value) : [model];
  busy = true;
  buttons();
  $('message').textContent = 'Classifying locally. The first request may take a moment.';
  $('comparison').hidden = true;
  $('compare').setAttribute('aria-expanded', 'false');
  try {
    const responses = await Promise.allSettled(keys.map(async key => {
      if (key === model && prediction) return prediction;
      if (!available[key]) throw new Error('Model bundle missing');
      return getJSON(apiPrefix() + '/predict', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({model:key, target:rate, text})});
    }));
    if (revision !== current) return;
    const primary = responses[keys.indexOf(model)];
    $('message').textContent = primary.reason?.message || '';
    if (primary.value) showDecision(primary.value);
    if (compare) {
      $('compare-caption').textContent = studyMonth() + ' study · ' + policyMonth() + ' cutoffs · ' + percent(Number(rate), 0) + ' target coverage';
      table('compare-table', ['Model', 'Suggested category', 'Confidence', 'Cutoff', 'Route'],
        responses.map(({value:p, reason}, i) => p ?
          [names[keys[i]], p.category + (p.truncated ? ' (first 384 tokens)' : ''),
            percent(p.confidence, 2), percent(p.threshold, 2), routeBadge(p.accepted)] :
          [names[keys[i]], reason.message, '—', '—', 'Unavailable']));
      $('comparison').hidden = false;
      $('compare').setAttribute('aria-expanded', 'true');
      $('comparison').focus();
      $('comparison').scrollIntoView({block:'nearest'});
    } else if (primary.value) $('result').focus();
  } finally {
    busy = false;
    buttons();
  }
}

$('prediction-form').onsubmit = e => { e.preventDefault(); predict(false); };
$('compare').onclick = () => predict(true);
$('expand').onclick = () => probabilities($('expand').getAttribute('aria-expanded') !== 'true');
$('example').onchange = () => {
  $('complaint').value = examples[$('example').value] || '';
  reset();
};
$('clear').onclick = () => {
  $('example').value = '';
  $('example').onchange();
  $('complaint').focus();
};
$('complaint').oninput = () => { $('example').value = ''; reset(); };
$('model').onchange = $('target').onchange = reset;
$('example').value = 'purchase';
$('example').onchange();
new ResizeObserver(preview).observe($('preview-chart'));
function selectMode(isResearch) {
  const current = ++modeRevision;
  research = isResearch;
  if (location.hash !== '#evidence') history.replaceState(null, '', research ? '/?study=april' : '/');
  study = available = null;
  $('original-mode').setAttribute('aria-pressed', String(!research));
  $('research-mode').setAttribute('aria-pressed', String(research));
  $('research-note').hidden = !research;
  $('original-note').hidden = research;
  $('asset-note').hidden = true;
  $('preview-chart').replaceChildren();
  delete $('preview-chart').dataset.policy;
  $('preview-stats').replaceChildren();
  $('snapshot').textContent = $('preview-detail').textContent = '';
  $('preview-caption').textContent = 'Loading ' + studyMonth() + ' results...';
  const keys = research ? ['tapt', 'transformer', 'tfidf'] : ['transformer_tuned', 'tfidf_full', 'bilstm'];
  $('model').replaceChildren(...keys.map(key => new Option(
    key.startsWith('tfidf') ? 'TF-IDF + logistic regression' : key === 'tapt' ? 'TAPT DistilBERT' : names[key], key)));
  reset();
  getJSON(apiPrefix() + '/config').then(config => {
    if (current !== modeRevision) return;
    available = config.available;
    buttons();
    if (Object.values(available).every(Boolean)) return;
    const missing = keys.filter(k => !available[k]).map(k => names[k]).join(', ');
    throw new Error(missing + ' unavailable. See the README for model bundles. Saved results are still available.');
  }).catch(error => {
    if (current !== modeRevision) return;
    $('asset-note').hidden = false;
    $('asset-note').textContent = error.message;
  });
  getJSON(research ? '/api/results/april' : '/api/results').then(data => {
    if (current !== modeRevision) return;
    study = data;
    $('snapshot').textContent = study.n.toLocaleString('en-US') + ' test complaints · ' + studyMonth() + ' 2025';
    preview();
  }).catch(error => {
    if (current === modeRevision) $('preview-caption').textContent = error.message;
  });
}
$('original-mode').onclick = () => { if (research) selectMode(false); };
$('research-mode').onclick = () => { if (!research) selectMode(true); };
selectMode(new URLSearchParams(location.search).get('study') === 'april');
