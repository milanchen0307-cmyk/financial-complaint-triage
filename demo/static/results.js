'use strict';
const query = new URLSearchParams(location.search);
const april = query.get('study') === 'april';
const month = april ? 'April' : 'February';
const prior = april ? 'March' : 'January';
const targets = ['0.5', '0.7', '0.9'];
const pct = value => percent(value, 2);
const difference = value => (value > 0 ? '+' : '') + (100 * value).toFixed(2) + ' pp';
const count = n => n.toLocaleString('en-US');
$(april ? 'april' : 'february').setAttribute('aria-current', 'page');

function label(key) {
  const name = node('span', names[key], 'series');
  name.style.setProperty('--series', colors[key]);
  return name;
}

function renderPolicies(models) {
  const target = document.querySelector('input[name=coverage]:checked').value;
  const key = $('category-model').value;
  query.set('target', target);
  query.set('model', key);
  history.replaceState(null, '', '/results?' + query.toString() + location.hash);
  table('fixed', ['Model', 'Cutoff', 'Actual coverage', 'Accepted', 'Errors', 'Accepted error', 'Random review'],
    Object.entries(models).map(([id, m]) => {
      const p = m.thresholds[target];
      return [label(id), pct(p.threshold), pct(p.coverage), count(p.accepted), count(p.errors),
        pct(p.risk), pct(m.random_referral_expected_risk)];
    }));
  const categories = models[key].thresholds[target].per_category;
  const policy = models[key].thresholds[target];
  $('category-summary').textContent = names[key] + ' sent ' + count(models[key].n - policy.accepted) +
    ' complaints to review. The table lists the most frequently referred categories first.';
  table('category-table', ['Recorded issue', 'Total', 'Review rate', 'Accepted', 'Errors', 'Accepted error'],
    Object.entries(categories).sort((a,b) => b[1].review_rate - a[1].review_rate).map(([category, p]) => {
      const rate = node('span', pct(p.review_rate), 'review-rate');
      rate.style.setProperty('--rate', pct(p.review_rate));
      return [category, p.n, rate, p.accepted, p.errors, pct(p.risk)];
    }));
}

function renderStudy({n, models, contrasts, raw_ece}) {
  const entries = Object.entries(models);
  $('period').textContent = month + ' 2025 · ' + count(n) + ' complaints · ' + prior + ' calibration and cutoffs';
  $('finding').textContent = april ? 'TAPT had a small, uncertain lead' : 'The lowest error depended on coverage';
  $('interpretation').textContent = april ?
    'TAPT averaged ' + pct(models.tapt.mean_equal_coverage_risk) +
    ' error across the three targets. Both differences were too uncertain to establish an advantage.' :
    'DistilBERT made fewer errors at 50% coverage. TF-IDF made fewer at 70% and 90%. The differences between them were inconclusive.';
  const headings = ['Model', '50%', '70%', '90%'];
  if (april) headings.push('Mean');
  table('matched', headings, entries.map(([key, m]) => {
    $('legend').append(label(key));
    $('category-model').add(new Option(names[key], key));
    const row = [label(key), ...targets.map(t => pct(m.equal_coverage_risk[t]))];
    if (april) row.push(pct(m.mean_equal_coverage_risk));
    return row;
  }));
  $('cutoff-explanation').textContent = 'Applying ' + prior + ' cutoffs to ' + month +
    ' complaints changes the share handled automatically.';
  if (Object.hasOwn(models, query.get('model'))) $('category-model').value = query.get('model');
  else $('category-model').value = april ? 'tapt' : 'transformer_tuned';
  for (const radio of document.getElementsByName('coverage')) {
    if (radio.value === query.get('target')) radio.checked = true;
  }
  $('target').onchange = $('category-model').onchange = () => renderPolicies(models);
  renderPolicies(models);
  $('uncertainty-note').textContent = (april ?
    'Negative values favor TAPT on mean error across all three matched coverage levels.' :
    'Negative values favor DistilBERT over TF-IDF at the stated coverage.') + ' Differences are in percentage points (pp).';
  table('intervals', ['Comparison', 'Difference', (april ? '97.5%' : '95%') + ' confidence interval'],
    Object.entries(contrasts).map(([key, d]) => [
      april ? 'TAPT minus ' + names[key] : 'DistilBERT minus TF-IDF at ' + percent(Number(key), 0),
      difference(d.estimate), (april ? d.ci97_5 : d.ci95).map(difference).join(' to ')
    ]));
  table('metrics', ['Model', 'Accuracy', 'Macro F1', 'Raw ECE', 'Calibrated ECE'],
    entries.map(([key, m]) => [label(key), pct(m.accuracy), m.macro_f1.toFixed(4), pct(raw_ece[key]), pct(m.probability.ece)]));
  $('study-note').textContent = april ?
    'Task-adaptive pretraining (TAPT) continued masked language modeling on training narratives before fine-tuning DistilBERT. Try this comparison in Single complaint under Research models. Batch review always uses the original January policies.' :
    'TF-IDF uses logistic regression. BiLSTM and DistilBERT are neural classifiers. These three models use January policies in the default workspace and in batch review.';
  $('figures').hidden = april;
  $('study').hidden = false;
  new ResizeObserver(() => drawRiskChart('risk-chart', models)).observe($('risk-chart'));
}

getJSON(april ? '/api/results/april' : '/api/results').then(renderStudy)
  .catch(error => { $('period').textContent = 'Could not load results. ' + error.message; });
