'use strict';
const $ = id => document.getElementById(id);
const percent = (v, digits = 1) => v == null ? '—' : (100 * v).toFixed(digits) + '%';
const names = {tfidf_full:'TF-IDF', tfidf:'TF-IDF', bilstm:'BiLSTM',
  transformer_tuned:'DistilBERT', transformer:'DistilBERT', tapt:'TAPT'};
const colors = {tfidf_full:'#344d82', tfidf:'#344d82', bilstm:'#ad551e',
  transformer_tuned:'#00776e', transformer:'#00776e', tapt:'#ad551e'};

async function getJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.error || 'Request failed. Check the local server and try again.');
  }
  return response.json();
}

function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}

function table(id, headings, rows) {
  const container = $(id);
  const grid = node('table');
  const header = grid.createTHead().insertRow();
  for (const heading of headings) {
    const cell = node('th', heading);
    cell.scope = 'col';
    header.append(cell);
  }
  const body = grid.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    values.forEach((value, index) => {
      const cell = row.insertCell();
      cell.dataset.label = headings[index];
      cell.append(value);
    });
  }
  container.classList.add('table-scroll');
  container.replaceChildren(grid);
}

function routeBadge(accepted) {
  return node('span', accepted ? 'Automatic classification' : 'Human review suggested',
    'badge' + (accepted ? '' : ' review'));
}

// Plot observed error among accepted predictions, never a fitted or projected curve.
function drawRiskChart(id, models, policy) {
  const width = Math.max(270, Math.round($(id).clientWidth));
  const height = Math.round(Math.min(policy ? 300 : 376, Math.max(policy ? 205 : 252, width * .51)));
  const left = width > 395 ? 51 : 38, right = width - 22, bottom = height - 54;
  const x = c => left + (right - left) * (c - .2) / .8;
  const y = r => bottom - (bottom - 16) * r / .4;
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', 'Error among automatic classifications by coverage, from 20% to 100%.');
  function add(tag, attrs, text) {
    const item = document.createElementNS(svg.namespaceURI, tag);
    for (const [key, val] of Object.entries(attrs)) item.setAttribute(key, val);
    if (text) item.textContent = text;
    svg.append(item);
  }
  for (let i = 0; i <= 4; i++) {
    const v = y(i / 10), u = x((i + 1) / 5);
    add('line', {x1:left, x2:right, y1:v, y2:v, stroke:'#cfdae0'});
    add('text', {x:left-9, y:v+4, 'text-anchor':'end'}, (10*i)+'%');
    add('text', {x:u, y:bottom+23, 'text-anchor':'middle'}, (20*(i+1))+'%');
  }
  add('text', {x:(left+right)/2, y:height-4, 'text-anchor':'middle'}, 'Automatic coverage');
  for (const [key, model] of Object.entries(models)) {
    const points = model.curve.filter(p => p.coverage >= .2);
    const path = 'M' + points.map(p => x(p.coverage).toFixed(2)+','+y(p.risk).toFixed(2)).join('L');
    if (policy) add('path', {d:path+'L'+right+','+bottom+'H'+left+'Z', fill:'#d9eee9'});
    add('path', {d:path, fill:'none', stroke:policy ? '#00776e' : colors[key],
      'stroke-width':policy ? 2.4 : 2, 'stroke-linejoin':'round'});
    if (!policy) {
      for (const [target, risk] of Object.entries(model.equal_coverage_risk)) {
        add('circle', {cx:x(Number(target)), cy:y(risk), r:3.8, fill:colors[key], stroke:'white'});
      }
    }
  }
  if (policy) {
    const cx = x(policy.coverage), cy = y(policy.risk);
    add('line', {x1:cx,x2:cx,y1:cy,y2:bottom,stroke:'#006b62','stroke-dasharray':'4 3'});
    add('circle', {cx,cy,r:5.5,fill:'#00776e',stroke:'white','stroke-width':2});
    add('text', {x:cx-8,y:cy-12,'text-anchor':'end',class:'point-label'}, percent(policy.risk)+' error');
  }
  $(id).replaceChildren(svg);
}
