const $ = id => document.getElementById(id);
const names = {queued:'Queued',processing:'Processing',auto_classified:'Automatic',needs_review:'Needs review',reviewed:'Reviewed',unable_to_determine:'Unable to determine',out_of_scope:'Out of scope',error:'Error'};
const outcomeNames = {categorized:'Category assigned',unable_to_determine:'Unable to determine',out_of_scope:'Out of scope'};
const percent = n => (100*n).toFixed(1)+'%';
const dateText = value => new Date(value).toLocaleString('en-US');
let batch=null, selectedRow=null, detailKey='', sample=null, fetching=false, saving=false;
let selectionEpoch=0;

async function api(path, payload) {
  const options=payload===undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)};
  const response=await fetch(path,options);
  const data=await response.json();
  if (!response.ok) { const error=new Error(data.error || 'The request failed.'); error.status=response.status; throw error; }
  return data;
}
function element(tag,text,className) {
  const node=document.createElement(tag); if(text!==undefined) node.textContent=text;
  if(className) node.className=className; return node;
}
function message(target, text, error=false) {
  const field=$(target+'-message');
  field.classList.toggle('error',error);
  field.textContent=text;
}
function badge(status) { return element('span',names[status],'status '+status); }
function selectedRecord() { return batch?.records.find(r=>r.row_id===selectedRow); }

async function listBatches(preferred) {
  const rows=await api('/api/batches');
  const choice=preferred || $('batch-select').value || sessionStorage.getItem('triage-batch');
  $('batch-select').replaceChildren();
  if(!rows.length) $('batch-select').append(new Option('No batches yet',''));
  for(const item of rows) $('batch-select').append(new Option(`${dateText(item.created_at)} | ${item.total} records | ${item.model}`,item.id));
  if(rows.some(r=>r.id===choice)) $('batch-select').value=choice;
}

async function loadBatch(force=false) {
  const id=$('batch-select').value, epoch=selectionEpoch;
  if(!id) { batch=null; $('batch-empty').hidden=false; $('batch-workspace').hidden=true; return; }
  const data=await api('/api/batches/'+id);
  if(id!==$('batch-select').value || epoch!==selectionEpoch) return;
  batch=data;sessionStorage.setItem('triage-batch',id);
  if(force) detailKey='';
  render();
}

function render() {
  $('batch-empty').hidden=true; $('batch-workspace').hidden=false;
  const p=batch.policy, pending=batch.counts.queued+batch.counts.processing;
  $('batch-policy').textContent=`${p.title} | Target: ${percent(Number(p.target))} | Frozen cutoff: ${percent(p.threshold)} | Imported ${dateText(batch.created_at)}`;
  $('batch-progress').max=batch.total; $('batch-progress').value=batch.total-pending;
  $('progress-text').textContent=`${batch.total-pending} / ${batch.total} processed${batch.counts.error ? ' (including errors)' : ''}`;
  const referrals=batch.records.filter(r=>r.prediction?.accepted===false);
  const completed=referrals.filter(r=>r.reviewed_at).length;
  const remaining=referrals.length-completed;
  const reviewProgress=$('review-progress');
  reviewProgress.max=referrals.length || 1;
  if(pending) reviewProgress.removeAttribute('value');
  else reviewProgress.value=completed;
  reviewProgress.hidden=!pending && !referrals.length;
  $('remaining-reviews').textContent=referrals.length
    ? `${completed} / ${referrals.length} reviewed · ${remaining} remaining${pending ? ' so far' : ''}`
    : pending ? 'Waiting for referrals' : 'No referrals among classified complaints';
  $('batch-counts').replaceChildren();
  for(const [key,label] of [['auto_classified','automatic'],['needs_review','need review'],['reviewed','reviewed with category'],['unable_to_determine','unable to determine'],['out_of_scope','out of scope'],['error','errors']]) {
    const item=element('span'); item.append(element('strong',batch.counts[key]),document.createTextNode(label)); $('batch-counts').append(item);
  }
  $('retry-errors').disabled=batch.active || !batch.counts.error;
  $('delete-batch').disabled=batch.active;
  $('export-batch').href='/api/batches/'+batch.id+'/export';
  const withoutCategory=batch.records.filter(r=>!r.final_category).length;
  $('export-note').textContent=withoutCategory ? `Export includes all ${batch.total} records. ${withoutCategory} have no final category, including ${batch.counts.unable_to_determine} reviewed as unable to determine and ${batch.counts.out_of_scope} reviewed as out of scope. Their outcomes and original predictions are retained.` : 'All records have a final category. Automatically classified records have not necessarily been checked by a person.';
  renderRows();renderDetail();
}

function filteredRecords() {
  const filter=$('status-filter').value;
  return batch.records.filter(r=>filter==='all' || r.status===filter || (filter==='pending' && ['queued','processing'].includes(r.status)));
}

function nextRecord(records) {
  return records.find(r=>r.row_id>selectedRow) || records.find(r=>r.row_id!==selectedRow);
}

function selectRecord(record, advance=false) {
  if(saving || !record || record.row_id===selectedRow) return;
  const current=selectedRecord();
  if(current?.prediction) {
    const outcome=outcomeNames[current.status] ? current.status : 'categorized';
    const dirty=$('review-note').value!==current.review_note || $('review-outcome').value!==outcome ||
      (outcome==='categorized' && $('final-category').value!==(current.final_category || current.prediction.category));
    if(dirty && !confirm('Discard unsaved changes and open another complaint?')) return;
  }
  selectionEpoch++;selectedRow=record.row_id;detailKey='';renderRows();renderDetail();
  if(advance || matchMedia('(max-width:950px)').matches) {
    $('record-id').focus({preventScroll:true});
    $('review-panel').scrollIntoView({block:'start'});
  }
}
$('next-record').onclick=()=>selectRecord(nextRecord(filteredRecords()),true);

function renderRows() {
  const records=filteredRecords();
  $('next-record').disabled=saving || !nextRecord(records);
  $('record-rows').replaceChildren();$('filter-empty').hidden=records.length>0;
  for(const record of records) {
    const row=element('tr');if(record.row_id===selectedRow) row.className='selected';
    const main=element('td'), button=element('button',record.complaint_id,'record-button');button.type='button';
    button.addEventListener('click',()=>selectRecord(record));
    main.append(button,element('span',record.prediction?.category || 'Awaiting prediction','record-category'));
    const status=element('td');status.append(badge(record.status));
    const confidence=element('td',record.prediction ? percent(record.prediction.confidence) : '--');
    confidence.dataset.label='Confidence';
    row.append(main,confidence,status);
    $('record-rows').append(row);
  }
}

function renderDetail() {
  const r=selectedRecord();
  $('review-empty').hidden=Boolean(r);$('record-detail').hidden=!r;
  if(!r) return;
  const key=`${batch.id}:${r.row_id}:${r.version}`;
  if(key===detailKey) return; detailKey=key;
  $('record-id').textContent=r.complaint_id;$('record-status').replaceChildren(badge(r.status));
  $('record-text').textContent=r.narrative;$('record-error').hidden=!r.error;$('record-error').textContent=r.error;
  $('prediction-detail').hidden=!r.prediction;$('review-form').hidden=!r.prediction;
  message('review', '');
  if(r.prediction) {
    const prediction=r.prediction;
    $('original-category').textContent=prediction.category;
    $('original-score').textContent=`Calibrated confidence: ${percent(prediction.confidence)} | Cutoff: ${percent(prediction.threshold)}`;
    $('original-route').textContent=prediction.decision;
    const scores=$('batch-scores');
    scores.replaceChildren();
    for(const {label,probability} of (prediction.probabilities || []).slice(0,3)) {
      const item=element('li');
      item.append(element('span',label),element('strong',percent(probability)));
      item.style.setProperty('--score',100*probability+'%');
      scores.append(item);
    }
    $('score-breakdown').hidden=!scores.childElementCount;
    $('record-truncated').hidden=!prediction.truncated;
    $('final-category').replaceChildren(...batch.policy.labels.map(label=>new Option(label,label)));
    $('final-category').value=r.final_category || prediction.category;
    $('review-outcome').value=['unable_to_determine','out_of_scope'].includes(r.status) ? r.status : 'categorized';
    $('review-note').value=r.review_note;
    updateOutcome();
  }
  $('review-history').hidden=!r.reviews.length;$('history-list').replaceChildren();
  for(const event of r.reviews) {
    const decision=(event.outcome || 'categorized')==='categorized' ? event.category : outcomeNames[event.outcome];
    $('history-list').append(element('li',`${dateText(event.reviewed_at)} - ${decision}${event.note ? '\n'+event.note : ''}`));
  }
}

function updateOutcome() {
  const categorized=$('review-outcome').value==='categorized';
  $('final-category-field').hidden=!categorized;
  $('final-category').disabled=!categorized;
  $('outcome-help').textContent=categorized ? 'Confirm or correct one of the eight issue categories.' : 'This saves your review without a final category. It does not change or validate the model prediction.';
  $('save-review').textContent=selectedRecord()?.reviewed_at ? 'Save revised review' : categorized ? 'Confirm reviewed category' : 'Save review outcome';
}
$('review-outcome').addEventListener('change',updateOutcome);

$('choose-file').addEventListener('click',()=>$('csv-file').click());
$('csv-file').addEventListener('change',()=>{ sample=null; $('file-name').textContent=$('csv-file').files[0]?.name || 'No file selected'; $('file-description').textContent='UTF-8 CSV with complaint_id,narrative. Up to 100 rows and 2 MiB.'; });
$('use-sample').addEventListener('click',async()=>{
  try { const response=await fetch('/batch-template.csv');if(!response.ok) throw new Error('Could not load sample.');
    sample=await response.text();$('csv-file').value='';$('file-name').textContent='Synthetic sample';$('file-description').textContent='Synthetic sample selected: 4 illustrative complaints. No test records.';
  } catch(error) { message('batch', error.message, true); }
});

$('import-form').addEventListener('submit',async event=>{
  event.preventDefault();message('batch', '');
  const file=$('csv-file').files[0], model=$('batch-model').value,target=$('batch-target').value;
  let text=sample;
  const controls=['import-button','csv-file','choose-file','use-sample','batch-model','batch-target'];
  controls.forEach(id=>$(id).disabled=true);
  try {
    if(!text) {
      if(!file) throw new Error('Choose a CSV file or use the synthetic sample.');
      if(file.size>2*1024*1024) throw new Error('Use a CSV no larger than 2 MiB.');
      try { text=new TextDecoder('utf-8',{fatal:true}).decode(await file.arrayBuffer()); }
      catch { throw new Error('The file must use UTF-8 encoding.'); }
    }
    const created=await api('/api/batches',{csv:text,model,target});
    selectionEpoch++; selectedRow=null; detailKey='';
    await listBatches(created.id); await loadBatch();
    message('batch', `Imported ${created.total} complaints. Progress is saved locally.`);
    $('queue-heading').scrollIntoView({behavior:'smooth'});
  } catch(error) { message('batch', error.message, true); }
  finally { controls.forEach(id=>$(id).disabled=false); }
});

$('batch-select').addEventListener('change',async()=>{
  selectionEpoch++;batch=null;selectedRow=null;detailKey='';$('batch-workspace').hidden=true;
  try { await loadBatch(); } catch(error) { message('batch', error.message, true); }
});
$('status-filter').addEventListener('change',()=>{if(batch) renderRows();});
$('review-form').addEventListener('submit',async event=>{
  event.preventDefault();const record=selectedRecord();if(!record || saving) return;
  const batchId=batch.id,rowId=record.row_id;
  const outcome=$('review-outcome').value;
  const payload={category:outcome==='categorized' ? $('final-category').value : null,outcome,note:$('review-note').value,version:record.version};
  selectionEpoch++;
  saving=true;$('save-review').disabled=true;$('next-record').disabled=true;
  try {
    const updated=await api(`/api/batches/${batchId}/records/${rowId}/review`,payload);
    if(batch?.id===batchId) { batch=updated;render();if(selectedRow===rowId) message('review', 'Review saved. The original model prediction is unchanged.'); }
  } catch(error) {
    if(error.status===409 && batch?.id===batchId && selectedRow===rowId) {
      const conflictEpoch=selectionEpoch;
      await loadBatch(true);
      if(batch?.id===batchId && selectedRow===rowId && selectionEpoch===conflictEpoch) {
        $('review-outcome').value=payload.outcome;
        if(payload.category!==null) $('final-category').value=payload.category;
        $('review-note').value=payload.note;updateOutcome();
        message('review', 'Another review changed this record. Latest history loaded. Your draft is retained. Inspect it before saving again.', true);
      }
    } else if(batch?.id===batchId && selectedRow===rowId) message('review', error.message, true);
  } finally {
    saving=false;$('save-review').disabled=false;
    if(batch) $('next-record').disabled=!nextRecord(filteredRecords());
  }
});
$('retry-errors').addEventListener('click',async()=>{
  if(!batch) return;
  try { await api('/api/batches/'+batch.id+'/retry',{});await loadBatch(); }
  catch(error) { message('batch', error.message, true); }
});
$('delete-batch').addEventListener('click',async()=>{
  if(!batch || !confirm('Delete this batch, its complaint text and review history from the local workspace? This cannot be undone. Export first if you need a copy.')) return;
  try {
    await api('/api/batches/'+batch.id+'/delete',{});selectionEpoch++;batch=null;selectedRow=null;detailKey='';
    sessionStorage.removeItem('triage-batch');$('batch-select').value='';
    await listBatches();await loadBatch();message('batch', 'Batch deleted from the local workspace.');
  } catch(error) { message('batch', error.message, true); }
});

setInterval(async()=>{
  if(!batch?.active || fetching || saving) return;
  fetching=true;
  try { await loadBatch(); } catch(error) { message('batch', error.message, true); }
  finally { fetching=false; }
},1500);
listBatches().then(()=>loadBatch()).catch(error=>{message('batch', error.message, true);});
