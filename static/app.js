'use strict';
const $ = id => document.getElementById(id);
const wide = matchMedia('(min-width: 861px)');
let topic = null, turns = [], running = null;

// Text always goes in through textContent, never innerHTML, so nothing from the
// PDF or the model can run as code in the page.
function el(tag, props = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k in n ? n[k] = v : n.setAttribute(k, v);
  n.append(...children.filter(Boolean));
  return n;
}
const save = {
  get(k) { try { return JSON.parse(localStorage.getItem(k)); } catch { return null; } },
  set(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, JSON.stringify(v)); } catch {} },
};

async function request(url, options) {
  let r;
  try { r = await fetch(url, options); }
  catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new Error("Can't reach the tutor. Check that its Terminal window is still open.");
  }
  if (r.ok) return r;
  const d = (await r.json().catch(() => ({}))).detail;
  throw Object.assign(new Error(Array.isArray(d) ? d[0].msg.replace('Value error, ', '') : d || `Something went wrong (${r.status}).`),
    { status: r.status });
}
const getJSON = url => request(url).then(r => r.json());

/* ---------- Start screen ---------- */

function status(text, bad = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', bad);
}

async function showStart(message = '') {
  running?.abort();
  topic = null; save.set('last', null);
  $('desk').hidden = true; $('start').hidden = false;
  document.title = 'My chapters · Folio';
  status(message, !!message);
  try {
    const list = await getJSON('/topics');
    $('saved').hidden = !list.length;
    $('try').hidden = !(await fetch('/sample.pdf', { method: 'HEAD' })).ok;
    $('library').replaceChildren(...list.map(t => el('li', {},
      el('button', { className: 'open', type: 'button', textContent: t.name, onclick: () => openTopic(t) }),
      el('span', { textContent: `${t.pages} ${t.pages === 1 ? "page" : "pages"}` }),
      el('button', { className: 'delete', type: 'button', title: 'Delete chapter', 'aria-label': `Delete ${title(t)}`,
        onclick: () => remove(t) }))));
  } catch (e) { status(e.message, true); }
}
const title = t => t.name.replace(/\.pdf$/i, '');

async function remove(t) {
  if (!confirm(`Delete "${title(t)}" and its chat? This can't be undone.`)) return;
  try { await request(`/topics/${t.topicId}`, { method: 'DELETE' }); save.set('chat-' + t.topicId, null); showStart(); }
  catch (e) { status(e.message, true); }
}

async function upload(file) {
  if (!file || $('drop').classList.contains('busy')) return;
  $('drop').classList.add('busy');
  $('saved').inert = $('file').disabled = $('sample').disabled = true;
  status(`Reading ${file.name}. This can take up to a minute.`);
  const data = new FormData();
  data.append('file', file);
  try {
    const t = await (await request('/upload', { method: 'POST', body: data })).json();
    status(''); openTopic(t);
  } catch (e) { status(e.message, true); }
  $('drop').classList.remove('busy');
  $('saved').inert = $('file').disabled = $('sample').disabled = false;
  $('file').value = '';
}

$('file').onchange = e => upload(e.target.files[0]);
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('over'); upload(e.dataTransfer.files[0]); };
$('sample').onclick = async () => {
  try { upload(new File([await (await request('/sample.pdf')).blob()], 'Sound.pdf', { type: 'application/pdf' })); }
  catch (e) { status(e.message, true); }
};
$('home').onclick = () => showStart();

/* ---------- Chapter ---------- */

async function openTopic(t) {
  $('stats').textContent = t.pages + ' pages · ' + t.chunks + ' chunks';
  $('q').value = '';
  topic = t; save.set('last', t.topicId);
  turns = save.get('chat-' + t.topicId) || [];
  $('start').hidden = true; $('desk').hidden = false;
  $('name').textContent = title(t); document.title = `${title(t)} · Folio`;
  setView('chat'); selectTab('pages');

  $('pages').replaceChildren(...Array.from({ length: t.textOnly ? 0 : t.pages }, (_, i) =>
    el('div', { className: 'page', id: `page-${i + 1}`, style: `aspect-ratio: ${t.pageRatio}` },
      el('img', { loading: 'lazy', src: `/topics/${t.topicId}/pages/${i + 1}`, alt: `Page ${i + 1}` }))));
  if (t.textOnly) {
    $('pages').replaceChildren();
    getJSON('/topics/' + t.topicId + '/passages').then(chunks => {
      if (topic === t) $('pages').replaceChildren(...chunks.map(c =>
        el('p', {className:'legacy', id:'chunk-' + c.id, textContent:'Page ' + c.pages.join(', ') + '\n' + c.text})));
    }).catch(e => { if (topic === t) showStart(e.message); });
  }
  $('pages').scrollTop = 0;
  $('sections').hidden = !t.sections.length;
  $('sections').replaceChildren(el('option', { value: '', textContent: 'Go to section' }),
    ...t.sections.map(s => el('option', { value: s.page, textContent: s.title })));

  $('tab-practice').hidden = !t.practice.length;
  drawPractice();
  drawLog();
  if (wide.matches) {
    $('q').focus();
    if (turns.at(-1)?.a.passages?.length) $('log').lastChild.querySelector('.source')?.click();
  }

  if (!t.textOnly) refreshEvidence(t, turns);
  const images = await getJSON(`/images/${t.topicId}`).catch(() => []);
  if (topic !== t) return;
  $('tab-diagrams').hidden = !images.length;
  $('diagrams').replaceChildren(...images.map(im => el('article', { className: 'diagram' },
    el('button', { type: 'button', onclick: () => enlarge(im), 'aria-label': `Enlarge ${im.title}` }, el('img', { src: im.url, alt: '' })),
    el('div', {}, el('h2', { textContent: im.title }), el('p', { textContent: im.description }),
      el('button', { className: 'link', type: 'button', textContent: 'Ask about this', onclick: () => ask(`Explain ${im.title.toLowerCase()}`) })))));
}

async function refreshEvidence(book, history) {
  // Older conversations only have chunk IDs. Fetch source passages locally.
  for (const turn of [...history].reverse()) {
    const a = turn.a;
    if (!a.grounded || a.passages || !a.sources.length) continue;
    try {
      const result = await (await request('/evidence', {method:'POST',
        headers:{'Content-Type':'application/json'},
        body:JSON.stringify({topicId:book.topicId, question:turn.q, answer:a.answer,
          chunks:a.sources.map(s => s.chunk)})})).json();
      if (topic !== book || turns !== history) return;
      a.passages = result.passages;
      if (result.image) a.image = result.image;
      store();
      if (!running) {
        const row = $('log').children[history.indexOf(turn)];
        const last = turn === history.at(-1);
        row?.replaceWith(drawTurn(turn, last));
        if (last && wide.matches) $('log').lastChild.querySelector('.source')?.click();
      }
    } catch { return; } // The saved answer remains readable offline.
  }
}

function drawPractice() {
  const asked = new Set(turns.map(t => t.q));
  $('practice').replaceChildren(
    el('p', { className: 'note', textContent: "Questions from the chapter itself. Answer one in your head first, then select it to check with the tutor." }),
    el('ul', {}, ...topic.practice.map(p => el('li', { className: asked.has(p.text) ? 'done' : '' },
      el('button', { type: 'button', onclick: () => ask(p.text) }, el('div', { textContent: p.text }),
        el('span', { textContent: asked.has(p.text) ? 'Asked' : `Page ${p.page}` }))))));
}

function selectTab(name) {
  for (const n of ['pages', 'diagrams', 'practice']) {
    $('tab-' + n).setAttribute('aria-selected', n === name);
    $(n).hidden = n !== name;
  }
}
for (const n of ['pages', 'diagrams', 'practice']) $('tab-' + n).onclick = () => selectTab(n);

function setView(v) {
  $('desk').dataset.view = v;
  document.querySelectorAll('.switch button').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === v));
}
document.querySelectorAll('.switch button').forEach(b => b.onclick = () => setView(b.dataset.view));

function goTo(target, offset = 0) {
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const image = target.closest('.page')?.querySelector('img');
  if (image) {
    image.fetchPriority = 'high';
    image.loading = 'eager';
  }
  const top = target.getBoundingClientRect().top - $('pages').getBoundingClientRect().top + $('pages').scrollTop;
  $('pages').scrollTo({ top: top - offset, behavior: calm || Math.abs(top - $('pages').scrollTop) > $('pages').clientHeight ? 'instant' : 'smooth' });
}
$('sections').onchange = e => { if (e.target.value) { selectTab('pages'); goTo($('page-' + e.target.value)); } e.target.value = ''; };

/* The highlighter: mark the passage an answer came from on the real page. */
function highlight(source, button) {
  document.querySelectorAll('.hl').forEach(n => n.remove());
  document.querySelectorAll('.source').forEach(n => n.setAttribute('aria-pressed', n === button));
  selectTab('pages');
  if (topic.textOnly) {
    const passage = $('chunk-' + source.chunk);
    if (passage) goTo(passage);
    return;
  }
  let first = null;
  const boxes = [...new Set(source.boxes.map(String))].map(b => b.split(',').map(Number));
  for (const [page, x0, y0, x1, y1] of boxes) {
    const mark = el('div', { className: 'hl', style:
      `left:${x0 * 100 - .6}%;top:${y0 * 100 - .3}%;width:${(x1 - x0) * 100 + 1.2}%;height:${(y1 - y0) * 100 + .6}%` });
    $('page-' + page).append(mark);
    first ??= mark;
  }
  if (!first && source.chunk) {
    const page = $('page-' + source.pages[0]);
    if (page) goTo(page);
  }
  if (first) goTo(first, 90);
}

function enlarge(im) {
  const d = $('viewer');
  d.querySelector('img').src = im.url; d.querySelector('img').alt = im.title;
  d.querySelector('p').textContent = im.description;
  d.showModal();
}
$('viewer').onclick = e => { if (e.target === $('viewer') || e.target.matches('button')) $('viewer').close(); };

/* ---------- Chat ---------- */

function drawLog() {
  $('log').replaceChildren();
  if (!turns.length) {
    const ideas = topic.sections.filter(s => /^\d+\.\d+\s/.test(s.title)).slice(0, 5)
      .map(s => `Explain ${s.title.replace(/^[\d.]+\s*/, '').toLowerCase()}`);
    if (!ideas.length) ideas.push(...topic.practice.slice(0, 4).map(p => p.text));
    $('log').append(el('div', { className: 'turn welcome' },
      el('h2', { textContent: 'Ask about this chapter' }),
      ideas.length ? el('ul', {}, ...ideas.map(q => el('li', {}, el('button', { type: 'button', textContent: q, onclick: () => ask(q) })))) : el("p", {textContent:"Type a question below to search this chapter."})));
  }
  turns.forEach((t, i) => $('log').append(drawTurn(t, i === turns.length - 1)));
  $('scroll').scrollTop = $('scroll').scrollHeight;
}

function drawTurn(t, last) {
  const a = t.a, node = el('article', { className: 'turn' },
    el('h2', { className: 'ask', textContent: t.q }), el('p', { className: 'answer', textContent: a.answer }));
  if (a.image) node.append(el('figure', {},
    el('button', { type: 'button', 'aria-label': `Enlarge ${a.image.title}`, onclick: () => enlarge(a.image) },
      el('img', { src: a.image.url, alt: a.image.description, onload: last ? keepDown : null })),
    el('figcaption', { textContent: a.image.page ? a.image.title + ' · ' + a.image.description : a.image.title })));
  if (a.passages?.length) {
    const passage = a.passages[0];
    const details = el('details', {className:'excerpt'},
      el('summary', {textContent:'From the book · Page ' + passage.pages[0]}),
      el('blockquote', {textContent:passage.text}));
    node.append(details);
  }
  if (a.sources.length) {
    const groups = new Map();  // passages from the same page and section share one button
    for (const s of (a.passages?.length ? a.passages : a.sources)) {
      const label = `Page ${s.pages.join(' and ')}, ${s.section.replace(/^[\d.]+\s*/, '')}`;
      groups.set(label, { label, chunk:s.chunk, pages:s.pages, boxes: [...(groups.get(label)?.boxes ?? []), ...s.boxes] });
    }
    node.append(el('div', { className: 'sources' }, ...[...groups.values()].map(s => {
      const b = el('button', { className: 'source', type: 'button', 'aria-pressed': 'false',
        textContent: s.label });
      b.onclick = () => { if (!wide.matches) setView('book'); highlight(s, b); };
      return b;
    })));
  }
  const tools = el('div', { className: 'tools' });
  if (a.grounded) {
    tools.append(el('button', { className: 'link', type: 'button', textContent: 'Copy', onclick: async e => {
      try { await navigator.clipboard.writeText(a.answer); e.target.textContent = 'Copied'; } catch { e.target.textContent = "Couldn't copy"; }
    } }));
    if (last) tools.prepend(el('button', { className: 'link', type: 'button', textContent: 'Explain it more simply', onclick: () => ask('Explain it more simply') }));
  }
  if (last) tools.append(el('button', { className: 'link', type: 'button', textContent: 'Clear chat', onclick: () => {
    if (!confirm('Clear this chat?')) return;
    turns = []; store(); drawLog(); drawPractice();
  } }));
  node.append(tools);
  return node;
}
const store = () => save.set('chat-' + topic.topicId, turns.length ? turns.slice(-40) : null);
const nearBottom = () => $('scroll').scrollHeight - $('scroll').scrollTop - $('scroll').clientHeight < 480;
function keepDown() { if (nearBottom()) $('scroll').scrollTop = $('scroll').scrollHeight; }

// A follow-up only makes sense together with the question it follows.
const previousQuestion = () => turns.findLast(t => t.a.grounded && !/^Explain it more simply/.test(t.q))?.q ?? null;

async function ask(question) {
  question = question.trim();
  if (!question || running || !topic) return;
  $('log').querySelectorAll('.tools button').forEach(button => button.disabled = true);
  setView('chat');
  const here = topic, control = running = new AbortController();
  $('q').value = ''; grow(); $('send').textContent = 'Stop';
  $('log').querySelector('.welcome')?.remove();
  const answer = el('p', { className: 'answer waiting', textContent: 'Reading the chapter…', 'aria-live': 'polite' });
  const node = el('article', { className: 'turn' }, el('h2', { className: 'ask', textContent: question }), answer);
  $('log').append(node);
  $('scroll').scrollTop = $('scroll').scrollHeight;
  try {
    const r = await request('/chat/stream', { method: 'POST', signal: control.signal, headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topicId: here.topicId, question, previousQuestion: previousQuestion() }) });
    let text = '', buffer = '', done = null;
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let part; !(part = await reader.read()).done;) {
      buffer += part.value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        const m = JSON.parse(line);
        if (m.error) throw new Error(m.error);
        if (m.done) done = m.done;
        else { text += m.text; answer.classList.remove('waiting'); answer.textContent = text; keepDown(); }
      }
    }
    if (!done) throw new Error('The answer was cut off. Please ask again.');
    if (topic !== here) return;
    turns.push({ q: question, a: done }); store(); drawLog(); drawPractice();
    if (done.sources.length && wide.matches) $('log').lastChild.querySelector('.source').onclick();
  } catch (e) {
    if (topic !== here) return;
    if (e.status === 404 || e.status === 409) return showStart(e.message);
    if (e.name === 'AbortError') { node.remove(); $('q').value = question; grow(); if (!turns.length) drawLog(); }
    else {
      answer.className = 'answer error'; answer.textContent = e.message;
      node.append(el('div', { className: 'tools' }, el('button', { className: 'link', type: 'button', textContent: 'Try again',
        onclick: () => { node.remove(); ask(question); } })));
    }
  } finally {
    if (running === control) {
      $('log').querySelectorAll('.tools button').forEach(button => button.disabled = false);
      running = null; $('send').textContent = 'Ask'; }
    if (wide.matches && topic) $('q').focus({ preventScroll: true });
  }
}

function grow() { $('q').style.height = 'auto'; $('q').style.height = $('q').scrollHeight + 4 + 'px'; }
$('q').oninput = grow;
$('q').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!running) ask($('q').value); } };
$('form').onsubmit = e => { e.preventDefault(); running ? running.abort() : ask($('q').value); };

/* Reopen the last chapter after a refresh. */
const last = save.get('last');
if (last) getJSON('/topics/' + encodeURIComponent(last)).then(openTopic).catch(() => showStart());
else showStart();
