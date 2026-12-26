'use strict';
const $ = (id) => document.getElementById(id);
const q = $('question'),
  sh = $('shared');
const steps = [
  ['预处理数据', '识别题型，拆分题干、选项和公共材料'],
  ['格式化题目', '统一术语与表达，保护代码和否定条件'],
  ['提取关键信息', '核对原始数字、单位和作用范围'],
  ['整理知识依据', '核对本题适用的定义、公式和约定'],
  ['确定解法和参数', '检查适用条件与参数来源'],
  ['按题型求解', '计算数值或给出解答'],
  ['核验结果', '核对单位、精度和原选项'],
  ['输出答案', '展示结论与依据'],
];
let active = '',
  previous = null,
  txt = '',
  photo = null,
  preview = '',
  timer,
  lastInput = '',
  ocrBusy = false;
let continuation = '';
let snapshots = {},
  selected = 0,
  paused = false,
  pending = 0,
  following = false,
  busyEdit = false;
let parsedOptions = [],
  payload = {},
  edits = {},
  current = 0;
const el = (tag, text) => {
  const e = document.createElement(tag);
  e.textContent = text;
  return e;
};
const showError = (s) => {
  $('error').textContent = s;
  $('error').hidden = !s;
};
const post = async (path, data, extra = {}) => {
  const r = await fetch(path, {
    method: 'POST',
    body: data instanceof Blob ? data : JSON.stringify(data),
    headers: {
      'X-Flow': 'local',
      'Content-Type': data instanceof Blob ? data.type : 'application/json',
      ...extra,
    },
  });
  if (!r.ok) throw new Error((await r.json()).error || '请求未成功。');
  return path === '/solve' ? r : r.json();
};
const examples = {
  simd: [
    '有 81 个满 warp。所有线程先执行 4 条公共指令，随后每束恰有 7 个线程继续。这些线程跨束，重新打包后再执行 8 条指令。两阶段合计的 SIMD 利用率为多少（%）？\nA\n99.52\nB\n100\nC\n99.68\nD\n90.56',
    '',
  ],
  kernel: [
    '两个共享数组在一个块中合计占用多少字节？\nA. 2112\nB. 2048\nC. 2240\nD. 2176',
    '模板实参 T=16。每个 float 占 4 B。\ntemplate<int T>\n__global__ void tile(float* a) {\n    __shared__ float u[T][T + 1], v[T][T + 2];\n    // 只统计声明的共享数组\n}',
  ],
  concept: [
    '（多选）关于 CUDA 线程组织，哪些说法正确？\nA. 一个线程块可以包含多个 warp\nB. 不同线程块可以通过 __syncthreads() 彼此同步\nC. 同一线程块内的线程可以通过共享内存交换数据\nD. threadIdx.x 表示线程块在整个网格中的编号',
    '',
  ],
};
function pane(id) {
  document.querySelectorAll('nav button').forEach((b) => {
    b.classList.toggle('selected', id === b.dataset.view);
    $(b.dataset.view).hidden = id !== b.dataset.view;
  });
}
document.querySelectorAll('nav button').forEach((b) => (b.onclick = () => pane(b.dataset.view)));
function tracker() {
  $('steps').append($('inspector'));
  const list = document.querySelector('#steps ol');
  list.replaceChildren();
  steps.forEach(([title, detail], i) => {
    const li = el('li', ''),
      v = el('div', title);
    v.append(el('small', detail));
    li.append(el('b', String(i + 1).padStart(2, '0')), v);
    list.append(li);
  });
}
function stage(n, detail) {
  const list = document.querySelectorAll('li');
  list.forEach((li, i) => (li.className = i < n - 1 ? 'past' : i === n - 1 ? 'now' : ''));
  list[n - 1].querySelector('small').textContent = detail;
}
function finish(label, warning) {
  const li = document.querySelector('li.now');
  if (li) {
    li.className = warning ? 'warn' : 'past';
    if (warning) li.querySelector('small').textContent = label;
  }
  $('status').textContent = label;
}
function counts() {
  $('count').textContent = q.value.length + ' 字';
  $('sCount').textContent = sh.value.trim() ? sh.value.length + ' 字' : '可选';
  if (previous && !active && lastInput !== JSON.stringify(input())) {
    $('expand').hidden = $('more').hidden = true;
    $('status').textContent = '上次解答 · 输入已变更';
  }
}
q.oninput = sh.oninput = $('mode').onchange = $('defaults').onchange = counts;
function controls() {
  $('review').disabled = !!active;
  $('pause').disabled = !active || following || busyEdit;
  $('pause').textContent = paused ? '继续' : '暂停';
  $('advance').disabled = $('auto').disabled = busyEdit || Boolean(active && !paused);
  $('auto').hidden = !active;
  if (!$('inspector').hidden && !busyEdit) {
    const dirty = Object.keys(changed()).length > 0;
    $('advance').disabled = !dirty && !paused;
    $('advance').textContent = dirty
      ? selected >= 6
        ? '应用修订'
        : '应用并重算'
      : paused
        ? selected === 7
          ? '确认输出'
          : '下一步'
        : '应用修改';
  }

  const busy = !!active || ocrBusy || busyEdit;
  for (const id of [
    'solve',
    'clear',
    'pick',
    'mode',
    'defaults',
    'ocr',
    'again',
    'remove',
    'simd',
    'kernel',
    'concept',
    'resume',
    'explain',
  ])
    $(id).disabled = busy;
  $('stop').disabled = !active;
  q.readOnly = sh.readOnly = busy;
}
function remove() {
  if (preview) URL.revokeObjectURL(preview);
  preview = '';
  photo = null;
  $('preview').hidden = true;
  $('pic').value = '';
}
function reset() {
  snapshots = {};
  parsedOptions = [];
  clearComparison();
  $('verdict').textContent = '';
  selected = current = pending = 0;
  paused = false;
  edits = {};
  $('inspector').hidden = true;
  $('answer').scrollTop = 0;
  $('steps').scrollTop = 0;
  showError('');
  previous = null;
  txt = '';
  tracker();
  pane('steps');
  $('timing').textContent = '单任务 · 等待开始';
  $('status').textContent = '等待输入';
  $('proof').textContent = '提交题目后，这里会显示结论与依据。可以在生成中随时停止，已生成的内容会保留。';
  $('extra').textContent = '';
  $('expand').hidden = $('verdict').hidden = $('copy').hidden = $('more').hidden = true;
  $('facts').textContent = '处理后可查看题目解析结果。';
  $('sources').textContent = '暂无知识依据。';
}
for (const [name, example] of Object.entries(examples))
  $(name).onclick = () => {
    reset();
    remove();
    [q.value, sh.value] = example;
    $('materials').open = !!sh.value;
    counts();
    q.focus();
    q.setSelectionRange(0, 0);
    q.scrollTop = 0;
  };
$('clear').onclick = () => {
  reset();
  remove();
  q.value = sh.value = '';
  $('materials').open = false;
  counts();
  q.focus();
  q.setSelectionRange(0, 0);
  q.scrollTop = 0;
};
function addFact(title, text) {
  if (!text) return;
  $('facts').append(el('strong', title), document.createTextNode(text));
}
let refIds = new Set();
function routeEvent(e, explain) {
  if (e.event === 'provider') return true;
  if (e.event === 'replace') {
    if (explain) {
      $('extra').textContent = e.text;
    } else {
      txt = continuation + e.text;
      $('proof').textContent = txt;
      $('copy').hidden = !txt;
    }
    return true;
  }
  return false;
}
function expandOptions(open) {
  $('allOptions').hidden = !open;
  $('toggleOptions').setAttribute('aria-expanded', String(open));
  $('toggleOptions').textContent = open ? '收起选项' : '全部选项';
}
$('toggleOptions').onclick = () => expandOptions($('allOptions').hidden);

function clearComparison() {
  $('comparison').hidden = true;
  expandOptions(false);
  $('chosen').replaceChildren();
  $('allOptions').replaceChildren();
  $('inference').textContent = '';
}

function choiceRow(option, selected) {
  const row = el('div', '');
  row.className = 'choice-row' + (selected ? ' is-picked' : '');
  const arrow = el('span', '→');
  arrow.setAttribute('aria-hidden', 'true');
  row.append(el('b', option.letter), arrow, el('span', option.text));
  return row;
}

function showComparison(result) {
  clearComparison();
  if (result.status !== 'done' || !result.pick) return;
  const options = result.displayOptions || parsedOptions;
  const byLetter = new Map(options.map((o) => [o.letter, o]));
  const chosen = [...result.pick].map((letter) => byLetter.get(letter));
  if (byLetter.size !== options.length || chosen.includes(undefined) || new Set(chosen).size !== chosen.length) {
    return;
  }
  for (const opt of chosen) $('chosen').append(choiceRow(opt, true));
  for (const opt of options) $('allOptions').append(choiceRow(opt, chosen.includes(opt)));

  // Use only existing answer fields. Never guess the conclusion from the last
  // sentence, which may be rejecting a distractor. Manual edits supersede step 6.
  const manual = result.route === '人工修订';
  const stepSix = manual ? '' : snapshots[6]?.fields.proof?.trim();
  const parts = result.value ? [result.value] : [];
  if (stepSix && stepSix !== result.proof.trim() && stepSix !== result.value) parts.push(stepSix);
  $('inference').textContent = parts.join('\n');
  $('inferenceLabel').textContent = manual && !parts.length ? '修订说明' : '推论结果';
  $('inferenceRow').hidden = !parts.length && !result.proof;
  $('verdict').hidden = true;
  $('comparison').hidden = false;
}

function copyAnswer() {
  if ($('comparison').hidden)
    return ($('verdict').hidden ? '' : $('verdict').textContent + '\n') + $('proof').textContent;
  const lines = [...$('chosen').children].map(
    (row) => row.firstChild.textContent + '. ' + row.lastChild.textContent,
  );
  const inference = $('inference').textContent;
  const proof = $('proof').textContent;
  return [
    '所选项　' + lines.join('\n'),
    (inference || proof) && $('inferenceLabel').textContent + '　' + (inference || proof),
    inference && proof,
  ].filter(Boolean).join('\n');
}

function event(e) {
  if (e.event === 'snapshot') {
    saveStep(e);
    return;
  }
  if (e.event === 'paused') {
    paused = true;
    if (e.step === 6 && txt && (!snapshots[6] || 'draft' in snapshots[6].fields)) {
      saveStep({ step: 6, fields: { draft: txt }, note: '模型已暂停。可直接继续，或编辑文字后接着生成。' });
    }
    $('status').textContent = e.step
      ? '已暂停 · 第 ' + e.step + ' 步 · ' + steps[e.step - 1][0]
      : '已暂停 · 可校对后继续';
    modelPolicy.channel?.postMessage('activity');
    const n = pending || Math.max(0, ...Object.keys(snapshots).map(Number));
    pending = 0;
    inspect(n, true);
    controls();
    return;
  }
  if (e.event === 'resumed') {
    paused = false;
    $('status').textContent = '继续处理';
    hideInspector();
    controls();
    return;
  }

  if (e.event === 'parsed') {
    parsedOptions = e.options;
    $('facts').replaceChildren();
    addFact(e.kind + ' · 题干', e.stem);
    addFact('原选项', e.options.map((o) => o.letter + '. ' + o.text).join('\n'));
    addFact('适用约定', e.assumptions.join('，'));
    addFact('规范术语', e.terms.join(' · '));
    addFact(
      '原文事实',
      e.facts.map((x) => x.ref + ' = ' + x.text + (x.unit ? ' [' + x.unit + ']' : '')).join('　'),
    );
  } else if (e.event === 'semantic') {
    addFact(
      '结构化提取',
      Object.entries(e.fields || {})
        .map(([k, v]) => k + '　' + v)
        .join('\n'),
    );
  } else if (e.event === 'sources') {
    if (!refIds.size && e.items.length) $('sources').replaceChildren();
    for (const r of e.items) {
      if (refIds.has(r.id)) continue;
      refIds.add(r.id);
      const d = el('details', '');
      d.append(el('summary', r.title || '本题知识依据'));
      if (r.id) d.append(el('small', r.id + '\n'));
      d.append(document.createTextNode(r.body));
      $('sources').append(d);
    }
  } else if (e.event === 'stage') {
    current = e.step;
    stage(e.step, steps[e.step - 1][1]);
    $('status').textContent = '处理中 · ' + steps[e.step - 1][0];
  } else if (e.event === 'delta') {
    txt += e.text;
    $('proof').append(document.createTextNode(e.text));
    $('copy').hidden = false;
  } else if (e.event === 'notice') {
    addFact('提示', e.text);
  } else if (e.event === 'cancelled') {
    hideInspector();
    finish('已停止 · 保留当前内容', true);
    if (!txt) $('proof').textContent = '本次任务已取消。';
    else $('more').hidden = false;
  } else if (e.event === 'error') {
    throw new Error(e.error);
  } else if (e.event === 'result') {
    const r = e;
    $('expand').hidden = !(r.status === 'done' && previous.mode !== 'rules');
    let label = { limit: '已截断 · 上下文已满', interrupted: '回答中断', review: '待核对', done: '完成' }[
      r.status
    ];
    finish(r.route === '人工修订' ? label + ' · 人工修订' : label, r.status !== 'done');
    const head = [r.pick ? '选 ' + r.pick : '', r.value].filter(Boolean).join('　');
    $('verdict').hidden = !head;
    $('verdict').textContent = head;
    $('proof').textContent = r.proof;
    showComparison(r);
    $('extra').textContent = '';
    $('answer').scrollTop = 0;
    txt = r.proof;
    $('copy').hidden = false;
    $('more').hidden = !['limit', 'interrupted'].includes(r.status) || !txt;
  }
}
const input = () => ({
  q: q.value,
  shared: sh.value,
  mode: $('mode').value,
  defaults: $('defaults').checked,
});
async function run(resume = false, explain = false, settings = {}) {
  if (active || ocrBusy) return;
  if (!q.value.trim()) {
    showError('先输入一道题，或点击上面的示例。');
    return;
  }
  if (!info && $('mode').value !== 'rules') {
    showError('还没有读到模型设置。请检查服务，或先用仅规则验算。');
    refreshInfo();
    return;
  }
  const prefix = resume ? txt : '';
  continuation = prefix;
  const kept = resume ? Object.values(snapshots).filter((e) => e.step < 6) : [];
  if (resume && snapshots[4]?.fields.notes) settings.notes = snapshots[4].fields.notes;
  const locked = explain ? $('verdict').textContent + '\n' + $('proof').textContent : '';
  if (!explain) {
    reset();
    for (const snap of kept) saveStep(snap);
    refIds = new Set();
  } else {
    $('extra').textContent = '';
    showError('');
  }
  previous = input();
  lastInput = JSON.stringify(previous);
  following = explain;
  if (!explain) payload = { ...previous, review: !resume && $('review').checked, ...settings };
  active = crypto.randomUUID();
  controls();
  if (!explain) {
    txt = prefix;
    $('proof').textContent = txt;
  }
  $('status').textContent = '正在准备';
  const started = performance.now(),
    tick = () => ($('timing').textContent = ((performance.now() - started) / 1000).toFixed(1) + ' 秒');
  timer = setInterval(tick, 150);
  try {
    const response = await post('/solve', {
      ...(explain ? previous : payload),
      id: active,
      provider: previous.mode === 'rules' ? 'local' : info.preferred,
      useSettings: true,
      continue: prefix,
      explain: locked,
    });
    let buffer = '',
      done = false;
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    for (;;) {
      const data = await reader.read();
      if (data.done) break;
      buffer += data.value;
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const e = JSON.parse(line);
        if (routeEvent(e, explain)) continue;
        if (!explain) event(e);
        else if (e.event === 'delta') $('extra').append(document.createTextNode(e.text));
        else if (e.event === 'result') {
          if (e.proof) $('extra').textContent = e.proof;
          $('status').textContent = e.status === 'done' ? '已补充解释' : '解释未完成';
        } else if (e.event === 'cancelled') $('status').textContent = '解释已停止';
        else if (e.event === 'error') throw new Error(e.error);
        else if (e.event === 'stage') $('status').textContent = '正在补充解释';
        if (['result', 'cancelled'].includes(e.event)) done = true;
      }
    }
    if (!done) throw new Error('与本地服务连接中断。');
  } catch (err) {
    pendingRefresh = true;
    showError(err.message);
    finish('未完成', true);
    if (txt && !explain) $('more').hidden = false;
  } finally {
    active = '';
    paused = following = false;
    clearInterval(timer);
    tick();
    controls();
    modelPolicy.channel?.postMessage('activity');
    if (pendingRefresh) refreshInfo();
    if (pending) {
      const n = pending;
      pending = 0;
      inspect(n);
    }
  }
}
$('explain').onclick = () => run(false, true);
$('solve').onclick = () => run();
$('resume').onclick = () => run(true);
$('stop').onclick = async () => {
  const id = active;
  if (!id) return;
  $('stop').disabled = true;
  try {
    const r = await post('/cancel', { id });
    if (id === active && !r.stopped) {
      $('stop').disabled = false;
      showError('任务正在启动或已完成，如仍在运行请重试。');
    } else if (id === active) $('status').textContent = '正在停止…';
  } catch (e) {
    showError(e.message);
    controls();
  }
};
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(copyAnswer());
    $('copy').textContent = '已复制';
    setTimeout(() => ($('copy').textContent = '复制解答'), 1400);
  } catch {
    showError('剪贴板未授权，可手动选中解答复制。');
  }
};
async function scan(file) {
  if (active || ocrBusy || !file) return;
  if (!['image/png', 'image/jpeg'].includes(file.type) || file.size > 10485760) {
    showError('请选择 10 MiB 以内的 PNG 或 JPEG 图片。');
    return;
  }
  if (q.value.trim() && file !== photo && !confirm('识别成功后将替换题干，保留公共材料。继续吗？')) return;
  if (preview) URL.revokeObjectURL(preview);
  photo = file;
  preview = URL.createObjectURL(file);
  $('preview').hidden = false;
  $('original').src = preview;
  $('ocrInfo').textContent = '正在本机识别…';
  ocrBusy = true;
  controls();
  showError('');
  try {
    const out = await post('/ocr', file, { 'X-OCR': $('ocr').value });
    reset();
    q.value = out.text;
    counts();
    $('ocrInfo').textContent = out.engine + ' · ' + out.warnings.join(' ');
    q.focus();
    q.setSelectionRange(0, 0);
    q.scrollTop = 0;
  } catch (err) {
    $('ocrInfo').textContent = '未完成识别，原题干已保留。';
    showError(err.message);
  } finally {
    ocrBusy = false;
    controls();
    $('pic').value = '';
  }
}
$('pick').onclick = () => $('pic').click();
$('pic').onchange = (e) => scan(e.target.files[0]);
$('again').onclick = () => scan(photo);
$('remove').onclick = remove;
document.addEventListener('paste', (e) => {
  if (e.clipboardData.files.length) {
    e.preventDefault();
    scan(e.clipboardData.files[0]);
  }
});
document.addEventListener('dragover', (e) => {
  if (e.dataTransfer.types.includes('Files')) {
    e.preventDefault();
    $('upload').classList.add('hot');
  }
});
document.addEventListener('dragleave', () => $('upload').classList.remove('hot'));
document.addEventListener('drop', (e) => {
  if (e.dataTransfer.files.length) {
    e.preventDefault();
    $('upload').classList.remove('hot');
    scan(e.dataTransfer.files[0]);
  }
});
document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    run();
  }
});
$('quit').onclick = async () => {
  if (!confirm('仅退出本页的解题服务？原版知识库不受影响。')) return;
  try {
    await post('/exit', {});
    stopped = true;
    $('system').textContent = '已退出';
    document.querySelector('main').replaceChildren(el('h1', '服务已退出，可以关闭本页。'));
  } catch (e) {
    showError(e.message);
  }
};
let info = null,
  stopped = false,
  pendingRefresh = false,
  refreshId = 0;

function displayPolicy() {
  $('system').textContent = info ? '服务已连接' : '未连接';
  $('privacy').textContent = 'OCR 在本机完成。请在模型设置中确认数据发送范围和费用。';
}
async function refreshInfo() {
  if (stopped) return;
  if (active) {
    pendingRefresh = true;
    return;
  }
  pendingRefresh = false;
  const id = ++refreshId;
  try {
    const res = await fetch('/info', { cache: 'no-store' });
    if (!res.ok) throw Error();
    const r = await res.json();
    if (id !== refreshId || stopped) return;
    if (active) {
      pendingRefresh = true;
      return;
    }
    info = r.providers;
    displayPolicy();
    $('foot').textContent = '课程资源　' + r.records + ' 条记录 · ' + r.methods + ' 张方法卡';
  } catch {
    if (id === refreshId && !stopped) {
      if (active) {
        pendingRefresh = true;
        return;
      }
      info = null;
      $('system').textContent = '连接失败';
    }
  }
}
$('mode').onchange = () => {
  displayPolicy();
  counts();
};
window.addEventListener('focus', refreshInfo);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden) refreshInfo();
});
if (modelPolicy.channel)
  modelPolicy.channel.onmessage = (e) => {
    if (e.data === 'changed') refreshInfo();
  };
// A normal link works on its own. In the workspace keep the live stream and
// unsaved edits in memory while navigating to the independent settings page.
const homeTitle = document.title;
let settingsFrame = null;
function syncPage() {
  const opening = location.pathname === '/settings';
  if (opening === !!settingsFrame) return;
  document.body.classList.toggle('settings-open', opening);
  for (const node of document.querySelectorAll('body > header,body > main,body > footer'))
    node.inert = opening;
  document.title = opening ? '模型设置 · GPU Flow' : homeTitle;
  if (opening) {
    settingsFrame = document.createElement('iframe');
    settingsFrame.title = '模型设置';
    settingsFrame.className = 'settings-frame';
    settingsFrame.src = '/settings';
    document.body.append(settingsFrame);
  } else {
    settingsFrame.remove();
    settingsFrame = null;
    $('settings').focus({ preventScroll: true });
    refreshInfo();
  }
}
$('settings').onclick = (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.button !== 0 || stopped) return;
  e.preventDefault();
  history.pushState({ settings: true }, '', '/settings');
  syncPage();
};
window.addEventListener('popstate', syncPage);
window.addEventListener('message', (e) => {
  if (
    e.origin === location.origin &&
    settingsFrame &&
    e.source === settingsFrame.contentWindow &&
    e.data === 'gpu-flow:back'
  )
    history.back();
});
tracker();
refreshInfo();

const names = {
  draft: '已生成部分（修改后由模型接续）',
  q: '题干与选项',
  shared: '公共材料与代码',
  stem: '题干与参数（保留原选项）',
  keywords: '补充关键词',
  notes: '参考资料',
  route: '解题方式',
  value: '计算值（保留单位）',
  pick: '选项字母',
  proof: '解答与依据',
};
function saveStep(e) {
  snapshots[e.step] = e;
  const item = document.querySelectorAll('#steps li')[e.step - 1];
  if (!item.querySelector('.inspect')) {
    const b = el('button', '查看 / 改');
    b.className = 'inspect';
    b.setAttribute('aria-controls', 'inspector');
    b.setAttribute('aria-expanded', 'false');
    b.setAttribute('aria-label', '查看或修改第 ' + e.step + ' 步');
    b.onclick = () => inspect(e.step);
    item.append(b);
  }
}
async function control(action) {
  if (!active) return;
  const id = active;
  const reply = await post('/control', { id, action });
  if (!reply.active && id === active && action !== 'pause') throw Error('任务已经结束，请从流程中查看结果。');
}
$('pause').onclick = async () => {
  if (!active || following || busyEdit) return;
  if (paused) {
    if (!$('inspector').hidden) return applyStep(false);
    try {
      await control('next');
    } catch (err) {
      showError(err.message);
    }
    return;
  }
  $('pause').disabled = true;
  $('status').textContent = '等待当前操作暂停…';
  try {
    await control('pause');
  } catch (err) {
    showError(err.message);
    controls();
  }
};
function showSelected(n) {
  document.querySelectorAll('#steps li').forEach((li, i) => {
    const open = i + 1 === n;
    li.classList.toggle('selected', open);
    const btn = li.querySelector('.inspect');
    if (!btn) return;
    btn.textContent = open ? '收起' : '查看 / 改';
    btn.setAttribute('aria-expanded', String(open));
    btn.setAttribute('aria-label', (open ? '收起第 ' : '查看或修改第 ') + (i + 1) + ' 步');
  });
}
function hideInspector() {
  $('inspector').hidden = true;
  selected = 0;
  edits = {};
  showSelected(0);
}
function changed() {
  if (!selected) return {};
  return Object.fromEntries(
    Object.entries(edits)
      .filter(([k, v]) => v.value !== snapshots[selected].fields[k])
      .map(([k, v]) => [k, v.value]),
  );
}
function mayLeave() {
  return !Object.keys(changed()).length || confirm('放弃本步尚未应用的修改？');
}
$('dismiss').onclick = () => {
  if (!mayLeave()) return;
  if (paused) {
    inspect(Math.max(0, ...Object.keys(snapshots).map(Number)), true);
    return;
  }
  hideInspector();
};
function inspect(n, force = false) {
  if ((busyEdit && !force) || following) return;
  if (!force && !mayLeave()) return;
  if (!force && n === selected && !$('inspector').hidden) {
    hideInspector();
    return;
  }
  if (active && !paused) {
    pending = n;
    $('pause').click();
    return;
  }
  const snap = snapshots[n];
  selected = n;
  edits = {};
  pane('steps');
  const row = document.querySelectorAll('#steps li')[Math.max(n - 1, 0)];
  row.append($('inspector'));
  showSelected(n || 1);
  $('inspector').hidden = false;
  $('fields').replaceChildren();
  $('editError').hidden = true;
  $('dismiss').hidden = !paused || n === Math.max(0, ...Object.keys(snapshots).map(Number));
  $('dismiss').textContent = '回到暂停处';
  $('stepName').textContent = n ? '本步结果' : '准备中';
  $('stepNote').textContent = snap ? snap.note : '还没有已完成的步骤，可以继续或停止。';
  const disabled = !!active && !paused;
  for (const [key, value] of Object.entries(snap?.fields || {})) {
    const lab = el('label', key === 'stem' && !parsedOptions.length ? '题干与参数' : names[key]);
    let box;
    if (key === 'route') {
      box = el('select', '');
      const options = [
        ['auto', '自动选择'],
        ['tools', '仅使用工具和课程规则'],
      ];
      if (previous.mode !== 'rules') options.push(['notes', '让模型根据指定资料作答']);
      for (const [v, text] of options) box.add(new Option(text, v));
    } else {
      box = el('textarea', '');
      box.rows = ['pick', 'keywords', 'value'].includes(key)
        ? 1
        : Math.min(7, Math.max(2, value.split('\n').length + Math.floor(value.length / 42)));
      box.spellcheck = false;
    }
    box.id = 'edit-' + key;
    box.value = value;
    box.disabled = disabled;
    edits[key] = box;
    lab.append(box);
    $('fields').append(lab);
  }
  $('tip').textContent =
    n < 6
      ? paused
        ? '修改后会重新计算后续步骤，保留原文可直接继续。'
        : '修改后可重新计算后续步骤。'
      : n === 6
        ? '修改数值会重新匹配原选项。手工修订会单独标注。'
        : '修改字母或解答会标注为人工修订。';
  controls();
  if (paused) $('advance').textContent = n === 7 ? '确认输出' : '下一步';
  const update = () => {
    const dirty = Object.keys(changed()).length > 0;
    $('advance').disabled = busyEdit || (!dirty && !paused);
    $('advance').textContent = dirty
      ? n >= 6
        ? '应用修订'
        : '应用并重算'
      : paused
        ? n === 7
          ? '确认输出'
          : '下一步'
        : '应用修改';
    $('auto').textContent = dirty ? (n >= 6 ? '应用并完成' : '重算到结束') : '自动完成';
  };
  for (const editor of Object.values(edits)) editor.oninput = update;
  update();
  if (edits.draft) $('tip').textContent = '直接继续会恢复原任务。编辑文字后会从修改处重新续写。';
  const region = $('steps');
  if (region.scrollHeight > region.clientHeight) {
    const r = row.getBoundingClientRect(),
      box = region.getBoundingClientRect();
    // Keep the step in context. Only scroll as far as needed to read the editor.
    const top = region.scrollTop + r.top - box.top;
    const keepPrevious = (row.previousElementSibling?.offsetHeight || 0) + 5;
    const fullView = Math.max(0, top + r.height + 6 - region.clientHeight);
    if (fullView === 0) region.scrollTop = 0;
    else if (r.top < box.top || r.bottom > box.bottom - 6) {
      region.scrollTop = Math.min(fullView, Math.max(0, top - keepPrevious));
    }
  } else {
    row.scrollIntoView({ block: 'nearest' });
  }
}
async function stopAndWait() {
  const id = active;
  if (!id) return;
  await post('/cancel', { id });
  while (id === active) await new Promise((resolve) => setTimeout(resolve, 40));
  // Settings may have changed while this review was paused.
  if (!stopped) await refreshInfo();
}
async function applyStep(all) {
  if (busyEdit) return;
  const n = selected,
    changes = changed(),
    snap = snapshots[n];
  const dirty = Object.keys(changes).length > 0;
  $('editError').hidden = true;
  if (!dirty && !active) return;
  busyEdit = true;
  controls();
  try {
    if (!dirty) {
      await control(all ? 'all' : 'next');
      return;
    }
    if (lastInput !== JSON.stringify(input())) throw Error('左侧输入已变化，请先重新解题。');
    if ('draft' in changes) {
      if (!changes.draft.trim()) throw Error('续写需要保留部分内容。');
      await stopAndWait();
      txt = changes.draft;
      busyEdit = false;
      run(true, false, { review: !all, after: 6, editedPrefix: true });
      return;
    }
    if (n >= 6) {
      const fields = { ...snap.fields, ...changes };
      const rebind = 'value' in changes;
      const original = snap.fields.value || '';
      if (!rebind && 'pick' in changes && !('proof' in changes))
        fields.proof = '已手动修改选项。原推导保留在第 6 步，请自行核对。';
      if (rebind && !('proof' in changes)) fields.proof = '原计算记录保留在第 6 步。';
      if (!rebind && 'pick' in changes) fields.value = '';
      const updated = await post('/review', { ...previous, ...fields, rebind, original });
      await stopAndWait();
      const resultFields = { proof: updated.proof };
      if (updated.value) resultFields.value = updated.value;
      if ('pick' in fields) resultFields.pick = updated.pick;
      const note = '人工修订　' + [updated.pick, updated.value].filter(Boolean).join(' · ');
      for (const step of [7, 8]) if (step >= n) saveStep({ step, fields: resultFields, note });
      stage(8, '人工修订');
      event({ event: 'result', ...updated });
      hideInspector();
      return;
    }
    let nextQ = changes.q ?? previous.q,
      nextShared = changes.shared ?? previous.shared;
    if ('stem' in changes) {
      if (!changes.stem.trim()) throw Error('题干不能为空。');
      nextQ = changes.stem;
      const choices = parsedOptions.map((o) => o.letter + '. ' + o.text);
      if (choices.length) nextQ += '\n' + choices.join('\n');
      nextShared = changes.shared ?? snapshots[1].fields.shared;
    }
    if ('q' in changes && !('shared' in changes)) nextShared = snapshots[1].fields.shared;
    if (n === 1 && 'shared' in changes && !('q' in changes)) nextQ = snap.fields.q;
    if (n === 5 && 'shared' in changes && !('stem' in changes)) nextQ = snapshots[1].fields.q;
    if (!nextQ.trim() || nextQ.length + nextShared.length > 24000) throw Error('请检查题面与公共材料长度。');
    if ((changes.keywords || '').length > 300) throw Error('补充关键词最多 300 字。');
    const settings = { review: !all, after: n };
    if (n >= 2) settings.keywords = changes.keywords ?? payload.keywords ?? '';
    if (n === 4 && payload.route === 'notes' && payload.notes) {
      settings.notes = payload.notes;
      settings.route = 'notes';
    }
    if (n === 4 && 'notes' in changes) {
      if (!changes.notes.trim()) throw Error('请填写知识依据，或保留原文。');
      settings.notes = changes.notes;
      settings.route = 'notes';
    }
    if (n === 5) {
      settings.route = changes.route ?? payload.route ?? 'auto';
      if (settings.route === 'notes') {
        settings.notes = payload.notes ?? snapshots[4]?.fields.notes ?? '';
        if (!settings.notes.trim()) throw Error('请先在第 4 步填写知识依据。');
      }
    }
    await stopAndWait();
    q.value = nextQ;
    sh.value = nextShared;
    $('materials').open = !!sh.value;
    counts();
    busyEdit = false;
    run(false, false, settings);
  } catch (err) {
    $('editError').textContent = err.message;
    $('editError').hidden = false;
  } finally {
    busyEdit = false;
    controls();
  }
}
$('advance').onclick = () => applyStep(false);
$('auto').onclick = () => applyStep(true);
