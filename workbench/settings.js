'use strict';
const $ = (id) => document.getElementById(id);
const choice = $('priorityForm').elements.provider;
const cliNames = ['antigravity', 'codex'];
const { labels } = modelPolicy;
let cfg,
  localInfo,
  shown,
  busy = false,
  editedCloud = false;
const drafts = {},
  lists = {};

function message(id, text = '', error = false) {
  const node = $(id);
  node.hidden = !text;
  node.textContent = text;
  node.classList.toggle('bad', error);
}
async function api(path, data) {
  const init =
    data === undefined
      ? { cache: 'no-store' }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Flow': 'local' },
          body: JSON.stringify(data),
        };
  const response = await fetch(path, init);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || '请求未成功，请检查本机服务。');
  return result;
}
function candidates(id, models) {
  $(id).replaceChildren(...models.map((x) => new Option(x, x)));
}
function paint() {
  $('routeList').replaceChildren();
  modelPolicy.order(cfg.preferred).forEach((name, i) => {
    const line = document.createElement('div');
    const ready = name === 'local' ? localInfo.localInstalled : cfg.ready[name];
    line.className = 'tier' + (ready ? '' : ' skipped');
    const num = document.createElement('b'),
      model = document.createElement('strong'),
      state = document.createElement('span');
    num.textContent = i + 1;
    model.textContent = labels[name];
    state.textContent =
      name === 'local'
        ? ready
          ? '已安装'
          : '缺少权重'
        : name === 'deepseek'
          ? ready
            ? '已配置'
            : '未配置 · 跳过'
          : ready
            ? '已检测'
            : '未检测 · 跳过';
    line.append(num, model, state);
    $('routeList').append(line);
  });
  const active = modelPolicy.route(cfg).filter((x) => x !== 'local' || localInfo.localInstalled);
  $('available').textContent = active.length
    ? '当前可用　' + active.map((x) => labels[x]).join(' → ')
    : '请先安装或配置模型。';
  $('cloudStatus').textContent = cfg.ready.deepseek
    ? cfg.saved
      ? '已配置'
      : '本次已配置'
    : cfg.saved
      ? '已停用'
      : '未配置';
  $('cloudStatus').classList.toggle('off', !cfg.ready.deepseek);
  $('key').placeholder = cfg.ready.deepseek || cfg.saved ? '已配置，留空复用' : '输入个人密钥';
  $('disable').hidden = !cfg.ready.deepseek;
  $('forget').hidden = !cfg.saved && !cfg.ready.deepseek;
  $('localState').textContent = localInfo.loaded
    ? '已加载'
    : localInfo.localInstalled
      ? '待加载'
      : '缺少权重';
  $('localState').classList.toggle('off', !localInfo.loaded);
  $('runtime').textContent =
    localInfo.context.toLocaleString('zh-CN') + ' tokens · ' + localInfo.backend.toUpperCase() + ' · Q4_K_M';
  $('unload').disabled = busy || !localInfo.loaded;
  $('activity').replaceChildren();
  if (localInfo.activity) {
    const last = localInfo.activity;
    $('activity').hidden = false;
    const title = document.createElement('strong');
    title.textContent =
      {
        running: '本次请求 · 处理中',
        paused: '本次请求 · 已暂停',
        cancelled: '最近请求 · 已停止',
        error: '最近请求 · 未完成',
      }[last.status] || '最近请求';
    $('activity').append(title);
    for (const line of last.lines) {
      const item = document.createElement('div');
      item.textContent = line;
      $('activity').append(item);
    }
  } else $('activity').hidden = true;
}
function showChoice() {
  const name = choice.value,
    cli = cliNames.includes(name);
  $('cliFields').hidden = !cli;
  if (cli) {
    $('modelLabel').textContent = labels[name] + ' 模型名称';
    $('cliModel').value = drafts[name].model;
    $('maxEffort').hidden = $('maxEffort').disabled = name !== 'antigravity';
    $('effort').value = drafts[name].effort;
    candidates('cliModels', lists[name] || []);
    $('testCli').disabled = !cfg.ready[name];
    $('listCli').disabled = name === 'antigravity' && !cfg.ready[name];
  }
  shown = name;
  const list = modelPolicy
    .order(name)
    .map((key) => labels[key])
    .join(' → ');
  $('previewRoute').textContent =
    name === 'local'
      ? '仅使用本机模型，保留已保存的外部配置。'
      : list +
        (name === 'deepseek' && !cfg.ready.deepseek ? '。请在下方配置 DeepSeek，否则会使用本地模型。' : '');
  $('routeNotice').textContent =
    name === 'local' ? '题目和资料留在本机。' : '外部服务会收到题目和公共材料，可能产生费用。';
}
function readCli() {
  if (cliNames.includes(shown))
    drafts[shown] = { model: $('cliModel').value.trim(), effort: $('effort').value };
}
function changed() {
  readCli();
  return (
    editedCloud ||
    choice.value !== cfg.preferred ||
    (cliNames.includes(shown) &&
      (drafts[shown].model !== cfg.models[shown] || drafts[shown].effort !== cfg.efforts[shown]))
  );
}
async function refresh(first = false) {
  const info = await api('/info');
  const keep = !first && cfg && changed();
  localInfo = info;
  cfg = info.providers;
  if (!keep) {
    for (const n of cliNames) drafts[n] = { model: cfg.models[n], effort: cfg.efforts[n] };
    choice.value = cfg.preferred;
    $('dsModel').value = cfg.models.deepseek;
    $('remember').checked = cfg.saved;
    showChoice();
  }
  paint();
  $('layout').hidden = false;
  $('loading').hidden = true;
}
function notify(data) {
  cfg = data;
  paint();
  modelPolicy.channel?.postMessage('changed');
}
async function perform(target, fn) {
  if (busy) return;
  busy = true;
  for (const field of document.querySelectorAll('fieldset')) field.disabled = true;
  $('unload').disabled = true;
  message(target, '正在处理…');
  try {
    message(target, await fn());
  } catch (e) {
    message(target, e instanceof TypeError ? '无法连接工作台，请检查本机服务。' : e.message, true);
  } finally {
    busy = false;
    for (const field of document.querySelectorAll('fieldset')) field.disabled = false;
    $('unload').disabled = !localInfo.loaded;
  }
}
for (const item of choice)
  item.onchange = () => {
    readCli();
    showChoice();
    message('routeMsg');
  };
$('priorityForm').onsubmit = (e) => {
  e.preventDefault();
  perform('routeMsg', async () => {
    readCli();
    const first = choice.value;
    notify(await api('/api/settings', { provider: first, ...drafts[first] }));
    showChoice();
    return '已保存。从下一次请求开始使用新设置。';
  });
};
$('listCli').onclick = () =>
  perform('routeMsg', async () => {
    const { models } = await api('/api/' + shown + '/models', {});
    lists[shown] = models;
    candidates('cliModels', models);
    return models.length
      ? '已获取 ' + models.length + ' 个模型，可在模型名称栏选择或输入。'
      : '没有可列出的模型，可手动输入。';
  });
$('testCli').onclick = () =>
  perform('routeMsg', async () => {
    readCli();
    await api('/api/' + shown + '/test', drafts[shown]);
    return labels[shown] + ' 连接正常。';
  });
function cloudInput() {
  if (!$('consent').checked) throw Error('请先确认 DeepSeek 的数据使用和费用。');
  return {
    model: $('dsModel').value.trim(),
    key: $('key').value.trim(),
    saveKey: $('remember').checked,
    consent: true,
  };
}
function resetCloud() {
  editedCloud = false;
  $('key').value = '';
  $('consent').checked = false;
  $('remember').checked = cfg.saved;
  $('dsModel').value = cfg.models.deepseek;
  readCli();
  showChoice();
}
$('cloudForm').oninput = () => {
  editedCloud = true;
};
$('cloudForm').onsubmit = (e) => {
  e.preventDefault();
  perform('cloudMsg', async () => {
    const options = cloudInput();
    notify(await api('/api/deepseek', options));
    resetCloud();
    return options.saveKey ? 'DeepSeek 已启用，密钥已保存到本机。' : 'DeepSeek 已启用。';
  });
};
$('listDs').onclick = () =>
  perform('cloudMsg', async () => {
    const { models } = await api('/api/models', cloudInput());
    candidates('dsModels', models);
    return '已获取 ' + models.length + ' 个可选模型。';
  });
$('disable').onclick = () =>
  perform('cloudMsg', async () => {
    notify(await api('/api/deepseek', { enabled: false }));
    resetCloud();
    return '已停用 DeepSeek。';
  });
$('forget').onclick = () => {
  if (!confirm('清除本次使用及本机已保存的 DeepSeek 密钥？')) return;
  perform('cloudMsg', async () => {
    notify(await api('/api/forget', { provider: 'deepseek', confirmed: true }));
    resetCloud();
    return '密钥已清除。';
  });
};
$('unload').onclick = () =>
  perform('localMsg', async () => {
    await api('/api/unload', {});
    localInfo.loaded = false;
    paint();
    return '本机模型内存已释放。';
  });
$('back').onclick = (e) => {
  if (busy || (cfg && changed() && !confirm('还有未保存的更改，放弃并返回工作台？'))) {
    e.preventDefault();
    return;
  }
  if (window.parent !== window) {
    e.preventDefault();
    window.parent.postMessage('gpu-flow:back', location.origin);
  }
};
window.addEventListener('pagehide', () => {
  $('key').value = '';
});
function reload() {
  if (!busy && cfg) refresh().catch(() => message('loading', '无法更新，请检查本机服务。', true));
}
window.addEventListener('focus', reload);
if (modelPolicy.channel) modelPolicy.channel.onmessage = reload;
refresh(true).catch(() => message('loading', '无法读取配置，请确认工作台服务正在运行。', true));
