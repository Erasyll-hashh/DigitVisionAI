/* DigitVision AI — общий код: обращение к API, переключение страниц, Dashboard и Settings.
   Весь код сайта живёт в одном объекте DV, чтобы не плодить глобальные переменные. */
const DV = { pages: {}, charts: {}, settings: {}, status: null, current: null };

/* ---------- маленькие помощники ---------- */
DV.$ = id => document.getElementById(id);
DV.esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
DV.pct = (x, d = 1) => (x == null || isNaN(x)) ? '—' : (x * 100).toFixed(d) + '%';
DV.time = sec => { sec = Math.max(0, Math.round(sec)); return Math.floor(sec / 60) + ':' + String(sec % 60).padStart(2, '0'); };
DV.mb = bytes => (bytes / 1048576).toFixed(bytes < 1048576 * 10 ? 2 : 1) + ' МБ';

/* Запрос к серверу. При ошибке бросает Error с понятным текстом (и err.code от сервера). */
DV.api = async (url, options = {}) => {
  let res;
  try {
    const isForm = options.body instanceof FormData;   // для загрузки файлов заголовок задаёт сам браузер
    res = await fetch(url, { headers: isForm ? {} : { 'Content-Type': 'application/json' }, ...options });
  } catch (e) {
    const err = new Error('Нет связи с сервером. Проверьте, что Flask запущен (python app.py).');
    err.code = 'network'; throw err;
  }
  let data = null;
  try { data = await res.json(); } catch (e) { /* ответ без JSON */ }
  if (!res.ok || (data && data.ok === false)) {
    const err = new Error((data && data.error) || 'Ошибка сервера (' + res.status + ')');
    err.code = data && data.code; err.status = res.status; throw err;
  }
  return data || {};
};

DV.toast = (msg, type = 'info', ms = 4000) => {
  const el = document.createElement('div');
  el.className = 'toast ' + type; el.textContent = msg;
  DV.$('toasts').appendChild(el);
  setTimeout(() => el.remove(), ms);
};

/* Графики Chart.js. Если библиотека не загрузилась (нет интернета), сайт продолжает работать. */
DV.chart = (id, config) => {
  if (typeof Chart === 'undefined') {
    if (!DV._chartWarned) { DV._chartWarned = true; DV.toast('Chart.js не загрузился (нужен интернет). Графики недоступны.', 'error', 6000); }
    return null;
  }
  if (DV.charts[id]) DV.charts[id].destroy();
  DV.charts[id] = new Chart(DV.$(id), config);
  return DV.charts[id];
};
DV.barChart = (id, color) => DV.chart(id, {
  type: 'bar',
  data: { labels: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], datasets: [{ data: Array(10).fill(0), backgroundColor: color || '#7c6cf6', borderRadius: 6, maxBarThickness: 38 }] },
  options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } },
    scales: { y: { beginAtZero: true, ticks: { precision: 0 } }, x: { grid: { display: false } } } }
});

/* ---------- страницы ---------- */
DV.show = name => {
  if (!DV.pages[name]) name = 'dashboard';
  if (DV.current && DV.pages[DV.current].onHide) DV.pages[DV.current].onHide();
  DV.current = name;
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('active', p.id === 'page-' + name));
  document.querySelectorAll('.nav a').forEach(a => a.classList.toggle('active', a.dataset.page === name));
  window.scrollTo(0, 0);
  if (DV.pages[name].onShow) DV.pages[name].onShow();
};

DV.refreshStatus = async () => {
  const s = await DV.api('/api/status');
  DV.status = s;
  const m = s.model, dot = DV.$('side-dot'), label = DV.$('side-model');
  if (m.loaded) { dot.className = 'dot good'; label.textContent = 'Модель готова' + (m.test_accuracy != null ? ' · ' + DV.pct(m.test_accuracy) : ''); }
  else if (m.error) { dot.className = 'dot bad'; label.textContent = 'Ошибка загрузки модели'; }
  else if (s.training.status === 'running' || s.training.status === 'preparing') { dot.className = 'dot warn'; label.textContent = 'Идёт обучение…'; }
  else { dot.className = 'dot'; label.textContent = 'Модель не обучена'; }
  return s;
};

DV.start = async () => {
  try { DV.settings = (await DV.api('/api/settings')).settings; } catch (e) { DV.toast(e.message, 'error'); }
  Object.values(DV.pages).forEach(p => p.init && p.init());
  window.addEventListener('hashchange', () => DV.show(location.hash.slice(1)));
  DV.show(location.hash.slice(1) || 'dashboard');
  setInterval(() => { if (!document.hidden) DV.refreshStatus().catch(() => {}); }, 10000);
};

/* ---------- Dashboard ---------- */
DV.pages.dashboard = {
  init() { this.chart = DV.barChart('d-chart', '#7c6cf6'); },
  async onShow() {
    try { this.render(await DV.refreshStatus()); } catch (e) { DV.toast(e.message, 'error'); }
  },
  render(s) {
    const d = s.dataset, m = s.model;
    DV.$('d-total').textContent = d.total;
    DV.$('d-total-hint').textContent = DV.mb(d.size_bytes);
    DV.$('d-dataset').textContent = d.status_label;
    DV.$('d-dataset-hint').textContent = d.issues[0] || d.balance;
    DV.$('d-model').textContent = m.loaded ? 'Обучена' : (m.error ? 'Ошибка загрузки' : 'Не обучена');
    DV.$('d-model-hint').textContent = m.error || (m.trained_at ? new Date(m.trained_at).toLocaleString('ru-RU') : (m.tf_available ? 'Нужно запустить обучение' : 'TensorFlow не установлен'));
    DV.$('d-acc').textContent = DV.pct(m.test_accuracy);
    DV.$('d-acc-hint').textContent = m.test_accuracy == null ? 'появится после обучения' : (m.test_accuracy >= 0.8 ? 'цель 80% достигнута' : 'ниже цели 80%');
    const ch = DV.charts['d-chart'];
    if (ch) { ch.data.datasets[0].data = d.counts; ch.update(); }
    const list = DV.$('d-activity');
    list.innerHTML = s.activity.length
      ? s.activity.map(a => '<li><time>' + DV.esc(new Date(a.time).toLocaleString('ru-RU', { day: '2-digit', month: '2-digit', hour: '2-digit', minute: '2-digit' })) + '</time><span>' + DV.esc(a.text) + '</span></li>').join('')
      : '<li class="muted">Действий пока нет. Начните со сбора данных.</li>';
  }
};

/* ---------- Settings ---------- */
DV.pages.settings = {
  fields: { 's-threshold': 'confidence_threshold', 's-smooth': 'smoothing_frames', 's-interval': 'recognition_interval_ms',
            's-auto': 'auto_capture_interval_ms', 's-epochs': 'default_epochs', 's-batch': 'default_batch_size', 's-split': 'default_val_split' },
  init() {
    DV.$('s-save').addEventListener('click', () => this.save());
    DV.$('s-delete').addEventListener('click', () => this.deleteModel());
  },
  async onShow() {
    for (const [id, key] of Object.entries(this.fields)) DV.$(id).value = DV.settings[key];
    try {
      const s = await DV.refreshStatus(), m = s.model;
      const rows = [['Модель', m.loaded ? 'загружена' : (m.exists ? 'файл есть, но не загружен' : 'не обучена')],
        ['Ошибка', m.error || '—'], ['TensorFlow', m.tf_available ? 'установлен' : 'НЕ установлен (pip install -r requirements.txt)'],
        ['Файл модели', 'models/digit_cnn.keras'], ['Датасет', 'data/0 … data/9'], ['Результаты', 'results/training_results.json']];
      DV.$('s-info').innerHTML = rows.map(r => '<dt>' + DV.esc(r[0]) + '</dt><dd>' + DV.esc(r[1]) + '</dd>').join('');
      DV.$('s-delete').disabled = !m.exists;
    } catch (e) { DV.toast(e.message, 'error'); }
  },
  async save() {
    const body = {};
    for (const [id, key] of Object.entries(this.fields)) body[key] = DV.$(id).value;
    try {
      DV.settings = (await DV.api('/api/settings', { method: 'POST', body: JSON.stringify(body) })).settings;
      this.onShow(); DV.toast('Настройки сохранены', 'success');
    } catch (e) { DV.toast(e.message, 'error'); }
  },
  async deleteModel() {
    if (!confirm('Удалить обученную модель и результаты обучения? Фотографии останутся.')) return;
    try { await DV.api('/api/model', { method: 'DELETE' }); DV.toast('Модель удалена', 'success'); this.onShow(); }
    catch (e) { DV.toast(e.message, 'error'); }
  }
};
