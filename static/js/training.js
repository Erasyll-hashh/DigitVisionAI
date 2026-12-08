/* Страница Model Training: запуск обучения, прогресс, графики и итоговые метрики.
   Все цифры приходят с сервера (/api/train/status и /api/train/results) — ничего не рассчитывается "для красоты". */
DV.pages.training = {
  timer: null, lastStatus: null,
  LABELS: { idle: ['Не запущено', ''], preparing: ['Подготовка данных', 'live'], running: ['Обучение идёт', 'live'],
            completed: ['Завершено', 'good'], stopped: ['Остановлено', 'warn'], error: ['Ошибка', 'bad'] },

  init() {
    const line = (id, a, b) => DV.chart(id, {
      type: 'line',
      data: { labels: [], datasets: [
        { label: a, data: [], borderColor: '#8b5cf6', backgroundColor: '#8b5cf6', tension: .25, pointRadius: 2 },
        { label: b, data: [], borderColor: '#22d3ee', backgroundColor: '#22d3ee', tension: .25, pointRadius: 2 }] },
      options: { responsive: true, maintainAspectRatio: false, animation: false,
        plugins: { legend: { position: 'bottom' } }, scales: { x: { title: { display: true, text: 'Эпоха' } } } }
    });
    line('t-chart-acc', 'Training Accuracy', 'Validation Accuracy');
    line('t-chart-loss', 'Training Loss', 'Validation Loss');
    DV.$('t-split').addEventListener('input', () => this.showSplit());
    DV.$('t-start').addEventListener('click', () => this.start());
    DV.$('t-stop').addEventListener('click', () => this.stop());
  },

  showSplit() {
    const v = +DV.$('t-split').value;
    DV.$('t-split-val').textContent = Math.round((1 - v) * 100) + ' / ' + Math.round(v * 100);
  },

  async onShow() {
    if (!this.timer && !['preparing', 'running'].includes(this.lastStatus)) {   // значения по умолчанию — только когда обучение не идёт
      DV.$('t-epochs').value = DV.settings.default_epochs;
      DV.$('t-batch').value = DV.settings.default_batch_size;
      DV.$('t-split').value = DV.settings.default_val_split;
    }
    this.showSplit();
    await this.checkDataset();
    await this.poll();
    this.timer = setInterval(() => this.poll(), 1000);
    try { this.showResults(await DV.api('/api/train/results')); } catch (e) { if (e.code !== 'no_results') DV.toast(e.message, 'error'); }
  },
  onHide() { clearInterval(this.timer); this.timer = null; },

  async checkDataset() {
    try {
      const s = await DV.api('/api/dataset/stats'), box = DV.$('t-ready');
      box.hidden = s.ready;
      box.className = 'notice warn';
      box.innerHTML = s.ready ? '' : DV.esc(s.issues.join('. ')) + '. <a href="#dataset">Загрузить готовые файлы</a> или <a href="#collection">снять на камеру</a>';
      this.datasetReady = s.ready;
    } catch (e) { DV.toast(e.message, 'error'); }
  },

  async start() {
    try {
      await DV.api('/api/train/start', { method: 'POST', body: JSON.stringify({
        epochs: DV.$('t-epochs').value, batch_size: DV.$('t-batch').value, val_split: DV.$('t-split').value }) });
      DV.$('t-results').hidden = true;
      DV.toast('Обучение запущено', 'success');
      await this.poll();
    } catch (e) { DV.toast(e.message, 'error', 7000); }
  },

  async stop() {
    try { await DV.api('/api/train/stop', { method: 'POST' }); DV.toast('Останавливаю обучение…'); }
    catch (e) { DV.toast(e.message, 'error'); }
  },

  async poll() {
    try {
      const s = await DV.api('/api/train/status');
      this.apply(s);
      const was = this.lastStatus, active = ['preparing', 'running'];
      if (was && active.includes(was) && !active.includes(s.status)) {   // обучение только что закончилось
        DV.refreshStatus().catch(() => {});
        if (s.status === 'completed') { this.showResults(await DV.api('/api/train/results')); DV.toast(s.message, 'success', 7000); }
        else if (s.status === 'error') DV.toast(s.message, 'error', 9000);
        else DV.toast(s.message, 'info');
      }
      this.lastStatus = s.status;
    } catch (e) { /* временная ошибка связи при опросе — просто попробуем ещё раз */ }
  },

  apply(s) {
    const [text, cls] = this.LABELS[s.status] || ['—', ''], active = ['preparing', 'running'].includes(s.status);
    const pill = DV.$('t-status'); pill.textContent = text; pill.className = 'pill ' + cls;
    DV.$('t-bar').style.width = (s.progress * 100).toFixed(1) + '%';
    DV.$('t-percent').textContent = Math.round(s.progress * 100) + '%';
    DV.$('t-epoch').textContent = s.epoch + ' / ' + s.epochs;
    DV.$('t-time').textContent = DV.time(s.elapsed);
    DV.$('t-message').textContent = s.message;
    DV.$('t-start').disabled = active; DV.$('t-stop').disabled = !active;
    ['t-epochs', 't-batch', 't-split'].forEach(id => DV.$(id).disabled = active);
    if (active && s.params) {   // показываем параметры текущего запуска
      DV.$('t-epochs').value = s.params.epochs; DV.$('t-batch').value = s.params.batch_size;
      DV.$('t-split').value = s.params.val_split; this.showSplit();
    }
    if (s.history.loss.length) this.drawHistory(s.history);
  },

  drawHistory(h) {
    const set = (id, a, b) => {
      const ch = DV.charts[id]; if (!ch) return;
      ch.data.labels = a.map((_, i) => i + 1);
      ch.data.datasets[0].data = a; ch.data.datasets[1].data = b; ch.update();
    };
    set('t-chart-acc', h.accuracy, h.val_accuracy);
    set('t-chart-loss', h.loss, h.val_loss);
  },

  showResults(r) {
    const t = r.test, el = DV.$('t-results');
    el.hidden = false;
    DV.$('t-m-acc').textContent = DV.pct(t.accuracy);
    DV.$('t-m-prec').textContent = DV.pct(t.precision);
    DV.$('t-m-rec').textContent = DV.pct(t.recall);
    DV.$('t-m-f1').textContent = DV.pct(t.f1);
    const v = DV.$('t-verdict');
    v.textContent = r.meets_target ? 'Цель 80% достигнута' : 'Ниже цели 80%';
    v.className = 'pill ' + (r.meets_target ? 'good' : 'warn');
    const s = r.samples;
    DV.$('t-samples').textContent = 'Фото: всего ' + s.total + ' · обучение ' + s.train + ' · validation ' + s.val + ' · test ' + s.test +
      (s.rejected_no_digit ? ' · пропущено без цифры: ' + s.rejected_no_digit : '') +
      '. Эпох: ' + r.epochs_run + ', время обучения: ' + DV.time(r.duration_sec) + '. Test Loss: ' + t.loss.toFixed(3) + '.';
    DV.$('t-notes').innerHTML = r.notes.map(n => '<li>' + DV.esc(n) + '</li>').join('');
    DV.$('t-arch').textContent = r.architecture.summary + '\nПараметров: ' + r.architecture.params;
    if (!['preparing', 'running'].includes(this.lastStatus) && r.history.loss.length) this.drawHistory(r.history);
    this.drawMatrix(t.confusion_matrix);
    DV.$('t-report').innerHTML = '<table><tr><th>Цифра</th><th>Precision</th><th>Recall</th><th>F1</th><th>Фото</th></tr>' +
      t.per_class.map(c => '<tr><td>' + c.digit + '</td><td>' + DV.pct(c.precision, 0) + '</td><td>' + DV.pct(c.recall, 0) +
        '</td><td>' + DV.pct(c.f1, 0) + '</td><td>' + c.support + '</td></tr>').join('') + '</table>';
  },

  drawMatrix(cm) {
    let html = '<table class="cm"><tr><th></th>' + cm.map((_, j) => '<th>' + j + '</th>').join('') + '</tr>';
    cm.forEach((row, i) => {
      const total = row.reduce((a, b) => a + b, 0) || 1;
      html += '<tr><th>' + i + '</th>' + row.map((v, j) => {
        const a = (v / total).toFixed(2), color = i === j ? '34,211,238' : '248,113,113';
        return '<td class="' + (i === j ? 'diag' : '') + (v === 0 ? ' zero' : '') + '" style="background:rgba(' + color + ',' + (v ? Math.max(0.12, a * 0.75) : 0) + ')">' + v + '</td>';
      }).join('') + '</tr>';
    });
    DV.$('t-cm').innerHTML = html + '</table>';
  }
};
