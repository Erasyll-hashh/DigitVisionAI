/* Страница Live Recognition: кадры из рамки отправляются на /api/predict,
   ответы усредняются по нескольким кадрам, чтобы цифра не "прыгала". */
DV.pages.recognition = {
  cam: null, running: false, timer: null, buffer: [], model: null, errorShown: 0,

  init() {
    this.cam = new Camera('r');
    DV.barChart('r-chart', '#3b82f6');
    const ch = DV.charts['r-chart'];
    if (ch) { ch.options.scales.y.max = 100; ch.options.animation = false; ch.options.scales.y.ticks.callback = v => v + '%'; }
    DV.$('r-start').addEventListener('click', () => this.startCamera());
    DV.$('r-stop').addEventListener('click', () => this.stopCamera());
    DV.$('r-threshold').addEventListener('input', () => {
      DV.$('r-threshold-val').textContent = Math.round(DV.$('r-threshold').value * 100) + '%';
    });
  },

  async onShow() {
    DV.$('r-threshold').value = DV.settings.confidence_threshold;
    DV.$('r-threshold-val').textContent = Math.round(DV.settings.confidence_threshold * 100) + '%';
    await this.checkModel();
  },
  onHide() { this.stopCamera(); },

  async checkModel() {
    const pill = DV.$('r-model-pill'), box = DV.$('r-nomodel');
    try {
      this.model = await DV.api('/api/model/status');
    } catch (e) { this.model = null; DV.toast(e.message, 'error'); }
    const m = this.model;
    if (m && m.loaded) { pill.textContent = 'Модель готова' + (m.test_accuracy != null ? ' · Test Accuracy ' + DV.pct(m.test_accuracy) : ''); pill.className = 'pill good'; box.hidden = true; }
    else if (m && m.error) { pill.textContent = 'Ошибка модели'; pill.className = 'pill bad'; box.hidden = false; box.className = 'notice bad'; box.textContent = m.error + ' Попробуйте обучить модель заново на странице Model Training.'; }
    else {
      pill.textContent = 'Модель не обучена'; pill.className = 'pill warn'; box.hidden = false; box.className = 'notice warn';
      box.innerHTML = 'Модель ещё не обучена. Распознавание станет доступно после обучения. <a href="#training">Перейти к Model Training</a>';
    }
    DV.$('r-start').disabled = !(m && m.loaded);
  },

  async startCamera() {
    try { await this.cam.start(); } catch (e) { DV.toast(e.message, 'error', 8000); return; }
    DV.$('r-stop').disabled = false;
    this.running = true; this.buffer = [];
    this.setResult('idle', '–', '—', 'Покажите цифру в рамке');
    this.loop();
  },

  stopCamera() {
    this.running = false; clearTimeout(this.timer);
    this.cam.stop(); DV.$('r-stop').disabled = true;
    this.setResult('idle', '–', '—', 'Камера выключена');
  },

  async loop() {
    if (!this.running) return;
    const t0 = performance.now();
    try {
      const r = await DV.api('/api/predict', { method: 'POST', body: JSON.stringify({ image: this.cam.captureROI() }) });
      if (!this.running) return;
      this.handle(r);
    } catch (e) {
      if (e.code === 'model_missing' || e.code === 'model_error') { this.stopCamera(); this.checkModel(); DV.toast(e.message, 'error', 7000); return; }
      if (Date.now() - this.errorShown > 5000) { this.errorShown = Date.now(); DV.toast(e.message, 'error'); }
      this.setResult('idle', '–', '—', 'Ошибка распознавания: ' + e.message);
    }
    this.timer = setTimeout(() => this.loop(), Math.max(50, DV.settings.recognition_interval_ms - (performance.now() - t0)));
  },

  handle(r) {
    if (r.preview) { const img = DV.$('r-processed'); img.src = r.preview; img.hidden = false; DV.$('r-processed-empty').hidden = true; }
    if (!r.found) {   // в рамке нет цифры — сбрасываем накопленные кадры
      this.buffer = []; this.drawProbs(Array(10).fill(0), -1);
      this.setResult('idle', '–', '—', r.reason === 'too_much' ? 'В рамке слишком много лишнего. Уберите фон и руки.' : 'Цифра не найдена. Поднесите лист с цифрой к рамке.');
      return;
    }
    // Стабилизация: усредняем вероятности последних N кадров
    this.buffer.push(r.probabilities);
    while (this.buffer.length > DV.settings.smoothing_frames) this.buffer.shift();
    const avg = Array(10).fill(0).map((_, i) => this.buffer.reduce((s, p) => s + p[i], 0) / this.buffer.length);
    const best = avg.indexOf(Math.max(...avg)), conf = avg[best], threshold = +DV.$('r-threshold').value;
    this.drawProbs(avg, best);
    if (conf >= threshold) this.setResult('ok', best, DV.pct(conf), 'Уверенное предсказание');
    else this.setResult('unsure', best, DV.pct(conf), 'Модель не уверена (порог ' + Math.round(threshold * 100) + '%). Попробуйте написать крупнее или улучшить освещение.');
  },

  setResult(state, digit, conf, msg) {
    DV.$('r-result').dataset.state = state;
    DV.$('r-digit').textContent = digit; DV.$('r-conf').textContent = conf; DV.$('r-message').textContent = msg;
  },

  drawProbs(probs, best) {
    const ch = DV.charts['r-chart']; if (!ch) return;
    ch.data.datasets[0].data = probs.map(p => +(p * 100).toFixed(1));
    ch.data.datasets[0].backgroundColor = probs.map((_, i) => i === best ? '#22d3ee' : '#4a5380');
    ch.update('none');
  }
};
