/* Страница Data Collection: съёмка фотографий и сохранение их в data/<цифра>/ */
DV.pages.collection = {
  digit: 0, counts: Array(10).fill(0), last: null, autoTimer: null, busy: false, cam: null,

  init() {
    this.cam = new Camera('c');
    const grid = DV.$('c-digits');
    for (let d = 0; d < 10; d++) {
      const b = document.createElement('button');
      b.className = 'digit-btn'; b.dataset.digit = d;
      b.innerHTML = '<b>' + d + '</b><span>0</span>';
      b.addEventListener('click', () => this.select(d));
      grid.appendChild(b);
    }
    DV.$('c-start').addEventListener('click', () => this.startCamera());
    DV.$('c-stop').addEventListener('click', () => this.stopCamera());
    DV.$('c-capture').addEventListener('click', () => this.capture());
    DV.$('c-auto').addEventListener('click', () => this.toggleAuto());
    DV.$('c-delete').addEventListener('click', () => this.deleteLast());
    DV.$('c-interval').addEventListener('change', () => { if (this.autoTimer) { this.toggleAuto(); this.toggleAuto(); } });
    document.addEventListener('keydown', e => {
      if (DV.current !== 'collection' || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
      if (/^[0-9]$/.test(e.key)) this.select(+e.key);
      else if (e.code === 'Space') { e.preventDefault(); this.capture(); }
    });
  },

  async onShow() {
    DV.$('c-interval').value = String(DV.settings.auto_capture_interval_ms || 1000);
    if (![...DV.$('c-interval').options].some(o => o.value === DV.$('c-interval').value)) DV.$('c-interval').value = '1000';
    this.select(this.digit);
    await this.refreshCounts();
  },
  onHide() { this.stopCamera(); },

  async refreshCounts() {
    try {
      const s = await DV.api('/api/dataset/stats');
      this.counts = s.counts; this.render();
      DV.$('c-total').textContent = 'Всего в датасете: ' + s.total + ' · ' + s.status_label;
    } catch (e) { DV.toast(e.message, 'error'); }
  },

  select(d) { this.digit = d; this.render(); },

  render() {
    document.querySelectorAll('#c-digits .digit-btn').forEach(b => {
      const d = +b.dataset.digit;
      b.classList.toggle('active', d === this.digit);
      b.setAttribute('aria-pressed', d === this.digit);
      b.querySelector('span').textContent = this.counts[d];
    });
    DV.$('c-count').textContent = this.counts[this.digit];
    DV.$('c-label').textContent = this.digit;
  },

  async startCamera() {
    try {
      await this.cam.start();
      ['c-capture', 'c-auto', 'c-stop'].forEach(id => DV.$(id).disabled = false);
    } catch (e) { DV.toast(e.message, 'error', 8000); }
  },

  stopCamera() {
    if (this.autoTimer) this.toggleAuto();
    this.cam.stop();
    ['c-capture', 'c-auto', 'c-stop'].forEach(id => DV.$(id).disabled = true);
  },

  flash(text, error) {
    const el = DV.$('c-saved');
    el.textContent = text; el.className = 'saved show' + (error ? ' error' : '');
    clearTimeout(this._flashTimer);
    this._flashTimer = setTimeout(() => el.classList.remove('show'), 1200);
  },

  async capture() {
    if (!this.cam.active) { DV.toast('Сначала включите камеру', 'error'); return; }
    if (this.busy) return;
    this.busy = true;
    const digit = this.digit;
    try {
      const r = await DV.api('/api/dataset/capture', { method: 'POST', body: JSON.stringify({ digit, image: this.cam.captureROI() }) });
      this.counts[digit] = r.count; this.last = { digit, filename: r.filename };
      this.render();
      const img = DV.$('c-last');
      img.src = '/api/dataset/file/' + digit + '/' + r.filename; img.hidden = false;
      DV.$('c-last-empty').hidden = true; DV.$('c-delete').disabled = false;
      this.flash('Сохранено: цифра ' + digit + ' ✓');
      this.refreshCounts();
    } catch (e) {
      this.flash('Ошибка сохранения', true);
      DV.toast(e.message, 'error');
      if (this.autoTimer) this.toggleAuto();   // при ошибке Auto Capture выключаем
    } finally { this.busy = false; }
  },

  toggleAuto() {
    const btn = DV.$('c-auto');
    if (this.autoTimer) {
      clearInterval(this.autoTimer); this.autoTimer = null;
      btn.classList.remove('on'); btn.setAttribute('aria-pressed', 'false'); btn.textContent = 'Auto Capture: выкл';
    } else {
      if (!this.cam.active) return;
      this.autoTimer = setInterval(() => this.capture(), +DV.$('c-interval').value);
      btn.classList.add('on'); btn.setAttribute('aria-pressed', 'true'); btn.textContent = 'Auto Capture: вкл';
    }
  },

  async deleteLast() {
    if (!this.last) return;
    const { digit, filename } = this.last;
    try {
      const r = await DV.api('/api/dataset/images/' + digit + '/' + filename, { method: 'DELETE' });
      this.counts[digit] = r.count; this.last = null; this.render();
      DV.$('c-last').hidden = true; DV.$('c-last-empty').hidden = false; DV.$('c-delete').disabled = true;
      DV.toast('Последнее фото удалено', 'success');
      this.refreshCounts();
    } catch (e) { DV.toast(e.message, 'error'); }
  }
};
