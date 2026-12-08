/* Страница Dataset: статистика, график и просмотр/удаление фотографий */
DV.pages.dataset = {
  digit: 0, offset: 0, PAGE: 60,

  init() {
    DV.barChart('ds-chart', '#3b82f6');
    const tabs = DV.$('ds-tabs');
    for (let d = 0; d < 10; d++) {
      const b = document.createElement('button');
      b.className = 'tab'; b.dataset.digit = d; b.textContent = d;
      b.addEventListener('click', () => { this.digit = d; this.loadImages(true); });
      tabs.appendChild(b);
    }
    DV.$('ds-more').addEventListener('click', () => this.loadImages(false));
    this.initImport();
  },

  /* ----- загрузка готовых файлов ----- */
  initImport() {
    const mode = DV.$('im-mode');
    mode.innerHTML = '<option value="auto">Автоматически: по папке (…/7/…) или по имени файла (7_001.png)</option>' +
      [...Array(10).keys()].map(d => '<option value="' + d + '">Все выбранные файлы — цифра ' + d + '</option>').join('');
    [['im-files', 'im-files-input'], ['im-folder', 'im-folder-input'], ['im-zip', 'im-zip-input']].forEach(([btn, input]) => {
      DV.$(btn).addEventListener('click', () => DV.$(input).click());
      DV.$(input).addEventListener('change', e => { const f = [...e.target.files]; e.target.value = ''; this.upload(f); });
    });
  },

  async upload(files) {
    if (!files.length) return;
    const mode = DV.$('im-mode').value, btns = ['im-files', 'im-folder', 'im-zip'];
    const total = { imported: 0, seen: 0, per: Array(10).fill(0), skipped: [], skippedTotal: 0 };
    // отправляем пачками (до 60 файлов или ~25 МБ), чтобы не упереться в лимиты и показывать прогресс
    const batches = []; let cur = [], size = 0;
    for (const f of files) {
      if (cur.length && (cur.length >= 60 || size + f.size > 25 * 1048576)) { batches.push(cur); cur = []; size = 0; }
      cur.push(f); size += f.size;
    }
    if (cur.length) batches.push(cur);

    btns.forEach(id => DV.$(id).disabled = true);
    DV.$('im-progress').hidden = false; DV.$('im-bar').style.width = '0%'; DV.$('im-result').hidden = true;
    let done = 0;
    try {
      for (const batch of batches) {
        const form = new FormData();
        batch.forEach(f => { form.append('files', f, f.name); form.append('paths', f.webkitRelativePath || f.name); });
        form.append('digit', mode);
        const r = await DV.api('/api/dataset/import', { method: 'POST', body: form });
        total.imported += r.imported; total.seen += r.files_seen; total.skippedTotal += r.skipped_total;
        r.per_class.forEach((n, i) => total.per[i] += n);
        total.skipped.push(...r.skipped);
        done += batch.length;
        DV.$('im-bar').style.width = Math.round(done / files.length * 100) + '%';
      }
    } catch (e) {
      DV.toast(e.message, 'error', 8000);
    } finally {
      btns.forEach(id => DV.$(id).disabled = false);
      DV.$('im-progress').hidden = true;
    }
    this.showImportResult(total, files.length);
    await this.loadStats(); await this.loadImages(true);
  },

  showImportResult(t, nFiles) {
    const box = DV.$('im-result');
    let html = '<b>Загружено изображений: ' + t.imported + '</b> (выбрано файлов: ' + nFiles + ').<br>По цифрам: ' +
      t.per.map((n, i) => i + ': ' + n).join(' · ');
    if (t.skippedTotal) {
      html += '<br><br>Пропущено: ' + t.skippedTotal + '. Примеры:<ul class="notes">' +
        t.skipped.slice(0, 5).map(s => '<li>' + DV.esc(s.name) + ' — ' + DV.esc(s.reason) + '</li>').join('') + '</ul>';
      if (t.skipped.some(s => s.reason.includes('определить цифру')))
        html += 'Если цифру нельзя определить по названиям, выберите режим «Все выбранные файлы — цифра N» и загрузите файлы каждой цифры отдельно.';
    }
    if (t.imported) html += '<br>Проверьте, что количество по цифрам совпадает с ожидаемым, — затем переходите к <a href="#training">Model Training</a>.';
    box.className = 'notice' + (t.imported ? '' : ' warn'); box.innerHTML = html; box.hidden = false;
  },

  async onShow() { await this.loadStats(); await this.loadImages(true); },

  async loadStats() {
    try {
      const s = await DV.api('/api/dataset/stats');
      DV.$('ds-total').textContent = s.total;
      DV.$('ds-size').textContent = DV.mb(s.size_bytes);
      DV.$('ds-balance').textContent = s.balance;
      DV.$('ds-balance-hint').textContent = s.total ? 'мин/макс = ' + s.balance_ratio : '';
      const ch = DV.charts['ds-chart'];
      if (ch) { ch.data.datasets[0].data = s.counts; ch.update(); }
      let html = '<ul class="check-list">';
      html += s.ready ? '<li><span class="pill good">Готов</span><span>Каждый класс содержит не меньше ' + s.min_per_class + ' фото — можно обучать.</span></li>'
                      : s.issues.map(t => '<li><span class="pill bad">Нужно</span><span>' + DV.esc(t) + '</span></li>').join('');
      if (s.ready && s.below_recommended.length)
        html += '<li><span class="pill warn">Совет</span><span>Для хорошей точности соберите хотя бы ' + s.recommended_per_class + ' фото на класс. Сейчас меньше у цифр: ' + s.below_recommended.join(', ') + '.</span></li>';
      if (s.total && s.balance_ratio < 0.7) html += '<li><span class="pill warn">Баланс</span><span>Классы заметно различаются по размеру — добавьте фото в самые маленькие.</span></li>';
      DV.$('ds-ready').innerHTML = html + '</ul>';
      document.querySelectorAll('#ds-tabs .tab').forEach(t => t.title = s.counts[+t.dataset.digit] + ' фото');
    } catch (e) { DV.toast(e.message, 'error'); }
  },

  async loadImages(reset) {
    if (reset) { this.offset = 0; DV.$('ds-grid').innerHTML = ''; }
    document.querySelectorAll('#ds-tabs .tab').forEach(t => t.classList.toggle('active', +t.dataset.digit === this.digit));
    try {
      const r = await DV.api('/api/dataset/images/' + this.digit + '?limit=' + this.PAGE + '&offset=' + this.offset);
      const grid = DV.$('ds-grid');
      r.items.forEach(it => {
        const el = document.createElement('div');
        el.className = 'thumb';
        el.innerHTML = '<a href="' + it.url + '" target="_blank" rel="noopener"><img loading="lazy" src="' + it.thumb + '" alt="Цифра ' + this.digit + '"></a>' +
                       '<button title="Удалить" aria-label="Удалить фото">✕</button>';
        el.querySelector('button').addEventListener('click', () => this.remove(it.filename, el));
        grid.appendChild(el);
      });
      this.offset += r.items.length;
      DV.$('ds-more').hidden = this.offset >= r.total;
      DV.$('ds-empty').hidden = r.total > 0;
    } catch (e) { DV.toast(e.message, 'error'); }
  },

  async remove(filename, el) {
    if (!confirm('Удалить это фото из датасета?')) return;
    try {
      await DV.api('/api/dataset/images/' + this.digit + '/' + filename, { method: 'DELETE' });
      el.remove(); this.offset = Math.max(0, this.offset - 1);
      DV.toast('Фото удалено', 'success');
      this.loadStats();
      if (!DV.$('ds-grid').children.length) this.loadImages(true);
    } catch (e) { DV.toast(e.message, 'error'); }
  }
};
