/* Работа с веб-камерой. Один и тот же класс используется на страницах
   Data Collection и Live Recognition, поэтому кадры вырезаются ОДИНАКОВО. */
class Camera {
  static ROI_FRACTION = 0.7;   // рамка = 70% от меньшей стороны кадра
  static OUT_SIZE = 224;       // размер отправляемого квадрата в пикселях

  constructor(prefix) {        // prefix: 'c' (collection) или 'r' (recognition)
    this.video = DV.$(prefix + '-video');
    this.frame = DV.$(prefix + '-frame');
    this.roi = DV.$(prefix + '-roi');
    this.placeholder = DV.$(prefix + '-ph');
    this.stream = null;
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.canvas.height = Camera.OUT_SIZE;
  }

  get active() { return !!this.stream && this.video.videoWidth > 0; }

  async start() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Браузер не даёт доступ к камере. Откройте сайт в Chrome или Edge по адресу http://127.0.0.1:5000');
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    } catch (e) {
      const map = {
        NotAllowedError: 'Доступ к камере запрещён. Разрешите камеру в настройках браузера (значок замка рядом с адресом) и попробуйте снова.',
        PermissionDeniedError: 'Доступ к камере запрещён. Разрешите камеру в настройках браузера и попробуйте снова.',
        NotFoundError: 'Камера не найдена. Подключите веб-камеру и обновите страницу.',
        NotReadableError: 'Камера занята другим приложением (Zoom, Teams и т.п.). Закройте его и попробуйте снова.',
        OverconstrainedError: 'Камера не поддерживает нужные параметры.'
      };
      throw new Error(map[e.name] || 'Не удалось включить камеру: ' + e.message);
    }
    this.video.srcObject = this.stream;
    await this.video.play();
    if (!this.video.videoWidth) await new Promise(r => this.video.addEventListener('loadedmetadata', r, { once: true }));
    this._layout();
  }

  /* Подгоняем контейнер под пропорции видео и рисуем рамку ровно там, откуда вырезается кадр */
  _layout() {
    const vw = this.video.videoWidth, vh = this.video.videoHeight, side = Math.min(vw, vh) * Camera.ROI_FRACTION;
    this.frame.style.aspectRatio = vw + ' / ' + vh;
    this.roi.style.width = (side / vw * 100) + '%';
    this.roi.style.height = (side / vh * 100) + '%';
    this.roi.hidden = false; this.placeholder.hidden = true;
  }

  stop() {
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = null; this.video.srcObject = null;
    this.roi.hidden = true; this.placeholder.hidden = false;
    this.frame.style.aspectRatio = '';
  }

  /* Вырезает центральный квадрат (то, что внутри рамки) и возвращает JPEG в виде data URL.
     Изображение НЕ отражается зеркально — цифры должны быть читаемыми, как на бумаге. */
  captureROI() {
    const vw = this.video.videoWidth, vh = this.video.videoHeight;
    const side = Math.floor(Math.min(vw, vh) * Camera.ROI_FRACTION);
    this.canvas.getContext('2d').drawImage(this.video, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, Camera.OUT_SIZE, Camera.OUT_SIZE);
    return this.canvas.toDataURL('image/jpeg', 0.92);
  }
}
