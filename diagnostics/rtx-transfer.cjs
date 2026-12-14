// Synthetic same-origin capability probe. No extension permissions or service token.
const { browserRuntime } = require('./browser-runtime.cjs');
const { chromium, executablePath } = browserRuntime();

async function run() {
  const browser = await chromium.launch({ executablePath, headless: true });
  try {
    const page = await browser.newPage();
    const result = await page.evaluate(async () => {
      const width = 640, height = 360;
      const canvas = document.createElement('canvas');
      canvas.width = width;
      canvas.height = height;
      const context = canvas.getContext('2d', { willReadFrequently: true });
      const image = context.createImageData(width, height);
      for (let i = 0; i < image.data.length; i += 4) {
        image.data.set([(i >> 2) % 251, (i >> 10) % 255, i % 223, 255], i);
      }
      context.putImageData(image, 0, 0);
      const workerUrl = URL.createObjectURL(new Blob([`
        onmessage = async ({data}) => {
          try {
            let buffer;
            if (data instanceof ArrayBuffer) buffer = data;
            else if (typeof data === 'string') {
              const bitmap = await createImageBitmap(await (await fetch(data)).blob());
              const ctx = new OffscreenCanvas(bitmap.width, bitmap.height).getContext('2d');
              ctx.drawImage(bitmap, 0, 0);
              bitmap.close();
              buffer = ctx.getImageData(0, 0, ctx.canvas.width, ctx.canvas.height).data.buffer;
            } else {
              try {
                buffer = new ArrayBuffer(data.displayWidth * data.displayHeight * 4);
                await data.copyTo(new Uint8Array(buffer), {format:'RGBA'});
              } finally { data.close(); }
            }
            postMessage(buffer, [buffer]);
          } catch (error) { postMessage(error.name); }
        };
      `], { type:'text/javascript' }));
      const worker = new Worker(workerUrl);
      const results = {};
      try {
        for (const mode of ['png', 'buffer', 'videoFrame']) {
          if (mode === 'videoFrame' && typeof VideoFrame === 'undefined') continue;
          const times = [];
          let bytes;
          for (let i = 0; i < 33; i++) {
            const start = performance.now();
            const frame = mode === 'png' ? canvas.toDataURL('image/png')
              : mode === 'buffer' ? context.getImageData(0, 0, width, height).data.buffer
                : new VideoFrame(canvas, {timestamp:i*41667});
            bytes = mode === 'png' ? frame.length : mode === 'buffer' ? frame.byteLength : null;
            const pixels = await new Promise((resolve, reject) => {
              const timer = setTimeout(() => reject(new Error('worker timeout')), 5000);
              worker.onerror = event => { clearTimeout(timer); reject(new Error(event.message)); };
              worker.onmessage = ({data}) => { clearTimeout(timer); resolve(data); };
              worker.postMessage(frame, mode === 'png' ? [] : [frame]);
            });
            const ms = performance.now() - start;
            if (mode === 'buffer' && frame.byteLength !== 0) throw new Error('Buffer not detached');
            if (typeof pixels === 'string') throw new Error(mode + ': ' + pixels);
            const actual = new Uint8Array(pixels);
            if (actual.length !== image.data.length || !actual.every((v, j) => v === image.data[j]))
              throw new Error(mode + ': pixel mismatch');
            if (i >= 3) times.push(ms);
          }
          times.sort((a,b) => a-b);
          results[mode] = {samples:times.length, p50Ms:times[14], p95Ms:times[28], inputBytes:bytes};
        }
      } finally {
        worker.terminate();
        URL.revokeObjectURL(workerUrl);
      }
      return {width, height, results};
    });
    console.log(JSON.stringify({browser:browser.version(), ...result}));
  } finally { await browser.close(); }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
