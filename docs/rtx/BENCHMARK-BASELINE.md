# Referência anterior a RTX

Origem main 589668cb52682b0d4552d85f201e84488d3f7bf5, Linux x64 sem dispositivo NVIDIA, Node 22.24.0, Python 3.12.14, Torch 2.8 CPU. Instalar com npm ci, npm run setup:runtime, seguir README para pesos, npm run setup:models e npm run setup:fp16. Usar os dois locks de native, Pillow e Torch CPU, OMP_NUM_THREADS=2. Executar separadamente na raiz.

| comando | passou | falhou | cancelado | ignorado |
| --- | ---: | ---: | ---: | ---: |
| npm run test:cpu | 515 | 1 | 2 | 0 |
| npm test | 516 | 1 | 2 | 0 |
| npm run test:native:cpu | 300 | 2 | 0 | 42 |

O módulo de referência temporal não foi publicado. AbortSignal.timeout não mantém vivo o loop de Node 22 durante duas simulações sem sockets. Linux usa renameat2, mas o teste injetava a corrida em os.rename. O teste de Zenkai esperava barra de Windows para uma chave local.

Evidência histórica em [playback](../playback-evidence-20261015.md) registra mediana de 4,46 quadros processados/s para entrada a 24,02 no caminho inline de outra placa. Não extrapolar para RTX. Sem números NVIDIA. Para comparar, fixe origem, pesos, dimensões, transporte e versões. Separe criação do engine, primeira inferência e intervalo aquecido. Consulte GPU-VALIDATION.md.

## Medições da branch em Linux

Em Chromium 156.0.8078.79 headless, rodar ANIMESCALER_CHROMIUM=/usr/bin/chromium node diagnostics/rtx-transfer.cjs. Imagem sintética opaca, fixa, 640×360, três aquecimentos e 30 amostras por caminho. Cronômetro inclui preparação da entrada, envio ao worker da mesma origem, decodificação/cópia e devolução de bytes, sem a comparação posterior. Cada pixel foi conferido. Não inclui extensão, WebSocket, inferência ou apresentação.

| Método | P50 ms | P95 ms |
| --- | ---: | ---: |
| PNG data URL | 20,9 | 44,0 |
| ArrayBuffer transferível | 5,4 | 7,2 |
| VideoFrame transferível | 6,2 | 9,5 |

A imagem comprimiu para 75.070 caracteres na data URL contra 921.600 bytes RGBA. Não generalizar para filmes. Teste exploratório sem contrabalanceamento de ordem.

```sh
ffmpeg -loglevel error -f lavfi -i testsrc2=size=96x64:rate=24 -frames:v 12 -c:v ffv1 /tmp/rtx-test.mkv
OMP_NUM_THREADS=2 python -I native/rtx_video.py /tmp/rtx-test.mkv --shape 96x64 --backend onnx
```

Dois ensaios com AnimeJaNai via ORT CPU processaram 12/12 quadros, 0 descartes em modo offline, 0,320 e 0,335 s no laço de leitura, inferência e hash. Saída RGB SHA-256 2cca0f9e9938dddc9f0d62c2f9579b1af6a329c2bbf13d10c77b1e3b554cdfda em ambos. Sem tela nem áudio. Não converter esse valor em FPS apresentado.
