# Referência anterior a RTX

Origem main 589668cb52682b0d4552d85f201e84488d3f7bf5, Linux x64 sem dispositivo NVIDIA, Node 22.24.0, Python 3.12.14, Torch 2.8 CPU. Instalar com npm ci, npm run setup:runtime, seguir README para pesos, npm run setup:models e npm run setup:fp16. Usar os dois locks de native, Pillow e Torch CPU, OMP_NUM_THREADS=2. Executar separadamente na raiz.

| comando | passou | falhou | cancelado | ignorado |
| --- | ---: | ---: | ---: | ---: |
| npm run test:cpu | 515 | 1 | 2 | 0 |
| npm test | 516 | 1 | 2 | 0 |
| npm run test:native:cpu | 300 | 2 | 0 | 42 |

O módulo de referência temporal não foi publicado. AbortSignal.timeout não mantém vivo o loop de Node 22 durante duas simulações sem sockets. Linux usa renameat2, mas o teste injetava a corrida em os.rename. O teste de Zenkai esperava barra de Windows para uma chave local.

Evidência histórica em [playback](../playback-evidence-20261015.md) registra mediana de 4,46 quadros processados/s para entrada a 24,02 no caminho inline de outra placa. Não extrapolar para RTX. Sem números NVIDIA. Para comparar, fixe origem, pesos, dimensões, transporte e versões. Separe criação do engine, primeira inferência e intervalo aquecido. Consulte GPU-VALIDATION.md.
