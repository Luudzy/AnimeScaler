# Qualificação no Windows 11

Executar na raiz em cmd.exe. Usar driver NVIDIA compatível, Python 3.10 x64 via py, Node 22, Git e espaço para caches. Não há versão de driver homologada aqui. Antes de instalar, conferir [licenças](MODEL-RESEARCH.md). O instalador usa native/.venv-nvidia e npm ci, baixa Adore e AnimeJaNai e verifica hashes. Se já usa uma venv NVIDIA personalizada, preserve-a antes de instalar os pins. Não execute scripts de modelos, planos ou plugins de origem desconhecida.

```bat
nvidia-smi
Instalar-RTX.cmd
native\.venv-nvidia\Scripts\python.exe -I native\prepare_tensorrt.py --probe
Qualificar-RTX.cmd 30 adore 640x360
Qualificar-RTX.cmd 30 animejanai 640x360
```

O alvo inicial do instalador é Torch 2.8.0 cu128 e tensorrt-cu12 10.13.3.9. Confirmar no probe SM [12,0], nome da placa, CUDA, memória livre, produto e versão. O probe executa matmul FP16 e cria o runtime, mas não prova suporte de todos os operadores. Se falhar, revisar wheel, driver, dependências DLL e saída antes de prosseguir. Não misturar instalações de provedores. TensorRT 11 é experimental. Para o SDK TensorRT-RTX instalado separadamente, usar set ANIMESCALER_TRT_PROVIDER=tensorrt_rtx na mesma janela antes do probe, compilação e serviço. Retornar com set ANIMESCALER_TRT_PROVIDER=tensorrt em ambiente convencional.

## Perfis, memória e duração

```bat
set ANIMESCALER_RTX_PRESET=balanced
set ANIMESCALER_TRT_WORKSPACE_MB=512
native\.venv-nvidia\Scripts\python.exe -I native\prepare_tensorrt.py --model adore --shape 1280x720
native\.venv-nvidia\Scripts\python.exe -I native\qualify_rtx.py --model adore --shape 1280x720 --output-size 1920x1080 --compare-graphs --seconds 30 --report diagnostics\rtx-720-1080.json
```

Sem argumentos, o compilador prepara Adore em 320×180, 240×132 e 160×88. Para outro preset adaptativo, repetir --shape para todos os tamanhos da mensagem de perfil ou usar --all-shapes para os oito tamanhos 16:9. O viewer pode usar proporções diferentes. A preparação aceita múltiplos --model. O serviço nunca compila sob demanda.

Eco, balanced, quality e maximum usam respectivamente 256, 512, 1024 e 2048 MiB de workspace nominal, com nomes em minúsculas. O override vence o preset e é limitado a 1/8 da VRAM total. Reserva antes de compilar de pelo menos 512 MiB ou 1/8 do total, o maior. O limite de workspace é aplicado ao builder convencional. Em RTX é estimativa para admissão. Não é limite de memória do processo. Se faltar VRAM, reduzir o perfil e preparar de novo com as mesmas variáveis do serviço.

Qualificar-RTX.cmd recebe duração **por modo**, modelo e entrada. Repetir com 30, 300, 1800, 3600 segundos e depois sessões prolongadas. Cada relatório diagnostics/rtx-*.json inclui versão, driver se acessível, revisão do modelo, oito aquecimentos, hashes de oito saídas, média, P50/P95/P99, máximo, memória e throughput sintético. Percentis via reservatório até 16.384 amostras. O primeiro quadro inclui preparação local e, no segundo modo, captura com engine já carregado. Não comparar partidas a frio por esses dois valores. Nenhuma leitura de FPS apresentado. A comparação falha se houver divergência byte a byte ou captura inativa. Modelos com restrições de captura devem rodar sem --compare-graphs. Graphs permanecem desativados por padrão.

## Serviço e extensão

```bat
set ANIMESCALER_TRT_GRAPH=0
Iniciar-TensorRT.cmd --model adore --shape 640x360
```

Em outro terminal com o serviço ocioso:

```bat
native\.venv-nvidia\Scripts\python.exe -I native\rtx_stream.py --model adore --shape 640x360 --frames 120
npm run diagnostics
```

O teste compara a mesma revisão ONNX CPU com dois quadros, verifica repetição exata e mede round trip binário RGB. Triagem inicial: MAE ≤1 e erro máximo ≤8 em bytes. Guardar relatório e não relaxar após observar resultados. Erro zero tem exact=true e PSNR nulo. O tempo fora do servidor também inclui fila e agendamento. Para testar graphs reinicie com ANIMESCALER_TRT_GRAPH=1 após paridade isolada.

No Chromium que permita a extensão, carregue a raiz sem compactação. Com o servidor de diagnóstico já ativo e um MP4 local autorizado 640×360 com áudio e duração superior ao teste em diagnostics/stability-media/clip.mp4, em outro terminal:

```bat
set "ANIMESCALER_CHROMIUM=C:\caminho\para\chromium.exe"
set ANIMESCALER_INLINE_MEDIA=/diagnostics/stability-media/clip.mp4
set ANIMESCALER_INLINE_MODEL=adore
set ANIMESCALER_INLINE_BACKEND=tensorrt
set ANIMESCALER_INLINE_DURATION_MS=30000
set ANIMESCALER_INLINE_SOURCE_AUDIO=true
node diagnostics\check-native-inline-playback.cjs
node diagnostics\rtx-transfer.cjs
```

Exigir sessão ativa, sem disparo do guard, diagnósticos de inferência, áudio presente e avanço da fonte. O runner aceita parada segura pelo guard como comportamento esperado, o que não aprova desempenho. Medir sincronismo A/V com marcadores de flash e tom, rastrear compositor via DevTools e distinguir FPS de origem, processado e apresentado. Repetir em Brave, Chrome e Edge com pausa, seek, fullscreen, troca de fonte, desconexão e restart. Não alterar políticas administradas.

## Prova desktop

Com FFmpeg e ffplay no PATH e o perfil preparado, executar:

```bat
native\.venv-nvidia\Scripts\python.exe -I native\rtx_video.py clip.mp4 --model adore --shape 640x360 --backend tensorrt --preview --realtime
```

Para referência use --backend onnx. Para hash determinístico remova --preview e --realtime. A saída é CFR sem áudio. O preview recebe bytes e não mede scanout.

## Critérios antes de mudar padrões

Fixar hash do vídeo e commit, relatório anterior e candidato, perfil de energia, monitor e softwares concorrentes. Pré-registrar [gates](../benchmark-protocol.md). Proposta de triagem: três rodadas pareadas sem falha nem erro de paridade, p95 total dentro do orçamento do preset, melhoria no p95 acima de 5% e sem regressão no P99. Em 8 GB, interromper se memória livre cair abaixo de 512 MiB, investigar crescimento acima de 256 MiB entre janelas aquecidas iguais. Fazer amostragem independente via nvidia-smi ou NVML. Integrar potência no tempo e dividir energia por quadros únicos, registrando o consumo de fundo. Usar Nsight Systems para cópias e streams, Nsight Compute apenas em kernels identificados. Não enviar relatórios com tokens, quadros privados ou URLs.
