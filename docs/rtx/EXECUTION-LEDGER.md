# Registro de execução

14/12/2026 UTC. Branch astra/rtx-next-generation iniciada no HEAD remoto confirmado 589668c. Histórico de implementação em ordem. As verificações sobrepostas não devem ser somadas.

| Commit | Experimento e resultado |
| --- | --- |
| f77dbac | [Baseline](BENCHMARK-BASELINE.md) antes de editar o código. Sem dispositivo NVIDIA disponível. |
| db2c0f5 | Referência temporal sem memoização reconstruída do código publicado, independente em tempo de teste. Corrida reproduzida na chamada real de publicação, caminho local portátil, timeout Node 22 com timer ativo. Após correção: JS CPU 519, JS completo 520, Python 302 aprovados e 42 ignorados. |
| 74a6fd6 | Preparação seletiva, perfis, cache de timing, identidade de arquivos e ONNX sem NPZ. 11 testes direcionados passaram. |
| 6b649b3 | Stream, eventos e graph opcional, cópia direta e reset. Três testes com tensores CPU, eventos e replay simulados. |
| 31483db | Transporte inline e retorno, tempo por estágio e época de mídia. JS completo 523, Python 310 aprovados e 42 ignorados. |
| 9fcac30 | Harness de qualificação e teste de simulação, amostras limitadas. Comparação física pendente. |
| b41f58c | [Prova Chromium](BENCHMARK-BASELINE.md) com pixels exatos. Política local bloqueia extensão descompactada, não testada nesta máquina. |
| 1b4356e | Quatro redes, transformação estrutural e ONNX. Equivalência CPU em duas geometrias após atualização sintética. Nenhum checkpoint promovido. |
| 684d814 | Instalador e caminhos tipados. Testes de cache e preflight passaram. Extração testada com ZIP oficial local, segunda execução não baixou novamente. CMD pendente em Windows. |
| 28a4f4b | Histerese por tempo e veto à recuperação por cauda ou VRAM. Testes de relógio e saneamento. |
| 23a1af2 | Vídeo local e sobreposição de estágios. Dois ensaios reais CPU com saída idêntica. |
| 7dcea66 | Teste do protocolo real via aiohttp em loopback, renderizador e referência sintéticos. Verificação física do serviço em rtx_stream.py pendente. |
| 4fc6d9e | Bloqueio de compilação em serviço e separação de calibração. Execução final das três suítes abaixo. |

Node 22.24.0, Python 3.12.14, Torch 2.8 CPU, OMP_NUM_THREADS=2. npm run test:cpu 526/526, npm test 527/527. npm run test:native:cpu executou 361 testes, 319 passaram, 42 ignorados, zero erros ou falhas. O runner gerou ResourceWarning ao transmitir corpo grande no teste aiohttp. O exportador ONNX legado do Torch está deprecado. A configuração não alterou clocks, tensões, consumo ou drivers.
