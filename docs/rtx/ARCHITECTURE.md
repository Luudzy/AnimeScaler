# Caminhos de um quadro

## Extensão

O popup grava preferências normalizadas. background.js coordena aba, captura, portas privadas e documento offscreen. content-bootstrap.js é gerado de src/content. O controller usa requestVideoFrameCallback, com alternativa por animação, FramePacer e exclusão de processamento concorrente. O descritor e engine-factory escolhem a rota.

* Inline nativo: NativeInlineEngine verifica acesso ao vídeo, captura PNG e envia a NativeHostClient. A porta de extensão leva JSON com sequência, mediaTime e sessão. O host valida tamanho e IHDR antes da decodificação. Há um item em voo e um pendente substituível no cliente e no host. O worker recebe ImageBitmap por transferência. Na volta transfere o ArrayBuffer PNG ao host do engine. O cliente e o overlay verificam dimensões, ordem e validade antes da apresentação. A época de mídia invalida respostas atravessando seek ou troca de fonte, inclusive durante createImageBitmap.
* Viewer: captura da aba com recorte e atualização de geometria. O último quadro pendente substitui os anteriores durante inferência. NativeEngine prefere VideoFrame transferível, com ImageBitmap alternativo. O worker tenta copyTo direto em RGBA quando não precisa redimensionar. Caso contrário usa OffscreenCanvas e getImageData. O renderer WebGPU desempacota RGB. A apresentação temporal pode usar textura externa e uma cadência distinta da inferência. O Canvas 2D continua disponível.
* WebGPU local: FsrEngine executa o caminho espacial. AdoreEngine e ONNX Runtime Web têm restrições de qualificação próprias. Os gates de modelos neurais permanecem ativos. O navegador não fornece ponte para ponteiros CUDA privados.

## Serviço

O WebSocket local em 127.0.0.1:8766 usa autenticação inicial e mensagens de controle separadas dos pixels. O cabeçalho little-endian contém seis inteiros de 32 bits. ASC1 recebe RGBA, ASC3 devolve RGB e ASC4 permite repetir uma imagem já entregue à mesma conexão. A comparação cobre todos os bytes. A revisão evita repetir uma saída de outra conexão. O servidor valida dimensões e tamanho exato. O executor tem um proprietário da GPU e recusa concorrência ocupada.

ModelRegistry distingue arquivos ONNX e pesos Torch. O compilador local prepara somente os perfis selecionados. A consulta profile-check é limitada a oito shapes exatos por modelo. Um perfil ausente impede a reprodução, com instrução de preparo. A troca de modelo descarrega os inativos.

Em TensorRT, FrameLane mantém entrada e saída host pinned, staging CUDA, normalização FP16 e seis eventos em stream dedicado. Para entrada FP16 normaliza diretamente no binding. Para FP32 conserva a ordem histórica das conversões. Captura opcional engloba somente execute_async_v3 após aquecimento. Mudanças de formato, dimensões ou modelo invalidam o grafo. O último evento protege a leitura CPU. Uma falha propaga o erro, desarma o grafo e libera o contexto após drenagem, sem reutilizar pixels inválidos. Falhas fatais de driver podem exigir reinício.

## Concorrência e limites

O caminho online mantém uma inferência por vez. Não há promessa de sobreposição de duas inferências. A prova desktop rtx_video.py sobrepõe leitura FFmpeg, inferência e consumo RGB com uma tarefa por estágio. O produtor e o consumidor têm pressão de retorno. O relógio CFR descarta atrasos maiores que um período no modo realtime. Sem áudio, seek interativo, NVDEC ou IPC gráfico. Ainda há cópias CPU. O caminho CUDA reutiliza Renderer, o comparador CPU usa o mesmo catálogo.
