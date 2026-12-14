# Auditoria técnica

Ponto de partida: histórico publicado contém apenas o commit inicial e o snapshot 589668c. Vários relatórios brutos citados em docs não foram distribuídos. Ver [protocolo](../benchmark-protocol.md) antes de extrapolar medições.

| Área | Evidência e consequência | Tratamento |
| --- | --- | --- |
| Registro | legacy_loaders exigia NPZ até para ONNX. Renderer iniciava Adore incondicionalmente e misturava workers OpenCL na preparação. | Registro independente e preparação direta pelo registry. O serviço NVIDIA publica só os modelos TensorRT disponíveis. |
| Compilação | Todos os modelos vezes oito perfis. A extensão exige os degraus adaptativos do preset. | Adore e três entradas do preset performance 16:9 por padrão. Outras proporções explícitas. Sem compilação via serviço. |
| Cache | Leitura integral do modelo por consulta, temporário compartilhado e publicação antes dos bindings. | Digest incremental com LRU de 64 identidades de arquivo, temporários exclusivos e publicação atômica após validação. Validadores congelados ainda calculam o hash integral. Escritas simultâneas podem perder informação de timing pelo último escritor. Não compartilhar engines de origem desconhecida. |
| Render | Cópia HWC→NCHW, FP16, contiguous, nova cópia ao binding e barreira global por quadro. | Staging persistente e evento D2H. Sem promessa de fusão de kernels. A captura inicial pode sincronizar durante aquecimento. Um único contexto limita retenção de VRAM. |
| Transporte | PNG e Base64 em duas direções no inline. Uma decodificação integral do retorno era descartada. RGBA 1080p ocupa 8.294.400 bytes, RGB 4K ocupa 24.883.200 sem cabeçalho. | Validação de cabeçalho preservada, conversão nativa quando disponível, uma cópia a menos na serialização. O PNG inicial ainda bloqueia a thread da página. |
| Isolamento | O [teste anterior](../native-content-context-probe-20261015.md) já demonstrou falha de Worker da extensão na origem da página. | Sem nova permissão, URL de serviço fixa, origem e Host restritos, token privado, sem exposição da conexão em web_accessible_resources. Nenhum acesso a DRM. A prova de transferência não valida MV3. |
| Ciclo de vida | Troca de forma podia deixar um contexto parcial associado à forma anterior. Respostas durante seek chegavam à apresentação. | Commit dos bindings somente após sucesso, época de mídia e testes de OOM, configuração, pausa, troca, desconexão e limpeza. OOM real pendente. |
| Temporal | TemporalPresenter mede movimento e confiança em miniaturas. Duplicata exata conserva pequenas alterações de legenda. | Restaurada referência sem cache para regressão. Não interpolar cortes, baixa confiança, quadros retidos ou legendas até qualificar máscaras. |
| Treino | Decisões históricas de V2, scheduler, Codec50 e Domain10 não promoveram modelos. | [Hipótese e controles](MODEL-RESEARCH.md) separados da implantação. |
| Dependências | npm ci, ORT Web 1.29, locks de Python distintos, SDKs e licenças externas. | Windows isolado, hashes dos modelos, sem atualização global de driver, potência ou clocks. Consulte [avisos](../../THIRD_PARTY_NOTICES.md). |

A instalação Python usa pins diretos e dependências transitivas resolvidas por pip. A memória relatada por Torch não inclui todas as alocações do TensorRT. mem_get_info também reflete outras aplicações e pode diferir do orçamento DXGI. Nenhum desses indicadores prova ausência de vazamentos.
