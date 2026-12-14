"""TensorRT 10, 11 and experimental TensorRT-RTX runner; GPU buffers remain on the PyTorch CUDA stream."""
import hashlib
import json
import os
from rtx_runtime import MIB, attach_timing_cache, bindings, model_digest, provider, publish, workspace_mib


class TensorRTModel:
    def __init__(self, root, model, torch, path=None, scale=None):
        trt = bindings()
        self.rtx = provider() == 'tensorrt_rtx'
        total = torch.cuda.get_device_properties(0).total_memory // MIB if hasattr(torch.cuda, 'get_device_properties') else 8192
        self.workspace = workspace_mib(total, os.environ)
        self.trt, self.torch = trt, torch
        from user_models import USER_MODELS
        self.scale=scale or USER_MODELS.get(model,{}).get('scale',2)
        names = {'adore': '2x_Adore_renarchi_webgpu_fp16.onnx',
                 'animejanai': '2x_AnimeJaNai_HD_V3_SuperUltraCompact_webgpu_fp16.onnx',
                 'adore-lite': 'adore-lite-experimental.onnx', 'adore-lite-v3':'adore-lite-v3-experimental.onnx'}
        names.update({name:name+'.onnx' for name in ('hfa2k-cugan','realesr-anime','span-mssim')})
        self.path = path if path is not None else root / 'models' / names[model]
        if not self.path.is_file():
            raise RuntimeError(f'Exporte o modelo antes de iniciar TensorRT: {self.path.name}')
        self.cache = root / 'diagnostics/native-cache/tensorrt'
        if self.rtx:
            self.cache = self.cache / 'rtx'
        if self.workspace != 512:
            self.cache = self.cache / f'workspace-{self.workspace}'
        self.cache.mkdir(parents=True, exist_ok=True)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.shape = None
        self.cache_only = False

    def profile_cache_path(self, shape):
        return self.profile_cache_paths([shape])[0]

    def profile_cache_paths(self, shapes):
        base=[model_digest(self.path),self.trt.__version__,self.torch.version.cuda,
              self.torch.cuda.get_device_name(),self.torch.cuda.get_device_capability()]
        paths=[]
        for shape in shapes:
            key=hashlib.sha256(json.dumps([*base,shape]).encode()).hexdigest()
            paths.append(self.cache/(key+'.engine'))
        return paths

    def has_cached_profile(self, shape):
        return self.profile_cache_path(shape).is_file()

    def missing_cached_profiles(self,shapes):
        return [shape for shape,path in zip(shapes,self.profile_cache_paths(shapes)) if not path.is_file()]

    def prepare(self, shape):
        if self.shape == shape:
            return
        self.release_context()
        trt, torch = self.trt, self.torch
        timing_cache = serialized = None
        path = self.profile_cache_path(shape)
        engine = None
        if path.exists():
            try:
                engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
            except RuntimeError:
                if self.cache_only or os.environ.get('ANIMESCALER_TRT_BUILD') != '1':
                    raise
        if engine is None:
            if self.cache_only or os.environ.get('ANIMESCALER_TRT_BUILD') != '1':
                raise RuntimeError('Engine TensorRT ausente. Execute native/prepare_tensorrt.py antes de abrir o viewer.')
            builder = trt.Builder(self.logger)
            # TRT 11 is strongly typed by default. Precision comes from ONNX.
            legacy = not self.rtx and trt.__version__.startswith('10.')
            flags = 0
            if self.rtx:
                flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
            elif legacy:
                flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            network = builder.create_network(flags)
            parser = trt.OnnxParser(network, self.logger)
            payload = self.path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != model_digest(self.path) or path != self.profile_cache_path(shape):
                raise RuntimeError('Model changed during preparation')
            if not parser.parse(payload):
                raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            if network.num_inputs != 1 or network.num_outputs != 1:
                raise RuntimeError('Expected one image input/output')
            config = builder.create_builder_config()
            if hasattr(torch.cuda, 'mem_get_info'):
                free, total = torch.cuda.mem_get_info()
                if free < self.workspace * MIB + max(512 * MIB, total // 8):
                    raise RuntimeError('Insufficient free VRAM. Close other applications or lower ANIMESCALER_TRT_WORKSPACE_MB.')
            if not self.rtx:
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace * MIB)
                timing_path = self.profile_cache_path(('timing',)).with_suffix('.timing')
                timing_cache = attach_timing_cache(config, timing_path)
            elif hasattr(config, 'set_compute_capability'):
                config.num_compute_capabilities = 1
                config.set_compute_capability(trt.ComputeCapability.CURRENT, 0)
            if legacy and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            profile = builder.create_optimization_profile()
            if profile.set_shape(network.get_input(0).name, shape, shape, shape) is False:
                raise RuntimeError('Invalid input profile')
            if config.add_optimization_profile(profile) == -1:
                raise RuntimeError('Rejected optimization profile')
            print(f'Compilando TensorRT {self.path.name} {shape}; aguarde antes de abrir o viewer.', flush=True)
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError('TensorRT engine build failed')
            engine = self.runtime.deserialize_cuda_engine(serialized)
            if engine is None:
                raise RuntimeError('TensorRT engine load failed')
        context = engine.create_execution_context()
        if context is None:
            raise RuntimeError('TensorRT context creation failed')
        inputs = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
                  if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
        outputs = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError('Unexpected TensorRT I/O')
        input_name, output_name = inputs[0], outputs[0]
        if not context.set_input_shape(input_name, shape):
            raise RuntimeError('TensorRT rejected input shape')
        dtypes = {trt.float32: torch.float32, trt.float16: torch.float16}
        input = torch.empty(shape, device='cuda', dtype=dtypes[engine.get_tensor_dtype(input_name)])
        output_shape = tuple(context.get_tensor_shape(output_name))
        if output_shape != (shape[0], 3, shape[2]*self.scale, shape[3]*self.scale):
            raise RuntimeError(f'Unexpected model output: {output_shape}')
        output = torch.empty(output_shape, device='cuda', dtype=dtypes[engine.get_tensor_dtype(output_name)])
        for name, tensor in [(input_name, input), (output_name, output)]:
            if not context.set_tensor_address(name, tensor.data_ptr()):
                raise RuntimeError('TensorRT tensor binding failed')
        if serialized is not None:
            if timing_cache is not None:
                publish(timing_path, bytes(timing_cache.serialize()))
            publish(path, bytes(serialized))
        self.engine, self.context = engine, context
        self.input_name, self.output_name = input_name, output_name
        self.input, self.output = input, output
        self.shape = shape

    def release_context(self):
        # Caller owns completion. Never leave a previous shape marked ready
        # after an allocation, deserialization or binding failure.
        self.shape = None
        self.context = None
        self.engine = None
        self.input = self.output = None

    def execute(self):
        if self.shape is None:
            raise RuntimeError('TensorRT profile not prepared')
        if not self.context.execute_async_v3(self.torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execution failed')
        return self.output

    def __call__(self, value):
        self.prepare(tuple(value.shape))
        self.input.copy_(value)
        return self.execute()
