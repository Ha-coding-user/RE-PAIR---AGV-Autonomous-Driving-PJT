"""TensorRT 7.x + PyCUDA; compatible with Python 3.6."""
import time

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # Owns one CUDA context for the application lifetime.


class FloorTRT(object):
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(engine_path, 'rb') as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError('TensorRT engine deserialization failed')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('Cannot create TensorRT execution context')
        self.stream = cuda.Stream()
        self.bindings = [0] * self.engine.num_bindings
        self.buffers = {}
        input_indices, output_indices = [], []
        for idx in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(idx))
            if not shape or any(d <= 0 for d in shape):
                raise RuntimeError('Only fixed input/output shapes are supported: {}'.format(shape))
            dtype = trt.nptype(self.engine.get_binding_dtype(idx))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.bindings[idx] = int(device)
            self.buffers[idx] = dict(shape=shape, dtype=dtype, host=host, device=device)
            if self.engine.binding_is_input(idx):
                input_indices.append(idx)
            else:
                output_indices.append(idx)
            print('[TRT] {} {} {} {}'.format('input' if self.engine.binding_is_input(idx) else 'output',
                                               self.engine.get_binding_name(idx), shape, dtype))
        if len(input_indices) != 1 or len(output_indices) != 1:
            raise RuntimeError('Expected exactly 1 input and 1 output binding')
        self.in_idx, self.out_idx = input_indices[0], output_indices[0]
        input_shape = self.buffers[self.in_idx]['shape']
        output_shape = self.buffers[self.out_idx]['shape']
        if len(input_shape) != 4 or input_shape[0] != 1 or input_shape[1] != 3:
            raise RuntimeError('Expected input shape [1,3,H,W], got {}'.format(input_shape))
        if len(output_shape) != 4 or output_shape[0:2] != (1, 2):
            raise RuntimeError('Expected two-class logits [1,2,H,W], got {}'.format(output_shape))
        self.height, self.width = input_shape[2], input_shape[3]
        self.out_shape = output_shape
        self.mean = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)

    def predict(self, bgr):
        t0 = time.monotonic()
        resized = cv2.resize(bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        x = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...],
                                  dtype=self.buffers[self.in_idx]['dtype'])
        np.copyto(self.buffers[self.in_idx]['host'], x.ravel())
        t_preprocess = time.monotonic()
        cuda.memcpy_htod_async(self.buffers[self.in_idx]['device'],
                               self.buffers[self.in_idx]['host'], self.stream)
        ok = self.context.execute_async_v2(bindings=self.bindings,
                                           stream_handle=self.stream.handle)
        if not ok:
            raise RuntimeError('TensorRT inference failed')
        cuda.memcpy_dtoh_async(self.buffers[self.out_idx]['host'],
                               self.buffers[self.out_idx]['device'], self.stream)
        self.stream.synchronize()
        t_infer = time.monotonic()
        logits = self.buffers[self.out_idx]['host'].reshape(self.out_shape)
        if not np.isfinite(logits).all():
            raise RuntimeError('Invalid TensorRT logits')
        mask = logits.argmax(axis=1)[0].astype(np.uint8)
        if mask.shape != (self.height, self.width):
            raise RuntimeError('Unexpected output size: {}'.format(mask.shape))
        return mask, {'preprocess_ms': (t_preprocess-t0)*1000.,
                      'trt_transfer_ms': (t_infer-t_preprocess)*1000.,
                      'total_ms': (time.monotonic()-t0)*1000.}

    def close(self):
        try:
            self.stream.synchronize()
        except Exception:
            pass
        for buf in self.buffers.values():
            try:
                buf['device'].free()
            except Exception:
                pass
        self.buffers.clear()
        self.context = None
        self.engine = None
        self.runtime = None
