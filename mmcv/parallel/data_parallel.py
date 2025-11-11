# Copyright (c) OpenMMLab. All rights reserved.
from itertools import chain

from torch.nn.parallel import DataParallel

from .scatter_gather import scatter_kwargs


class MMDataParallel(DataParallel):
    """The DataParallel module that supports DataContainer.

    MMDataParallel has two main differences with PyTorch DataParallel:

    - It supports a custom type :class:`DataContainer` which allows more
      flexible control of input data during both GPU and CPU inference.
    - It implement two more APIs ``train_step()`` and ``val_step()``.

    .. warning::
        MMDataParallel only supports single GPU training, if you need to
        train with multiple GPUs, please use MMDistributedDataParallel
        instead. If you have multiple GPUs and you just want to use
        MMDataParallel, you can set the environment variable
        ``CUDA_VISIBLE_DEVICES=0`` or instantiate ``MMDataParallel`` with
        ``device_ids=[0]``.

    Args:
        module (:class:`nn.Module`): Module to be encapsulated.
        device_ids (list[int]): Device IDS of modules to be scattered to.
            Defaults to None when GPU is not available.
        output_device (str | int): Device ID for output. Defaults to None.
        dim (int): Dimension used to scatter the data. Defaults to 0.
    """

    def __init__(self, *args, dim=0, **kwargs):
        super().__init__(*args, dim=dim, **kwargs)
        self.dim = dim
        # Check if model is on XPU
        self._xpu_mode = False
        if hasattr(self, 'module'):
            try:
                import torch
                # Check if any parameter is on XPU
                for p in self.module.parameters():
                    if hasattr(torch, 'xpu') and p.device.type == 'xpu':
                        self._xpu_mode = True
                        # Force device_ids to None for XPU to avoid GPU scatter path
                        self.device_ids = None
                        break
            except Exception:
                pass

    def forward(self, *inputs, **kwargs):
        """Override the original forward function.

        The main difference lies in the CPU inference where the data in
        :class:`DataContainers` will still be gathered.
        """
        if not self.device_ids:
            # We add the following line thus the module could gather and
            # convert data containers as those in GPU inference
            inputs, kwargs = self.scatter(inputs, kwargs, [-1])
            # If model is on XPU, move inputs/kwargs to XPU
            if self._xpu_mode:
                import torch
                def to_xpu(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.to('xpu')
                    elif isinstance(obj, dict):
                        return {k: to_xpu(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [to_xpu(item) for item in obj]
                    elif isinstance(obj, tuple):
                        return tuple(to_xpu(item) for item in obj)
                    else:
                        return obj
                inputs = tuple(to_xpu(inp) for inp in inputs)
                kwargs = tuple(to_xpu(kw) for kw in kwargs)
            return self.module(*inputs[0], **kwargs[0])
        else:
            return super().forward(*inputs, **kwargs)

    def scatter(self, inputs, kwargs, device_ids):
        return scatter_kwargs(inputs, kwargs, device_ids, dim=self.dim)

    def train_step(self, *inputs, **kwargs):
        if not self.device_ids:
            # We add the following line thus the module could gather and
            # convert data containers as those in GPU inference
            inputs, kwargs = self.scatter(inputs, kwargs, [-1])
            # If model is on XPU, move inputs/kwargs to XPU
            if self._xpu_mode:
                import torch
                def to_xpu(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.to('xpu')
                    elif isinstance(obj, dict):
                        return {k: to_xpu(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [to_xpu(item) for item in obj]
                    elif isinstance(obj, tuple):
                        return tuple(to_xpu(item) for item in obj)
                    else:
                        return obj
                inputs = tuple(to_xpu(inp) for inp in inputs)
                kwargs = tuple(to_xpu(kw) for kw in kwargs)
            return self.module.train_step(*inputs[0], **kwargs[0])

        assert len(self.device_ids) == 1, \
            ('MMDataParallel only supports single GPU training, if you need to'
             ' train with multiple GPUs, please use MMDistributedDataParallel'
             ' instead.')

        for t in chain(self.module.parameters(), self.module.buffers()):
            if t.device != self.src_device_obj:
                raise RuntimeError(
                    'module must have its parameters and buffers '
                    f'on device {self.src_device_obj} (device_ids[0]) but '
                    f'found one of them on device: {t.device}')

        inputs, kwargs = self.scatter(inputs, kwargs, self.device_ids)
        return self.module.train_step(*inputs[0], **kwargs[0])

    def val_step(self, *inputs, **kwargs):
        if not self.device_ids:
            # We add the following line thus the module could gather and
            # convert data containers as those in GPU inference
            inputs, kwargs = self.scatter(inputs, kwargs, [-1])
            # If model is on XPU, move inputs/kwargs to XPU
            if self._xpu_mode:
                import torch
                def to_xpu(obj):
                    if isinstance(obj, torch.Tensor):
                        return obj.to('xpu')
                    elif isinstance(obj, dict):
                        return {k: to_xpu(v) for k, v in obj.items()}
                    elif isinstance(obj, list):
                        return [to_xpu(item) for item in obj]
                    elif isinstance(obj, tuple):
                        return tuple(to_xpu(item) for item in obj)
                    else:
                        return obj
                inputs = tuple(to_xpu(inp) for inp in inputs)
                kwargs = tuple(to_xpu(kw) for kw in kwargs)
            return self.module.val_step(*inputs[0], **kwargs[0])

        assert len(self.device_ids) == 1, \
            ('MMDataParallel only supports single GPU training, if you need to'
             ' train with multiple GPUs, please use MMDistributedDataParallel'
             ' instead.')

        for t in chain(self.module.parameters(), self.module.buffers()):
            if t.device != self.src_device_obj:
                raise RuntimeError(
                    'module must have its parameters and buffers '
                    f'on device {self.src_device_obj} (device_ids[0]) but '
                    f'found one of them on device: {t.device}')

        inputs, kwargs = self.scatter(inputs, kwargs, self.device_ids)
        return self.module.val_step(*inputs[0], **kwargs[0])
