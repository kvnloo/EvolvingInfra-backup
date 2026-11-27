"""Record the decode rank's target GDN backend and its first multimodal verify copy.

Only the benchmark workers receive this directory on PYTHONPATH. Both wrappers
restore the original method before the timed replay. No CUDA calls are added.
"""
import functools
import importlib.machinery
import inspect
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def record(label, **facts):
    # Observe rank through the same published context the PEAR ModelRunner uses.
    try:
        from decoupled_engine.srt.runtime_context import get_parallel
        directory = Path(os.environ['PEAR_CHAIN_AUDIT_DIR'])
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{label}-{os.getpid()}.json'
        path.write_text(json.dumps(dict(tp_rank=int(get_parallel().tp_rank),
                                        pid=os.getpid(), time=time.time(), **facts)))
    except Exception as error:
        print(f'PEAR benchmark audit could not record {label}: {error!r}', file=sys.stderr, flush=True)


def watch_gdn(module):
    cls = module.GDNAttnBackend
    original = cls.__init__

    @functools.wraps(original)
    def init(self, model_runner, *args, **kwargs):
        original(self, model_runner, *args, **kwargs)
        if not model_runner.is_draft_worker:
            cls.__init__ = original
            from decoupled_engine.srt.speculative.pear_tree import calib_module
            table = calib_module()
            record('gdn', tree_backend=self.pear_tree is not None,
                   mode=getattr(self.pear_tree, 'mode', None), packed_rows=getattr(self.pear_tree, 'packed_rows', False),
                   blend=table.BLEND, table_sha256=hashlib.sha256(Path(table.__file__).read_bytes()).hexdigest(),
                   backend=type(self).__name__, packed_rows_requested=os.environ['SGLANG_PEAR_GDN_PACKED_ROWS'])

    cls.__init__ = init


def watch_positions(module):
    cls = module.ForwardBatch
    original = cls.compute_spec_mrope_positions
    source, first = inspect.getsourcelines(original)
    pinned = next(first + i for i, s in enumerate(source) if 'mrope_delta_tensor.pin_memory()' in s)
    blocking = next(first + i for i, s in enumerate(source) if 'mrope_delta_tensor.to(device=device)' in s)

    @functools.wraps(original)
    def positions(self, model_runner, batch, *args, **kwargs):
        inputs = getattr(batch, 'multimodal_inputs', None) or []
        if not self.forward_mode.is_target_verify() or not any(x is not None for x in inputs):
            return original(self, model_runner, batch, *args, **kwargs)
        cls.compute_spec_mrope_positions = original
        lines = set()

        def trace(frame, event, arg):
            if frame.f_code is original.__code__:
                if event == 'line':
                    lines.add(frame.f_lineno)
                return trace
            return None

        previous = sys.gettrace()
        try:
            sys.settrace(trace)
            result = original(self, model_runner, batch, *args, **kwargs)
        finally:
            sys.settrace(previous)
        record('copy', pinned_nonblocking=pinned in lines,
               default_copy=blocking in lines, destination=str(model_runner.device),
               batch_size=len(inputs), tree_pack=getattr(batch.spec_info, 'tree_pack', None) is not None,
               source_devices=sorted({str(x.mrope_position_delta.device) for x in inputs if x is not None}))
        return result

    cls.compute_spec_mrope_positions = positions


class ObserveImport:
    def __init__(self, callbacks):
        self.callbacks = callbacks

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.callbacks:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None:
            return None
        callback = self.callbacks.pop(fullname)
        load = spec.loader.exec_module

        def load_and_observe(module):
            load(module)
            callback(module)

        spec.loader.exec_module = load_and_observe
        if not self.callbacks:
            sys.meta_path.remove(self)
        return spec


if os.environ.get('PEAR_CHAIN_AUDIT_DIR') and os.environ.get('CUDA_VISIBLE_DEVICES') == '4,5,6,7':
    sys.meta_path.insert(0, ObserveImport({
        'decoupled_engine.srt.model_executor.forward_batch_info': watch_positions,
        'decoupled_engine.srt.layers.attention.linear.gdn_backend': watch_gdn,
    }))
