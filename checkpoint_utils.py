"""Inspect project safetensors safely without loading tensors or requiring CUDA.

Header/shape checks detect truncation and adapter/full-model mixups. SHA-256
verification additionally identifies the exact supplied checkpoint bytes.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

DTYPE_BYTES = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8, 'I64': 8,
               'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}


def read_header(path):
    """Parse the safetensors header of `path` without loading tensors; check offsets are contiguous and match the file size (detects truncation) and return {tensor name: info}."""
    path = Path(path)
    size = path.stat().st_size
    with path.open('rb') as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f'{path.name}: truncated safetensors header')
        length = struct.unpack('<Q', prefix)[0]
        if not 2 <= length <= min(size - 8, 100_000_000):
            raise ValueError(f'{path.name}: invalid safetensors header length')
        data = json.loads(stream.read(length))
    if not isinstance(data, dict):
        raise ValueError(f'{path.name}: header must be an object')
    tensors = {k: v for k, v in data.items() if k != '__metadata__'}
    if not tensors:
        raise ValueError(f'{path.name}: no tensors')
    intervals = []
    for name, tensor in tensors.items():
        shape = tensor['shape']
        if not all(isinstance(n, int) and n >= 0 for n in shape):
            raise ValueError(f'{name}: invalid shape')
        if tensor['dtype'] not in DTYPE_BYTES:
            raise ValueError(f'{name}: unsupported dtype {tensor["dtype"]}')
        start, end = tensor['data_offsets']
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end):
            raise ValueError(f'{name}: invalid data offsets')
        if end - start != math.prod(shape) * DTYPE_BYTES[tensor['dtype']]:
            raise ValueError(f'{name}: shape and byte length disagree')
        intervals.append((start, end))
    cursor = 0
    for start, end in sorted(intervals):
        if start != cursor:
            raise ValueError(f'{path.name}: overlapping or non-contiguous tensor data')
        cursor = end
    if cursor != size - 8 - length:
        raise ValueError(f'{path.name}: truncated data or unexpected trailing bytes')
    return tensors


def inspect_checkpoint(path, expected_kind=None):
    """Summarise a checkpoint (tensor count, size, dtypes) and classify it as a LoRA adapter or full model; raise if it differs from `expected_kind` or mixes both."""
    tensors = read_header(path)
    adapter = [k for k in tensors if '.lora_A.' in k or '.lora_B.' in k]
    if adapter:
        if len(adapter) != len(tensors):
            raise ValueError('Mixed full weights and LoRA tensors are not supported here')
        for name in adapter:
            if '.lora_A.' not in name:
                continue
            partner = name.replace('.lora_A.', '.lora_B.')
            a = tensors[name]['shape']
            b = tensors.get(partner, {}).get('shape', [])
            if len(a) != 2 or len(b) != 2 or a[0] != b[1]:
                raise ValueError(f'{name}: missing or incompatible LoRA B matrix')
        if any(k.replace('.lora_B.', '.lora_A.') not in tensors for k in adapter if '.lora_B.' in k):
            raise ValueError('LoRA B matrix has no matching A matrix')
        kind = 'lora'
    elif 'patch_embedding.weight' in tensors and 'head.head.weight' in tensors:
        kind = 'full'
    else:
        raise ValueError('Not a recognized Wan DiT checkpoint or LoRA adapter')
    if expected_kind and kind != expected_kind:
        raise ValueError(f'Expected {expected_kind} weights, got {kind}. Student inference needs '
                         'student_dmd_1.3b.safetensors; teacher inference needs teacher_14b_lora.safetensors.')
    return {'kind': kind, 'tensor_count': len(tensors), 'size_bytes': Path(path).stat().st_size,
            'dtypes': sorted({v['dtype'] for v in tensors.values()})}


def sha256(path):
    """Return the SHA-256 hex digest of the file at `path`, read in 8 MiB chunks."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_entry(path, entry):
    """Check a checkpoint against its manifest entry (kind, size, tensor count, SHA-256); raise ValueError on any mismatch and return the inspection summary."""
    info = inspect_checkpoint(path, entry['kind'])
    if info['size_bytes'] != entry['size_bytes'] or info['tensor_count'] != entry['tensor_count']:
        raise ValueError(f'{Path(path).name}: size or tensor count differs from manifest')
    if sha256(path) != entry['sha256']:
        raise ValueError(f'{Path(path).name}: SHA-256 mismatch')
    return info
