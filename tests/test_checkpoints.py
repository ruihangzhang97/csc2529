"""Verify checkpoint error handling using small synthetic safetensors files."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from checkpoint_utils import inspect_checkpoint, read_header, sha256, verify_entry
from scripts.install_checkpoints import install


def fixture(path, kind='lora'):
    """Write a tiny synthetic safetensors file ('lora' adapter or 'full' model) and return its manifest-style entry."""
    shapes = {'blocks.0.self_attn.q.lora_A.default.weight': [2, 3],
              'blocks.0.self_attn.q.lora_B.default.weight': [3, 2]} if kind == 'lora' else {
              'patch_embedding.weight': [2, 1, 1, 1, 1], 'head.head.weight': [1, 2]}
    offset, header = 0, {}
    for key, shape in shapes.items():
        size = 2
        for dim in shape:
            size *= dim
        header[key] = dict(dtype='BF16', shape=shape, data_offsets=[offset, offset+size])
        offset += size
    raw = json.dumps(header).encode()
    raw += b' ' * (-len(raw) % 8)
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + b'\0' * offset)
    return dict(filename=path.name, sha256=sha256(path), **inspect_checkpoint(path))


class CheckpointTests(unittest.TestCase):
    """Checkpoint inspection, verification and installation, on small synthetic files."""
    def test_adapter_is_not_full_student(self):
        """A LoRA adapter must be rejected when a full model is expected."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.safetensors'
            fixture(path)
            with self.assertRaisesRegex(ValueError, 'Expected full'):
                inspect_checkpoint(path, 'full')

    def test_full_checkpoint(self):
        """A full-model checkpoint passes inspection with the matching kind."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.safetensors'
            entry = fixture(path, 'full')
            self.assertEqual(verify_entry(path, entry)['kind'], 'full')

    def test_truncated_tensor_data(self):
        """A file whose tensor data is cut short is detected as truncated."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.safetensors'
            fixture(path)
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, 'truncated data'):
                read_header(path)

    def test_corrupted_payload_hash(self):
        """Corrupting the payload changes the SHA-256, so verification fails."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.safetensors'
            entry = fixture(path)
            path.write_bytes(path.read_bytes()[:-1] + b'\1')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                verify_entry(path, entry)

    def test_install_does_not_overwrite_different_weights(self):
        """Installing must refuse to overwrite an existing file that has different contents."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'; source.mkdir()
            dest = root / 'dest'; dest.mkdir()
            entry = fixture(source / 'weights.safetensors')
            target = dest / 'weights.safetensors'
            target.write_bytes(b'existing contents')
            with self.assertRaises(ValueError):
                install(source, dest, {'checkpoints': [entry]})
            self.assertEqual(target.read_bytes(), b'existing contents')

    def test_link_install_and_idempotence(self):
        """Installing with links works, and repeating the install is a harmless no-op."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'; source.mkdir()
            dest = root / 'dest'
            entry = fixture(source / 'weights.safetensors')
            install(source, dest, {'checkpoints': [entry]}, link=True)
            self.assertTrue((dest / entry['filename']).is_symlink())
            install(source, dest, {'checkpoints': [entry]}, link=True)
            verify_entry(dest / entry['filename'], entry)


if __name__ == '__main__':
    unittest.main()
