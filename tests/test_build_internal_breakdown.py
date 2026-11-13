import json
from pathlib import Path

import pytest

from tools import build_internal_breakdown as builder


@pytest.mark.parametrize('manifest_soc', ['ascend910b4', 'wrong'])
def test_build_receipt_with_cmake_soc_and_cache(tmp_path, monkeypatch, manifest_soc):
    monkeypatch.setattr(builder, 'source_hashes', lambda: {'source': 'hash'})
    monkeypatch.setattr(builder, 'validate_schemas', lambda generation: None)
    monkeypatch.setattr(builder, 'discover_toolchain', lambda *args: (
        {'cmake': 'cmake', 'cann': '/toolkit', 'package_paths': {'torch_npu': '/torch_npu'}}, {}))
    calls = []

    def phase(name, args, **kwargs):
        calls.append(name)
        if name == 'internal-generate':
            directory = Path(args[-1]); directory.mkdir(parents=True)
            (directory / 'generation.json').write_text(json.dumps({'operator_sources': {'op': 'source'}}))
        elif name == 'internal-configure':
            directory = Path(args[args.index('-B') + 1]); directory.mkdir()
            artifacts = {'soc': manifest_soc}
            for key in ('library', 'kernel_library'):
                artifact = directory / (key + '.so'); artifact.write_bytes(b'fixture')
                artifacts[key] = str(artifact)
            (directory / 'build_manifest.json').write_text(json.dumps(artifacts))

    monkeypatch.setattr(builder, '_phase', phase)
    args = dict(output=tmp_path / 'receipt.json', log_dir=tmp_path / 'logs',
                output_dir=tmp_path / 'build')
    if manifest_soc == 'wrong':
        with pytest.raises(ValueError, match='SoC'):
            builder.build(**args)
        assert not args['output'].exists()
        return
    result = builder.build(**args)
    assert result['soc'] == 'ascend910b4' and result['status'] == 'built'
    assert json.loads(args['output'].read_text()) == result
    assert builder.build(**args) == result
    assert calls == ['internal-generate', 'internal-configure', 'internal-compile']
