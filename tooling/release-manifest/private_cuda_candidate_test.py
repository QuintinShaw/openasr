import argparse
import hashlib
import json
import struct
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest import mock
import zipfile

import backend_catalog
import private_cuda_candidate as candidate


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.version = tomllib.loads((candidate.ROOT / 'Cargo.toml').read_text())['workspace']['package']['version']
        flags = hashlib.sha256(b'build_shared_libs=1\nggml_backend_dl=1\nverified_backend_loading_only=1\nposition_independent_code=1\nopenasr_backend_abi_export=1\n').hexdigest()
        self.abi = dict(schema_version=3, fingerprint='', target='x86_64-pc-windows-msvc', crt='msvc-md', toolchain='msvc-v143', compile_flags_sha256=flags, ggml_backend_api_version=1, ggml_revision='a'*40, ggml_headers_sha256='b'*64, openasr_ffi_sha256='c'*64, openasr_extension_sha256='d'*64)
        text = f'schema=3\nactivation_policy=local-trial-v2-rescue\ntarget={self.abi["target"]}\ncrt=msvc-md\ntoolchain=msvc-v143\ncompile_flags_sha256={flags}\nbackend_dl=1\nshared=1\nbackend_api_version=1\nggml_revision={"a"*40}\nggml_headers_sha256={"b"*64}\nopenasr_ffi_sha256={"c"*64}\nopenasr_extension_sha256={"d"*64}\n'
        self.abi['fingerprint'] = hashlib.sha256(text.encode()).hexdigest()
        abi = self.root / 'abi.json'
        abi.write_text(json.dumps(self.abi))
        plugin = self.root / 'plugin.dll'
        header = bytearray(88)
        header[:2] = b'MZ'
        struct.pack_into('<I', header, 0x3c, 64)
        header[64:68] = b'PE\0\0'
        struct.pack_into('<H', header, 68, 0x8664)
        struct.pack_into('<H', header, 86, 0x2000)
        plugin.write_bytes(header + self.abi['fingerprint'].encode())
        tree = self.root / 'tree'
        tree.mkdir()
        names = ('cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')
        for name in names:
            (tree / name).write_bytes(b'runtime')
        archive = self.root / 'vendor.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for name in names:
                z.writestr(name, b'runtime')
        build = self.root / 'build.json'
        build.write_text('{}')
        self.args = argparse.Namespace(version=self.version, host_abi=abi, build_manifest=build, plugin=plugin, vendor_archive=archive, vendor_tree=tree, output_directory=self.root / 'out', minimum_driver_api='12.0')
        files = []
        for path, role in [(plugin, 'plugin'), (archive, 'archive')]:
            sha, size = backend_catalog.sha256_size(path)
            files.append(dict(filename=path.name, role=role, sha256=sha, size_bytes=size, url=f'{candidate.ARTIFACT_URL}/{path.name}', mirrors=[]))
        files[1].update(extract_subdir='vendor', extracted_tree_sha256=backend_catalog.materialized_tree_sha256(tree, 'vendor'))
        self.entry = dict(id='cuda-test', vendor='cuda', version=self.version, host_abi=self.abi, targets=['sm_86'], files=files)
        self.shared = mock.patch.object(backend_catalog, 'compile_shared_entries', side_effect=lambda args: {'backend-pack-cuda-sm_86.json': self.entry})
        self.shared.start()
        self.addCleanup(self.shared.stop)
        self.pe = mock.patch.object(backend_catalog, 'pe_image_identity', return_value=('a'*64, 6))
        self.pe.start()
        self.addCleanup(self.pe.stop)

    def test_candidate_preserves_signed_public_models_and_is_inert(self):
        result = candidate.generate(self.args)
        catalog = json.loads(result.read_bytes())
        public = json.loads((candidate.ROOT / 'model-registry/catalog.public.json').read_bytes())
        self.assertEqual(catalog['models'], public['models'])
        self.assertEqual(catalog['catalog_url'], candidate.CATALOG_URL)
        self.assertEqual(len(catalog['backends']), 1)
        self.assertEqual(catalog['backends'][0]['activation'], {'state': 'published-inert'})
        self.assertEqual(catalog['backends'][0]['targets'], ['sm_86'])
        self.assertEqual(catalog['backends'][0]['min_cli_version'], self.version)
        self.assertEqual(catalog['backends'][0]['min_driver_api'], '12.8.0')
        self.assertNotIn('execution_approvals', catalog)
        self.assertTrue(all(f['mirrors'] == [] for f in catalog['backends'][0]['files']))
        with self.assertRaises(FileExistsError):
            candidate.generate(self.args)

    def test_v4_fingerprint_uses_surface_not_provenance(self):
        abi = dict(self.abi, schema_version=4, ggml_host_surface_sha256='e' * 64)
        text = ('schema=4\nactivation_policy=local-trial-v2-rescue\ntarget=x86_64-pc-windows-msvc\n'
                f'crt=msvc-md\ntoolchain=msvc-v143\ncompile_flags_sha256={abi["compile_flags_sha256"]}\n'
                'backend_dl=1\nshared=1\nbackend_api_version=1\n'
                f'openasr_ffi_sha256={"c" * 64}\nopenasr_extension_sha256={"d" * 64}\n'
                f'ggml_host_surface_sha256={"e" * 64}\n')
        abi['fingerprint'] = hashlib.sha256(text.encode()).hexdigest()
        self.args.host_abi.write_text(json.dumps(abi))
        plugin = self.args.plugin
        plugin.write_bytes(plugin.read_bytes()[:88] + abi['fingerprint'].encode())
        self.entry['files'][0]['sha256'] = backend_catalog.sha256_size(plugin)[0]
        pack = dict(abi, ggml_revision='f' * 40, ggml_headers_sha256='1' * 64)
        candidate.validate_abi(pack)
        self.entry['host_abi'] = pack
        catalog = json.loads(candidate.generate(self.args).read_bytes())
        self.assertEqual(catalog['backends'][0]['host_abi'], pack)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            candidate.validate_abi(dict(abi, ggml_host_surface_sha256='a' * 64))
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            candidate.validate_abi(dict(self.abi, ggml_revision='f' * 40))

    def test_rejects_wrong_abi_version_target_and_zip(self):
        self.args.version = '0.0.0'
        with self.assertRaises(ValueError): candidate.generate(self.args)
        self.args.version = self.version
        self.entry['targets'] = ['sm_89']
        with self.assertRaises(ValueError): candidate.generate(self.args)
        self.entry['targets'] = ['sm_86']
        self.abi['fingerprint'] = 'f'*64
        with self.assertRaises(ValueError): candidate.generate(self.args)
        self.abi['fingerprint'] = json.loads(self.args.host_abi.read_text())['fingerprint']
        with zipfile.ZipFile(self.args.vendor_archive, 'w') as z:
            z.writestr('cudart64_12.dll', b'different')
        with self.assertRaises(ValueError): candidate.generate(self.args)
        self.assertFalse(self.args.output_directory.exists())

    def test_rejects_missing_or_duplicate_plugin_abi_and_wrong_runtime_set(self):
        original = self.args.plugin.read_bytes()
        for payload in (original[:88], original + self.abi['fingerprint'].encode()):
            self.args.plugin.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, 'fingerprint exactly once'):
                candidate.generate(self.args)
        self.args.plugin.write_bytes(original)
        (self.args.vendor_tree / 'extra.dll').write_bytes(b'extra')
        with zipfile.ZipFile(self.args.vendor_archive, 'a') as z:
            z.writestr('extra.dll', b'extra')
        self.entry['files'][1]['extracted_tree_sha256'] = backend_catalog.materialized_tree_sha256(self.args.vendor_tree, 'vendor')
        with self.assertRaisesRegex(ValueError, 'three root CUDA'):
            candidate.generate(self.args)
        self.assertFalse(self.args.output_directory.exists())

    def test_real_shared_compiler(self):
        import windows_shared_plugin as shared
        self.shared.stop()
        version = self.version
        new_plugin = self.root / f'openasr-{version}-windows-x86_64-cuda-shared-plugin.dll'
        self.args.plugin.rename(new_plugin)
        self.args.plugin = new_plugin
        contract = {'schema_version': 1, 'entries': {
            'CMAKE_BUILD_TYPE': 'Release', 'BUILD_SHARED_LIBS': 'ON',
            'GGML_BACKEND_DL': 'ON', 'OPENASR_VERIFIED_BACKEND_LOADING_ONLY': 'ON',
            'GGML_NATIVE': 'OFF'}, 'compilers': {
                role: {'sha256': '1'*64, 'size_bytes': 1} for role in ('c', 'cxx', 'cuda')}}
        targets = shared.build_targets('cuda', shared.plan('cuda', json.loads(shared.MATRIX.read_bytes())))
        manifest = {'schema_version': 1, 'topology': 'neutral-backend-dl', 'host_abi': self.abi,
                    'providers': {'cuda': True}, 'backend_targets': {'cuda': targets},
                    'build_flags': {'backend_dl': True, 'shared': True, 'verified_backend_loading_only': True},
                    'cmake_contract': contract, 'cmake_contract_sha256': hashlib.sha256(
                        json.dumps(contract, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()}
        self.args.build_manifest.write_text(json.dumps(manifest))
        output = json.loads(candidate.generate(self.args).read_bytes())
        self.assertEqual(output['backends'][0]['targets'], ['sm_86'])
        self.assertEqual(output['backends'][0]['files'][0]['filename'], new_plugin.name)

    def test_rejects_output_in_repository(self):
        self.args.output_directory = candidate.ROOT / 'not-created'
        with self.assertRaises(ValueError): candidate.generate(self.args)


if __name__ == '__main__':
    unittest.main()
