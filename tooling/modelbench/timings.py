"""Read only numeric counters from one Core diagnostic log, never its text/audio."""

from collections import defaultdict
import re
from statistics import median


# Keep the literal stderr prefixes and their units together. Neither free-form
# component names nor unknown stage values should become keys in the report.
_EVENT = re.compile(r'(?:\[[^\]\r\n]+\] )?(openasr cohere \S+|\S+) ')
_STAGES = {
    'native_transcribe:': ('duration_ms', {
        'inference', 'postprocess', 'model_resolve', 'prepared_sample_attach', 'longform_slice_decode'}),
    'forced_aligner:': ('duration_ms', {'session_load', 'segment_align'}),
    'speaker_attribution:': ('duration_ms', {'diarization', 'identity', 'complete'}),
    'speaker_identity:': ('duration_ms', {'evidence', 'matching'}),
    'external_diarization:': ('duration_ms', {
        'clustering', 'reconstruction', 'complete', 'segmenter', 'firered_vad', 'embedding_plan', 'redimnet_embedding'}),
    'server_boot:': ('duration_ms', {
        'ggml_backend_verify1', 'ggml_backend_lock', 'ggml_backend_verify2', 'ggml_backend_probe',
        'ggml_backend_load', 'ggml_backend', 'host_system', 'validate_listen_security', 'runtime_validate',
        'default_selection_migration', 'tcp_listener_bind', 'router_build', 'tls_self_signed_identity'}),
    'http_transcription:': ('duration_ms', {'upload_ingest', 'decode_normalize', 'admission_wait', 'compute'}),
    'realtime_warmup:': ('duration_ms', {'complete'}),
    'openasr cohere timing:': ('elapsed_ms', {'runtime_preflight', 'prepared_runtime', 'frontend', 'encoder', 'decoder'}),
    'openasr cohere prepared-runtime:': ('elapsed_ms', {'tokenizer', 'frontend_plan', 'weights'}),
    'OPENASR_FIRERED_LLM_PROFILE': ('ms', {'adapter'}),
    'openasr_xasr_profile': ('elapsed_ms', {
        'runtime_checkout', 'encoder_weights', 'device_head_init', 'fbank', 'decode_total', 'greedy', 'encoder_chunk',
        'encoder_graph_runner_init', 'encoder_graph_runner_reuse', 'encoder_embed_graph_build',
        'encoder_embed_graph_compute', 'encoder_embed_graph_total', 'encoder_graph_build', 'encoder_graph_compute',
        'encoder_graph_total', 'encoder_graph_upload', 'resident_upload', 'resident_compute_readback', 'resident_reset'}),
    'openasr_qwen_decode_profile:': ('total_us', {
        'runtime_preflight', 'prepared_runtime_and_execute', 'execute_inner_total', 'validate_prepared_audio_shape',
        'mel_frontend', 'execute_with_runtime_assets_total', 'audio_encoder_actor', 'decode_prompt', 'decode_token_budget',
        'validate_materialized_block_stacks', 'serve_batch_submit', 'decoder_actor_checkout', 'layer_kv_cache_alloc',
        'greedy_decode_loop', 'decode_text_postprocess', 'word_timestamps', 'decode_with_runtime_assets_total',
        'prefill_prompt_resident_token_ids', 'prefill_prompt_resident_bulk', 'prefill_prompt_total',
        'prefill_prompt_bulk_host', 'prefill_prompt_chunked', 'prefill_chunk'}),
}


def _samples(line):
    match = _EVENT.match(line)
    if not match:
        return
    source = match[1]
    body = line[match.end():]
    whisper = source == 'openasr_whisper_ggml_trace'
    if whisper:
        # Exclude token, top-k and tensor traces before reading any detail fields.
        if not re.match(r'stage=(?:encoder_graph|decoder_graph) event=detail status=ok ', body):
            return
    elif source not in _STAGES and source not in ('model_pack_load:', 'openasr_qwen_encoder_profile:'):
        return
    fields = {}
    for token in body.split():
        key, sep, value = token.partition('=')
        if not sep or key in fields:
            return
        fields[key] = value
    if whisper:
        for key in ('graph_build_ms', 'upload_ms', 'compute_ms', 'total_ms'):
            raw = fields.get(key, '')
            if re.fullmatch(r'[0-9]{1,23}', raw):
                yield f"{source}.{fields['stage']}.{key[:-3]}", float(raw)
        return
    if 'stage' in fields:
        if source not in _STAGES or not body.startswith('stage='):
            return
        unit, names = _STAGES[source]
        name = fields['stage']
        if name not in names:
            return
        component = source.removesuffix(':').lower().replace(' ', '_').replace('-', '_')
        counters = {unit: f'{component}.{name}'}
    elif source == 'model_pack_load:' and body.startswith(('pack_content_id=', 'duration_ms=')):
        counters = {'duration_ms': 'model_pack_load.load'}
    elif source == 'openasr_qwen_encoder_profile:' and re.match(r'rows=[0-9]+ ', body):
        counters = {'setup_us': 'openasr_qwen_encoder_profile.setup',
                    'compute_us': 'openasr_qwen_encoder_profile.compute'}
    elif source == 'openasr_qwen_decode_profile:' and re.match(r'cache_position=[0-9]+ ', body):
        counters = {'total_us': 'openasr_qwen_decode_profile.token',
                    'build_us': 'openasr_qwen_decode_profile.token.build',
                    'compute_us': 'openasr_qwen_decode_profile.token.compute'}
    else:
        return
    for key, label in counters.items():
        raw = fields.get(key, '')
        # Rust Duration fits in 26 decimal microsecond digits. Only ms logs use fractions.
        if key.endswith('_us'):
            if re.fullmatch(r'[0-9]{1,26}', raw):
                yield label, float(raw) / 1000
        elif re.fullmatch(r'[0-9]{1,23}(?:\.[0-9]{1,3})?', raw):
            yield label, float(raw)


def stages(lines):
    # Coarse native_transcribe totals include nested work. Do not sum across keys.
    times = defaultdict(list)
    for line in lines:
        for label, ms in _samples(line):
            times[label].append(ms)
    return {k: {'samples': len(v), 'median_ms': round(median(v), 4), 'sum_ms': round(sum(v), 4)}
            for k, v in sorted(times.items(), key=lambda pair: -sum(pair[1]))}
