"""Read only numeric counters from one Core diagnostic log, never its text/audio."""

from collections import defaultdict
import re
from statistics import median


# Coarse native_transcribe totals include nested work. Do not sum across keys.
_EVENT = re.compile(r'(?:^|\] )([\w.]+): (.*)')
_FIELD = re.compile(r'\b(stage|duration_ms|total_us|build_us|compute_us|cache_position)=([\w.]+)(?=\s|$)')


def stages(lines):
    times = defaultdict(list)
    for line in lines:
        match = _EVENT.search(line)
        if not match:
            continue
        component, body = match.groups()
        fields = dict(_FIELD.findall(body))
        keys = ['duration_ms', 'total_us']
        name = fields.get('stage')
        if not name and component == 'model_pack_load':
            name = 'load'
        if not name and component == 'openasr_qwen_decode_profile' and 'cache_position' in fields:
            name = 'token'
            keys += ['build_us', 'compute_us']
        if not name:
            continue
        for key in keys:
            if not re.fullmatch(r'\d+(?:\.\d+)?', fields.get(key, '')):
                continue
            suffix = '' if key in ('duration_ms', 'total_us') else '.' + key[:-3]
            ms = float(fields[key]) / (1000 if key.endswith('_us') else 1)
            times[f'{component}.{name}{suffix}'].append(ms)
    return {k: {'samples': len(v), 'median_ms': round(median(v), 4), 'sum_ms': round(sum(v), 4)}
            for k, v in sorted(times.items(), key=lambda pair: -sum(pair[1]))}
