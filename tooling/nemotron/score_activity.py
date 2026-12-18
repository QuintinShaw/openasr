"""Score local eight-channel f32 probabilities against a single recording's RTTM."""

import argparse
import math
from pathlib import Path

import numpy as np


def reference(path, recording, offset, frames):
    speakers = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if not fields or fields[0] != "SPEAKER" or fields[1] != recording:
            continue
        start = float(fields[3]) - offset
        end = start + float(fields[4])
        first = max(0, math.ceil(start * 100 - 0.5))
        last = min(frames, math.ceil(end * 100 - 0.5))
        if first < last:
            if fields[7] not in speakers:
                speakers[fields[7]] = np.zeros(frames, dtype=bool)
            speakers[fields[7]][first:last] = True
    if not speakers:
        raise ValueError("no reference speech for the selected recording and interval")
    return np.stack(list(speakers.values()), axis=1)


def score(ref, probabilities):
    if probabilities.shape != (len(ref), 8):
        raise ValueError("expected eight channels per frame")
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("invalid activity probabilities")
    hyp = probabilities > 0.5
    # A single mapping for the entire recording, including overlap. The mask
    # tracks assigned output channels, so even a reference with >8 speakers
    # cannot get extra credit by changing channel identities between blocks.
    best = {0: 0}
    for row in ref.astype(np.int64).T @ hyp:
        updated = best.copy()
        for used, value in best.items():
            for i, gain in enumerate(row):
                combined = used | (1 << i)
                if combined != used:
                    updated[combined] = max(updated.get(combined, 0), value + int(gain))
        best = updated
    actual, predicted = ref.sum(axis=1), hyp.sum(axis=1)
    total = int(actual.sum())
    if not total:
        raise ValueError("DER is undefined for silence")
    miss = int(np.maximum(actual - predicted, 0).sum())
    false_alarm = int(np.maximum(predicted - actual, 0).sum())
    confusion = int(np.minimum(actual, predicted).sum()) - max(best.values())
    return dict(reference_s=total / 100, missed_s=miss / 100, false_alarm_s=false_alarm / 100,
                confusion_s=confusion / 100, predicted_speakers=int(hyp.any(axis=0).sum()),
                der=(miss + false_alarm + confusion) / total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probabilities", type=Path)
    parser.add_argument("rttm", type=Path)
    parser.add_argument("recording")
    parser.add_argument("--offset", type=float, default=0)
    args = parser.parse_args()
    scores = np.fromfile(args.probabilities, dtype="<f4").reshape(-1, 8)
    print(score(reference(args.rttm, args.recording, args.offset, len(scores)), scores))
