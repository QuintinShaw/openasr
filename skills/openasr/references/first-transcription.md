# Transcribe one local recording

Use the same absolute executable path that printed this guide wherever an
example says `openasr`. Use absolute input and output paths. Choose a new
output file unless the user requested replacement. Until network use is approved, set
`OPENASR_OFFLINE=1` in the command environment for discovery and execution,
including when the user has configured a remote catalog. A custom remote
catalog needs a previously verified local cache for exact offline lookup.

1. Run `openasr list --json`. It returns an array of installed packs; an
   empty store returns `[]`. Each record includes `model_id`, `pull` (the
   installed quantized reference), and `path`.
2. For an installed candidate, run `openasr show MODEL_ID --json` using
   its exact `model_id`. Check `kind` is `asr-model` and check `languages`
   against the recording. Honor the user's model choice. Use `pull` from
   the installed row as the transcription model, so the installed quant is
   selected. Omit a language hint unless the model supports setting it.
   A catalog hit does not imply installation. For a user-supplied local
   `.oasr` outside the catalog, use `openasr show /path/to/file.oasr` and
   `transcribe --model-pack /path/to/file.oasr` with the matching model ID.
3. If no suitable pack is installed, use `openasr search QUERY` for
   discovery (omit QUERY to browse). If the user wants help choosing a model,
   `openasr recommend --language en --json` checks available memory and the
   local catalog. Substitute the recording's language code. Estimates are
   advisory. Preserve the user's explicit choices. Inspect the exact ID with
   `openasr show MODEL_ID --json`. If `update_required_to` names a version,
   explain the minimum required by this pack before choosing an upgrade or
   another model. For an installable quant, show its `pull`, `size_bytes`,
   and the license. If `requires_license_acceptance` is true, show the
   `license_url` and obtain explicit license acceptance as well as download
   consent before using `--accept-license`. A registry-only card with no
   catalog quant is insufficient to plan a download.
   - When offline, a user-supplied pack can run directly as above.
     If no pack is available, report the missing pack and stop.
     If the user asks to install their local pack, keep
     `OPENASR_OFFLINE=1` and use `openasr pull REF --from /path/to/model.oasr`.
     The exact bytes must match the verified catalog entry.
   - For an approved download, run `openasr pull REF` for the agreed quant
     with network access limited to that command. List again offline.
     On exit 4 inspect the reported reason. The selected model
     or a capability may be missing, or a license may require acceptance.
     Recheck inventory and permissions. Never retry with automatic consent.
4. For a request to distinguish speakers, check the installed inventory for
   `redimnet2-b6-cn` and `pyannote-segmentation-3.0`. These are the default
   external diarization capability packs; an ASR pack with native diarization
   may not need both. Some ASR models also require
   `qwen3-forced-aligner-0.6b` for speaker attribution. An offline attempt
   reports missing required packs; do not install optional packs preemptively.
   Inspect each required missing pack with `openasr show ID --json`, including
   its pull reference, size and license. Obtain download consent for each
   required missing pack and separate license
   acceptance where required. Install approved packs with `openasr pull REF`
   (and `--accept-license` only after acceptance), then return to offline mode.
   A local approved pack can instead use `pull REF --from /path/to/pack.oasr`
   offline. Do not infer download consent from the request to transcribe.
   With no approval, run offline only; if a required pack is missing, report
   the CLI error and stop rather than silently dropping speaker labels.

5. Run once, substituting the installed reference and paths:

   ```sh
   openasr transcribe "/absolute/path/recording.wav" --model "MODEL:QUANT" --offline -f verbose_json -o "/absolute/path/transcript.json"
   ```

   For speaker separation, use:

   ```sh
   openasr transcribe "/absolute/path/recording.wav" --model "MODEL:QUANT" --diarize --offline -f verbose_json -o "/absolute/path/transcript.json"
   ```

   For a speaker-labelled document and subtitles, produce all requested
   files in one pass. Use a **new directory** for `-o` with repeated `-f`,
   even for a single recording:

   ```sh
   openasr transcribe "/absolute/path/recording.wav" --model "MODEL:QUANT" --diarize --offline -f markdown -f srt -f verbose_json -o "/absolute/path/transcripts"
   ```

   Read `recording.wav.md`, `recording.wav.srt` and `recording.wav.verbose.json`
   there. Markdown groups speech by speaker. Use SRT or JSON for timecodes.
   Subtitle export requires the forced aligner. If it is unavailable, ask
   before downloading it or omitting subtitles.

   Leave the command running while models load. The first run may be quiet
   for a while, especially with alignment. Check the exit status before
   starting another copy.

   Add `--speakers N` only when the user knows the exact count. It forces
   clustering to that count. Do not
   use `-y` or remove `--offline` to bypass a missing dependency.

6. Read the output file. Check `text`, `segments`, and any `truncated`
   entries. When present, report the affected slice or coverage limit.
   Check `timeline_quality` and `timeline_degraded_reason` before citing
   times. Cite text and start/end from the same segment; a segment span
   does not locate each word. If there is no speech or usable timing, say
   so. Return the file path and the requested excerpts or summary. Keep
   anonymous speaker labels unless the user supplies identities. For a
   diarized request, inspect each segment's `speaker` and `speaker_label`;
   if labels are missing or only one is present, report that outcome rather
   than inventing speakers. Labels are session-relative, not verified names;
   review uncertain turns against the recording. Return the JSON file with
   the requested speaker-labelled transcript. Subtitle export may require
   a separate aligner pack; see `openasr skill workflows`.

Use `openasr skill devices` for several files, measured device selection and
Windows GPU plugins. Use `openasr skill workflows` for alignment, subtitles
and live capture. Use `openasr skill http` for the local HTTP interface.
