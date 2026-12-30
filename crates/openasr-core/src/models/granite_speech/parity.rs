//! Opt-in comparison of the frontend against reference features.

use std::path::{Path, PathBuf};

use crate::models::parity::{TensorDiff, tensor_diff};

use super::frontend::GraniteSpeechMelFrontend;

const GOLDEN_ROOT_ENV: &str = "OPENASR_GRANITE_SPEECH_GOLDEN_ROOT";
const SAMPLES_ROOT_ENV: &str = "OPENASR_GRANITE_SPEECH_SAMPLES_ROOT";

fn golden_root() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os(GOLDEN_ROOT_ENV)?);
    path.is_dir().then_some(path)
}

fn sample_wav(name: &str) -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os(SAMPLES_ROOT_ENV)?).join(name);
    path.is_file().then_some(path)
}

fn load_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    assert_eq!(&bytes[..6], b"\x93NUMPY", "npy magic");
    let major = bytes[6];
    let header_len = if major == 1 {
        u16::from_le_bytes(bytes[8..10].try_into().unwrap()) as usize
    } else {
        u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize
    };
    let header_start = if major == 1 { 10 } else { 12 };
    let header = std::str::from_utf8(&bytes[header_start..header_start + header_len])
        .expect("npy header utf8");
    assert!(header.contains("'<f4'"), "expected <f4 npy, got {header}");
    assert!(
        header.contains("'fortran_order': False"),
        "expected C order"
    );

    let shape_start = header.find("'shape':").expect("shape key");
    let paren = header[shape_start..].find('(').unwrap() + shape_start;
    let close = header[paren..].find(')').unwrap() + paren;
    let shape: Vec<usize> = header[paren + 1..close]
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .collect();

    let data_start = header_start + header_len;
    let values: Vec<f32> = bytes[data_start..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (shape, values)
}

/// Little-endian `<i8` (int64) npy reader, for `decoder_input_ids.npy`.
fn load_wav_pcm16_mono_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    assert_eq!(&bytes[0..4], b"RIFF", "expected RIFF wav");
    assert_eq!(&bytes[8..12], b"WAVE", "expected WAVE wav");
    // Walk chunks to find "data" (canonical 44-byte header assumed absent
    // any extra chunks, which is what ffmpeg's pcm_s16le writer emits).
    let mut cursor = 12usize;
    let mut data_offset = None;
    let mut data_len = 0usize;
    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_len =
            u32::from_le_bytes(bytes[cursor + 4..cursor + 8].try_into().unwrap()) as usize;
        if chunk_id == b"data" {
            data_offset = Some(cursor + 8);
            data_len = chunk_len;
            break;
        }
        cursor += 8 + chunk_len + (chunk_len % 2);
    }
    let data_offset = data_offset.expect("wav data chunk");
    bytes[data_offset..data_offset + data_len]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes(c.try_into().unwrap()) as f32 / 32768.0)
        .collect()
}

#[test]
fn granite_speech_frontend_parity() {
    let Some(golden) = golden_root() else {
        eprintln!("skip: set {GOLDEN_ROOT_ENV} to a local granite-speech golden dir");
        return;
    };
    let Some(sample_path) = sample_wav("en_short.wav") else {
        eprintln!("skip: set {SAMPLES_ROOT_ENV} to a local granite-speech samples dir");
        return;
    };
    let golden_path = golden.join("en_short_input_features.npy");
    if !golden_path.exists() {
        eprintln!("skip: {golden_path:?} not present");
        return;
    }

    let samples = load_wav_pcm16_mono_f32(&sample_path);
    let frontend = GraniteSpeechMelFrontend::new();
    let (actual, frames) = frontend.extract(&samples).expect("extract");

    let (golden_shape, golden_features) = load_npy_f32(&golden_path);
    assert_eq!(
        golden_shape.len(),
        3,
        "expected (1,T,160), got {golden_shape:?}"
    );
    assert_eq!(frames, golden_shape[1], "frame count mismatch");
    assert_eq!(
        actual.len(),
        golden_features.len(),
        "element count mismatch"
    );

    let TensorDiff {
        max_abs: m,
        mean_abs: mean,
        relative_max: rel,
    } = tensor_diff(&actual, &golden_features);
    println!("== Granite Speech mel frontend parity ==");
    println!("frames {frames}: max {m:.3e}  mean {mean:.3e}  rel {rel:.3e}");

    assert!(
        m < 1.0e-2,
        "input_features max abs diff {m:.3e} exceeds the 1e-2 parity bound"
    );
}
