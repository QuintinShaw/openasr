//! Test-only comparisons for dense, finite activations (not masked logits).

#[derive(Debug)]
pub(super) struct TensorDiff {
    pub max_abs: f32,
    pub mean_abs: f32,
    pub relative_max: f32,
}

#[track_caller]
pub(super) fn tensor_diff(actual: &[f32], expected: &[f32]) -> TensorDiff {
    assert_eq!(actual.len(), expected.len(), "tensor length mismatch");
    assert!(!actual.is_empty(), "empty parity tensor");
    let mut max_abs = 0.0_f32;
    let mut sum = 0.0_f64;
    let mut scale = 0.0_f32;
    for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        // f32::max ignores a single NaN. Check before reducing; this also
        // catches subtraction overflow and matching infinities.
        let error = (a - e).abs();
        assert!(
            error.is_finite(),
            "non-finite parity error at index {index}"
        );
        max_abs = max_abs.max(error);
        sum += f64::from(error);
        scale = scale.max(e.abs());
    }
    TensorDiff {
        max_abs,
        mean_abs: (sum / actual.len() as f64) as f32,
        relative_max: if scale > 0.0 {
            max_abs / scale
        } else {
            max_abs
        },
    }
}

#[test]
fn scale_uses_reference_peak_and_falls_back_to_absolute_error() {
    let diff = tensor_diff(&[-3.0, 2.0], &[-4.0, 2.0]);
    assert_eq!(diff.max_abs, 1.0);
    assert_eq!(diff.mean_abs, 0.5);
    assert_eq!(diff.relative_max, 0.25);
    assert_eq!(tensor_diff(&[2.0], &[0.0]).relative_max, 2.0);
}

#[test]
fn non_finite_errors_cannot_disappear_in_a_maximum() {
    for (a, e) in [
        (f32::NAN, 0.0),
        (0.0, f32::NAN),
        (f32::INFINITY, f32::INFINITY),
        (0.0, f32::NEG_INFINITY),
        (f32::MAX, -f32::MAX),
    ] {
        assert!(std::panic::catch_unwind(|| tensor_diff(&[1.0, a, 2.0], &[1.0, e, 2.0])).is_err());
    }
}

#[test]
#[should_panic(expected = "empty parity tensor")]
fn empty_tensors_are_not_evidence() {
    tensor_diff(&[], &[]);
}

#[test]
#[should_panic(expected = "tensor length mismatch")]
fn mismatched_lengths_are_not_truncated() {
    tensor_diff(&[1.0], &[1.0, 2.0]);
}
