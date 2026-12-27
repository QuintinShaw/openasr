//! Negative compilation fixture: include temporarily from native_matmul.
use super::{EncoderMatmulBuilder, EncoderMatmulOwner};
use crate::ggml_runtime::GgmlCpuGraphRunner;

fn owner_cannot_drop_before_graph_use(owner: EncoderMatmulOwner, runner: &mut GgmlCpuGraphRunner) {
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_2d_f32(32, 1, "input").unwrap();
    let weight = owner.tensor("weight").unwrap();
    let output = graph.mul_mat(weight, input).unwrap();
    drop(owner);
    let _ = graph.compute_output_f32(output, 1);
}

fn no_cross_arena_upload(left: EncoderMatmulOwner, mut right: EncoderMatmulOwner) {
    let tensor = left.tensor("weight").unwrap();
    right.upload(tensor).unwrap();
}

fn prepared_graph_cannot_outlive_owner(owner: EncoderMatmulOwner, runner: &mut GgmlCpuGraphRunner) {
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_2d_f32(32, 1, "input").unwrap();
    let weight = owner.tensor("weight").unwrap();
    let output = graph.mul_mat(weight, input).unwrap();
    graph.set_output(output).unwrap();
    graph
        .prepare_one_shot_outputs_for_upload(&[output])
        .unwrap();
    drop(owner);
    let _ = graph.compute_side_effects();
}

fn builder_cannot_upload_after_its_arena_is_moved(builder: EncoderMatmulBuilder<'_, '_>) {
    drop(builder.arena);
    let _ = builder.finish();
}

fn caller_cannot_drop_runner_after_builder_takes_it(runner: GgmlCpuGraphRunner) {
    let builder = EncoderMatmulBuilder::new(runner, 1024 * 1024).unwrap();
    drop(runner);
    let _ = builder.finish();
}

fn external_arena_cannot_be_passed_to_builder(arena: crate::ggml_runtime::GgmlStaticTensorArena) {
    let _ = EncoderMatmulBuilder::new(arena, 1024 * 1024);
}

fn owner_cannot_drop_while_its_runner_graph_is_live(owner: EncoderMatmulOwner) {
    let mut runner = owner.execution().unwrap();
    let mut graph = runner.start_graph();
    let input = graph.new_tensor_2d_f32(32, 1, "input").unwrap();
    let weight = owner.tensor("weight").unwrap();
    let output = graph.mul_mat(weight, input).unwrap();
    drop(owner);
    let _ = graph.compute_output_f32(output, 1);
}

fn cannot_replace_owner_backend(owner: EncoderMatmulOwner, other: GgmlCpuGraphRunner) {
    let mut execution = owner.execution().unwrap();
    let _old = std::mem::replace(&mut *execution, other);
}
