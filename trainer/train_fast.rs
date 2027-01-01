//! Exact `jw1912/bullet` CUDA trainer for `FastNet = PairwiseNet<128, 1>`.
//! Output matches `crates/engine/src/nnue.rs` byte-for-byte (`198,928` bytes).
//! Fits 100% inside Skylake `256 KB` L2 cache AND embeds cleanly in browser WASM SIMD128.

use bullet_lib::{
    game::{inputs::Chess768, outputs::MaterialCount},
    nn::optimiser::{AdamW, AdamWParams},
    trainer::{
        save::SavedFormat,
        schedule::{lr, wdl, TrainingSchedule, TrainingSteps},
        settings::LocalSettings,
    },
    value::{loader::DirectSequentialDataLoader, ValueTrainerBuilder},
};

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

fn main() {
    let data_path = env_or("DATA_PATH", "data/train.data");
    let out_dir = env_or("OUT_DIR", "checkpoints_fast");
    let superbatches: usize = env_or("SUPERBATCHES", "80").parse().expect("SUPERBATCHES");
    let wdl_weight: f32 = env_or("WDL_WEIGHT", "0.35").parse().expect("WDL_WEIGHT");
    let initial_lr: f32 = env_or("INITIAL_LR", "0.002").parse().expect("INITIAL_LR");
    let final_lr: f32 = initial_lr * 0.3f32.powi(5);
    let hl_size = 128;
    const NUM_OUTPUT_BUCKETS: usize = 8;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            SavedFormat::id("l1w").transpose().round().quantise::<i16>(64),
            SavedFormat::id("l1b").round().quantise::<i16>(255 * 64),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", 768, hl_size);
            let l1 = builder.new_affine("l1", hl_size, NUM_OUTPUT_BUCKETS);

            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden =
                ft(stm_inputs, 0, hl_size / 2) * ft(stm_inputs, hl_size / 2, hl_size);
            let ntm_hidden =
                ft(ntm_inputs, 0, hl_size / 2) * ft(ntm_inputs, hl_size / 2, hl_size);

            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    let l0_clip = AdamWParams {
        max_weight: 0.99,
        min_weight: -0.99,
        ..Default::default()
    };
    let l1_clip = AdamWParams {
        max_weight: 1.98,
        min_weight: -1.98,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);

    let schedule = TrainingSchedule {
        net_id: "nnue_fast".to_string(),
        eval_scale: 400.0,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch: 1,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_weight },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: superbatches,
        },
        save_rate: 20,
    };

    let settings = LocalSettings {
        threads: 4,
        test_set: None,
        output_directory: &out_dir,
        batch_queue_size: 32,
    };

    let dataloader = DirectSequentialDataLoader::new(&[data_path.as_str()]);
    trainer.run(&schedule, &settings, &dataloader);
}
