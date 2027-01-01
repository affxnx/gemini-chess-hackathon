//! Exact `jw1912/bullet` CUDA multi-layer trainer for `BigNet::Deep4L = DeepNet<1024, 10>`.
//! Matches `crates/engine/src/nnue.rs` (`DeepNet<1024, 10>`) byte-for-byte
//! (`15,880,736` bytes raw / `15,880,768` bytes 64B-padded Bullet `quantised.bin`).
//!
//! Architecture:
//!   `768x10hm (l0f factoriser merged) -> 1024 Pairwise CReLU -> 16 (i8, Q=64) -> 32 (f32 SCReLU) -> 1 (x8)`
//!
//! Environment variables:
//!   DATA_PATH      path to decompressed 32-byte `.bullet` / `.data` file
//!   OUT_DIR        output directory for checkpoints and final raw `.bin`
//!   SUPERBATCHES   default 400 (increase to 640-800 for peak long-game strength)
//!   WDL_WEIGHT     default 0.35 (low-WDL distillation avoids noisy outcome overfitting)
//!   INITIAL_LR     default 0.001

use bullet_lib::{
    game::{
        inputs::{get_num_buckets, ChessBucketsMirrored},
        outputs::MaterialCount,
    },
    nn::{
        optimiser::{AdamW, AdamWParams},
        InitSettings, Shape,
    },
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
    let out_dir = env_or("OUT_DIR", "checkpoints_deep");
    let superbatches: usize = env_or("SUPERBATCHES", "400").parse().expect("SUPERBATCHES");
    let wdl_weight: f32 = env_or("WDL_WEIGHT", "0.35").parse().expect("WDL_WEIGHT");
    let initial_lr: f32 = env_or("INITIAL_LR", "0.001").parse().expect("INITIAL_LR");
    let final_lr: f32 = initial_lr * 0.3f32.powi(5);
    let hl_size = 1024;
    let l2 = 16;
    const NUM_OUTPUT_BUCKETS: usize = 8;

    #[rustfmt::skip]
    const BUCKET_LAYOUT: [usize; 32] = [
        0, 1, 2, 3,
        4, 4, 5, 5,
        6, 6, 6, 6,
        7, 7, 7, 7,
        8, 8, 8, 8,
        8, 8, 8, 8,
        9, 9, 9, 9,
        9, 9, 9, 9,
    ];
    const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            // Merge factoriser `l0f` into each king bucket before quantising to i16 (QA=255).
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights
                        .into_iter()
                        .zip(factoriser)
                        .map(|(a, b)| a + b)
                        .collect()
                })
                .round()
                .quantise::<i16>(255),
            SavedFormat::id("l0b").round().quantise::<i16>(255),
            // Row-major [bucket][out_j: 0..16][in_i: 0..1024] i8 (Q1=64).
            SavedFormat::id("l1w").transpose().round().quantise::<i8>(64),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0f = builder.new_weights("l0f", Shape::new(hl_size, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, hl_size);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(NUM_INPUT_BUCKETS);

            let l1 = builder.new_affine("l1", hl_size, NUM_OUTPUT_BUCKETS * l2);
            let l2_layer = builder.new_affine("l2", l2, NUM_OUTPUT_BUCKETS * 32);
            let l3 = builder.new_affine("l3", 32, NUM_OUTPUT_BUCKETS);

            // Pairwise CReLU: 1024 -> 512 pairwise products per perspective (1024 total into l1).
            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden =
                ft(stm_inputs, 0, hl_size / 2) * ft(stm_inputs, hl_size / 2, hl_size);
            let ntm_hidden =
                ft(ntm_inputs, 0, hl_size / 2) * ft(ntm_inputs, hl_size / 2, hl_size);

            let hl1 = stm_hidden.concat(ntm_hidden);
            let hl2 = l1.forward(hl1).select(output_buckets).screlu();
            let hl3 = l2_layer.forward(hl2).select(output_buckets).screlu();
            l3.forward(hl3).select(output_buckets)
        });

    let l0_clip = AdamWParams {
        max_weight: 0.99,
        min_weight: -0.99,
        ..Default::default()
    };
    // Strict [-1.98, 1.98] guarantees quantized |l1w_i8| <= 127 (zero i8 export overflow).
    let l1_clip = AdamWParams {
        max_weight: 1.98,
        min_weight: -1.98,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);
    trainer.optimiser.set_params_for_weight("l0f", l0_clip);
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);

    let schedule = TrainingSchedule {
        net_id: "nnue_big_deep".to_string(),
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
        save_rate: 40,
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
