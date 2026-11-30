use std::hint::black_box;
use std::time::{Duration, Instant};

use half::f16;
use rayon::prelude::*;

use super::*;
use crate::Sampler;
use crate::artifact::Mixer;
use crate::cpu::prefill::{batch_attention, batch_attention_tiled, recurrent_batch};
use crate::lab::{KernelTiming, projection_shape_labels};
use crate::model::{CONV, G_HEADS, HIDDEN, KV_HEADS, LINEAR, Q_HEADS, filled, reserved};
use crate::sampling::{TOP, WINDOW};
use crate::session::SamplingPlan;

const WARMUPS: usize = 2;

impl Cpu {
    /// Scan the packed Q4_K/Q6_K payloads in source order, without copying the
    /// arena or charging for F32 tensors, GGUF metadata, or alignment gaps.
    pub(crate) fn stream(&self, reps: usize) -> Result<(usize, Vec<Duration>), Error> {
        let mut tensors = vec![self.weights.plan.embedding];
        for layer in &self.weights.plan.layers {
            tensors.extend([layer.gate, layer.up, layer.down]);
            match layer.mixer {
                Mixer::Gdn(g) => tensors.extend([g.qkv, g.z, g.alpha, g.beta, g.out]),
                Mixer::Attention(a) => tensors.extend([a.q, a.k, a.v, a.out]),
            }
        }
        tensors.retain(|tensor| matches!(tensor.kind, Kind::Q4 | Kind::Q6));
        tensors.sort_unstable_by_key(|tensor| tensor.offset());
        let bytes = tensors.iter().map(|tensor| tensor.byte_len()).sum();
        let parts: Vec<_> = tensors
            .iter()
            .flat_map(|tensor| self.weights.bytes[tensor.byte_range()].chunks(4 * 1024 * 1024))
            .collect();
        let measured = self.pool.install(|| {
            samples(reps, || {
                let checksum = black_box(parts.as_slice())
                    .par_iter()
                    .map(|part| xor_words(part))
                    .reduce(|| 0, |a, b| a ^ b);
                black_box(checksum);
                Ok(())
            })
        })?;
        Ok((bytes, measured))
    }

    pub(crate) fn kernels(&self, reps: usize) -> Result<Vec<KernelTiming>, Error> {
        let mut timers = Timers {
            reps,
            rows: Vec::new(),
        };
        timers.record("pool_install", "rayon", "empty synchronous install", || {
            black_box(self.pool.install(|| black_box(1usize)));
            Ok(())
        })?;
        self.pool.install(|| {
            let exec = self.fast();
            exec.projection_timings(&mut timers)?;
            exec.head_timings(&mut timers)?;
            exec.recurrence_timings(&mut timers)?;
            exec.attention_timings(&mut timers)
        })?;
        Ok(timers.rows)
    }
}

impl Execution<'_> {
    fn projection_timings(self, timers: &mut Timers) -> Result<(), Error> {
        let layers = &self.cpu.weights.plan.layers;
        let Mixer::Gdn(recurrent) = layers[0].mixer else {
            unreachable!()
        };
        let Mixer::Attention(attention) = layers[3].mixer else {
            unreachable!()
        };
        // The pinned inventory covers all three production projection K widths.
        // Vary N on the same tensor and inputs, not between unrelated layers.
        macro_rules! case {
            ($tensor:expr, $kind:ident, $m:literal, $k:literal) => {{
                let tensor = $tensor;
                assert_eq!((tensor.kind, tensor.rows(), tensor.k()), (Kind::$kind, $m, $k));
                (tensor, projection_shape_labels!($kind, $m, $k; 1, 2, 4, 8, 16, 32))
            }};
        }
        let cases = [
            case!(layers[0].gate, Q4, 3584, 1024),
            case!(recurrent.qkv, Q6, 6144, 1024),
            case!(attention.out, Q4, 1024, 2048),
            case!(layers[3].down, Q4, 1024, 3584),
            case!(layers[0].down, Q6, 1024, 3584),
        ];
        #[cfg(target_arch = "x86_64")]
        let integer = [IntegerDot::avx2(), IntegerDot::vnni()];
        #[cfg(target_arch = "x86_64")]
        let mut pack = BatchPack::default();
        #[cfg(target_arch = "x86_64")]
        if integer[0].is_some() {
            pack.enable(BATCH)?;
        }
        for (tensor, labels) in cases {
            let input = activation(BATCH * tensor.k(), 0x43b0_d7e5)?;
            let mut output = filled("CPU projection probe output", BATCH * tensor.rows(), 0.0)?;
            for (n, shape) in labels {
                let (stage, variant) = if n == 1 {
                    ("matvec", self.dot.variant())
                } else {
                    ("gemm", math_variant(self.math))
                };
                let x = &input[..n * tensor.k()];
                let y = &mut output[..n * tensor.rows()];
                #[cfg(target_arch = "x86_64")]
                if n > 1 && integer[0].is_some() {
                    timers.paired(stage, [variant, "avx2-int8-m4-n4"], shape, |variant| {
                        if variant == 0 {
                            self.project(x, [Projection::new(tensor, y)]);
                        } else {
                            self.project_batch(
                                pack.prepare(x, tensor.k()),
                                [Projection::new(tensor, y)],
                            );
                        }
                        black_box(&*y);
                        Ok(())
                    })?;
                    continue;
                }
                timers.record(stage, variant, shape, || {
                    self.project(x, [Projection::new(tensor, y)]);
                    black_box(&*y);
                    Ok(())
                })?;
                #[cfg(target_arch = "x86_64")]
                if n == 1 {
                    for dot in integer.into_iter().flatten() {
                        let counterpart = if dot.variant() == "avx2-int8" {
                            "f32-paired-with-avx2"
                        } else {
                            "f32-paired-with-vnni"
                        };
                        timers.paired(
                            "matvec",
                            [counterpart, dot.variant()],
                            shape,
                            |variant| {
                                if variant == 0 {
                                    self.project(x, [Projection::new(tensor, y)]);
                                } else {
                                    self.with_integer(Some(dot))
                                        .project(x, [Projection::new(tensor, y)]);
                                }
                                black_box(&*y);
                                Ok(())
                            },
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    fn head_timings(self, timers: &mut Timers) -> Result<(), Error> {
        let tensor = self.cpu.weights.plan.embedding;
        let shape = "Q6_K M=248320 K=1024 N=1";
        let variant = self.dot.variant();
        let projected: [f32; HIDDEN] = std::array::from_fn(|i| signal(i, 0x92d6_8ca2));
        let mut input = [0.0; HIDDEN];
        self.norm(self.cpu.weights.plan.final_norm, &projected, &mut input);
        let mut output = filled("CPU head probe output", tensor.rows(), 0.0)?;
        timers.record("head_logits", variant, shape, || {
            self.project(&input, [Projection::new(tensor, &mut output)]);
            black_box(&output);
            Ok(())
        })?;
        timers.record("head_greedy", variant, shape, || {
            black_box(self.rank::<1>(&input, None, 1).greedy()?);
            Ok(())
        })?;
        let plan = SamplingPlan::new(Sampler::default())?;
        let mut history = History::new(plan)?.expect("default sampling uses history");
        for i in 0..WINDOW {
            history.push((i * 2459 % tensor.rows()) as u32);
        }
        timers.record("head_top20_sample", variant, shape, || {
            black_box(self.rank::<TOP>(&input, Some(&history), TOP).sample(
                plan.settings,
                TOP,
                0,
                0,
            )?);
            Ok(())
        })
    }

    fn recurrence_timings(self, timers: &mut Timers) -> Result<(), Error> {
        let variant = math_variant(self.math);
        let mut qkv = activation(BATCH * CONV, 0xe939_a49c)?;
        // Match the asymmetric Q and K normalization of actual recurrence inputs.
        for token in qkv.chunks_exact_mut(CONV) {
            let (q, k) = token[..2 * LINEAR].split_at_mut(LINEAR);
            for head in q.chunks_exact_mut(G_DIM) {
                let norm = self.math.l2_scale(head) / (G_DIM as f32).sqrt();
                head.iter_mut().for_each(|v| *v *= norm);
            }
            for head in k.chunks_exact_mut(G_DIM) {
                let norm = self.math.l2_scale(head);
                head.iter_mut().for_each(|v| *v *= norm);
            }
        }
        let decay: [_; BATCH * G_HEADS] = std::array::from_fn(|i| 0.83 + 0.01 * (i % 16) as f32);
        let beta: [_; BATCH * G_HEADS] = std::array::from_fn(|i| 0.16 + 0.03 * (i % 23) as f32);
        let mut state = filled("CPU recurrence probe state", LINEAR, StateRow([0.0; G_DIM]))?;
        let mut output = filled("CPU recurrence probe output", BATCH * LINEAR, 0.0)?;
        // Gated Delta Networks (arXiv:2412.06464): Θ(N·H·D²) work,
        // Θ(H·D²) live state, no history-sized state per token.
        for (batch, shape) in [
            (1, "N=1 H=16 K=128 V=128 warm F32 state"),
            (32, "N=32 H=16 K=128 V=128 warm F32 state"),
        ] {
            for (i, row) in state.iter_mut().enumerate() {
                row.0 = std::array::from_fn(|j| 0.02 * signal(i * G_DIM + j, 0x8722_4961));
            }
            let y = &mut output[..batch * LINEAR];
            timers.record("gdn_recurrence", variant, shape, || {
                recurrent_batch(
                    self.math,
                    self.cpu.pool.current_num_threads(),
                    false,
                    &mut state,
                    &qkv[..batch * CONV],
                    [&decay[..batch * G_HEADS], &beta[..batch * G_HEADS]],
                    y,
                );
                black_box((&state, &*y));
                Ok(())
            })?;
        }
        Ok(())
    }

    fn attention_timings(self, timers: &mut Timers) -> Result<(), Error> {
        const STRIDE: usize = 8192 * HEAD;
        let variant = math_variant(self.math);
        let query = activation(BATCH * Q_HEADS * 2 * HEAD, 0x8171_4cea)?;
        let key = half_activation(KV_HEADS * STRIDE, 0xbb12_1e9d)?;
        let value = half_activation(KV_HEADS * STRIDE, 0x9754_2caa)?;
        let mut output = filled("CPU attention probe output", BATCH * Q_HEADS * HEAD, 0.0)?;
        // FlashAttention (arXiv:2205.14135) online reduction, with the executor's
        // split-KV traversal for a single query and no explicit score matrix.
        for (batch, prefix, shape) in [
            (1, 31, "N=1 T=32 Q=8 KV=2 D=256 F16 KV"),
            (1, 511, "N=1 T=512 Q=8 KV=2 D=256 F16 KV"),
            (1, 4095, "N=1 T=4096 Q=8 KV=2 D=256 F16 KV"),
            (1, 8191, "N=1 T=8192 Q=8 KV=2 D=256 F16 KV"),
            (2, 512, "N=2 prefix=512 Q=8 KV=2 D=256 F16 KV"),
            (3, 512, "N=3 prefix=512 Q=8 KV=2 D=256 F16 KV"),
            (4, 512, "N=4 prefix=512 Q=8 KV=2 D=256 F16 KV"),
            (5, 512, "N=5 prefix=512 Q=8 KV=2 D=256 F16 KV"),
            (32, 512, "N=32 prefix=512 Q=8 KV=2 D=256 F16 KV"),
            (32, 4096, "N=32 prefix=4096 Q=8 KV=2 D=256 F16 KV"),
        ] {
            let q = &query[..batch * Q_HEADS * 2 * HEAD];
            let y = &mut output[..batch * Q_HEADS * HEAD];
            if batch == 1 {
                timers.record("attention_gqa", variant, shape, || {
                    batch_attention(self.math, q, &key, &value, STRIDE, prefix, y, true);
                    black_box(&*y);
                    Ok(())
                })?;
            } else {
                timers.paired(
                    "attention_gqa",
                    [variant, "f32-query-tile4"],
                    shape,
                    |variant| {
                        if variant == 0 {
                            batch_attention(self.math, q, &key, &value, STRIDE, prefix, y, false);
                        } else {
                            batch_attention_tiled(self.math, q, &key, &value, STRIDE, prefix, y);
                        }
                        black_box(&*y);
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    }
}

fn math_variant(math: Math) -> &'static str {
    match math {
        Math::Scalar => "scalar-f32",
        #[cfg(target_arch = "x86_64")]
        Math::Avx2 => "avx2-fma",
        #[cfg(target_arch = "aarch64")]
        Math::Neon => "neon",
        Math::Reference => "scalar-f64",
    }
}

fn signal(index: usize, seed: u32) -> f32 {
    let bits = (index as u32 ^ seed).wrapping_mul(0x9e37_79b9);
    ((bits ^ (bits >> 11)) >> 22) as f32 / 512.0 - 1.0
}

fn activation(len: usize, seed: u32) -> Result<Vec<f32>, Error> {
    let mut data = reserved("CPU probe activations", len)?;
    data.extend((0..len).map(|i| signal(i, seed)));
    Ok(data)
}

fn half_activation(len: usize, seed: u32) -> Result<Vec<f16>, Error> {
    let mut data = reserved("CPU probe F16 activations", len)?;
    data.extend((0..len).map(|i| f16::from_f32(signal(i, seed))));
    Ok(data)
}

// Full-payload, vectorizable word reduction. XOR is associative so Rayon can
// split the scan without imposing serialization or a byte-at-a-time checksum.
fn xor_words(bytes: &[u8]) -> u64 {
    let (words, tail) = bytes.as_chunks::<8>();
    let bulk = words
        .iter()
        .fold(0, |acc, word| acc ^ u64::from_ne_bytes(*word));
    let mut last = [0; 8];
    last[..tail.len()].copy_from_slice(tail);
    bulk ^ u64::from_ne_bytes(last)
}

fn samples(
    reps: usize,
    mut operation: impl FnMut() -> Result<(), Error>,
) -> Result<Vec<Duration>, Error> {
    let mut measured = reserved("CPU timing samples", reps)?;
    for _ in 0..WARMUPS {
        operation()?;
    }
    for _ in 0..reps {
        let start = Instant::now();
        operation()?;
        measured.push(start.elapsed());
    }
    Ok(measured)
}

struct Timers {
    reps: usize,
    rows: Vec<KernelTiming>,
}

impl Timers {
    fn record(
        &mut self,
        stage: &'static str,
        variant: &'static str,
        shape: &'static str,
        operation: impl FnMut() -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.rows.push(KernelTiming {
            stage,
            variant,
            shape,
            samples: samples(self.reps, operation)?,
        });
        Ok(())
    }

    fn paired(
        &mut self,
        stage: &'static str,
        variants: [&'static str; 2],
        shape: &'static str,
        mut operation: impl FnMut(usize) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut samples = [
            reserved("CPU timing samples", self.reps)?,
            reserved("CPU timing samples", self.reps)?,
        ];
        for rep in 0..self.reps + WARMUPS {
            for index in [rep % 2, 1 - rep % 2] {
                let before = Instant::now();
                operation(index)?;
                if rep >= WARMUPS {
                    samples[index].push(before.elapsed());
                }
            }
        }
        self.rows
            .extend(
                variants
                    .into_iter()
                    .zip(samples)
                    .map(|(variant, samples)| KernelTiming {
                        stage,
                        variant,
                        shape,
                        samples,
                    }),
            );
        Ok(())
    }
}
