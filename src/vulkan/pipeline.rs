use std::sync::Arc;

use ash::vk;

use super::device::Device;
use super::submit::barrier;
use crate::Error;

struct ShaderCode {
    name: &'static str,
    words: &'static [u32],
    requires: Requirements,
}

struct Requirements {
    packed_dot: bool,
    #[cfg(any(test, feature = "lab"))]
    projection_subgroup: bool,
    #[cfg(any(test, feature = "lab"))]
    full_subgroups: bool,
}

impl Requirements {
    const BASE: Self = Self {
        packed_dot: false,
        #[cfg(any(test, feature = "lab"))]
        projection_subgroup: false,
        #[cfg(any(test, feature = "lab"))]
        full_subgroups: false,
    };
}

const fn checked_spirv(words: &[u32]) -> &[u32] {
    assert!(words.len() >= 5, "truncated SPIR-V header");
    assert!(words[0] == 0x0723_0203, "invalid SPIR-V magic");
    // Match the shader build target, which avoids the SPIR-V 1.6 LocalSizeId path.
    assert!(words[1] == 0x0001_0500, "expected SPIR-V 1.5");
    assert!(words[4] == 0, "unsupported SPIR-V instruction schema");
    words
}

macro_rules! shaders {
    ($($(#[$attr:meta])* $variant:ident => $name:literal $([$($feature:ident),+])?),+ $(,)?) => {
        #[derive(Clone, Copy)]
        #[repr(usize)]
        pub(super) enum Shader { $($(#[$attr])* $variant),+ }
        static SHADERS: &[ShaderCode] = &[$(
            $(#[$attr])*
            {
                const LEN: usize = include_bytes!(concat!("../../shaders/spv/", $name, ".spv")).len();
                // SAFETY: Neither array has padding and all u32 bit patterns are valid.
                // transmute enforces equal sizes at compile time. The crate only
                // supports little-endian hosts, so the byte order already matches.
                static WORDS: [u32; LEN / size_of::<u32>()] = unsafe {
                    std::mem::transmute(*include_bytes!(concat!("../../shaders/spv/", $name, ".spv")))
                };
                ShaderCode {
                    name: $name,
                    words: checked_spirv(&WORDS),
                    requires: Requirements { $($($feature: true,)+)? ..Requirements::BASE },
                }
            }
        ),+];

        #[cfg(feature = "lab")]
        impl Shader {
            pub(super) fn name(self) -> &'static str {
                SHADERS[self as usize].name
            }
        }
    };
}

shaders! {
    Embed => "embed", Norm => "norm", Project => "project", ProjectBatch => "project_batch",
    Element => "element", Control => "control", GdnPrepare => "gdn_prepare", GdnRecur => "gdn_recur",
    GdnGate => "gdn_gate", AttnKv => "attn_kv", AttnQuery => "attn_query", Attention => "attention",
    AttentionMerge => "attention_merge", Head => "head", HeadMerge => "head_merge", Sample => "sample",
    RankLogits => "rank_logits",
    #[cfg(feature = "lab")]
    SampleLab => "sample_lab",
    #[cfg(feature = "lab")]
    StreamLab => "stream_lab",
    #[cfg(feature = "lab")]
    ProjectSubgroupLab => "project_subgroup_lab" [projection_subgroup],
    #[cfg(feature = "lab")]
    HeadSubgroupLab => "head_subgroup_lab" [full_subgroups],
    #[cfg(feature = "lab")]
    GdnPrepareLogLab => "gdn_prepare_log_lab",
    #[cfg(feature = "lab")]
    GdnTriCoeffLab => "gdn_tri_coeff_lab",
    #[cfg(feature = "lab")]
    GdnTriSolveLab => "gdn_tri_solve_lab",
    ActivationPack => "activation_pack" [packed_dot],
    ProjectPackedDot => "project_packed_dot" [packed_dot],
    ProjectBatchPackedDot => "project_batch_packed_dot" [packed_dot],
    HeadPackedDot => "head_packed_dot" [packed_dot],
    #[cfg(feature = "lab")]
    ResidualNormLab => "residual_norm_lab",
    #[cfg(feature = "lab")]
    GatedActivationPackLab => "gated_activation_pack_lab" [packed_dot],
    #[cfg(feature = "lab")]
    HeadPackedShuffleLab => "head_packed_shuffle_lab" [packed_dot, full_subgroups],
    #[cfg(feature = "lab")]
    HeadPackedBlockLab => "head_packed_block_lab" [packed_dot],
    #[cfg(feature = "lab")]
    HeadPackedBlockShuffleLab => "head_packed_block_shuffle_lab" [packed_dot, full_subgroups],
    #[cfg(feature = "lab")]
    HeadF32BlockLab => "head_f32_block_lab",
    #[cfg(feature = "lab")]
    EmbedBlockLab => "embed_block_lab",
}

const SHADER_COUNT: usize = SHADERS.len();

#[repr(C)]
struct Push {
    weights: u64,
    arena: u64,
    control: u64,
    args: [u32; 26],
}

const _: () = {
    assert!(std::mem::size_of::<Push>() == 128);
    assert!(std::mem::offset_of!(Push, weights) == 0);
    assert!(std::mem::offset_of!(Push, arena) == 8);
    assert!(std::mem::offset_of!(Push, control) == 16);
    assert!(std::mem::offset_of!(Push, args) == 24);
};

pub(super) struct Pipelines {
    device: Arc<Device>,
    layout: vk::PipelineLayout,
    handles: [vk::Pipeline; SHADER_COUNT],
}

struct ShaderModules<'a> {
    device: &'a ash::Device,
    handles: [vk::ShaderModule; SHADER_COUNT],
}

impl Drop for ShaderModules<'_> {
    fn drop(&mut self) {
        for &module in &self.handles {
            if module != vk::ShaderModule::null() {
                unsafe { self.device.destroy_shader_module(module, None) };
            }
        }
    }
}

impl Pipelines {
    pub(super) fn new(device: &Arc<Device>) -> Result<Self, Error> {
        Self::build(device, |_| true)
    }

    #[cfg(feature = "lab")]
    pub(super) fn sampling_probe(device: &Arc<Device>) -> Result<Self, Error> {
        use Shader::*;
        let needed = [
            Head, RankLogits, HeadMerge, Sample, SampleLab, Embed, Control,
        ];
        Self::build(device, |index| {
            needed.iter().any(|shader| *shader as usize == index)
        })
    }

    fn build(device: &Arc<Device>, requested: impl Fn(usize) -> bool) -> Result<Self, Error> {
        let raw = &device.raw;
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(128)];
        let layout = vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges);
        let layout = device.check(
            unsafe { raw.create_pipeline_layout(&layout, None) },
            "create fixed pipeline layout",
        )?;
        let mut this = Self {
            device: Arc::clone(device),
            layout,
            handles: [vk::Pipeline::null(); SHADER_COUNT],
        };
        let mut modules = ShaderModules {
            device: raw,
            handles: [vk::ShaderModule::null(); SHADER_COUNT],
        };
        let mut infos = [vk::ComputePipelineCreateInfo::default(); SHADER_COUNT];
        let mut slots = [0; SHADER_COUNT];
        let mut count = 0;
        for (
            index,
            ShaderCode {
                name,
                words,
                requires,
                ..
            },
        ) in SHADERS.iter().enumerate()
        {
            let available = !requires.packed_dot || device.packed_dot;
            #[cfg(feature = "lab")]
            let available = available
                && (!requires.projection_subgroup || device.subgroup_projection)
                && (!requires.full_subgroups || device.subgroup_head);
            if !available || !requested(index) {
                continue;
            }
            let create = vk::ShaderModuleCreateInfo::default().code(words);
            let module = device.check(unsafe { raw.create_shader_module(&create, None) }, name)?;
            modules.handles[count] = module;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            #[cfg(feature = "lab")]
            let stage = if requires.full_subgroups {
                stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            } else {
                stage
            };
            infos[count] = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout);
            slots[count] = index;
            count += 1;
        }

        // Submit the dense set of supported stages. Shader modules stay alive
        // through the call, and partial results are owned even on failure.
        debug_assert_ne!(count, 0);
        let mut created = [vk::Pipeline::null(); SHADER_COUNT];
        let result = unsafe {
            (raw.fp_v1_0().create_compute_pipelines)(
                raw.handle(),
                vk::PipelineCache::null(),
                count as u32,
                infos.as_ptr(),
                std::ptr::null(),
                created.as_mut_ptr(),
            )
        };
        for (&slot, pipeline) in slots[..count].iter().zip(created) {
            this.handles[slot] = pipeline;
        }
        if result != vk::Result::SUCCESS {
            return device.check(Err(result), "create compute pipelines");
        }
        drop(modules);
        device.check_health()?;
        Ok(this)
    }
}

impl Drop for Pipelines {
    fn drop(&mut self) {
        unsafe {
            for &pipeline in &self.handles {
                if pipeline != vk::Pipeline::null() {
                    self.device.raw.destroy_pipeline(pipeline, None);
                }
            }
            self.device.raw.destroy_pipeline_layout(self.layout, None);
        }
    }
}

pub(super) struct Recorder<'a> {
    pipelines: &'a Pipelines,
    cmd: vk::CommandBuffer,
    addresses: [u64; 3],
    #[cfg(feature = "lab")]
    pub(super) force_sampler: bool,
    #[cfg(feature = "lab")]
    pub(super) capture: Option<super::trace::Target>,
    #[cfg(feature = "lab")]
    pub(super) profile: Option<&'a super::bench::DispatchProfile<'a>>,
}

impl<'a> Recorder<'a> {
    pub(super) fn new(
        pipelines: &'a Pipelines,
        cmd: vk::CommandBuffer,
        addresses: [u64; 3],
    ) -> Self {
        Self {
            pipelines,
            cmd,
            addresses,
            #[cfg(feature = "lab")]
            force_sampler: false,
            #[cfg(feature = "lab")]
            capture: None,
            #[cfg(feature = "lab")]
            profile: None,
        }
    }

    pub(super) fn dispatch(&self, shader: Shader, args: [u32; 26], groups: [u32; 3]) {
        #[cfg(feature = "lab")]
        let shader = if self.force_sampler && matches!(shader, Shader::Sample) {
            Shader::SampleLab
        } else {
            shader
        };
        let [weights, arena, control] = self.addresses;
        let push = Push {
            weights,
            arena,
            control,
            args,
        };
        let raw = &self.pipelines.device.raw;
        let pipeline = self.pipelines.handles[shader as usize];
        debug_assert_ne!(pipeline, vk::Pipeline::null());
        debug_assert!(
            groups
                .into_iter()
                .zip(self.pipelines.device.limits.max_compute_work_group_count)
                .all(|(g, limit)| g > 0 && g <= limit)
        );
        // Push consists entirely of initialized scalar fields and has no padding.
        let bytes = unsafe { std::slice::from_raw_parts((&raw const push).cast::<u8>(), 128) };
        unsafe {
            raw.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            raw.cmd_push_constants(
                self.cmd,
                self.pipelines.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            raw.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);
        }
        #[cfg(feature = "lab")]
        if let Some(profile) = self.profile {
            profile.dispatch(self.cmd, shader, args, groups);
        }
    }

    pub(super) fn compute_barrier(&self) {
        barrier(
            &self.pipelines.device,
            self.cmd,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_WRITE,
            vk::PipelineStageFlags2::COMPUTE_SHADER,
            vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE,
        );
    }

    #[cfg(feature = "lab")]
    pub(super) fn layer_trace(&self, layer: usize, hidden: u32, recurrent: Option<u32>) {
        if let Some(capture) = &self.capture {
            capture.record(&self.pipelines.device, self.cmd, layer, hidden, recurrent);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "expected SPIR-V 1.5")]
    fn shader_embedding_rejects_a_different_spirv_version() {
        checked_spirv(&[0x0723_0203, 0x0001_0600, 0, 1, 0]);
    }

    #[test]
    fn packaged_shaders_have_static_sizes_and_push_abi() {
        for &ShaderCode {
            name,
            words,
            ref requires,
        } in SHADERS
        {
            let mut offsets = Vec::new();
            let mut names = Vec::new();
            let mut structs = Vec::new();
            let mut push_types = Vec::new();
            let mut word_arrays = Vec::new();
            let mut i = 5;
            while i < words.len() {
                let op = words[i] as u16;
                let n = (words[i] >> 16) as usize;
                assert!(n != 0 && n <= words.len() - i, "instruction size in {name}");
                let args = &words[i + 1..i + n];
                match op {
                    6 => names.push((
                        args[0],
                        args[1],
                        args[2..]
                            .iter()
                            .flat_map(|n| n.to_le_bytes())
                            .take_while(|&b| b != 0)
                            .collect::<Vec<_>>(),
                    )),
                    30 => structs.push((args[0], &args[1..])), // TypeStruct
                    32 if args[1] == 9 => push_types.push(args[2]), // TypePointer PushConstant
                    71 if n == 4 && args[1..] == [6, 4] => word_arrays.push(args[0]), // ArrayStride 4
                    17 => assert!(
                        matches!(args[0], 1 | 5347)
                            || (requires.projection_subgroup && matches!(args[0], 61 | 63))
                            || (requires.full_subgroups && matches!(args[0], 61 | 65))
                            || (requires.packed_dot && matches!(args[0], 6018 | 6019)),
                        "capability in {name}"
                    ),
                    331 => panic!("execution mode by ID in {name}"),
                    72 if n == 5 && args[2] == 35 => offsets.push((args[0], args[1], args[3])), // MemberDecorate Offset
                    _ => {}
                }
                i += n;
            }
            // -Os legally removes unused members and renumbers the others,
            // but their declared offsets remain fixed by the host ABI.
            let command = names
                .iter()
                .find(|(ty, _, field)| push_types.contains(ty) && field == b"a")
                .unwrap()
                .0;
            let members = structs.iter().find(|(ty, _)| *ty == command).unwrap().1;
            for (member, ty) in members.iter().enumerate() {
                let member = member as u32;
                let field = &names
                    .iter()
                    .find(|(id, n, _)| *id == command && *n == member)
                    .unwrap()
                    .2;
                let offset = match field.as_slice() {
                    b"weights" => 0,
                    b"arena" => 8,
                    b"control" => 16,
                    b"a" => {
                        assert!(word_arrays.contains(ty), "argument array stride for {name}");
                        24
                    }
                    _ => panic!("unknown push member {:?} in {name}", field),
                };
                assert!(
                    offsets.contains(&(command, member, offset)),
                    "push offset for {name}"
                );
            }
        }
    }
}
