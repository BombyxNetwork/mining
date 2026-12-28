use std::ffi::c_void;
use std::mem::size_of_val;
use std::ptr::NonNull;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::sel;
use objc2_foundation::NSString;
use objc2_metal::*;

use crate::{Buffer, Device, HalfMatrix, Library, Pipeline, Result, Weights, check, grid};

const HIDDEN: usize = 1024;
const INTERMEDIATE: usize = 3584;
const LIN_QKV_DIM: usize = 6144;
const LIN_VAL_DIM: usize = 2048;
const ATTN_KV_DIM: usize = 512;
const VOCAB: usize = 248_320;

pub struct FloatBuf {
    pub(crate) buf: Buffer,
    len: usize,
}

// SAFETY: shared buffer is only accessed by CPU outside GPU command execution.
unsafe impl Send for FloatBuf {}
unsafe impl Sync for FloatBuf {}

impl FloatBuf {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[f32] {
        // SAFETY: shared buffer holds at least `len` f32 elements.
        unsafe { std::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<f32>(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: exclusive `&mut self` guarantees no concurrent access; buffer holds at least `len` f32 elements.
        unsafe { std::slice::from_raw_parts_mut(self.buf.contents().as_ptr().cast::<f32>(), self.len) }
    }
}

pub struct Int7WeightRef<'a> {
    pub w: &'a Weights,
    pub scale: &'a FloatBuf,
}

pub enum MixerLayerRef<'a> {
    Linear {
        qkv: Int7WeightRef<'a>,
        z: Int7WeightRef<'a>,
        out: Int7WeightRef<'a>,
        a: &'a FloatBuf,
        b: &'a FloatBuf,
        conv: &'a FloatBuf,
        a_log: &'a FloatBuf,
        dt_bias: &'a FloatBuf,
        norm: &'a FloatBuf,
    },
    Full {
        q: Int7WeightRef<'a>,
        k: Int7WeightRef<'a>,
        v: Int7WeightRef<'a>,
        o: Int7WeightRef<'a>,
        q_norm: &'a FloatBuf,
        k_norm: &'a FloatBuf,
    },
}

pub struct LayerRef<'a> {
    pub in_ln: &'a FloatBuf,
    pub post_ln: &'a FloatBuf,
    pub mixer: MixerLayerRef<'a>,
    pub mlp_gate: Int7WeightRef<'a>,
    pub mlp_up: Int7WeightRef<'a>,
    pub mlp_down: Int7WeightRef<'a>,
}

pub enum LayerStateRef<'a> {
    Linear {
        conv: &'a mut FloatBuf,
        ssm: &'a mut FloatBuf,
    },
    Full {
        k_cache: &'a mut FloatBuf,
        v_cache: &'a mut FloatBuf,
    },
}

pub struct Qwen35Decode {
    embed_lookup: Pipeline,
    rms_norm_quant: Pipeline,
    final_rms_norm: Pipeline,
    quant_i8_vec: Pipeline,
    swiglu_quant: Pipeline,
    gemv_i8: Pipeline,
    matvec_ab: Pipeline,
    conv_silu: Pipeline,
    ssm_gated: Pipeline,
    full_k_update: Pipeline,
    full_q_attend: Pipeline,
    matvec_f16: Pipeline,
    argmax_s1: Pipeline,
    argmax_s2: Pipeline,
    tok_buf: Buffer,
    hidden: Buffer,
    normed: Buffer,
    q_i8: Buffer,
    a_scale: Buffer,
    qkv: Buffer,
    qkv_act: Buffer,
    z_or_up: Buffer,
    v_buf: Buffer,
    ab_buf: Buffer,
    attn_out: Buffer,
    logits: Buffer,
    part_val: Buffer,
    part_idx: Buffer,
}

// SAFETY: Metal pipelines and buffers are thread-safe when synchronized via the command queue.
unsafe impl Send for Qwen35Decode {}
unsafe impl Sync for Qwen35Decode {}

impl Device {
    pub fn float_buf(&self, values: &[f32]) -> Result<FloatBuf> {
        autoreleasepool(|_| Ok(FloatBuf { buf: self.upload(values, 0)?, len: values.len() }))
    }

    pub fn float_buf_zeroed(&self, len: usize) -> Result<FloatBuf> {
        autoreleasepool(|_| {
            let bytes = len.checked_mul(4).ok_or_else(|| "float buffer overflow".to_string())?;
            let buf = self.allocate(bytes)?;
            // SAFETY: shared buffer holds at least `bytes` bytes and GPU has not seen it yet.
            unsafe {
                std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, bytes);
            }
            Ok(FloatBuf { buf, len })
        })
    }

    pub fn qwen35_decode(&self) -> Result<Qwen35Decode> {
        autoreleasepool(|_| {
            let options = MTLCompileOptions::new();
            if options.respondsToSelector(sel!(setMathMode:)) {
                options.setMathMode(MTLMathMode::Safe);
            } else {
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
            }
            let lib = self
                .device
                .newLibraryWithSource_options_error(&NSString::from_str(include_str!("infer.metal")), Some(&options))
                .map_err(|e| format!("Metal infer compilation: {e}"))?;
            let pipe = |library: &Library, name: &str, threads: usize| -> Result<Pipeline> {
                let f = library.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| format!("missing Metal function {name}"))?;
                let p = self.device.newComputePipelineStateWithFunction_error(&f).map_err(|e| format!("Metal pipeline {name}: {e}"))?;
                if p.threadExecutionWidth() != 32 || p.maxTotalThreadsPerThreadgroup() < threads {
                    return Err(format!("unsupported pipeline limits for {name}"));
                }
                Ok(p)
            };
            Ok(Qwen35Decode {
                embed_lookup: pipe(&lib, "embed_lookup", 256)?,
                rms_norm_quant: pipe(&lib, "rms_norm_quant_i8", 256)?,
                final_rms_norm: pipe(&lib, "final_rms_norm", 256)?,
                quant_i8_vec: pipe(&lib, "quant_i8_vec", 256)?,
                swiglu_quant: pipe(&lib, "swiglu_quant_i8", 256)?,
                gemv_i8: pipe(&lib, "gemv_i8_dequant", 128)?,
                matvec_ab: pipe(&lib, "matvec_f32_ab", 128)?,
                conv_silu: pipe(&lib, "linear_attn_conv_silu", 64)?,
                ssm_gated: pipe(&lib, "linear_attn_ssm_gated", 128)?,
                full_k_update: pipe(&lib, "full_attn_k_update", 256)?,
                full_q_attend: pipe(&lib, "full_attn_q_attend", 256)?,
                matvec_f16: pipe(&lib, "matvec_f16_fast", 128)?,
                argmax_s1: pipe(&lib, "argmax_stage1", 256)?,
                argmax_s2: pipe(&lib, "argmax_stage2", 256)?,
                tok_buf: self.allocate(4)?,
                hidden: self.allocate(HIDDEN * 4)?,
                normed: self.allocate(HIDDEN * 4)?,
                q_i8: self.allocate(INTERMEDIATE)?,
                a_scale: self.allocate(4)?,
                qkv: self.allocate(LIN_QKV_DIM * 4)?,
                qkv_act: self.allocate(LIN_QKV_DIM * 4)?,
                z_or_up: self.allocate(INTERMEDIATE * 4)?,
                v_buf: self.allocate(ATTN_KV_DIM * 4)?,
                ab_buf: self.allocate(32 * 4)?,
                attn_out: self.allocate(LIN_VAL_DIM * 4)?,
                logits: self.allocate(VOCAB * 4)?,
                part_val: self.allocate(256 * 4)?,
                part_idx: self.allocate(256 * 4)?,
            })
        })
    }
}

fn enc_gemv(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipe: &Pipeline,
    q_i8: &Buffer,
    a_scale: &Buffer,
    w: &Int7WeightRef<'_>,
    out: &Buffer,
    add_res: u32,
) {
    let p: [u32; 4] = [w.w.n as u32, w.w.k as u32, add_res, 0];
    enc.setComputePipelineState(pipe);
    // SAFETY: buffer bindings and constant layout match gemv_i8_dequant in infer.metal.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(q_i8), 0, 0);
        enc.setBuffer_offset_atIndex(Some(a_scale), 0, 1);
        enc.setBuffer_offset_atIndex(Some(&w.w.bt), 0, 2);
        enc.setBuffer_offset_atIndex(Some(&w.scale.buf), 0, 3);
        enc.setBuffer_offset_atIndex(Some(out), 0, 4);
        enc.setBytes_length_atIndex(NonNull::from(&p).cast::<c_void>(), size_of_val(&p), 5);
    }
    enc.dispatchThreadgroups_threadsPerThreadgroup(grid(w.w.n.div_ceil(4), 1), grid(128, 1));
}

impl Qwen35Decode {
    #[allow(clippy::too_many_arguments)]
    pub fn step_token(
        &self,
        device: &Device,
        token_id: u32,
        pos: usize,
        max_ctx: usize,
        rope_cs: &[f32; 64],
        embed: &HalfMatrix,
        final_norm: &FloatBuf,
        layers: &[LayerRef<'_>],
        states: &mut [LayerStateRef<'_>],
    ) -> Result<u32> {
        if pos >= max_ctx {
            return Err(format!("kv cache overflow: pos {pos} >= max_ctx {max_ctx}"));
        }
        autoreleasepool(|_| {
            // SAFETY: tok_buf is a 4-byte shared buffer and no GPU command is active on it.
            unsafe {
                *self.tok_buf.contents().as_ptr().cast::<u32>() = token_id;
            }
            let cmd = device.command()?;
            let enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> =
                cmd.computeCommandEncoder().ok_or("cannot create infer encoder")?;

            let hidden_u32 = HIDDEN as u32;
            let lin_qkv_u32 = LIN_QKV_DIM as u32;
            let lin_val_u32 = LIN_VAL_DIM as u32;
            let inter_u32 = INTERMEDIATE as u32;
            let vocab_u32 = VOCAB as u32;
            let ctx_params: [u32; 2] = [pos as u32, max_ctx as u32];
            let lm_shape: [u32; 2] = [VOCAB as u32, HIDDEN as u32];

            enc.setComputePipelineState(&self.embed_lookup);
            // SAFETY: buffer bindings match embed_lookup in infer.metal.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&embed.buf), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.tok_buf), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&self.hidden), 0, 2);
                enc.setBytes_length_atIndex(NonNull::from(&hidden_u32).cast::<c_void>(), size_of_val(&hidden_u32), 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(HIDDEN / 256, 1), grid(256, 1));

            for (layer, state) in layers.iter().zip(states.iter_mut()) {
                enc.setComputePipelineState(&self.rms_norm_quant);
                // SAFETY: buffer bindings match rms_norm_quant_i8 in infer.metal.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&self.hidden), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&layer.in_ln.buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&self.normed), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&self.q_i8), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&self.a_scale), 0, 4);
                    enc.setBytes_length_atIndex(NonNull::from(&hidden_u32).cast::<c_void>(), size_of_val(&hidden_u32), 5);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

                match (&layer.mixer, state) {
                    (
                        MixerLayerRef::Linear { qkv, z, out, a, b, conv, a_log, dt_bias, norm },
                        LayerStateRef::Linear { conv: conv_state, ssm },
                    ) => {
                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, qkv, &self.qkv, 0);
                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, z, &self.z_or_up, 0);

                        enc.setComputePipelineState(&self.matvec_ab);
                        // SAFETY: buffer bindings match matvec_f32_ab in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.normed), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&a.buf), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&b.buf), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&self.ab_buf), 0, 3);
                            enc.setBytes_length_atIndex(NonNull::from(&hidden_u32).cast::<c_void>(), size_of_val(&hidden_u32), 4);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(8, 1), grid(128, 1));

                        enc.setComputePipelineState(&self.conv_silu);
                        // SAFETY: buffer bindings match linear_attn_conv_silu in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.qkv), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&conv_state.buf), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&conv.buf), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&self.qkv_act), 0, 3);
                            enc.setBytes_length_atIndex(NonNull::from(&lin_qkv_u32).cast::<c_void>(), size_of_val(&lin_qkv_u32), 4);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(LIN_QKV_DIM / 64, 1), grid(64, 1));

                        enc.setComputePipelineState(&self.ssm_gated);
                        // SAFETY: buffer bindings match linear_attn_ssm_gated in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.qkv_act), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&self.z_or_up), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&self.ab_buf), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&a_log.buf), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&dt_bias.buf), 0, 4);
                            enc.setBuffer_offset_atIndex(Some(&norm.buf), 0, 5);
                            enc.setBuffer_offset_atIndex(Some(&ssm.buf), 0, 6);
                            enc.setBuffer_offset_atIndex(Some(&self.attn_out), 0, 7);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(16, 1), grid(128, 1));

                        enc.setComputePipelineState(&self.quant_i8_vec);
                        // SAFETY: buffer bindings match quant_i8_vec in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.attn_out), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&self.q_i8), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&self.a_scale), 0, 2);
                            enc.setBytes_length_atIndex(NonNull::from(&lin_val_u32).cast::<c_void>(), size_of_val(&lin_val_u32), 3);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, out, &self.hidden, 1);
                    }
                    (
                        MixerLayerRef::Full { q, k, v, o, q_norm, k_norm },
                        LayerStateRef::Full { k_cache, v_cache },
                    ) => {
                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, q, &self.qkv, 0);
                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, k, &self.z_or_up, 0);
                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, v, &self.v_buf, 0);

                        enc.setComputePipelineState(&self.full_k_update);
                        // SAFETY: buffer bindings match full_attn_k_update in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.z_or_up), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&self.v_buf), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&k_norm.buf), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&k_cache.buf), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&v_cache.buf), 0, 4);
                            enc.setBytes_length_atIndex(NonNull::from(rope_cs).cast::<c_void>(), size_of_val(rope_cs), 5);
                            enc.setBytes_length_atIndex(NonNull::from(&ctx_params).cast::<c_void>(), size_of_val(&ctx_params), 6);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(2, 1), grid(256, 1));

                        enc.setComputePipelineState(&self.full_q_attend);
                        // SAFETY: buffer bindings match full_attn_q_attend in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.qkv), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&q_norm.buf), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&k_cache.buf), 0, 2);
                            enc.setBuffer_offset_atIndex(Some(&v_cache.buf), 0, 3);
                            enc.setBuffer_offset_atIndex(Some(&self.attn_out), 0, 4);
                            enc.setBytes_length_atIndex(NonNull::from(rope_cs).cast::<c_void>(), size_of_val(rope_cs), 5);
                            enc.setBytes_length_atIndex(NonNull::from(&ctx_params).cast::<c_void>(), size_of_val(&ctx_params), 6);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(8, 1), grid(256, 1));

                        enc.setComputePipelineState(&self.quant_i8_vec);
                        // SAFETY: buffer bindings match quant_i8_vec in infer.metal.
                        unsafe {
                            enc.setBuffer_offset_atIndex(Some(&self.attn_out), 0, 0);
                            enc.setBuffer_offset_atIndex(Some(&self.q_i8), 0, 1);
                            enc.setBuffer_offset_atIndex(Some(&self.a_scale), 0, 2);
                            enc.setBytes_length_atIndex(NonNull::from(&lin_val_u32).cast::<c_void>(), size_of_val(&lin_val_u32), 3);
                        }
                        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

                        enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, o, &self.hidden, 1);
                    }
                    _ => return Err("layer state mismatch".into()),
                }

                enc.setComputePipelineState(&self.rms_norm_quant);
                // SAFETY: buffer bindings match rms_norm_quant_i8 in infer.metal.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&self.hidden), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&layer.post_ln.buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&self.normed), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&self.q_i8), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&self.a_scale), 0, 4);
                    enc.setBytes_length_atIndex(NonNull::from(&hidden_u32).cast::<c_void>(), size_of_val(&hidden_u32), 5);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

                enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, &layer.mlp_gate, &self.qkv, 0);
                enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, &layer.mlp_up, &self.z_or_up, 0);

                enc.setComputePipelineState(&self.swiglu_quant);
                // SAFETY: buffer bindings match swiglu_quant_i8 in infer.metal.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&self.qkv), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&self.z_or_up), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&self.q_i8), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&self.a_scale), 0, 3);
                    enc.setBytes_length_atIndex(NonNull::from(&inter_u32).cast::<c_void>(), size_of_val(&inter_u32), 4);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

                enc_gemv(&enc, &self.gemv_i8, &self.q_i8, &self.a_scale, &layer.mlp_down, &self.hidden, 1);
            }

            enc.setComputePipelineState(&self.final_rms_norm);
            // SAFETY: buffer bindings match final_rms_norm in infer.metal.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.hidden), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&final_norm.buf), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&self.normed), 0, 2);
                enc.setBytes_length_atIndex(NonNull::from(&hidden_u32).cast::<c_void>(), size_of_val(&hidden_u32), 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

            enc.setComputePipelineState(&self.matvec_f16);
            // SAFETY: buffer bindings match matvec_f16_fast in infer.metal.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.normed), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&embed.buf), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&self.logits), 0, 2);
                enc.setBytes_length_atIndex(NonNull::from(&lm_shape).cast::<c_void>(), size_of_val(&lm_shape), 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(VOCAB.div_ceil(4), 1), grid(128, 1));

            enc.setComputePipelineState(&self.argmax_s1);
            // SAFETY: buffer bindings match argmax_stage1 in infer.metal.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.logits), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.part_val), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&self.part_idx), 0, 2);
                enc.setBytes_length_atIndex(NonNull::from(&vocab_u32).cast::<c_void>(), size_of_val(&vocab_u32), 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(256, 1), grid(256, 1));

            enc.setComputePipelineState(&self.argmax_s2);
            // SAFETY: buffer bindings match argmax_stage2 in infer.metal.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&self.part_val), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&self.part_idx), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&self.tok_buf), 0, 2);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(1, 1), grid(256, 1));

            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            check(&cmd)?;

            // SAFETY: GPU completed writing the 4-byte argmax token id into tok_buf.
            let next = unsafe { *self.tok_buf.contents().as_ptr().cast::<u32>() };
            Ok(next)
        })
    }
}
