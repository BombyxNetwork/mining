#![cfg(any(target_os = "macos", target_os = "ios"))]

use std::ffi::c_void;
use std::mem::{size_of, size_of_val};
use std::ptr::NonNull;

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::sel;
use objc2_foundation::{NSRange, NSString};
use objc2_metal::*;

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

pub mod infer;

type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
type Command = ProtocolObject<dyn MTLCommandBuffer>;
type Library = ProtocolObject<dyn MTLLibrary>;

pub type Result<T> = std::result::Result<T, String>;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    m: u32,
    n: u32,
    k: u32,
    r: u32,
    pm: u32,
    pn: u32,
    nct: u32,
    tiles: u32,
    chunks: u32,
    transcript: u32,
}

pub struct Device {
    pub name: String,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    gemm: Pipeline,
    gemv: Pipeline,
    matvec_f16: Pipeline,
    fold: Pipeline,
    chunks: Pipeline,
    parents: Pipeline,
    derive: Pipeline,
    uniform: Pipeline,
    shuffle: Pipeline,
    add: Pipeline,
    sums: Pipeline,
    remove: Pipeline,
    score: Pipeline,
}

// SAFETY: Metal devices, command queues and pipeline states are thread-safe; every call encodes its own command buffer.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

pub struct Weights {
    pub(crate) bt: Buffer,
    pub(crate) n: usize,
    pub(crate) k: usize,
    pn: usize,
}

// SAFETY: the buffer is written once in `Device::weights` and only read by the GPU afterwards.
unsafe impl Send for Weights {}
unsafe impl Sync for Weights {}

impl Weights {
    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn as_i8_slice(&self) -> &[i8] {
        // SAFETY: shared buffer holds at least n*k i8 elements and is immutable after creation.
        unsafe { std::slice::from_raw_parts(self.bt.contents().as_ptr().cast::<i8>(), self.n * self.k) }
    }
}

pub struct HalfMatrix {
    pub(crate) buf: Buffer,
    n: usize,
    k: usize,
}

// SAFETY: the buffer is written once in `Device::half_matrix` and only read afterwards.
unsafe impl Send for HalfMatrix {}
unsafe impl Sync for HalfMatrix {}

impl HalfMatrix {
    pub fn n(&self) -> usize {
        self.n
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn row_bits(&self, row: usize) -> Option<&[u16]> {
        if row >= self.n {
            return None;
        }
        // SAFETY: shared buffer holds n*k u16 (IEEE-754 binary16) elements and is immutable after creation.
        let all = unsafe { std::slice::from_raw_parts(self.buf.contents().as_ptr().cast::<u16>(), self.n * self.k) };
        Some(&all[row * self.k..(row + 1) * self.k])
    }
}

pub struct Mined {
    pub c: Vec<i32>,
    pub jackpots: Vec<[u32; 16]>,
    pub hashes: Vec<[u8; 32]>,
    pub hits: Vec<bool>,
}

fn grid(width: usize, height: usize) -> MTLSize {
    MTLSize { width, height, depth: 1 }
}

fn len(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).filter(|&n| n <= u32::MAX as usize).ok_or_else(|| "buffer exceeds the shader's u32 range".into())
}

fn pad32(x: usize) -> Result<usize> {
    x.checked_add(31).map(|v| v / 32 * 32).ok_or_else(|| "padding overflow".into())
}

fn int7(v: &[i8]) -> bool {
    v.iter().all(|x| (-64..=63).contains(x))
}

fn read<T: Copy>(b: &Buffer, count: usize) -> Vec<T> {
    assert!(count * size_of::<T>() <= b.length());
    // SAFETY: called after the command completed; shared storage is CPU visible and large enough.
    unsafe { std::slice::from_raw_parts(b.contents().as_ptr().cast::<T>(), count).to_vec() }
}

fn check(cmd: &Command) -> Result<()> {
    if cmd.status() != MTLCommandBufferStatus::Completed {
        return Err(format!("Metal command failed: {:?}: {:?}", cmd.status(), cmd.error()));
    }
    Ok(())
}

impl Device {
    pub fn new() -> Result<Self> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
            let queue = device.newCommandQueue().ok_or("cannot create a Metal command queue")?;
            let options = MTLCompileOptions::new();
            // `mathMode` exists from macOS 15 / iOS 18; older systems (e.g. iOS 17) only have the equivalent `fastMathEnabled = NO`.
            if options.respondsToSelector(sel!(setMathMode:)) {
                options.setMathMode(MTLMathMode::Safe);
            } else {
                #[allow(deprecated)]
                options.setFastMathEnabled(false);
            }
            let gemm = device
                .newLibraryWithSource_options_error(&NSString::from_str(include_str!("gemm.metal")), Some(&options))
                .map_err(|e| format!("Metal compilation: {e}"))?;
            let mining = device
                .newLibraryWithSource_options_error(&NSString::from_str(include_str!("mining.metal")), None)
                .map_err(|e| format!("Metal compilation: {e}"))?;
            let pipeline = |library: &Library, name: &str, threads: usize| -> Result<Pipeline> {
                let f = library.newFunctionWithName(&NSString::from_str(name)).ok_or_else(|| format!("missing Metal function {name}"))?;
                let p = device.newComputePipelineStateWithFunction_error(&f).map_err(|e| format!("Metal pipeline {name}: {e}"))?;
                if p.threadExecutionWidth() != 32 || p.maxTotalThreadsPerThreadgroup() < threads {
                    return Err(format!("unsupported pipeline limits for {name}"));
                }
                Ok(p)
            };
            Ok(Self {
                name: device.name().to_string(),
                gemm: pipeline(&gemm, "mma_gemm_i8", 128)?,
                gemv: pipeline(&gemm, "gemv_i8", 128)?,
                matvec_f16: pipeline(&gemm, "matvec_f16", 128)?,
                fold: pipeline(&gemm, "fold_jackpots", 256)?,
                chunks: pipeline(&mining, "chunks", 64)?,
                parents: pipeline(&mining, "parents", 64)?,
                derive: pipeline(&mining, "derive", 64)?,
                uniform: pipeline(&mining, "uniform_noise", 64)?,
                shuffle: pipeline(&mining, "shuffle_noise", 64)?,
                add: pipeline(&mining, "add_noise", 64)?,
                sums: pipeline(&mining, "group_sums", 64)?,
                remove: pipeline(&gemm, "remove_noise_mma", 128)?,
                score: pipeline(&mining, "score_tiles", 64)?,
                queue,
                device,
            })
        })
    }

    fn allocate(&self, bytes: usize) -> Result<Buffer> {
        let bytes = bytes.max(4);
        if bytes > self.device.maxBufferLength() {
            return Err(format!("buffer of {bytes} bytes exceeds maxBufferLength"));
        }
        self.device
            .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| format!("Metal allocation failed ({bytes} bytes)"))
    }

    fn upload<T: Copy>(&self, values: &[T], padded_bytes: usize) -> Result<Buffer> {
        let bytes = size_of_val(values);
        let buffer = self.allocate(padded_bytes.max(bytes))?;
        // SAFETY: the shared buffer holds at least `max(bytes, padded_bytes)` bytes and the GPU has not seen it yet.
        unsafe {
            let dst = buffer.contents().as_ptr().cast::<u8>();
            std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), dst, bytes);
            std::ptr::write_bytes(dst.add(bytes), 0, buffer.length() - bytes);
        }
        Ok(buffer)
    }

    fn command(&self) -> Result<Retained<Command>> {
        self.queue.commandBuffer().ok_or_else(|| "cannot create a Metal command buffer".into())
    }

    pub fn weights(&self, bt: &[i8], n: usize, k: usize) -> Result<Weights> {
        if n == 0 || !(1024..=65536).contains(&k) || !k.is_multiple_of(64) {
            return Err("unsupported weight shape".into());
        }
        if bt.len() != len(n, k)? || !int7(bt) {
            return Err("weights must be n×k int7".into());
        }
        let pn = pad32(n)?;
        autoreleasepool(|_| Ok(Weights { bt: self.upload(bt, len(pn, k)?)?, n, k, pn }))
    }

    fn activations(&self, a: &[i8], m: usize, k: usize) -> Result<(usize, Buffer)> {
        if m == 0 || a.len() != len(m, k)? || !int7(a) {
            return Err("activations must be m×k int7".into());
        }
        let pm = pad32(m)?;
        Ok((pm, self.upload(a, len(pm, k)?)?))
    }

    fn encode_gemm(&self, cmd: &Command, p: Params, buffers: [&Buffer; 7]) -> Result<()> {
        if p.transcript != 0 {
            let blit = cmd.blitCommandEncoder().ok_or("cannot create a clear encoder")?;
            blit.fillBuffer_range_value(buffers[3], NSRange::new(0, buffers[3].length()), 0);
            blit.endEncoding();
        }
        let enc = cmd.computeCommandEncoder().ok_or("cannot create a GEMM encoder")?;
        enc.setComputePipelineState(&self.gemm);
        // SAFETY: buffer order and the Params layout match GEMM_ARGS in gemm.metal; the command retains each buffer.
        unsafe {
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
            enc.setBytes_length_atIndex(NonNull::from(&p).cast::<c_void>(), size_of_val(&p), 7);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(p.pn as usize / 32, p.pm as usize / 32), grid(128, 1));
        enc.endEncoding();
        if p.transcript != 0 {
            let fold = cmd.computeCommandEncoder().ok_or("cannot create a folding encoder")?;
            fold.setComputePipelineState(&self.fold);
            // SAFETY: same binding table and Params layout as the GEMM; buffers stay alive until completion.
            unsafe {
                fold.setBuffer_offset_atIndex(Some(buffers[3]), 0, 3);
                fold.setBuffer_offset_atIndex(Some(buffers[6]), 0, 6);
                fold.setBytes_length_atIndex(NonNull::from(&p).cast::<c_void>(), size_of_val(&p), 7);
            }
            fold.dispatchThreadgroups_threadsPerThreadgroup(grid((p.tiles as usize * 16).div_ceil(256), 1), grid(256, 1));
            fold.endEncoding();
        }
        Ok(())
    }

    fn dispatch(&self, cmd: &Command, pipeline: &Pipeline, buffers: &[&Buffer], p: [u32; 4], threads: u32) -> Result<()> {
        let enc = cmd.computeCommandEncoder().ok_or("cannot create a mining encoder")?;
        enc.setComputePipelineState(pipeline);
        // SAFETY: buffer order and the 16-byte constant match mining.metal; the command retains each buffer.
        unsafe {
            for (i, b) in buffers.iter().enumerate() {
                enc.setBuffer_offset_atIndex(Some(b), 0, i);
            }
            enc.setBytes_length_atIndex(NonNull::from(&p).cast::<c_void>(), size_of_val(&p), 8);
        }
        enc.dispatchThreadgroups_threadsPerThreadgroup(grid(threads.div_ceil(64) as usize, 1), grid(64, 1));
        enc.endEncoding();
        Ok(())
    }

    fn root(&self, cmd: &Command, data: &Buffer, key: &Buffer, bytes: u32) -> Result<Buffer> {
        let mut count = bytes.div_ceil(1024);
        let mut current = self.allocate(count as usize * 32)?;
        let mut next = self.allocate(count.div_ceil(2) as usize * 32)?;
        self.dispatch(cmd, &self.chunks, &[data, key, &current], [count, 0, 0, 0], count)?;
        while count > 1 {
            self.dispatch(cmd, &self.parents, &[&current, key, &next], [count, 0, 0, 0], count.div_ceil(2))?;
            std::mem::swap(&mut current, &mut next);
            count = count.div_ceil(2);
        }
        Ok(current)
    }

    pub fn half_matrix(&self, f16_bytes: &[u8], n: usize, k: usize) -> Result<HalfMatrix> {
        if n == 0 || k == 0 || !k.is_multiple_of(4) {
            return Err("unsupported half matrix shape".into());
        }
        let expected = len(n, k)?.checked_mul(2).ok_or_else(|| "half matrix size overflow".to_string())?;
        if f16_bytes.len() != expected {
            return Err("half matrix byte length mismatch".into());
        }
        autoreleasepool(|_| Ok(HalfMatrix { buf: self.upload(f16_bytes, expected)?, n, k }))
    }

    pub fn matvec_f16(&self, x: &[f32], w: &HalfMatrix) -> Result<Vec<f32>> {
        if x.len() != w.k {
            return Err("matvec_f16 input length mismatch".into());
        }
        autoreleasepool(|_| {
            let xb = self.upload(x, 0)?;
            let out = self.allocate(w.n * 4)?;
            let shape: [u32; 2] = [w.n as u32, w.k as u32];
            let cmd = self.command()?;
            let enc = cmd.computeCommandEncoder().ok_or("cannot create matvec_f16 encoder")?;
            enc.setComputePipelineState(&self.matvec_f16);
            // SAFETY: buffer order and shape layout match matvec_f16 in gemm.metal; command retains each buffer.
            unsafe {
                enc.setBuffer_offset_atIndex(Some(&xb), 0, 0);
                enc.setBuffer_offset_atIndex(Some(&w.buf), 0, 1);
                enc.setBuffer_offset_atIndex(Some(&out), 0, 2);
                enc.setBytes_length_atIndex(NonNull::from(&shape).cast::<c_void>(), size_of_val(&shape), 3);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(w.n.div_ceil(4), 1), grid(128, 1));
            enc.endEncoding();
            cmd.commit();
            cmd.waitUntilCompleted();
            check(&cmd)?;
            Ok(read(&out, w.n))
        })
    }

    pub fn plain(&self, a: &[i8], m: usize, w: &Weights) -> Result<Vec<i32>> {
        autoreleasepool(|_| {
            if m == 1 {
                if a.len() != w.k || !int7(a) {
                    return Err("activations must be 1×k int7".into());
                }
                let ab = self.upload(a, 0)?;
                let c = self.allocate(w.n * 4)?;
                let p = Params {
                    m: 1,
                    n: w.n as u32,
                    k: w.k as u32,
                    r: 64,
                    pm: 32,
                    pn: w.pn as u32,
                    nct: 0,
                    tiles: 0,
                    chunks: 0,
                    transcript: 0,
                };
                let cmd = self.command()?;
                let enc = cmd.computeCommandEncoder().ok_or("cannot create gemv encoder")?;
                enc.setComputePipelineState(&self.gemv);
                // SAFETY: buffer order and Params layout match gemv_i8 in gemm.metal; command retains each buffer.
                unsafe {
                    enc.setBuffer_offset_atIndex(Some(&ab), 0, 0);
                    enc.setBuffer_offset_atIndex(Some(&w.bt), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&c), 0, 2);
                    enc.setBytes_length_atIndex(NonNull::from(&p).cast::<c_void>(), size_of_val(&p), 7);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid(w.n.div_ceil(4), 1), grid(128, 1));
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();
                check(&cmd)?;
                return Ok(read(&c, w.n));
            }
            let (pm, a) = self.activations(a, m, w.k)?;
            let c = self.allocate(len(m, w.n)? * 4)?;
            let unused = self.allocate(4)?;
            let p = Params {
                m: m as u32,
                n: w.n as u32,
                k: w.k as u32,
                r: 64,
                pm: pm as u32,
                pn: w.pn as u32,
                nct: 0,
                tiles: 0,
                chunks: 0,
                transcript: 0,
            };
            let cmd = self.command()?;
            self.encode_gemm(&cmd, p, [&a, &w.bt, &c, &unused, &unused, &unused, &unused])?;
            cmd.commit();
            cmd.waitUntilCompleted();
            check(&cmd)?;
            Ok(read(&c, m * w.n))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mine(
        &self,
        key: &[u8; 32],
        bound: &[u8; 32],
        a: &[i8],
        m: usize,
        w: &Weights,
        r: usize,
        row_tiles: &[Vec<usize>],
        col_tiles: &[Vec<usize>],
    ) -> Result<Mined> {
        self.mine_impl(key, bound, a, m, w, r, row_tiles, col_tiles, false).map(|(o, _)| o)
    }

    /// Same work as `mine`, but each stage runs in its own command buffer and its GPU time (seconds)
    /// is returned: [roots + seed + noise, transcript GEMM + fold, group sums, remove noise, score].
    /// Benchmarking only; outputs are identical to `mine`.
    #[cfg(feature = "profile")]
    #[allow(clippy::too_many_arguments)]
    pub fn mine_profiled(
        &self,
        key: &[u8; 32],
        bound: &[u8; 32],
        a: &[i8],
        m: usize,
        w: &Weights,
        r: usize,
        row_tiles: &[Vec<usize>],
        col_tiles: &[Vec<usize>],
    ) -> Result<(Mined, Vec<f64>)> {
        self.mine_impl(key, bound, a, m, w, r, row_tiles, col_tiles, true)
    }

    /// Commits `cmd`, records its GPU time and returns a fresh command buffer on the same (serial) queue.
    fn cut(&self, cmd: Retained<Command>, stages: &mut Vec<f64>) -> Result<Retained<Command>> {
        cmd.commit();
        cmd.waitUntilCompleted();
        check(&cmd)?;
        stages.push(cmd.GPUEndTime() - cmd.GPUStartTime());
        self.command()
    }

    #[allow(clippy::too_many_arguments)]
    fn mine_impl(
        &self,
        key: &[u8; 32],
        bound: &[u8; 32],
        a: &[i8],
        m: usize,
        w: &Weights,
        r: usize,
        row_tiles: &[Vec<usize>],
        col_tiles: &[Vec<usize>],
        split: bool,
    ) -> Result<(Mined, Vec<f64>)> {
        let (n, k) = (w.n, w.k);
        let tiles = len(row_tiles.len(), col_tiles.len())?;
        if tiles == 0 || !(r == 64 || r == 128) || k < 16 * r {
            return Err("shape is not minable".into());
        }
        autoreleasepool(|_| {
            let (pm, a) = self.activations(a, m, k)?;
            let mut rows = vec![-1i32; pm];
            let mut cols = vec![-1i32; w.pn];
            for (map, set, dim) in [(&mut rows, row_tiles, m), (&mut cols, col_tiles, n)] {
                for (t, tile) in set.iter().enumerate() {
                    for &i in tile {
                        if i >= dim {
                            return Err("tile index out of range".into());
                        }
                        map[i] = t as i32;
                    }
                }
            }
            let chunks = k / r;
            let p = Params {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                r: r as u32,
                pm: pm as u32,
                pn: w.pn as u32,
                nct: col_tiles.len() as u32,
                tiles: tiles as u32,
                chunks: chunks as u32,
                transcript: 1,
            };
            let (m32, n32, k32, r32, t32) = (m as u32, n as u32, k as u32, r as u32, tiles as u32);
            let rows = self.upload(&rows[..], 0)?;
            let cols = self.upload(&cols[..], 0)?;
            let key = self.upload(&key[..], 0)?;
            let bound = self.upload(&bound[..], 0)?;
            let ah = self.allocate(len(pm, k)?)?;
            let bth = self.allocate(len(w.pn, k)?)?;
            let raw = self.allocate(len(m, n)? * 4)?;
            let c = self.allocate(len(m, n)? * 4)?;
            let x = self.allocate(len(tiles, chunks)? * 4)?;
            let jp = self.allocate(len(tiles, 16)? * 4)?;
            let seeds = self.allocate(64)?;
            let hashes = self.allocate(len(tiles, 32)?)?;
            let hits = self.allocate(tiles)?;
            let sums_a = self.allocate(len(m, r)? * 4)?;
            let sums_b = self.allocate(len(n, r)? * 4)?;

            let mut stages = Vec::new();
            let mut cmd = self.command()?;
            let ra = self.root(&cmd, &a, &key, len(m, k)? as u32)?;
            let rb = self.root(&cmd, &w.bt, &key, len(n, k)? as u32)?;
            self.dispatch(&cmd, &self.derive, &[&ra, &rb, &key, &seeds], [m32, n32, 0, 0], 1)?;
            let segments = k32.div_ceil(r32);
            let noise = |side: u32, count: u32, data: &Buffer, noisy: &Buffer| -> Result<(Buffer, Buffer)> {
                let factor = self.allocate((count * r32) as usize)?;
                let perm = self.allocate((segments * r32) as usize)?;
                let inv = self.allocate((segments * r32) as usize)?;
                let blocks = count * r32 / 32;
                self.dispatch(&cmd, &self.uniform, &[&seeds, &factor], [blocks, side, 0, 0], blocks)?;
                self.dispatch(&cmd, &self.shuffle, &[&seeds, &perm, &inv], [segments, side, r32, 0], segments)?;
                let padded = data.length() as u32;
                self.dispatch(&cmd, &self.add, &[data, &factor, &perm, noisy], [count * k32, k32, r32, padded], padded)?;
                Ok((factor, inv))
            };
            let (al, inv_a) = noise(0, m32, &a, &ah)?;
            let (br, inv_b) = noise(1, n32, &w.bt, &bth)?;
            if split {
                cmd = self.cut(cmd, &mut stages)?;
            }
            self.encode_gemm(&cmd, p, [&ah, &bth, &raw, &x, &rows, &cols, &jp])?;
            if split {
                cmd = self.cut(cmd, &mut stages)?;
            }
            self.dispatch(&cmd, &self.sums, &[&a, &inv_b, &sums_a], [m32 * r32, k32, r32, 0], m32 * r32)?;
            self.dispatch(&cmd, &self.sums, &[&bth, &inv_a, &sums_b], [n32 * r32, k32, r32, 0], n32 * r32)?;
            if split {
                cmd = self.cut(cmd, &mut stages)?;
            }
            // remove_noise_mma: 32x32 output tiles (128 threads / 4 simdgroups), compiled with Safe math mode.
            let enc = cmd.computeCommandEncoder().ok_or("cannot create a remove_noise encoder")?;
            enc.setComputePipelineState(&self.remove);
            let rp: [u32; 4] = [m32, n32, r32, 0];
            // SAFETY: buffer order and the 16-byte constant match remove_noise_mma in gemm.metal.
            unsafe {
                for (i, b) in [&raw, &sums_a, &sums_b, &al, &br, &c].iter().enumerate() {
                    enc.setBuffer_offset_atIndex(Some(b), 0, i);
                }
                enc.setBytes_length_atIndex(NonNull::from(&rp).cast::<c_void>(), size_of_val(&rp), 8);
            }
            enc.dispatchThreadgroups_threadsPerThreadgroup(grid(w.pn / 32, pm / 32), grid(128, 1));
            enc.endEncoding();
            if split {
                cmd = self.cut(cmd, &mut stages)?;
            }
            self.dispatch(&cmd, &self.score, &[&jp, &seeds, &bound, &hashes, &hits], [t32, 0, 0, 0], t32)?;
            cmd.commit();
            cmd.waitUntilCompleted();
            check(&cmd)?;
            if split {
                stages.push(cmd.GPUEndTime() - cmd.GPUStartTime());
            }
            Ok((
                Mined {
                    c: read(&c, m * n),
                    jackpots: read(&jp, tiles),
                    hashes: read(&hashes, tiles),
                    hits: read::<u8>(&hits, tiles).into_iter().map(|h| h != 0).collect(),
                },
                stages,
            ))
        })
    }
}
