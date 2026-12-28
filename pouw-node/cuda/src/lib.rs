#![cfg(target_os = "linux")]

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};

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

#[repr(C)]
#[derive(Clone, Copy)]
struct P4([u32; 4]);

// SAFETY: both are plain `repr(C)` structs of u32 that match `Params` and `P4` in kernels.cu.
unsafe impl DeviceRepr for Params {}
unsafe impl DeviceRepr for P4 {}

pub struct Device {
    pub name: String,
    stream: Arc<CudaStream>,
    gemm: CudaFunction,
    fold: CudaFunction,
    chunks: CudaFunction,
    parents: CudaFunction,
    derive: CudaFunction,
    uniform: CudaFunction,
    shuffle: CudaFunction,
    add: CudaFunction,
    sums: CudaFunction,
    remove: CudaFunction,
    score: CudaFunction,
}

pub struct Weights {
    bt: CudaSlice<i8>,
    n: usize,
    k: usize,
    pn: usize,
}

pub struct Mined {
    pub c: Vec<i32>,
    pub jackpots: Vec<[u32; 16]>,
    pub hashes: Vec<[u8; 32]>,
    pub hits: Vec<bool>,
}

fn err(e: impl std::fmt::Debug) -> String {
    format!("CUDA: {e:?}")
}

fn len(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).filter(|&n| n <= u32::MAX as usize).ok_or_else(|| "buffer exceeds the kernel's u32 range".into())
}

fn pad32(x: usize) -> Result<usize> {
    x.checked_add(31).map(|v| v / 32 * 32).ok_or_else(|| "padding overflow".into())
}

fn int7(v: &[i8]) -> bool {
    v.iter().all(|x| (-64..=63).contains(x))
}

fn blocks(threads: u32, width: u32) -> LaunchConfig {
    LaunchConfig { grid_dim: (threads.div_ceil(width).max(1), 1, 1), block_dim: (width, 1, 1), shared_mem_bytes: 0 }
}

impl Device {
    pub fn new() -> Result<Self> {
        let ctx = CudaContext::new(0).map_err(err)?;
        let (major, minor) = ctx.compute_capability().map_err(err)?;
        if major < 6 || (major == 6 && minor < 1) {
            return Err(format!("compute capability {major}.{minor} lacks __dp4a (needs 6.1)"));
        }
        let compile = |arch: String| {
            let opts = CompileOptions { options: vec![format!("--gpu-architecture={arch}")], ..Default::default() };
            compile_ptx_with_opts(include_str!("kernels.cu"), opts)
        };
        let ptx = compile(format!("compute_{major}{minor}")).or_else(|_| compile("compute_61".into())).map_err(err)?;
        let module = ctx.load_module(ptx).map_err(err)?;
        let f = |name: &str| module.load_function(name).map_err(err);
        Ok(Self {
            name: ctx.name().map_err(err)?,
            gemm: f("alu_gemm")?,
            fold: f("fold_jackpots")?,
            chunks: f("chunks")?,
            parents: f("parents")?,
            derive: f("derive")?,
            uniform: f("uniform_noise")?,
            shuffle: f("shuffle_noise")?,
            add: f("add_noise")?,
            sums: f("group_sums")?,
            remove: f("remove_noise")?,
            score: f("score_tiles")?,
            stream: ctx.default_stream(),
        })
    }

    fn zeros<T: DeviceRepr + ValidAsZeroBits>(&self, count: usize) -> Result<CudaSlice<T>> {
        self.stream.alloc_zeros(count.max(1)).map_err(err)
    }

    fn upload<T: DeviceRepr + ValidAsZeroBits>(&self, values: &[T], padded: usize) -> Result<CudaSlice<T>> {
        let mut buffer = self.zeros(padded.max(values.len()))?;
        if !values.is_empty() {
            self.stream.memcpy_htod(values, &mut buffer.slice_mut(..values.len())).map_err(err)?;
        }
        Ok(buffer)
    }

    fn download<T: DeviceRepr>(&self, buffer: &CudaSlice<T>, count: usize) -> Result<Vec<T>> {
        self.stream.clone_dtoh(&buffer.slice(..count)).map_err(err)
    }

    pub fn weights(&self, bt: &[i8], n: usize, k: usize) -> Result<Weights> {
        if n == 0 || !(1024..=65536).contains(&k) || !k.is_multiple_of(64) {
            return Err("unsupported weight shape".into());
        }
        if bt.len() != len(n, k)? || !int7(bt) {
            return Err("weights must be n×k int7".into());
        }
        let pn = pad32(n)?;
        Ok(Weights { bt: self.upload(bt, len(pn, k)?)?, n, k, pn })
    }

    fn activations(&self, a: &[i8], m: usize, k: usize) -> Result<(usize, CudaSlice<i8>)> {
        if m == 0 || a.len() != len(m, k)? || !int7(a) {
            return Err("activations must be m×k int7".into());
        }
        let pm = pad32(m)?;
        Ok((pm, self.upload(a, len(pm, k)?)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        p: Params,
        a: &CudaSlice<i8>,
        bt: &CudaSlice<i8>,
        c: &CudaSlice<i32>,
        x: &CudaSlice<u32>,
        rows: &CudaSlice<i32>,
        cols: &CudaSlice<i32>,
        jp: &CudaSlice<u32>,
    ) -> Result<()> {
        let cfg = LaunchConfig { grid_dim: (p.pn / 32, p.pm / 32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: argument order and types match `alu_gemm`; every buffer covers the padded pm×k / pn×k / m×n /
        // tiles×chunks ranges the kernel indexes, and the stream keeps launches in order.
        unsafe { self.stream.launch_builder(&self.gemm).arg(a).arg(bt).arg(c).arg(x).arg(rows).arg(cols).arg(&p).launch(cfg) }.map_err(err)?;
        if p.transcript != 0 {
            // SAFETY: matches `fold_jackpots`; x holds tiles×chunks words and jp tiles×16.
            unsafe { self.stream.launch_builder(&self.fold).arg(x).arg(jp).arg(&p).launch(blocks(p.tiles * 16, 256)) }.map_err(err)?;
        }
        Ok(())
    }

    fn dispatch(&self, f: &CudaFunction, buffers: &[&dyn Arg], p: [u32; 4], threads: u32) -> Result<()> {
        let p = P4(p);
        let mut b = self.stream.launch_builder(f);
        for x in buffers {
            x.push(&mut b);
        }
        b.arg(&p);
        // SAFETY: each call site passes the buffers in the order of the matching kernel in kernels.cu, sized for
        // the bounds that kernel checks against `p`.
        unsafe { b.launch(blocks(threads, 64)) }.map_err(err)?;
        Ok(())
    }

    fn root(&self, data: &CudaSlice<i8>, key: &CudaSlice<u8>, bytes: u32) -> Result<CudaSlice<u8>> {
        let mut count = bytes.div_ceil(1024);
        let mut current = self.zeros::<u8>(count as usize * 32)?;
        let mut next = self.zeros::<u8>(count.div_ceil(2) as usize * 32)?;
        self.dispatch(&self.chunks, &[data, key, &current], [count, 0, 0, 0], count)?;
        while count > 1 {
            self.dispatch(&self.parents, &[&current, key, &next], [count, 0, 0, 0], count.div_ceil(2))?;
            std::mem::swap(&mut current, &mut next);
            count = count.div_ceil(2);
        }
        Ok(current)
    }

    pub fn plain(&self, a: &[i8], m: usize, w: &Weights) -> Result<Vec<i32>> {
        let (pm, a) = self.activations(a, m, w.k)?;
        let c = self.zeros::<i32>(len(m, w.n)?)?;
        let (x, jp) = (self.zeros::<u32>(1)?, self.zeros::<u32>(1)?);
        let unused = self.zeros::<i32>(1)?;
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
        self.gemm(p, &a, &w.bt, &c, &x, &unused, &unused, &jp)?;
        self.download(&c, m * w.n)
    }

    /// # Safety
    /// `a` must point to at least `pad32(m) × k` readable `i8` values and `c` to at least `m × n` writable `i32`
    /// values, both allocated in the primary context of device 0 and kept alive until the stream reaches this
    /// launch. Work that produces `a` or reads `c` must be ordered with the legacy default stream.
    pub unsafe fn plain_device(&self, a: u64, m: usize, w: &Weights, c: u64) -> Result<()> {
        if m == 0 || a == 0 || c == 0 {
            return Err("empty GEMM or null pointer".into());
        }
        let pm = pad32(m)?;
        len(pm, w.k)?;
        len(m, w.n)?;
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
        let null = 0u64;
        let cfg = LaunchConfig { grid_dim: (p.pn / 32, p.pm / 32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        // SAFETY: the caller guarantees the a/c ranges; bt covers pn×k; with transcript = 0 the kernel never
        // touches x, row_map, col_map or jp, so null is passed for them.
        unsafe {
            self.stream.launch_builder(&self.gemm).arg(&a).arg(&w.bt).arg(&c).arg(&null).arg(&null).arg(&null).arg(&p).launch(cfg)
        }
        .map_err(err)?;
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(err)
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
        let (n, k) = (w.n, w.k);
        let tiles = len(row_tiles.len(), col_tiles.len())?;
        if tiles == 0 || !(r == 64 || r == 128) || k < 16 * r {
            return Err("shape is not minable".into());
        }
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
        let rows = self.upload(&rows, 0)?;
        let cols = self.upload(&cols, 0)?;
        let key = self.upload(&key[..], 0)?;
        let bound = self.upload(&bound[..], 0)?;
        let ah = self.zeros::<i8>(len(pm, k)?)?;
        let bth = self.zeros::<i8>(len(w.pn, k)?)?;
        let raw = self.zeros::<i32>(len(m, n)?)?;
        let c = self.zeros::<i32>(len(m, n)?)?;
        let x = self.zeros::<u32>(len(tiles, chunks)?)?;
        let jp = self.zeros::<u32>(len(tiles, 16)?)?;
        let seeds = self.zeros::<u8>(64)?;
        let hashes = self.zeros::<u8>(len(tiles, 32)?)?;
        let hits = self.zeros::<u8>(tiles)?;
        let sums_a = self.zeros::<i32>(len(m, r)?)?;
        let sums_b = self.zeros::<i32>(len(n, r)?)?;

        let ra = self.root(&a, &key, len(m, k)? as u32)?;
        let rb = self.root(&w.bt, &key, len(n, k)? as u32)?;
        self.dispatch(&self.derive, &[&ra, &rb, &key, &seeds], [m32, n32, 0, 0], 1)?;
        let segments = k32.div_ceil(r32);
        let noise = |side: u32, count: u32, data: &CudaSlice<i8>, noisy: &CudaSlice<i8>| -> Result<(CudaSlice<i8>, CudaSlice<u8>)> {
            let factor = self.zeros::<i8>((count * r32) as usize)?;
            let perm = self.zeros::<u8>((segments * r32) as usize)?;
            let inv = self.zeros::<u8>((segments * r32) as usize)?;
            let blocks = count * r32 / 32;
            self.dispatch(&self.uniform, &[&seeds, &factor], [blocks, side, 0, 0], blocks)?;
            self.dispatch(&self.shuffle, &[&seeds, &perm, &inv], [segments, side, r32, 0], segments)?;
            let padded = data.len() as u32;
            self.dispatch(&self.add, &[data, &factor, &perm, noisy], [count * k32, k32, r32, padded], padded)?;
            Ok((factor, inv))
        };
        let (al, inv_a) = noise(0, m32, &a, &ah)?;
        let (br, inv_b) = noise(1, n32, &w.bt, &bth)?;
        self.gemm(p, &ah, &bth, &raw, &x, &rows, &cols, &jp)?;
        self.dispatch(&self.sums, &[&a, &inv_b, &sums_a], [m32 * r32, k32, r32, 0], m32 * r32)?;
        self.dispatch(&self.sums, &[&bth, &inv_a, &sums_b], [n32 * r32, k32, r32, 0], n32 * r32)?;
        self.dispatch(&self.remove, &[&raw, &sums_a, &sums_b, &al, &br, &c], [m32 * n32, n32, r32, 0], m32 * n32)?;
        self.dispatch(&self.score, &[&jp, &seeds, &bound, &hashes, &hits], [t32, 0, 0, 0], t32)?;

        let jackpots = self.download(&jp, tiles * 16)?;
        let hashes = self.download(&hashes, tiles * 32)?;
        Ok(Mined {
            c: self.download(&c, m * n)?,
            jackpots: jackpots.chunks_exact(16).map(|j| j.try_into().unwrap_or([0; 16])).collect(),
            hashes: hashes.chunks_exact(32).map(|h| h.try_into().unwrap_or([0; 32])).collect(),
            hits: self.download(&hits, tiles)?.into_iter().map(|h| h != 0).collect(),
        })
    }
}

trait Arg {
    fn push<'a>(&'a self, b: &mut cudarc::driver::LaunchArgs<'a>);
}

impl<T> Arg for CudaSlice<T> {
    fn push<'a>(&'a self, b: &mut cudarc::driver::LaunchArgs<'a>) {
        b.arg(self);
    }
}
