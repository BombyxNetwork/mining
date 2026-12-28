use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bombyx_consensus::Header;
use bombyx_pouw_node::mining::{self, PlainProof, mine_gemm, plain_gemm};
use bombyx_pouw_node::plain::seal_plain;
use bombyx_pouw_node::{PouwProver, job_for};
use bombyx_primitives::{Hash48, Target};
use bombyx_prover::{Cli, RpcArgs, Template, Work, connect};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

pub const MAX_SHARES_PER_GEMM: usize = 1;
const PENDING: u64 = 2;

#[derive(Default, Clone)]
struct Stats {
    gemms: u64,
    mined_gemms: u64,
    tiles: u64,
    hits: u64,
    queued: u64,
    dropped: u64,
    skipped_busy: u64,
    skipped_stale: u64,
    proved: u64,
    prove_errors: u64,
    accepted: u64,
    rejected: u64,
    fetch_errors: u64,
    prove_secs_total: f64,
    mine_secs_total: f64,
    last_error: String,
}

struct Job {
    template: Template,
    bound: Target,
    fetched: Instant,
}

struct HitWork {
    template: Template,
    plain: PlainProof,
}

struct Inner {
    work: Box<dyn Work>,
    solo: bool,
    plain: bool,
    refresh: Duration,
    job: Mutex<Option<Job>>,
    submitted: Mutex<HashSet<Hash48>>,
    stats: Mutex<Stats>,
    busy: Mutex<u64>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl Inner {
    fn current(&self) -> Option<(Template, Target)> {
        let mut job = lock(&self.job);
        if job.as_ref().is_none_or(|j| j.fetched.elapsed() >= self.refresh || self.work.stale(&j.template)) {
            match self.work.fetch() {
                Ok((template, bound)) => *job = Some(Job { template, bound, fetched: Instant::now() }),
                Err(e) => {
                    let mut s = lock(&self.stats);
                    s.fetch_errors += 1;
                    s.last_error = format!("fetch: {e}");
                }
            }
        }
        job.as_ref().map(|j| (j.template.clone(), j.bound))
    }

    fn invalidate(&self) {
        *lock(&self.job) = None;
    }

    fn superseded(&self, t: &Template, refresh: bool) -> bool {
        if refresh {
            self.invalidate();
            let _ = self.current();
        }
        self.work.stale(t) || lock(&self.job).as_ref().is_some_and(|j| j.template.header.height > t.header.height)
    }

    fn gemm(&self, tx: &SyncSender<HitWork>, a: &[i8], w: &mining::Weights, m: usize) -> Result<Vec<i32>, String> {
        lock(&self.stats).gemms += 1;
        if !mining::minable(m, w.n(), w.k()) {
            return plain_gemm(a, w, m).map_err(|e| format!("{e:#}"));
        }
        if *lock(&self.busy) >= PENDING {
            lock(&self.stats).skipped_busy += 1;
            return plain_gemm(a, w, m).map_err(|e| format!("{e:#}"));
        }
        let Some((template, bound)) = self.current().filter(|(t, _)| t.header.timestamp <= now() + 2) else {
            return plain_gemm(a, w, m).map_err(|e| format!("{e:#}"));
        };
        let job = job_for(&template.header, bound).map_err(|e| format!("{e:#}"))?;
        let want = if !self.solo {
            MAX_SHARES_PER_GEMM
        } else if lock(&self.submitted).contains(&template.header.parent) {
            0
        } else {
            1
        };
        let t = Instant::now();
        let out = mine_gemm(&job, a, w, m, want).map_err(|e| format!("{e:#}"))?;
        let mine_secs = t.elapsed().as_secs_f64();
        let dup = self.solo && !out.hits.is_empty() && !lock(&self.submitted).insert(template.header.parent);
        let send: Vec<PlainProof> = if dup { Vec::new() } else { out.hits };
        let hits = out.tiles.iter().filter(|t| t.hit).count() as u64;
        {
            let mut s = lock(&self.stats);
            s.mined_gemms += 1;
            s.tiles += out.tiles.len() as u64;
            s.hits += hits;
            s.mine_secs_total += mine_secs;
        }
        for plain in send {
            *lock(&self.busy) += 1;
            match tx.try_send(HitWork { template: template.clone(), plain }) {
                Ok(()) => lock(&self.stats).queued += 1,
                Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                    *lock(&self.busy) -= 1;
                    lock(&self.stats).dropped += 1;
                }
            }
        }
        Ok(out.c)
    }

    fn prove_loop(self: Arc<Self>, rx: Receiver<HitWork>, pool: Option<rayon::ThreadPool>) {
        let prover = PouwProver::new();
        while let Ok(HitWork { template, plain }) = rx.recv() {
            if self.superseded(&template, !self.solo && !self.plain) {
                lock(&self.stats).skipped_stale += 1;
                *lock(&self.busy) -= 1;
                continue;
            }
            let mut h: Header = template.header;
            let t = Instant::now();
            let mut prove = || if self.plain { seal_plain(&mut h, &plain) } else { prover.prove_plain(&mut h, &plain) };
            let r = match &pool {
                Some(p) => p.install(prove),
                None => prove(),
            };
            let secs = t.elapsed().as_secs_f64();
            match r {
                Err(e) => {
                    let mut s = lock(&self.stats);
                    s.prove_errors += 1;
                    s.last_error = format!("prove: {e:#}");
                }
                Ok(cert) => {
                    {
                        let mut s = lock(&self.stats);
                        s.proved += 1;
                        s.prove_secs_total += secs;
                    }
                    match self.work.submit(&template, &h, &cert, secs) {
                        Ok(counted) => {
                            let mut s = lock(&self.stats);
                            if counted {
                                s.accepted += 1;
                            } else {
                                s.rejected += 1;
                            }
                        }
                        Err(e) => {
                            let mut s = lock(&self.stats);
                            s.rejected += 1;
                            s.last_error = format!("submit: {e}");
                        }
                    }
                    if self.solo {
                        self.invalidate();
                    }
                }
            }
            *lock(&self.busy) -= 1;
        }
    }
}

fn int8_buffer(py: Python<'_>, obj: &Bound<'_, PyAny>, len: usize, what: &str) -> PyResult<Vec<i8>> {
    let buf = PyBuffer::<i8>::get(obj).map_err(|e| PyValueError::new_err(format!("{what}: expected an int8 buffer ({e})")))?;
    if buf.item_count() != len {
        return Err(PyValueError::new_err(format!("{what}: expected {len} elements, got {}", buf.item_count())));
    }
    buf.to_vec(py)
}

fn i32_bytes<'py>(py: Python<'py>, c: &[i32]) -> Bound<'py, PyBytes> {
    let mut b = Vec::with_capacity(c.len() * 4);
    for v in c {
        b.extend_from_slice(&v.to_le_bytes());
    }
    PyBytes::new(py, &b)
}

#[pyclass(frozen)]
struct Weights(Arc<mining::Weights>);

#[pymethods]
impl Weights {
    #[new]
    fn new(py: Python<'_>, bt: &Bound<'_, PyAny>, n: usize, k: usize) -> PyResult<Self> {
        let len = n.checked_mul(k).ok_or_else(|| PyValueError::new_err("n*k overflows"))?;
        let bt = int8_buffer(py, bt, len, "bt")?;
        let w = py.allow_threads(move || mining::Weights::new(bt, n, k)).map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
        Ok(Self(Arc::new(w)))
    }

    #[getter]
    fn n(&self) -> usize {
        self.0.n()
    }

    #[getter]
    fn k(&self) -> usize {
        self.0.k()
    }
}

fn activations(py: Python<'_>, a: &Bound<'_, PyAny>, m: usize, k: usize) -> PyResult<Vec<i8>> {
    let len = m.checked_mul(k).ok_or_else(|| PyValueError::new_err("m*k overflows"))?;
    int8_buffer(py, a, len, "a")
}

#[pyclass]
struct Miner {
    inner: Arc<Inner>,
    tx: SyncSender<HitWork>,
}

#[pymethods]
impl Miner {
    #[new]
    #[pyo3(signature = (rpc=None, payee=None, pool=None, pool_id=None, key=None, refresh_ms=500, rpc_cookie=None, rpc_user=None, rpc_password_file=None, worker=None, plain_shares=false, prove_threads=0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        rpc: Option<String>,
        payee: Option<String>,
        pool: Option<String>,
        pool_id: Option<String>,
        key: Option<String>,
        refresh_ms: u64,
        rpc_cookie: Option<String>,
        rpc_user: Option<String>,
        rpc_password_file: Option<String>,
        worker: Option<String>,
        plain_shares: bool,
        prove_threads: usize,
    ) -> PyResult<Self> {
        let cli = Cli {
            rpc: RpcArgs {
                rpc: rpc.map(|r| r.parse()).transpose().map_err(|e| PyValueError::new_err(format!("rpc: {e}")))?,
                rpc_cookie: rpc_cookie.map(PathBuf::from),
                rpc_user,
                rpc_password_file: rpc_password_file.map(PathBuf::from),
            },
            payee,
            pool: pool.map(|p| p.parse()).transpose().map_err(|e: String| PyValueError::new_err(e))?,
            pool_id,
            key: key.map(PathBuf::from),
            worker: worker.unwrap_or_default(),
            plain_shares,
            blocks: None,
            interval_ms: 0,
            yield_to: None,
        };
        let solo = cli.rpc.rpc.is_some();
        if plain_shares && cli.pool.is_none() {
            return Err(PyValueError::new_err("plain_shares requires pool mode"));
        }
        let work = connect(&cli).map_err(PyRuntimeError::new_err)?;
        let inner = Arc::new(Inner {
            work,
            solo,
            plain: plain_shares,
            refresh: Duration::from_millis(refresh_ms),
            job: Mutex::new(None),
            submitted: Mutex::new(HashSet::new()),
            stats: Mutex::new(Stats::default()),
            busy: Mutex::new(0),
        });
        let pool = match prove_threads {
            0 => None,
            n => Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .thread_name(|i| format!("bombyx-prove-{i}"))
                    .build()
                    .map_err(|e| PyRuntimeError::new_err(format!("prover threads: {e}")))?,
            ),
        };
        let (tx, rx) = sync_channel(PENDING as usize);
        let worker = Arc::clone(&inner);
        thread::Builder::new()
            .name("bombyx-prove".into())
            .spawn(move || worker.prove_loop(rx, pool))
            .map_err(|e| PyRuntimeError::new_err(format!("spawn prover: {e}")))?;
        Ok(Self { inner, tx })
    }

    fn gemm<'py>(&self, py: Python<'py>, a: &Bound<'py, PyAny>, w: &Bound<'py, Weights>, m: usize) -> PyResult<Bound<'py, PyBytes>> {
        let w = Arc::clone(&w.get().0);
        let a = activations(py, a, m, w.k())?;
        let (inner, tx) = (Arc::clone(&self.inner), self.tx.clone());
        let c = py.allow_threads(move || inner.gemm(&tx, &a, &w, m)).map_err(PyValueError::new_err)?;
        Ok(i32_bytes(py, &c))
    }

    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = lock(&self.inner.stats).clone();
        let d = PyDict::new(py);
        for (k, v) in [
            ("gemms", s.gemms),
            ("mined_gemms", s.mined_gemms),
            ("tiles", s.tiles),
            ("hits", s.hits),
            ("queued", s.queued),
            ("dropped", s.dropped),
            ("skipped_busy", s.skipped_busy),
            ("skipped_stale", s.skipped_stale),
            ("proved", s.proved),
            ("prove_errors", s.prove_errors),
            ("accepted", s.accepted),
            ("rejected", s.rejected),
            ("fetch_errors", s.fetch_errors),
        ] {
            d.set_item(k, v)?;
        }
        d.set_item("prove_secs_total", s.prove_secs_total)?;
        d.set_item("mine_secs_total", s.mine_secs_total)?;
        d.set_item("last_error", s.last_error)?;
        d.set_item("plain_shares", self.inner.plain)?;
        Ok(d)
    }

    fn wait_idle(&self, py: Python<'_>, timeout_s: f64) -> bool {
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || {
            let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.0));
            loop {
                if *lock(&inner.busy) == 0 {
                    return true;
                }
                if Instant::now() >= deadline {
                    return false;
                }
                thread::sleep(Duration::from_millis(50));
            }
        })
    }
}

#[pyfunction]
fn plain<'py>(py: Python<'py>, a: &Bound<'py, PyAny>, w: &Bound<'py, Weights>, m: usize) -> PyResult<Bound<'py, PyBytes>> {
    let w = Arc::clone(&w.get().0);
    let a = activations(py, a, m, w.k())?;
    let c = py.allow_threads(move || plain_gemm(&a, &w, m)).map_err(|e| PyValueError::new_err(format!("{e:#}")))?;
    Ok(i32_bytes(py, &c))
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[pyfunction]
fn plain_cuda(py: Python<'_>, a_ptr: u64, a_rows: usize, m: usize, w: &Bound<'_, Weights>, c_ptr: u64) -> PyResult<()> {
    let w = Arc::clone(&w.get().0);
    let (d, g) = w.cuda().ok_or_else(|| PyValueError::new_err("weights are not on a CUDA device"))?;
    if m == 0 || a_rows < m.div_ceil(32) * 32 {
        return Err(PyValueError::new_err("a must hold m rows padded to a multiple of 32"));
    }
    // SAFETY: the Python caller (bombyx_worker.linear) passes data_ptr() of contiguous CUDA tensors on device 0:
    // a is a_rows×k int8 with a_rows ≥ pad32(m), c is m×n int32; torch keeps both alive and runs on the same legacy
    // default stream, so the launch is ordered after a is written and before c is read.
    py.allow_threads(|| unsafe { d.plain_device(a_ptr, m, g, c_ptr) }).map_err(PyValueError::new_err)
}

#[pyfunction]
fn device() -> String {
    mining::device_name()
}

#[pyfunction]
fn minable(m: usize, n: usize, k: usize) -> bool {
    mining::minable(m, n, k)
}

#[pymodule]
fn bombyx_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Miner>()?;
    m.add_class::<Weights>()?;
    m.add_function(wrap_pyfunction!(plain, m)?)?;
    m.add_function(wrap_pyfunction!(minable, m)?)?;
    m.add_function(wrap_pyfunction!(device, m)?)?;
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    m.add_function(wrap_pyfunction!(plain_cuda, m)?)?;
    m.add("INT7_MIN", mining::INT7_MIN)?;
    m.add("INT7_MAX", mining::INT7_MAX)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::atomic::{AtomicU64, Ordering};

    use bombyx_consensus::{Certificate, ConsensusParams};
    use bombyx_primitives::U256;

    use super::*;

    struct Pool {
        height: Arc<AtomicU64>,
        fetches: Arc<AtomicU64>,
    }

    impl Work for Pool {
        fn fetch(&self) -> bombyx_prover::Result<(Template, Target)> {
            self.fetches.fetch_add(1, Ordering::SeqCst);
            Ok((template(self.height.load(Ordering::SeqCst)), U256::MAX))
        }
        fn submit(&self, _: &Template, _: &Header, _: &Certificate, _: f64) -> bombyx_prover::Result<bool> {
            Ok(true)
        }
    }

    fn template(height: u64) -> Template {
        let z = Hash48::ZERO;
        let header = Header {
            version: bombyx_consensus::HEADER_V3,
            chain_id: ConsensusParams::devnet_pouw().chain_id,
            height,
            parent: z,
            anchor: z,
            tx_root: z,
            state_root: z,
            vote_key: z,
            timestamp: 0,
            target: U256::MAX,
            kernel_profile_id: 0,
            statement_commitment: z,
        };
        Template { header, reward: 0 }
    }

    fn inner(height: u64) -> (Inner, Arc<AtomicU64>, Arc<AtomicU64>) {
        let (h, f) = (Arc::new(AtomicU64::new(height)), Arc::new(AtomicU64::new(0)));
        let inner = Inner {
            work: Box::new(Pool { height: Arc::clone(&h), fetches: Arc::clone(&f) }),
            solo: false,
            plain: false,
            refresh: Duration::from_secs(3600),
            job: Mutex::new(None),
            submitted: Mutex::new(HashSet::new()),
            stats: Mutex::new(Stats::default()),
            busy: Mutex::new(0),
        };
        (inner, h, f)
    }

    #[test]
    fn refresh_skips_a_hit_once_the_pool_has_moved_on() {
        let (inner, height, fetches) = inner(5);
        let mined = inner.current().unwrap().0;
        height.store(6, Ordering::SeqCst);
        assert!(!inner.superseded(&mined, false), "the cached job still says height 5");
        assert!(inner.superseded(&mined, true));
        assert_eq!(fetches.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn refresh_keeps_a_hit_while_its_height_is_current() {
        let (inner, _, fetches) = inner(5);
        let mined = inner.current().unwrap().0;
        assert!(!inner.superseded(&mined, true));
        assert_eq!(fetches.load(Ordering::SeqCst), 2);
        assert!(!inner.superseded(&mined, false));
        assert_eq!(fetches.load(Ordering::SeqCst), 2);
    }
}
