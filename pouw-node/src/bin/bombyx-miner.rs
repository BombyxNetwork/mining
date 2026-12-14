#![deny(clippy::unwrap_used, clippy::expect_used, clippy::cast_possible_truncation)]

use std::collections::HashSet;
use std::net::{SocketAddr, ToSocketAddrs};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

type Result<T> = std::result::Result<T, String>;

const DEFAULT_CONFIG: &str = "/data/miner.toml";
const DEFAULT_KEY: &str = "/data/miner.key";
const PROVER: &str = "bombyx-prover-pouw";
const NODE: &str = "bombyxd-pouw";
const WORKER_MAX: usize = 32;
const CONFIG_MAX: u64 = 64 * 1024;

const USAGE: &str = "\
Usage: bombyx-miner [--config <file>] [options]

The default config file is /data/miner.toml (if missing, only the command line is used); command line options override the file.
  --config <file>       path to miner.toml (must exist if given)
  --mode solo|pool      default: pool if --pool is given, otherwise solo
  --network devnet|testnet  network (only affects displayed addresses; default devnet)
Pool:
  --pool <host:port>    pool endpoint (encrypted channel); plain://host:port for plain text (development)
  --pool-id <address>   expected pool address (64 hex digits)
  --key <file>          login key (default /data/miner.key, generated if missing)
  --worker <name>       worker name (up to 32 bytes, A-Z a-z 0-9 . _ -)
  --plain-shares true|false  submit plain witness shares: no ZK proving on this machine; the pool recomputes and proves (default false)
Solo:
  --rpc <host:port>     node JSON-RPC
  --rpc-cookie <file>   node cookie file
  --payee <address>     block reward address
General:
  --interval-ms <ms>    delay between attempts
  --yield-to <file>     pause while an inference worker holds this lock file (bombyx-worker run --hold-lock),
                        so the machine mines inference work when it has orders and random matrices otherwise
";

#[derive(Debug, Clone, PartialEq, Eq)]
enum Value {
    Str(String),
    Int(u64),
    Bool(bool),
}

#[derive(Debug, PartialEq, Eq)]
struct Entry {
    line: usize,
    key: String,
    value: Value,
}

fn parse_toml(src: &str) -> Result<Vec<Entry>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for (i, raw) in src.lines().enumerate() {
        let line = i + 1;
        let err = |m: &str| format!("line {line}: {m}");
        let s = raw.trim_matches([' ', '\t']);
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        if s.starts_with('[') {
            return Err(err("tables are not supported (flat key = value only)"));
        }
        let Some((k, rest)) = s.split_once('=') else {
            return Err(err("expected key = value"));
        };
        let key = k.trim_matches([' ', '\t']);
        if key.is_empty() || !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-') {
            return Err(err(&format!("invalid key {key:?} (bare keys [A-Za-z0-9_-] only)")));
        }
        let (value, tail) = parse_value(rest.trim_start_matches([' ', '\t'])).map_err(|m| err(&m))?;
        let tail = tail.trim_start_matches([' ', '\t']);
        if !(tail.is_empty() || tail.starts_with('#')) {
            return Err(err(&format!("unexpected text after value: {tail:?}")));
        }
        if let Some(c) = tail.chars().find(|c| c.is_control() && *c != '\t') {
            return Err(err(&format!("control character {c:?} in comment")));
        }
        if !seen.insert(key.to_string()) {
            return Err(err(&format!("duplicate key {key:?}")));
        }
        out.push(Entry { line, key: key.to_string(), value });
    }
    Ok(out)
}

fn parse_value(s: &str) -> Result<(Value, &str)> {
    match s.chars().next() {
        None => Err("missing value".into()),
        Some('"') => {
            let body = &s[1..];
            let end = body.find('"').ok_or("unterminated string")?;
            let v = &body[..end];
            if v.contains('\\') {
                return Err("escape sequences are not supported in strings".into());
            }
            if v.chars().any(|c| c.is_control() && c != '\t') {
                return Err("control character in string".into());
            }
            Ok((Value::Str(v.to_string()), &body[end + 1..]))
        }
        Some('[') => Err("arrays are not supported".into()),
        Some('{') => Err("inline tables are not supported".into()),
        Some('\'') => Err("literal strings are not supported; use \"...\"".into()),
        Some(_) => {
            let end = s.find([' ', '\t', '#']).unwrap_or(s.len());
            let (tok, rest) = s.split_at(end);
            let v = match tok {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                t if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) => {
                    if t.len() > 1 && t.starts_with('0') {
                        return Err(format!("integer {t:?} has a leading zero"));
                    }
                    Value::Int(t.parse().map_err(|_| format!("integer {t:?} out of range"))?)
                }
                t => return Err(format!("unsupported value {t:?} (string, non-negative integer, true or false)")),
            };
            Ok((v, rest))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Solo,
    Pool,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Settings {
    mode: Option<String>,
    network: Option<String>,
    pool: Option<String>,
    pool_id: Option<String>,
    key: Option<String>,
    worker: Option<String>,
    payee: Option<String>,
    rpc: Option<String>,
    rpc_cookie: Option<String>,
    interval_ms: Option<u64>,
    plain_shares: Option<bool>,
    yield_to: Option<String>,
}

impl Settings {
    fn str_slot(&mut self, key: &str) -> Option<&mut Option<String>> {
        Some(match key {
            "mode" => &mut self.mode,
            "network" => &mut self.network,
            "pool" => &mut self.pool,
            "pool_id" => &mut self.pool_id,
            "key" => &mut self.key,
            "worker" => &mut self.worker,
            "payee" => &mut self.payee,
            "rpc" => &mut self.rpc,
            "rpc_cookie" => &mut self.rpc_cookie,
            "yield_to" => &mut self.yield_to,
            _ => return None,
        })
    }

    fn apply_file(&mut self, entries: Vec<Entry>) -> Result<()> {
        for Entry { line, key, value } in entries {
            match (key.as_str(), value) {
                ("interval_ms", Value::Int(n)) => self.interval_ms = Some(n),
                ("interval_ms", _) => return Err(format!("line {line}: interval_ms must be an integer")),
                ("plain_shares", Value::Bool(b)) => self.plain_shares = Some(b),
                ("plain_shares", _) => return Err(format!("line {line}: plain_shares must be true or false")),
                (k, Value::Str(s)) => match self.str_slot(k) {
                    Some(slot) => *slot = Some(s),
                    None => return Err(format!("line {line}: unknown key {k:?}")),
                },
                (k, _) => match self.str_slot(k) {
                    Some(_) => return Err(format!("line {line}: {k} must be a string")),
                    None => return Err(format!("line {line}: unknown key {k:?}")),
                },
            }
        }
        Ok(())
    }

    fn overlay(&mut self, cli: Settings) {
        macro_rules! take {
            ($($f:ident),*) => { $(if cli.$f.is_some() { self.$f = cli.$f; })* };
        }
        take!(mode, network, pool, pool_id, key, worker, payee, rpc, rpc_cookie, interval_ms, plain_shares, yield_to);
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Args {
    config: Option<String>,
    set: Settings,
    help: bool,
}

fn parse_args(argv: &[String]) -> Result<Args> {
    let mut a = Args::default();
    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        if arg == "-h" || arg == "--help" {
            a.help = true;
            continue;
        }
        let Some(flag) = arg.strip_prefix("--") else {
            return Err(format!("unexpected argument {arg:?}"));
        };
        let (name, inline) = match flag.split_once('=') {
            Some((n, v)) => (n, Some(v.to_string())),
            None => (flag, None),
        };
        let v = match inline {
            Some(v) => v,
            None => it.next().cloned().ok_or_else(|| format!("--{name} needs a value"))?,
        };
        if name == "config" {
            a.config = Some(v);
        } else if name == "interval-ms" {
            a.set.interval_ms = Some(v.parse().map_err(|_| format!("--interval-ms: {v:?} is not a non-negative integer"))?);
        } else if name == "plain-shares" {
            a.set.plain_shares = Some(match v.as_str() {
                "true" => true,
                "false" => false,
                _ => return Err(format!("--plain-shares: {v:?} is not true or false")),
            });
        } else {
            match a.set.str_slot(&name.replace('-', "_")) {
                Some(slot) => *slot = Some(v),
                None => return Err(format!("unknown option --{name} (see --help)")),
            }
        }
    }
    Ok(a)
}

fn load_config(path: Option<&str>) -> Result<Settings> {
    let (p, explicit) = match path {
        Some(p) => (Path::new(p), true),
        None => (Path::new(DEFAULT_CONFIG), false),
    };
    let mut s = Settings::default();
    let meta = match std::fs::metadata(p) {
        Ok(m) => m,
        Err(e) if !explicit && e.kind() == std::io::ErrorKind::NotFound => return Ok(s),
        Err(e) => return Err(format!("{}: {e}", p.display())),
    };
    if meta.len() > CONFIG_MAX {
        return Err(format!("{}: larger than {CONFIG_MAX} bytes", p.display()));
    }
    let src = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
    s.apply_file(parse_toml(&src).map_err(|e| format!("{}: {e}", p.display()))?)
        .map_err(|e| format!("{}: {e}", p.display()))?;
    eprintln!("[miner] config {}", p.display());
    Ok(s)
}

fn check_worker(w: &str) -> Result<()> {
    if w.len() > WORKER_MAX {
        return Err(format!("worker name longer than {WORKER_MAX} bytes"));
    }
    if !w.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-')) {
        return Err("worker name may only contain A-Z a-z 0-9 . _ -".into());
    }
    Ok(())
}

fn resolve(what: &str, ep: &str) -> Result<String> {
    let (prefix, hostport) = match ep.strip_prefix("plain://") {
        Some(h) => ("plain://", h),
        None => ("", ep),
    };
    if hostport.parse::<SocketAddr>().is_ok() {
        return Ok(ep.to_string());
    }
    let addr = hostport
        .to_socket_addrs()
        .map_err(|e| format!("{what} {ep:?}: {e}"))?
        .next()
        .ok_or_else(|| format!("{what} {ep:?}: no address"))?;
    Ok(format!("{prefix}{addr}"))
}

fn sibling(dir: &Path, name: &str) -> PathBuf {
    dir.join(name)
}

fn node_cmd(dir: &Path, network: &str, args: &[&str]) -> Result<String> {
    let o = Command::new(sibling(dir, NODE))
        .args(["--network", network])
        .args(args)
        .output()
        .map_err(|e| format!("{NODE}: {e}"))?;
    if !o.status.success() {
        return Err(format!("{NODE} {}: {}", args.join(" "), String::from_utf8_lossy(&o.stderr).trim()));
    }
    Ok(String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").to_string())
}

fn prover_args(s: &Settings, ensure_key: &mut dyn FnMut(&str) -> Result<()>) -> Result<Vec<String>> {
    let mode = match s.mode.as_deref() {
        Some("pool") => Mode::Pool,
        Some("solo") => Mode::Solo,
        Some(m) => return Err(format!("mode {m:?}: expected \"pool\" or \"solo\"")),
        None if s.pool.is_some() => Mode::Pool,
        None => Mode::Solo,
    };
    let mut a = Vec::new();
    match mode {
        Mode::Pool => {
            let pool = s.pool.as_deref().ok_or("pool mode needs pool (--pool host:port)")?;
            let key = s.key.as_deref().unwrap_or(DEFAULT_KEY);
            let worker = s.worker.as_deref().unwrap_or("");
            check_worker(worker)?;
            ensure_key(key)?;
            a.extend(["--pool".to_string(), resolve("pool", pool)?]);
            if let Some(id) = &s.pool_id {
                a.extend(["--pool-id".to_string(), id.clone()]);
            }
            a.extend(["--key".to_string(), key.to_string()]);
            if !worker.is_empty() {
                a.extend(["--worker".to_string(), worker.to_string()]);
            }
            if s.plain_shares == Some(true) {
                a.push("--plain-shares".to_string());
            }
        }
        Mode::Solo => {
            if s.plain_shares == Some(true) {
                return Err("plain_shares needs pool mode".into());
            }
            let rpc = s.rpc.as_deref().ok_or("solo mode needs rpc (--rpc host:port), or give --pool for pool mode")?;
            let payee = s.payee.as_deref().ok_or("solo mode needs payee (--payee <address>)")?;
            a.extend(["--rpc".to_string(), resolve("rpc", rpc)?]);
            if let Some(c) = &s.rpc_cookie {
                a.extend(["--rpc-cookie".to_string(), c.clone()]);
            }
            a.extend(["--payee".to_string(), payee.to_string()]);
        }
    }
    if let Some(n) = s.interval_ms {
        a.extend(["--interval-ms".to_string(), n.to_string()]);
    }
    if let Some(f) = &s.yield_to {
        a.extend(["--yield-to".to_string(), f.clone()]);
    }
    Ok(a)
}

fn run(argv: &[String]) -> Result<std::io::Error> {
    let args = parse_args(argv)?;
    if args.help {
        print!("{USAGE}");
        std::process::exit(0);
    }
    let mut s = load_config(args.config.as_deref())?;
    s.overlay(args.set);
    let network = s.network.clone().unwrap_or_else(|| "devnet".into());
    if !matches!(network.as_str(), "devnet" | "testnet") {
        return Err(format!("network {network:?}: expected \"devnet\" or \"testnet\""));
    }
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let dir = exe.parent().ok_or("current_exe has no parent directory")?.to_path_buf();
    let mut ensure_key = |key: &str| -> Result<()> {
        let addr = if Path::new(key).exists() {
            node_cmd(&dir, &network, &["address", "--key", key])?
        } else {
            let a = node_cmd(&dir, &network, &["keygen", "--out", key])?;
            eprintln!("[miner] created key {key} (back it up: it owns your mining rewards)");
            a
        };
        eprintln!("[miner] address {addr}");
        Ok(())
    };
    let pa = prover_args(&s, &mut ensure_key)?;
    eprintln!("[miner] exec {PROVER} {}", pa.join(" "));
    Ok(Command::new(sibling(&dir, PROVER)).args(&pa).exec())
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match run(&argv) {
        Ok(e) => {
            eprintln!("error: exec {PROVER}: {e}");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn e(line: usize, key: &str, value: Value) -> Entry {
        Entry { line, key: key.into(), value }
    }

    #[test]
    fn toml_good() {
        let src = "# miner config\n\nmode = \"pool\"  # comment\npool=\"10.0.0.2:18500\"\n\tworker = \"rig-a\"\ninterval_ms = 0\nx = 250\nflag = true\nno = false\nempty = \"\"\nhash = \"a#b\"\r\n";
        assert_eq!(
            parse_toml(src).unwrap(),
            vec![
                e(3, "mode", Value::Str("pool".into())),
                e(4, "pool", Value::Str("10.0.0.2:18500".into())),
                e(5, "worker", Value::Str("rig-a".into())),
                e(6, "interval_ms", Value::Int(0)),
                e(7, "x", Value::Int(250)),
                e(8, "flag", Value::Bool(true)),
                e(9, "no", Value::Bool(false)),
                e(10, "empty", Value::Str(String::new())),
                e(11, "hash", Value::Str("a#b".into())),
            ]
        );
        assert_eq!(parse_toml("").unwrap(), vec![]);
        assert_eq!(parse_toml(&format!("n = {}", u64::MAX)).unwrap(), vec![e(1, "n", Value::Int(u64::MAX))]);
    }

    #[test]
    fn toml_bad() {
        for (src, want) in [
            ("[pool]\nx = 1", "line 1: tables"),
            ("a = 1\n[[x]]", "line 2: tables"),
            ("a = [1, 2]", "line 1: arrays"),
            ("a = { b = 1 }", "line 1: inline tables"),
            ("a.b = 1", "line 1: invalid key"),
            ("\"a\" = 1", "line 1: invalid key"),
            ("= 1", "line 1: invalid key"),
            ("a", "line 1: expected key = value"),
            ("a =", "line 1: missing value"),
            ("a = 'x'", "line 1: literal strings"),
            ("a = \"x", "line 1: unterminated string"),
            ("a = \"x\\ty\"", "line 1: escape sequences"),
            ("a = \"x\" y", "line 1: unexpected text"),
            ("a = 1 2", "line 1: unexpected text"),
            ("a = 01", "line 1: integer \"01\" has a leading zero"),
            ("a = -1", "line 1: unsupported value"),
            ("a = 1_000", "line 1: unsupported value"),
            ("a = 1.5", "line 1: unsupported value"),
            ("a = 18446744073709551616", "line 1: integer \"18446744073709551616\" out of range"),
            ("a = True", "line 1: unsupported value"),
            ("a = 1\n# c\na = 2", "line 3: duplicate key \"a\""),
        ] {
            let got = parse_toml(src).unwrap_err();
            assert!(got.starts_with(want), "{src:?}: got {got:?}, want prefix {want:?}");
        }
    }

    #[test]
    fn settings_from_file() {
        let mut s = Settings::default();
        s.apply_file(parse_toml("pool = \"p:1\"\nworker = \"rig-b\"\ninterval_ms = 5").unwrap()).unwrap();
        assert_eq!(s.pool.as_deref(), Some("p:1"));
        assert_eq!(s.worker.as_deref(), Some("rig-b"));
        assert_eq!(s.interval_ms, Some(5));
        for (src, want) in [
            ("wrker = \"x\"", "line 1: unknown key \"wrker\""),
            ("a = 1\nfoo = true", "line 1: unknown key \"a\""),
            ("worker = 3", "line 1: worker must be a string"),
            ("\ninterval_ms = \"5\"", "line 2: interval_ms must be an integer"),
        ] {
            let got = Settings::default().apply_file(parse_toml(src).unwrap()).unwrap_err();
            assert_eq!(got, want, "{src:?}");
        }
    }

    fn argv(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn cli_overrides_file() {
        let mut s = Settings::default();
        s.apply_file(parse_toml("pool = \"1.2.3.4:5\"\nworker = \"rig-b\"\nkey = \"/k\"").unwrap()).unwrap();
        let a = parse_args(&argv(&["--worker", "rig-a", "--interval-ms=7", "--pool-id", "ab", "--config", "/c.toml"])).unwrap();
        assert_eq!(a.config.as_deref(), Some("/c.toml"));
        s.overlay(a.set);
        assert_eq!(s.worker.as_deref(), Some("rig-a"));
        assert_eq!(s.pool.as_deref(), Some("1.2.3.4:5"));
        assert_eq!(s.key.as_deref(), Some("/k"));
        assert_eq!(s.pool_id.as_deref(), Some("ab"));
        assert_eq!(s.interval_ms, Some(7));
        assert!(parse_args(&argv(&["--bogus", "1"])).unwrap_err().contains("unknown option --bogus"));
        assert!(parse_args(&argv(&["--pool"])).unwrap_err().contains("needs a value"));
        assert!(parse_args(&argv(&["pool"])).unwrap_err().contains("unexpected argument"));
        assert!(parse_args(&argv(&["--interval-ms", "-1"])).is_err());
        assert!(parse_args(&argv(&["--rpc_cookie", "x"])).is_ok());
        assert_eq!(parse_args(&argv(&["--plain-shares", "true"])).unwrap().set.plain_shares, Some(true));
        assert!(parse_args(&argv(&["--plain-shares", "yes"])).unwrap_err().contains("not true or false"));
    }

    #[test]
    fn prover_command_lines() {
        let mut keys = Vec::new();
        let mut ensure = |k: &str| -> Result<()> {
            keys.push(k.to_string());
            Ok(())
        };
        let s = Settings { pool: Some("plain://127.0.0.1:9".into()), worker: Some("rig-a".into()), ..Default::default() };
        assert_eq!(
            prover_args(&s, &mut ensure).unwrap(),
            argv(&["--pool", "plain://127.0.0.1:9", "--key", DEFAULT_KEY, "--worker", "rig-a"])
        );
        let s = Settings {
            mode: Some("solo".into()),
            pool: Some("127.0.0.1:9".into()),
            rpc: Some("127.0.0.1:18445".into()),
            rpc_cookie: Some("/n.cookie".into()),
            payee: Some("dbx1x".into()),
            interval_ms: Some(3),
            ..Default::default()
        };
        assert_eq!(
            prover_args(&s, &mut ensure).unwrap(),
            argv(&["--rpc", "127.0.0.1:18445", "--rpc-cookie", "/n.cookie", "--payee", "dbx1x", "--interval-ms", "3"])
        );
        assert_eq!(keys, vec![DEFAULT_KEY.to_string()]);
        let bad = |s: Settings| prover_args(&s, &mut |_: &str| -> Result<()> { Ok(()) }).unwrap_err();
        assert!(bad(Settings::default()).contains("solo mode needs rpc"));
        assert!(bad(Settings { mode: Some("pool".into()), ..Default::default() }).contains("pool mode needs pool"));
        assert!(bad(Settings { mode: Some("x".into()), ..Default::default() }).contains("expected"));
        let w = |n: &str| Settings { pool: Some("127.0.0.1:9".into()), worker: Some(n.into()), ..Default::default() };
        assert!(bad(w("rig a")).contains("may only contain"));
        assert!(bad(w(&"a".repeat(33))).contains("longer than 32"));
        assert!(prover_args(&w(&"a".repeat(32)), &mut |_: &str| -> Result<()> { Ok(()) }).is_ok());
        let ps = |pool: bool| Settings {
            pool: pool.then(|| "127.0.0.1:9".into()),
            rpc: Some("127.0.0.1:1".into()),
            payee: Some("p".into()),
            plain_shares: Some(true),
            ..Default::default()
        };
        assert_eq!(prover_args(&ps(true), &mut |_: &str| -> Result<()> { Ok(()) }).unwrap().last().map(String::as_str), Some("--plain-shares"));
        assert!(bad(ps(false)).contains("needs pool mode"));
        let y = Settings { pool: Some("127.0.0.1:9".into()), yield_to: Some("/data/mining.lock".into()), ..Default::default() };
        assert_eq!(prover_args(&y, &mut |_: &str| -> Result<()> { Ok(()) }).unwrap()[4..], argv(&["--yield-to", "/data/mining.lock"]));
    }

    #[test]
    fn resolve_hosts() {
        assert_eq!(resolve("pool", "10.0.0.1:5").unwrap(), "10.0.0.1:5");
        assert_eq!(resolve("pool", "plain://[::1]:5").unwrap(), "plain://[::1]:5");
        assert_eq!(resolve("pool", "localhost:5").unwrap().rsplit_once(':').unwrap().1, "5");
        assert!(resolve("pool", "no-port").is_err());
    }
}
