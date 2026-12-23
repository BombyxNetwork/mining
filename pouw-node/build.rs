fn main() {
    println!("cargo::rustc-check-cfg=cfg(gpu)");
    if std::env::var_os("CARGO_FEATURE_METAL").is_some() && std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo::rustc-cfg=gpu");
    }
}
