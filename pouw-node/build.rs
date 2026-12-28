fn main() {
    println!("cargo::rustc-check-cfg=cfg(gpu)");
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let on = |feature: &str| std::env::var_os(format!("CARGO_FEATURE_{feature}")).is_some();
    if (on("METAL") && os == "macos") || (on("CUDA") && os == "linux") {
        println!("cargo::rustc-cfg=gpu");
    }
}
