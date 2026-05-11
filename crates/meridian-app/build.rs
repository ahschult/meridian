fn main() {
    println!(
        "cargo:rustc-env=BUILD_DATE={}",
        std::env::var("BUILD_DATE").unwrap_or_else(|_| "unknown".to_string())
    );
}
