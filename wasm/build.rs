fn main() {
    // The caller lays out its arrays above this address.
    println!("cargo:rustc-link-arg=--export=__heap_base");
}
