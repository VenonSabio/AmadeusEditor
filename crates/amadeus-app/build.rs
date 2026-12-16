// Embed the icon and version info in the Windows executable.
fn main() {
    println!("cargo:rerun-if-changed=../../assets/amadeus.ico");
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../../assets/amadeus.ico");
        res.set("ProductName", "Amadeus Editor");
        res.set("FileDescription", "Amadeus Editor — editor de vídeo livre");
        res.set("CompanyName", "VenonSabio (Caio Nazareth)");
        res.set("LegalCopyright", "GPL-3.0-or-later · VenonSabio (Caio Nazareth)");
        if let Err(e) = res.compile() {
            println!("cargo:warning=ícone não embutido: {e}");
        }
    }
}
