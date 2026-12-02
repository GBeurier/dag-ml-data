use std::path::Path;
use std::process::Command;

#[test]
fn fingerprint_schema_checks_represented_grid_coordinates() {
    let examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let fingerprint = |relative_path: &str| {
        Command::new(env!("CARGO_BIN_EXE_dag-ml-data-cli"))
            .arg("fingerprint-schema")
            .arg(examples.join(relative_path))
            .output()
            .unwrap()
    };

    let valid = fingerprint("minimal_schema.json");
    assert!(valid.status.success(), "{:?}", valid.stderr);
    assert_eq!(
        String::from_utf8_lossy(&valid.stdout).trim(),
        "e1b5174cbd2b6282d9d4017ba3b1f8dc2ad829b020e4e3df3bc9689496164ba0"
    );
    for (path, message) in [
        ("schema_grid_overflow.json", "is not finite"),
        ("schema_grid_coincident.json", "coincide in binary64"),
    ] {
        let output = fingerprint(&format!("fixtures/coordinates/{path}"));
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(diagnostic.contains("`wavelength`"), "{diagnostic}");
        assert!(diagnostic.contains(message), "{diagnostic}");
    }
}
