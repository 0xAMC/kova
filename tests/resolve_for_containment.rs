//! The public helper follows the tool rules.
#![cfg(all(unix, feature = "tools"))]

use std::os::unix::fs::symlink;

use kova_sdk::error::KovaError;
use kova_sdk::tools::resolve_for_containment;

fn tmp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().canonicalize().unwrap();
    (dir, path)
}

#[test]
fn parent_step_after_a_link_goes_where_the_os_would() {
    let (_d, base) = tmp();
    std::fs::create_dir_all(base.join("outside/sub")).unwrap();
    std::fs::create_dir_all(base.join("ws")).unwrap();
    symlink(base.join("outside/sub"), base.join("ws/link")).unwrap();
    let resolved = resolve_for_containment(&base.join("ws/link/../secret.txt")).unwrap();
    assert_eq!(resolved, base.join("outside/secret.txt"));
}

#[test]
fn dangling_link_resolves_to_its_target() {
    let (_d, base) = tmp();
    symlink(base.join("elsewhere/new.txt"), base.join("link")).unwrap();
    let resolved = resolve_for_containment(&base.join("link")).unwrap();
    assert_eq!(resolved, base.join("elsewhere/new.txt"));
}

#[test]
fn link_cycle_is_an_error() {
    let (_d, base) = tmp();
    symlink(base.join("b"), base.join("a")).unwrap();
    symlink(base.join("a"), base.join("b")).unwrap();
    let result: Result<_, KovaError> = resolve_for_containment(&base.join("a/x"));
    assert!(result.is_err(), "{result:?}");
}

#[test]
fn control_missing_components_are_kept() {
    let (_d, base) = tmp();
    let resolved = resolve_for_containment(&base.join("new/deeper/file")).unwrap();
    assert_eq!(resolved, base.join("new/deeper/file"));
}
