//! Tests that need a switch a process latches once (the relay, the
//! software adapter, the card's copies, the title-VA table) run in a child
//! of the same test exe with what they need, and their result there is
//! theirs (main 12-01: such tests returned at once without it and counted
//! as passed in every suite).
//!
//! A test that finds its process without what it needs calls
//! [`run_in_child`] and returns. The child, marked with [`MARK`], runs the
//! tests its filters name; there the same test finds what it needs, or
//! [`run_in_child`] panics instead of running yet another child.

use std::collections::HashMap;
use std::sync::Mutex;

/// The environment variable that marks a child, set to its group.
pub(crate) const MARK: &str = "VICTORY_TEST_CHILD";

/// Whether this process is the child of `group`.
pub(crate) fn is_child(group: &str) -> bool {
    std::env::var(MARK).is_ok_and(|g| g == group)
}

/// The current test, which this process cannot run (`why`), is run in a
/// child with `env`: the tests `filters` name (libtest's substring match;
/// name only tests of the group, or the child runs others' children too)
/// run there once per group, and this test must have passed there. Panics
/// in the group's own child: what `env` should give is not there.
pub(crate) fn run_in_child(group: &str, filters: &[&str], env: &[(&str, &str)], why: &str) {
    assert!(
        !is_child(group),
        "{why}, in a child of its own with {env:?}"
    );
    let test = std::thread::current()
        .name()
        .map(str::to_owned)
        .expect("the test's thread is named after it");
    static RAN: Mutex<Option<HashMap<String, String>>> = Mutex::new(None);
    let log = RAN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .entry(group.to_owned())
        .or_insert_with(|| {
            let mut child =
                std::process::Command::new(std::env::current_exe().expect("the test exe"));
            child.args(filters).arg("--test-threads=1").env(MARK, group);
            for &(k, v) in env {
                child.env(k, v);
            }
            let out = child.output().expect("the test exe runs again");
            format!(
                "{}\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
        })
        .clone();
    assert!(
        log.lines().any(|l| l == format!("test {test} ... ok")),
        "{test}: {why}; in a child with {env:?} it did not pass:\n{log}"
    );
}

/// [`run_in_child`] of the current test alone, in a child of its own
/// (its name is its group).
pub(crate) fn run_self_in_child(env: &[(&str, &str)], why: &str) {
    let test = std::thread::current()
        .name()
        .map(str::to_owned)
        .expect("the test's thread is named after it");
    run_in_child(&test, &[test.as_str(), "--exact"], env, why);
}
