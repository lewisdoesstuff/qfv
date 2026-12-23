//! Tests that need a switch a process latches once (the backend, the
//! relay, the title-VA table) run in a child of the same test exe with what
//! they need, and their result there is theirs (main 12-01: such tests
//! returned at once without it and counted as passed in every suite).
//!
//! A test that finds its process without what it needs calls
//! [`run_self_in_child`] and returns. The child, marked with [`MARK`], runs
//! that test alone; it finds there what it needs, or
//! [`run_self_in_child`] panics instead of running yet another child.

/// The environment variable that marks a child, set to its test's name.
pub(crate) const MARK: &str = "VICTORY_TEST_CHILD";

/// What a line of a child's output starts with when the parent, whose own
/// output is what a run shows, repeats it: something the test did not check.
pub(crate) const NOTE: &str = "not checked: ";

/// The current test's name.
fn current() -> String {
    std::thread::current()
        .name()
        .map(str::to_owned)
        .expect("the test's thread is named after it")
}

/// Whether this process is the current test's child.
pub(crate) fn is_child() -> bool {
    std::env::var(MARK).is_ok_and(|g| g == current())
}

/// The current test, which this process cannot run (`why`), is run alone in
/// a child with `env`, and must pass there. Panics in the child itself: what
/// `env` should give is not there.
pub(crate) fn run_self_in_child(env: &[(&str, &str)], why: &str) {
    assert!(!is_child(), "{why}, in a child of its own with {env:?}");
    let test = current();
    let out = std::process::Command::new(std::env::current_exe().expect("the test exe"))
        .args([&test, "--exact", "--test-threads=1", "--show-output"])
        .env(MARK, &test)
        .envs(env.iter().copied())
        .output()
        .expect("the test exe runs again");
    let log = format!(
        "{}\n{}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        log.lines().any(|l| l == format!("test {test} ... ok")),
        "{test}: {why}; in a child with {env:?} it did not pass:\n{log}"
    );
    for l in log.lines().filter(|l| l.starts_with(NOTE)) {
        eprintln!("{l}");
    }
}
