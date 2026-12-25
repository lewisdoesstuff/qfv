//! "Lock pages in memory" (`SeLockMemoryPrivilege`), the Windows user right
//! that the game's 2 MiB pages need (`VICTORY_TITLE_LARGE_PAGES`, on by
//! default in `victory.exe`; without the right it uses 4 KiB pages).
//!
//! The launcher reads its own token, which the game inherits. Only when the
//! user presses the button does it start itself again as administrator, once,
//! with `--grant-lock-pages <SID>`: that process gives the right to the named
//! account and ends with an [`Outcome`] as its exit code. The SID is the
//! player's and not the administrator's, who can be somebody else (a standard
//! account that elevates with another one's password). Windows puts a new
//! right into tokens made from then on: the user has to sign out and in.

use std::ffi::{OsStr, OsString};

/// The flag of the elevated run.
pub const FLAG: &str = "--grant-lock-pages";

/// What the window shows about the right.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum State {
    /// Windows did not say.
    #[default]
    Unknown,
    /// This account does not have it.
    Missing,
    /// The administrator prompt is up, or the grant runs.
    Asking,
    /// Given, but this sign-in is older than the right.
    SignOut,
    /// The game can use 2 MiB pages.
    Held,
}

/// The current sign-in, as far as the right goes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Token {
    /// The token lists the right. (It is listed as disabled until a process
    /// turns it on, as `victory.exe` does.)
    pub held: bool,
    /// The sign-in's number: another one after the user signs out and in.
    pub session: String,
}

impl State {
    /// The state at start. `granted_in`: the sign-in in which the launcher
    /// gave the right (`Settings::lock_pages_session`). If the right is still
    /// missing in a later one, something took it back (a policy): it can be
    /// asked for again.
    pub fn at_start(token: Option<&Token>, granted_in: &str) -> State {
        match token {
            None => State::Unknown,
            Some(t) if t.held => State::Held,
            Some(t) if !granted_in.is_empty() && t.session == granted_in => State::SignOut,
            Some(_) => State::Missing,
        }
    }

    /// The warning to show, if any (mirrors `bar::Verdict::warning`).
    pub fn warning(self, overridden: bool) -> Option<&'static str> {
        if overridden {
            return None;
        }
        match self {
            State::Missing => Some(
                "2 MiB large pages are disabled (\"Lock pages in memory\" right is missing). \
                 Lowers CPU load (~1 ms/frame on busy city streets). Enable them in Advanced -> Performance.",
            ),
            State::SignOut => {
                Some("2 MiB large pages need a Windows sign-out and sign-in once to take effect.")
            }
            State::Held | State::Asking | State::Unknown => None,
        }
    }

    /// A short badge for the Paths lamps (mirrors `bar::Verdict::badge`).
    pub fn badge(self, overridden: bool) -> Option<(bool, &'static str)> {
        if overridden && self == State::Held {
            return None;
        }
        match self {
            State::Held => Some((true, "2 MiB large pages on")),
            State::Missing => Some((false, "2 MiB large pages off")),
            State::Asking => Some((false, "2 MiB large pages: waiting...")),
            State::SignOut => Some((false, "2 MiB large pages: sign-out needed")),
            State::Unknown => None,
        }
    }
}

/// How asking for the right went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Granted,
    /// The user said no to the administrator prompt.
    Declined,
    /// The command line is not `--grant-lock-pages [SID]`.
    BadArguments,
    /// Not the SID of a user account.
    NotAUser,
    /// The elevated run did not end in time, or ended in an unknown way.
    NoAnswer,
    /// A Windows error.
    Windows(u32),
}

const GRANTED: u32 = 0;
const BAD_ARGUMENTS: u32 = 2;
const NOT_A_USER: u32 = 3;
/// Added to a Windows error number, to tell it from the codes above.
const WINDOWS: u32 = 0x1_0000;

const ERROR_CANCELLED: u32 = 1223;

impl Outcome {
    /// The elevated run's exit code.
    pub fn exit_code(self) -> u32 {
        match self {
            Outcome::Granted => GRANTED,
            Outcome::BadArguments => BAD_ARGUMENTS,
            Outcome::NotAUser => NOT_A_USER,
            Outcome::Windows(e) => WINDOWS + (e & 0xffff),
            // Never the elevated run's own answers.
            Outcome::Declined | Outcome::NoAnswer => 1,
        }
    }

    pub fn from_exit_code(code: u32) -> Outcome {
        match code {
            GRANTED => Outcome::Granted,
            BAD_ARGUMENTS => Outcome::BadArguments,
            NOT_A_USER => Outcome::NotAUser,
            c if (WINDOWS..WINDOWS + 0x1_0000).contains(&c) => Outcome::Windows(c - WINDOWS),
            _ => Outcome::NoAnswer,
        }
    }

    /// What `ShellExecuteExW` failed with.
    fn from_shell_error(error: u32) -> Outcome {
        match error {
            ERROR_CANCELLED => Outcome::Declined,
            e => Outcome::Windows(e),
        }
    }

    /// The state after it.
    pub fn state(self) -> State {
        match self {
            Outcome::Granted => State::SignOut,
            _ => State::Missing,
        }
    }

    /// The message for the user, and whether it is a success. `None` when
    /// they said no themselves.
    pub fn message(self) -> Option<(bool, String)> {
        let why = match self {
            Outcome::Granted => {
                return Some((
                    true,
                    "Large pages are set up. Sign out of Windows and back in once to turn them on."
                        .into(),
                ));
            }
            Outcome::Declined => return None,
            Outcome::BadArguments => "the launcher was started with the wrong arguments".into(),
            Outcome::NotAUser => "this isn't a user account Windows can give the right to".into(),
            Outcome::NoAnswer => "the administrator process gave no answer".into(),
            Outcome::Windows(e) => format!("Windows error {e}"),
        };
        Some((false, format!("Couldn't enable large pages: {why}.")))
    }
}

/// Whose right the elevated run is asked to add.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    /// Not our flag: an ordinary start.
    None,
    /// The account of this SID; without one, the account it runs as.
    Grant(Option<String>),
    /// Our flag, and something after it that is no SID.
    Bad,
}

/// Reads the arguments (without the exe). The flag counts only as the first.
pub fn parse_args<I: IntoIterator<Item = OsString>>(args: I) -> Request {
    let mut args = args.into_iter();
    if args.next().as_deref() != Some(OsStr::new(FLAG)) {
        return Request::None;
    }
    match (args.next(), args.next()) {
        (None, _) => Request::Grant(None),
        (Some(sid), None) => match sid.into_string() {
            Ok(sid) if is_sid(&sid) => Request::Grant(Some(sid)),
            _ => Request::Bad,
        },
        _ => Request::Bad,
    }
}

/// `S-1-<authority>-<number>...`, in decimal. Windows also takes two-letter
/// names of groups ("BA", "WD") for a SID; those are not let through.
pub fn is_sid(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("S-1-") else {
        return false;
    };
    let mut parts = rest.split('-');
    let number = |p: &str| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
    let authority = parts
        .next()
        .is_some_and(|p| number(p) && p.parse::<u64>().is_ok_and(|n| n < 1 << 48));
    let mut count = 0;
    let subs = parts.all(|p| {
        count += 1;
        number(p) && p.parse::<u32>().is_ok()
    });
    authority && subs && (1..=15).contains(&count)
}

/// The arguments of the elevated run.
pub fn grant_arguments(sid: &str) -> String {
    format!("{FLAG} {sid}")
}

#[cfg(windows)]
pub use win::{ask, foreground, read_token, run_elevated};

#[cfg(windows)]
mod win {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};

    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_NONE_MAPPED, GetLastError, HANDLE, HWND, LUID, LocalFree, WAIT_OBJECT_0,
    };
    use windows_sys::Win32::Security::Authentication::Identity::{
        LSA_OBJECT_ATTRIBUTES, LSA_UNICODE_STRING, LsaAddAccountRights, LsaClose,
        LsaNtStatusToWinError, LsaOpenPolicy, POLICY_CREATE_ACCOUNT, POLICY_LOOKUP_NAMES,
    };
    use windows_sys::Win32::Security::Authorization::{
        ConvertSidToStringSidW, ConvertStringSidToSidW,
    };
    use windows_sys::Win32::Security::{
        GetTokenInformation, LUID_AND_ATTRIBUTES, LookupAccountSidW, LookupPrivilegeValueW, PSID,
        SE_LOCK_MEMORY_NAME, SID_NAME_USE, SidTypeUser, TOKEN_INFORMATION_CLASS, TOKEN_PRIVILEGES,
        TOKEN_QUERY, TOKEN_STATISTICS, TOKEN_USER, TokenPrivileges, TokenStatistics, TokenUser,
    };
    use windows_sys::Win32::System::Com::{
        COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx, CoUninitialize,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetExitCodeProcess, OpenProcessToken, WaitForSingleObject,
    };
    use windows_sys::Win32::UI::Shell::{
        SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, SW_HIDE};

    use super::{Outcome, Token, grant_arguments};

    /// How long the elevated run may take once it was allowed (it takes
    /// milliseconds).
    const GRANT_MS: u32 = 30_000;

    fn last_error() -> u32 {
        // SAFETY: reads the thread's last error.
        unsafe { GetLastError() }
    }

    /// One answer of `GetTokenInformation` about our own token, in memory
    /// aligned for every structure it writes.
    fn token_information(class: TOKEN_INFORMATION_CLASS) -> Result<Vec<u64>, u32> {
        let mut token: HANDLE = null_mut();
        // SAFETY: our own process; the handle is closed below.
        if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
            return Err(last_error());
        }
        let mut bytes = 0u32;
        // SAFETY: asks for the size only.
        unsafe { GetTokenInformation(token, class, null_mut(), 0, &mut bytes) };
        let mut data = vec![0u64; (bytes as usize).div_ceil(8).max(8)];
        let room = (data.len() * 8) as u32;
        // SAFETY: a buffer of its stated length.
        let ok = unsafe {
            GetTokenInformation(token, class, data.as_mut_ptr().cast(), room, &mut bytes)
        };
        let error = last_error();
        // SAFETY: opened above, closed once.
        unsafe { CloseHandle(token) };
        if ok == 0 { Err(error) } else { Ok(data) }
    }

    fn lock_memory_luid() -> Result<LUID, u32> {
        let mut luid = LUID::default();
        // SAFETY: a constant name ending in a 0, and an out value.
        if unsafe { LookupPrivilegeValueW(null(), SE_LOCK_MEMORY_NAME, &mut luid) } == 0 {
            return Err(last_error());
        }
        Ok(luid)
    }

    /// Whether `privileges` lists `luid`, enabled or not.
    pub(super) fn lists(privileges: &[LUID_AND_ATTRIBUTES], luid: LUID) -> bool {
        privileges
            .iter()
            .any(|p| p.Luid.LowPart == luid.LowPart && p.Luid.HighPart == luid.HighPart)
    }

    /// What the launcher's own token says. `None` if Windows does not say.
    pub fn read_token() -> Option<Token> {
        let luid = lock_memory_luid().ok()?;
        let data = token_information(TokenPrivileges).ok()?;
        // SAFETY: Windows wrote a `TOKEN_PRIVILEGES` there, with
        // `PrivilegeCount` entries after the count.
        let privileges = unsafe {
            let t = data.as_ptr().cast::<TOKEN_PRIVILEGES>();
            std::slice::from_raw_parts(
                (&raw const (*t).Privileges).cast::<LUID_AND_ATTRIBUTES>(),
                (*t).PrivilegeCount as usize,
            )
        };
        let held = lists(privileges, luid);
        let data = token_information(TokenStatistics).ok()?;
        // SAFETY: Windows wrote a `TOKEN_STATISTICS` there.
        let id = unsafe { (*data.as_ptr().cast::<TOKEN_STATISTICS>()).AuthenticationId };
        Some(Token {
            held,
            session: format!("{:x}:{:x}", id.HighPart, id.LowPart),
        })
    }

    /// The SID of the account we run as.
    pub(super) fn own_sid() -> Result<String, u32> {
        let data = token_information(TokenUser)?;
        let mut text: *mut u16 = null_mut();
        // SAFETY: Windows wrote a `TOKEN_USER` there, whose SID lies in
        // `data`; the string is copied and freed below.
        unsafe {
            let user = data.as_ptr().cast::<TOKEN_USER>();
            if ConvertSidToStringSidW((*user).User.Sid, &mut text) == 0 {
                return Err(last_error());
            }
            let len = (0..).take_while(|&i| *text.add(i) != 0).count();
            let sid = String::from_utf16_lossy(std::slice::from_raw_parts(text, len));
            LocalFree(text.cast());
            Ok(sid)
        }
    }

    fn wide(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
        s.as_ref().encode_wide().chain([0]).collect()
    }

    /// A SID that Windows made from its text.
    pub(super) struct Sid(PSID);

    impl Drop for Sid {
        fn drop(&mut self) {
            // SAFETY: allocated by `ConvertStringSidToSidW`, freed once.
            unsafe { LocalFree(self.0) };
        }
    }

    impl Sid {
        pub(super) fn parse(text: &str) -> Option<Sid> {
            if !super::is_sid(text) {
                return None;
            }
            let mut sid: PSID = null_mut();
            // SAFETY: a text ending in a 0, and an out value.
            let ok = unsafe { ConvertStringSidToSidW(wide(text).as_ptr(), &mut sid) };
            (ok != 0 && !sid.is_null()).then_some(Sid(sid))
        }

        /// Whether it is one user's, so that a wrong argument never gives the
        /// right to a group.
        pub(super) fn is_user(&self) -> Result<bool, u32> {
            let (mut name, mut domain) = ([0u16; 512], [0u16; 512]);
            let (mut n, mut d) = (name.len() as u32, domain.len() as u32);
            let mut kind: SID_NAME_USE = 0;
            // SAFETY: a valid SID and buffers of their stated lengths.
            let ok = unsafe {
                LookupAccountSidW(
                    null(),
                    self.0,
                    name.as_mut_ptr(),
                    &mut n,
                    domain.as_mut_ptr(),
                    &mut d,
                    &mut kind,
                )
            };
            match ok {
                0 => match last_error() {
                    ERROR_NONE_MAPPED => Ok(false),
                    e => Err(e),
                },
                _ => Ok(kind == SidTypeUser),
            }
        }
    }

    /// Adds the right to the account. **Changes the PC's security policy**:
    /// only the elevated run gets here, never a test.
    fn add_right(sid: &Sid) -> Result<(), u32> {
        if cfg!(test) {
            panic!("a test must not change the security policy");
        }
        let mut name = wide(super::RIGHT);
        let bytes = ((name.len() - 1) * 2) as u16;
        let right = LSA_UNICODE_STRING {
            Length: bytes,
            MaximumLength: bytes + 2,
            Buffer: name.as_mut_ptr(),
        };
        let attributes = LSA_OBJECT_ATTRIBUTES {
            Length: size_of::<LSA_OBJECT_ATTRIBUTES>() as u32,
            ..Default::default()
        };
        let mut policy = Default::default();
        // SAFETY: this PC's policy (no system name), plain data that outlives
        // the calls, and a handle closed once.
        unsafe {
            let status = LsaOpenPolicy(
                null(),
                &attributes,
                (POLICY_CREATE_ACCOUNT | POLICY_LOOKUP_NAMES) as u32,
                &mut policy,
            );
            if status != 0 {
                return Err(LsaNtStatusToWinError(status));
            }
            let status = LsaAddAccountRights(policy, sid.0, &right, 1);
            LsaClose(policy);
            if status != 0 {
                return Err(LsaNtStatusToWinError(status));
            }
        }
        Ok(())
    }

    /// The elevated run: gives the right to `sid`, or to the account it runs
    /// as.
    pub fn run_elevated(sid: Option<String>) -> Outcome {
        let sid = match sid.map_or_else(own_sid, Ok) {
            Ok(s) => s,
            Err(e) => return Outcome::Windows(e),
        };
        let Some(sid) = Sid::parse(&sid) else {
            return Outcome::NotAUser;
        };
        match sid.is_user() {
            Ok(true) => {}
            Ok(false) => return Outcome::NotAUser,
            Err(e) => return Outcome::Windows(e),
        }
        match add_right(&sid) {
            Ok(()) => Outcome::Granted,
            Err(e) => Outcome::Windows(e),
        }
    }

    /// The window in front, which the administrator prompt belongs to (as a
    /// number, to hand to another thread).
    pub fn foreground() -> usize {
        // SAFETY: a plain query.
        unsafe { GetForegroundWindow() as usize }
    }

    /// Starts this exe as administrator (Windows asks the user) to give the
    /// right to the account we run as, and waits for its answer. Blocks: call
    /// it on a thread of its own, and only when the user asked for it.
    pub fn ask(window: usize) -> Outcome {
        if cfg!(test) {
            panic!("a test must not bring up the administrator prompt");
        }
        let sid = match own_sid() {
            Ok(s) => s,
            Err(e) => return Outcome::Windows(e),
        };
        let exe = match std::env::current_exe() {
            Ok(p) => wide(p),
            Err(e) => return Outcome::Windows(e.raw_os_error().unwrap_or(0) as u32),
        };
        let verb = wide("runas");
        let arguments = wide(grant_arguments(&sid));
        let mut info = SHELLEXECUTEINFOW {
            cbSize: size_of::<SHELLEXECUTEINFOW>() as u32,
            // `ShellExecuteW` with the process handed back, for its exit code.
            fMask: SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC,
            hwnd: window as HWND,
            lpVerb: verb.as_ptr(),
            lpFile: exe.as_ptr(),
            lpParameters: arguments.as_ptr(),
            nShow: SW_HIDE,
            ..Default::default()
        };
        // SAFETY: COM is started and ended on this thread, the strings end in
        // a 0 and outlive the call, and the process handle is closed once.
        unsafe {
            let com = CoInitializeEx(
                null::<c_void>(),
                (COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE) as u32,
            );
            let started = ShellExecuteExW(&mut info) != 0;
            let error = last_error();
            if com >= 0 {
                CoUninitialize();
            }
            if !started {
                return Outcome::from_shell_error(error);
            }
            if info.hProcess.is_null() {
                return Outcome::NoAnswer;
            }
            let mut code = u32::MAX;
            let ended = WaitForSingleObject(info.hProcess, GRANT_MS) == WAIT_OBJECT_0
                && GetExitCodeProcess(info.hProcess, &mut code) != 0;
            CloseHandle(info.hProcess);
            if ended {
                Outcome::from_exit_code(code)
            } else {
                Outcome::NoAnswer
            }
        }
    }
}

/// The right's name (`SE_LOCK_MEMORY_NAME`).
#[cfg(windows)]
const RIGHT: &str = "SeLockMemoryPrivilege";

/// Nothing here gives the right to an account or brings up the administrator
/// prompt: `add_right` and `ask` panic in a test build.
#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> Request {
        parse_args(a.iter().map(OsString::from))
    }

    const USER: &str = "S-1-5-21-1004336348-1177238915-682003330-1001";

    #[test]
    fn only_the_first_argument_asks_for_the_grant() {
        assert_eq!(args(&[]), Request::None);
        assert_eq!(args(&["--scene", "play"]), Request::None);
        assert_eq!(args(&["--scene", FLAG]), Request::None);
        assert_eq!(args(&["--grant-lock-pages=1"]), Request::None);
        assert_eq!(args(&[FLAG]), Request::Grant(None));
        assert_eq!(args(&[FLAG, USER]), Request::Grant(Some(USER.into())));
        for bad in ["", "BA", "WD", "Everyone", "S-1-5", "--force"] {
            assert_eq!(args(&[FLAG, bad]), Request::Bad, "{bad:?}");
        }
        assert_eq!(args(&[FLAG, USER, "more"]), Request::Bad);
        // What the button starts reads back as the same account.
        let line = grant_arguments(USER);
        let line: Vec<&str> = line.split(' ').collect();
        assert_eq!(args(&line), Request::Grant(Some(USER.into())));
    }

    #[test]
    fn sids_are_recognised() {
        for good in [
            USER,
            "S-1-5-18",
            "S-1-1-0",
            "S-1-12-1-3141592653-1234567890-4000000000-1",
        ] {
            assert!(is_sid(good), "{good}");
        }
        for bad in [
            "",
            "S-1-",
            "S-1-5",
            "S-1-5-",
            "S-1-5-21-",
            "S-1-5--21",
            "S-2-5-21",
            "s-1-5-21",
            "S-1-5-21 ",
            "S-1-5-+21",
            "S-1-5-4294967296",
            "S-1-281474976710656-1",
            "S-1-5-1-2-3-4-5-6-7-8-9-10-11-12-13-14-15-16",
            "S-1-5-21\" --other",
        ] {
            assert!(!is_sid(bad), "{bad:?}");
        }
    }

    #[test]
    fn exit_codes_read_back() {
        for o in [
            Outcome::Granted,
            Outcome::BadArguments,
            Outcome::NotAUser,
            Outcome::Windows(5),
            Outcome::Windows(1332),
        ] {
            assert_eq!(Outcome::from_exit_code(o.exit_code()), o);
        }
        // A crash or an unknown code is never taken for a grant.
        for code in [1, 101, 0xC000_0005, u32::MAX] {
            assert_eq!(Outcome::from_exit_code(code), Outcome::NoAnswer);
        }
        assert_ne!(Outcome::Declined.exit_code(), GRANTED);
        assert_ne!(Outcome::NoAnswer.exit_code(), GRANTED);
        assert_eq!(Outcome::from_shell_error(1223), Outcome::Declined);
        assert_eq!(Outcome::from_shell_error(2), Outcome::Windows(2));
    }

    #[test]
    fn only_a_grant_asks_to_sign_out() {
        assert_eq!(Outcome::Granted.state(), State::SignOut);
        let (ok, text) = Outcome::Granted.message().unwrap();
        assert!(ok && text.contains("Sign out"));
        assert_eq!(Outcome::Declined.message(), None);
        for o in [
            Outcome::Declined,
            Outcome::BadArguments,
            Outcome::NotAUser,
            Outcome::NoAnswer,
            Outcome::Windows(5),
        ] {
            assert_eq!(o.state(), State::Missing, "{o:?}");
            assert!(o.message().is_none_or(|(ok, _)| !ok), "{o:?}");
        }
        assert!(Outcome::Windows(5).message().unwrap().1.contains("error 5"));
    }

    #[test]
    fn the_state_at_start_follows_the_token_and_the_sign_in() {
        let t = |held, session: &str| Token {
            held,
            session: session.into(),
        };
        assert_eq!(State::at_start(None, ""), State::Unknown);
        assert_eq!(State::at_start(Some(&t(true, "0:1")), ""), State::Held);
        assert_eq!(State::at_start(Some(&t(true, "0:1")), "0:1"), State::Held);
        assert_eq!(State::at_start(Some(&t(false, "0:1")), ""), State::Missing);
        // Given in this sign-in: not in the token before the next one.
        assert_eq!(
            State::at_start(Some(&t(false, "0:1")), "0:1"),
            State::SignOut
        );
        // Still missing in a later one: it can be asked for again.
        assert_eq!(
            State::at_start(Some(&t(false, "0:2")), "0:1"),
            State::Missing
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_listed_right_counts_even_while_it_is_disabled() {
        use windows_sys::Win32::Foundation::LUID;
        use windows_sys::Win32::Security::{LUID_AND_ATTRIBUTES, SE_PRIVILEGE_ENABLED};
        let luid = |low, high| LUID {
            LowPart: low,
            HighPart: high,
        };
        let of = |low, high, attributes| LUID_AND_ATTRIBUTES {
            Luid: luid(low, high),
            Attributes: attributes,
        };
        let token = [of(23, 0, SE_PRIVILEGE_ENABLED), of(4, 0, 0)];
        assert!(win::lists(&token, luid(4, 0)));
        assert!(!win::lists(&token, luid(4, 1)));
        assert!(!win::lists(&token[..1], luid(4, 0)));
        assert!(!win::lists(&[], luid(4, 0)));
    }

    /// Our own token and account, read only: whatever this PC grants.
    #[cfg(windows)]
    #[test]
    fn our_own_token_and_account_can_be_read() {
        let token = read_token().expect("our own token");
        assert!(token.session.contains(':'), "{token:?}");
        assert_eq!(read_token(), Some(token));
        let sid = win::own_sid().expect("our own SID");
        assert!(is_sid(&sid));
        assert!(win::Sid::parse(&sid).is_some());
    }

    #[cfg(windows)]
    #[test]
    fn groups_and_unknown_accounts_are_refused_before_anything_is_changed() {
        // Everyone, Administrators, Users, the system, and nobody.
        for sid in ["S-1-1-0", "S-1-5-32-544", "S-1-5-32-545", "S-1-5-18"] {
            assert_eq!(
                win::Sid::parse(sid).expect(sid).is_user(),
                Ok(false),
                "{sid}"
            );
            // `add_right` would panic.
            assert_eq!(run_elevated(Some(sid.into())), Outcome::NotAUser);
        }
        assert!(win::Sid::parse("BA").is_none());
        assert_eq!(run_elevated(Some("BA".into())), Outcome::NotAUser);
    }
}
