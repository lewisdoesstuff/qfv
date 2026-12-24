//! Addresses to functions and modules, and whose code each is.

use super::*;

// ---------------------------------------------------------------------
// Names, found when a report is written.
// ---------------------------------------------------------------------

/// Whose code a frame is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) enum Kind {
    Ours = 0,
    Driver = 1,
    Direct3d = 2,
    System = 3,
    Title = 4,
    Other = 5,
}

pub(super) const KINDS: [&str; 6] = [
    "ours",
    "graphics driver",
    "d3d12 / dxgi",
    "ntdll + kernel",
    "title",
    "other",
];

/// The kind of a module by its file name (lower case).
pub(super) fn kind_of(file: &str, ours: bool) -> Kind {
    let starts = |list: &[&str]| list.iter().any(|p| file.starts_with(p));
    if ours {
        Kind::Ours
    } else if file.starts_with("victory-image-") {
        Kind::Title
    } else if starts(&["nv", "amd", "ati", "igd", "igc", "ig1", "ig9", "ig7", "ig8"]) {
        Kind::Driver
    } else if starts(&["d3d", "dxgi", "dxcore", "dxil", "dcomp", "dwmapi"]) {
        Kind::Direct3d
    } else if matches!(
        file,
        "ntdll.dll" | "kernelbase.dll" | "kernel32.dll" | "win32u.dll"
    ) {
        Kind::System
    } else {
        Kind::Other
    }
}

pub(super) struct Module {
    pub(super) base: u64,
    pub(super) end: u64,
    /// What its frames are named by: `title`, or its file name.
    pub(super) label: String,
    pub(super) kind: Kind,
}

/// A function as the report names it.
pub(super) struct Func {
    pub(super) name: String,
    /// Of ours, but the language's runtime (`std::`, `core::`, `alloc::`).
    pub(super) runtime: bool,
    /// A call that waits ([`waits`]).
    pub(super) wait: bool,
}

/// What an address is.
pub(super) struct Resolved {
    /// The functions it is in, outermost first: more than one where the
    /// compiler inlined calls (ours only).
    pub(super) funcs: Box<[u32]>,
    pub(super) kind: Option<Kind>,
    /// Its source line (ours), an index into `Symbols::lines`.
    pub(super) line: Option<u32>,
}

type SymFromAddr = unsafe extern "system" fn(HANDLE, u64, *mut u64, *mut SYMBOL_INFOW) -> i32;
pub(super) type SymFromInline =
    unsafe extern "system" fn(HANDLE, u64, u32, *mut u64, *mut SYMBOL_INFOW) -> i32;
pub(super) type SymInlineQuery =
    unsafe extern "system" fn(HANDLE, u64, u32, u64, u64, *mut u32, *mut u32) -> i32;
pub(super) type SymLine =
    unsafe extern "system" fn(HANDLE, u64, *mut u32, *mut IMAGEHLP_LINEW64) -> i32;
pub(super) type SymLineInline =
    unsafe extern "system" fn(HANDLE, u64, u32, u64, *mut u32, *mut IMAGEHLP_LINEW64) -> i32;

/// The system's symbol library (`dbghelp.dll`), loaded when the first
/// report is written: a build that does not profile does not load it.
pub(super) struct DbgHelp {
    pub(super) process: HANDLE,
    pub(super) refresh: unsafe extern "system" fn(HANDLE) -> i32,
    from_addr: SymFromAddr,
    pub(super) line: Option<SymLine>,
    module: Option<unsafe extern "system" fn(HANDLE, u64, *mut IMAGEHLP_MODULEW64) -> i32>,
    /// Inlined calls: how many at an address, their first context, a name
    /// and a line by context.
    pub(super) inline: Option<(
        unsafe extern "system" fn(HANDLE, u64) -> u32,
        SymInlineQuery,
        SymFromInline,
        Option<SymLineInline>,
    )>,
}

/// A symbol with room for its name.
#[repr(C)]
struct Symbol {
    pub(super) info: SYMBOL_INFOW,
    pub(super) name: [u16; 1024],
}

impl DbgHelp {
    fn open() -> Option<DbgHelp> {
        // SAFETY: loads the system's own dbghelp.dll and looks its
        // functions up by name; each is called with the signature the
        // system documents for it. The library's "process" is a second
        // handle to ours, so its tables are not the ones Rust's own
        // backtraces set up for the plain handle.
        unsafe {
            let library = LoadLibraryExA(
                c"dbghelp.dll".as_ptr().cast(),
                null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            );
            if library.is_null() {
                return None;
            }
            macro_rules! find {
                ($name:literal) => {
                    GetProcAddress(library, $name.as_ptr().cast()).map(|f| std::mem::transmute(f))
                };
            }
            let get_options: unsafe extern "system" fn() -> u32 = find!(c"SymGetOptions")?;
            let set_options: unsafe extern "system" fn(u32) -> u32 = find!(c"SymSetOptions")?;
            let initialize: unsafe extern "system" fn(HANDLE, *const u16, i32) -> i32 =
                find!(c"SymInitializeW")?;
            let refresh = find!(c"SymRefreshModuleList")?;
            let from_addr = find!(c"SymFromAddrW")?;
            let inline = match (
                find!(c"SymAddrIncludeInlineTrace"),
                find!(c"SymQueryInlineTrace"),
                find!(c"SymFromInlineContextW"),
            ) {
                (Some(count), Some(query), Some(name)) => {
                    Some((count, query, name, find!(c"SymGetLineFromInlineContextW")))
                }
                _ => None,
            };
            let mut process = null_mut();
            let me = GetCurrentProcess();
            if DuplicateHandle(me, me, me, &mut process, 0, 0, DUPLICATE_SAME_ACCESS) == 0 {
                return None;
            }
            // Names undecorated, lines loaded, a module's symbols read
            // when first asked for, no dialogs. Symbols are looked for
            // where the image says and beside our executable only: no
            // symbol server is asked (`_NT_SYMBOL_PATH` is not used when
            // a path is given).
            const UNDNAME: u32 = 0x2;
            const DEFERRED_LOADS: u32 = 0x4;
            const LOAD_LINES: u32 = 0x10;
            const FAIL_CRITICAL_ERRORS: u32 = 0x200;
            const NO_PROMPTS: u32 = 0x80000;
            set_options(
                get_options()
                    | UNDNAME
                    | DEFERRED_LOADS
                    | LOAD_LINES
                    | FAIL_CRITICAL_ERRORS
                    | NO_PROMPTS,
            );
            let folder = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(|p| p.to_path_buf()))
                .unwrap_or_default();
            let path: Vec<u16> = folder
                .to_string_lossy()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            if initialize(process, path.as_ptr(), 1) == 0 {
                CloseHandle(process);
                return None;
            }
            Some(DbgHelp {
                process,
                refresh,
                from_addr,
                line: find!(c"SymGetLineFromAddrW64"),
                module: find!(c"SymGetModuleInfoW64"),
                inline,
            })
        }
    }

    /// A symbol's name and address from a lookup that fills `symbol`.
    pub(super) fn named(lookup: impl FnOnce(*mut SYMBOL_INFOW) -> i32) -> Option<(String, u64)> {
        // SAFETY: a zeroed symbol is valid; its header says how much room
        // follows for the name, and the name read is inside that room.
        unsafe {
            let mut symbol: Box<Symbol> = Box::new(std::mem::zeroed());
            symbol.info.SizeOfStruct = size_of::<SYMBOL_INFOW>() as u32;
            symbol.info.MaxNameLen = symbol.name.len() as u32;
            // The whole of it: the name runs on past the header.
            let whole = (&raw mut *symbol).cast::<SYMBOL_INFOW>();
            if lookup(whole) == 0 {
                return None;
            }
            let len = ((*whole).NameLen as usize).min(symbol.name.len());
            let name = whole
                .cast::<u8>()
                .add(std::mem::offset_of!(SYMBOL_INFOW, Name))
                .cast::<u16>();
            let text = std::slice::from_raw_parts(name, len);
            let end = text.iter().position(|&c| c == 0).unwrap_or(len);
            Some((String::from_utf16_lossy(&text[..end]), (*whole).Address))
        }
    }

    /// The symbol at or before `address`: its name and its own address.
    fn symbol(&self, address: u64) -> Option<(String, u64)> {
        let mut displacement = 0;
        // SAFETY: the library's own call with a symbol of ours to fill.
        Self::named(|symbol| unsafe {
            (self.from_addr)(self.process, address, &mut displacement, symbol)
        })
    }

    /// The functions `address` is in, outermost first (the calls the
    /// compiler inlined there, if `inlined`), and the context of the
    /// innermost for [`DbgHelp::line`].
    pub(super) fn functions(&self, address: u64, inlined: bool) -> (Vec<String>, Option<u32>) {
        if inlined && let Some((count, query, name, _)) = self.inline {
            // SAFETY: the library's own calls, as documented: the count
            // of inlined calls at an address, the context of the first,
            // then a name per context; the last context is the function
            // itself.
            unsafe {
                let inlines = count(self.process, address);
                let (mut first, mut index) = (0, 0);
                if inlines > 0
                    && query(
                        self.process,
                        address,
                        0,
                        address,
                        address,
                        &mut first,
                        &mut index,
                    ) != 0
                {
                    let mut names: Vec<String> = (first..=first + inlines)
                        .filter_map(|context| {
                            let mut displacement = 0;
                            Self::named(|symbol| {
                                name(self.process, address, context, &mut displacement, symbol)
                            })
                        })
                        .map(|(name, _)| name)
                        .collect();
                    if !names.is_empty() {
                        names.reverse();
                        return (names, Some(first));
                    }
                }
            }
        }
        (
            self.symbol(address)
                .into_iter()
                .map(|(name, _)| name)
                .collect(),
            None,
        )
    }

    /// The source file and line of `address` (of the inlined call with
    /// `context`, if any).
    pub(super) fn line(&self, address: u64, context: Option<u32>) -> Option<(String, u32)> {
        // SAFETY: the library's own calls with a line of ours to fill;
        // the file name it points to is a string of its own.
        unsafe {
            let mut line: IMAGEHLP_LINEW64 = std::mem::zeroed();
            line.SizeOfStruct = size_of::<IMAGEHLP_LINEW64>() as u32;
            let mut displacement = 0;
            let found = match (context, self.inline.and_then(|i| i.3)) {
                (Some(context), Some(by_context)) => {
                    by_context(
                        self.process,
                        address,
                        context,
                        0,
                        &mut displacement,
                        &mut line,
                    ) != 0
                }
                _ => false,
            } || self.line.is_some_and(|by_address| {
                by_address(self.process, address, &mut displacement, &mut line) != 0
            });
            if !found || line.FileName.is_null() {
                return None;
            }
            let len = (0..1024)
                .take_while(|&i| *line.FileName.add(i) != 0)
                .count();
            let file = String::from_utf16_lossy(std::slice::from_raw_parts(line.FileName, len));
            Some((file, line.LineNumber))
        }
    }

    /// Whether the module at `base` has its symbols from a PDB, and what
    /// the library says it loaded.
    fn has_pdb(&self, base: u64) -> (bool, String) {
        let Some(module) = self.module else {
            return (false, String::new());
        };
        // SAFETY: the library's own call with a sized structure to fill.
        unsafe {
            let mut info: Box<IMAGEHLP_MODULEW64> = Box::new(std::mem::zeroed());
            info.SizeOfStruct = size_of::<IMAGEHLP_MODULEW64>() as u32;
            if module(self.process, base, &mut *info) == 0 {
                return (false, String::new());
            }
            let text = |chars: &[u16]| {
                let end = chars.iter().position(|&c| c == 0).unwrap_or(chars.len());
                String::from_utf16_lossy(&chars[..end])
            };
            // SymPdb is 3 and SymDia 7.
            (matches!(info.SymType, 3 | 7), text(&info.LoadedPdbName))
        }
    }
}

/// The start of the function `address` is in, by its image's unwind data
/// (the first part's, for a function in several); `None` for code that
/// has none.
fn function_start(address: u64) -> Option<u64> {
    let mut image = 0;
    // SAFETY: looks up the unwind data covering `address`, if any, and
    // reads it in its loaded image: a part of a function names the entry
    // of the function it belongs to after its codes.
    unsafe {
        let entry = RtlLookupFunctionEntry(address, &mut image, null_mut());
        if entry.is_null() {
            return None;
        }
        let mut entry = entry.cast::<[u32; 3]>().read_unaligned();
        for _ in 0..8 {
            if entry[2] & 1 != 0 {
                break;
            }
            let info = (image + u64::from(entry[2])) as *const u8;
            let [version, _, count, _] = info.cast::<[u8; 4]>().read();
            if version >> 3 & 4 == 0 {
                break;
            }
            let after = info.add(4 + 2 * ((usize::from(count) + 1) & !1));
            entry = after.cast::<[u32; 3]>().read_unaligned();
        }
        Some(image + u64::from(entry[0]))
    }
}

/// Whether a thread whose innermost frame is `name` waits there: the
/// kernel's waits, by their names in ntdll and win32u (`Nt` or `Zw`).
pub(super) fn waits(name: &str) -> bool {
    let function = name.rsplit('!').next().unwrap_or(name);
    let Some(call) = function
        .strip_prefix("Nt")
        .or_else(|| function.strip_prefix("Zw"))
    else {
        return false;
    };
    [
        "WaitFor",
        "DelayExecution",
        "RemoveIoCompletion",
        "SignalAndWait",
        "UserMsgWaitForMultipleObjects",
        "UserGetMessage",
        "UserWaitMessage",
        "GdiDdDDIWaitFor",
    ]
    .iter()
    .any(|wait| call.starts_with(wait))
}

/// What kind of wait the frames between a waiting call and the function
/// of ours that waited make it.
pub(super) fn wait_kind(path: &[&str]) -> &'static str {
    let has = |what: &str| path.iter().any(|name| name.contains(what));
    if has("SleepConditionVariable") || has("Condvar") {
        "condition variable"
    } else if has("SRWLock") {
        "lock (SRW)"
    } else if has("CriticalSection") {
        "lock (critical section)"
    } else if has("Mutex") || has("RwLock") || has("Once") {
        "lock (ours)"
    } else if has("park") {
        "parked"
    } else if has("Sleep") || has("sleep") || has("DelayExecution") {
        "sleep"
    } else if has("GdiDdDDIWaitFor") {
        "graphics kernel"
    } else if has("WaitOnAddress") || has("WaitForAlertByThreadId") {
        "wait on address"
    } else if has("IoCompletion") || has("GetQueuedCompletionStatus") {
        "I/O completion"
    } else if has("MsgWait") || has("GetMessage") || has("WaitMessage") {
        "window messages"
    } else if has("WaitForMultipleObjects") || has("WaitForSingleObject") {
        "event or handle"
    } else {
        "other wait"
    }
}

pub(super) struct Symbols {
    pub(super) dbghelp: Option<DbgHelp>,
    pub(super) inline: bool,
    /// Loaded modules by base, as of the report being written.
    pub(super) modules: Vec<Module>,
    /// Whether our executable's names come from its PDB, and which.
    pub(super) pdb: (bool, String),
    pub(super) funcs: Vec<Func>,
    by_name: HashMap<String, u32>,
    pub(super) lines: Vec<String>,
    by_line: HashMap<String, u32>,
    pub(super) resolved: Vec<Resolved>,
    by_address: FastMap<u64, u32>,
}

impl Symbols {
    pub(super) fn new(inline: bool) -> Symbols {
        Symbols {
            dbghelp: DbgHelp::open(),
            inline,
            modules: Vec::new(),
            pdb: (false, String::new()),
            funcs: Vec::new(),
            by_name: HashMap::new(),
            lines: Vec::new(),
            by_line: HashMap::new(),
            resolved: Vec::new(),
            by_address: FastMap::default(),
        }
    }

    /// Lists the loaded modules anew (a report's first step).
    pub(super) fn refresh(&mut self) {
        // SAFETY: plain queries of our own process with sized buffers.
        unsafe {
            if let Some(dbghelp) = &self.dbghelp {
                (dbghelp.refresh)(dbghelp.process);
            }
            let me = GetCurrentProcess();
            let mut handles: Vec<HMODULE> = vec![null_mut(); 2048];
            let mut bytes = 0;
            let size = (handles.len() * size_of::<HMODULE>()) as u32;
            if K32EnumProcessModules(me, handles.as_mut_ptr(), size, &mut bytes) == 0 {
                return;
            }
            handles.truncate(bytes as usize / size_of::<HMODULE>());
            let exe = GetModuleHandleW(null());
            let mut modules = Vec::with_capacity(handles.len());
            for handle in handles {
                let mut info = MODULEINFO {
                    lpBaseOfDll: null_mut(),
                    SizeOfImage: 0,
                    EntryPoint: null_mut(),
                };
                if K32GetModuleInformation(me, handle, &mut info, size_of::<MODULEINFO>() as u32)
                    == 0
                {
                    continue;
                }
                let mut path = [0u16; 520];
                let len = GetModuleFileNameW(handle, path.as_mut_ptr(), path.len() as u32);
                let path = String::from_utf16_lossy(&path[..len as usize]);
                let file = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned();
                let kind = kind_of(&file.to_ascii_lowercase(), handle == exe);
                let base = handle as u64;
                modules.push(Module {
                    base,
                    end: base + u64::from(info.SizeOfImage),
                    label: file,
                    kind,
                });
            }
            modules.sort_by_key(|m| m.base);
            // The title's images are named by their content: the largest
            // is the title itself, the others its libraries.
            let largest = modules
                .iter()
                .filter(|m| m.kind == Kind::Title)
                .map(|m| m.end - m.base)
                .max();
            for module in modules.iter_mut().filter(|m| m.kind == Kind::Title) {
                module.label = if Some(module.end - module.base) == largest {
                    "title".to_owned()
                } else {
                    let hash = module.label.trim_start_matches("victory-image-");
                    format!("title-{}", &hash[..hash.len().min(6)])
                };
            }
            self.modules = modules;
            if let Some(dbghelp) = &self.dbghelp
                && !self.pdb.0
            {
                // The executable's symbols are read when first asked for.
                dbghelp.symbol(function_start as *const () as u64);
                self.pdb = dbghelp.has_pdb(exe as u64);
            }
        }
    }

    pub(super) fn func(&mut self, name: String, kind: Option<Kind>) -> u32 {
        if let Some(&at) = self.by_name.get(&name) {
            return at;
        }
        // (By the name before its type arguments: a closure of ours is one.)
        let own_name = name.split('<').next().unwrap_or(&name);
        let runtime = kind == Some(Kind::Ours)
            && [
                "std::", "core::", "alloc::", "__rust", "__chkstk", "mem", "str",
            ]
            .iter()
            .any(|p| own_name.starts_with(p));
        self.funcs.push(Func {
            wait: waits(&name),
            name: name.clone(),
            runtime,
        });
        self.by_name.insert(name, self.funcs.len() as u32 - 1);
        self.funcs.len() as u32 - 1
    }

    /// What `address` is, as an index into `self.resolved`.
    pub(super) fn resolve(&mut self, address: u64) -> u32 {
        if let Some(&at) = self.by_address.get(&address) {
            return at;
        }
        let resolved = self.look_up(address);
        self.resolved.push(resolved);
        let at = self.resolved.len() as u32 - 1;
        self.by_address.insert(address, at);
        at
    }

    fn look_up(&mut self, address: u64) -> Resolved {
        let marker = match address {
            CUT => Some("[frames not kept]"),
            FULL => Some("[samples after the trees were full]"),
            _ => None,
        };
        if let Some(name) = marker {
            let func = self.func(name.to_owned(), None);
            return Resolved {
                funcs: Box::new([func]),
                kind: None,
                line: None,
            };
        }
        let at = self.modules.partition_point(|m| m.base <= address);
        let module = at
            .checked_sub(1)
            .map(|at| &self.modules[at])
            .filter(|m| address < m.end);
        let Some(module) = module else {
            let func = self.func("[code in no loaded module]".to_owned(), Some(Kind::Other));
            return Resolved {
                funcs: Box::new([func]),
                kind: Some(Kind::Other),
                line: None,
            };
        };
        let (base, kind, label) = (module.base, module.kind, module.label.clone());
        let start = function_start(address);
        // By the function's start in its module: what code with no names
        // (the title, the driver) is told apart by.
        let plain = || match start {
            Some(start) => format!("{label}+{:#x}", start - base),
            None => format!("{label}+{:#x}", (address - base) & !15),
        };
        let mut line = None;
        let names = match (&self.dbghelp, kind) {
            (_, Kind::Title) | (None, _) => vec![plain()],
            (Some(dbghelp), Kind::Ours) if self.pdb.0 => {
                let (names, context) = dbghelp.functions(address, self.inline);
                line = dbghelp.line(address, context);
                if names.is_empty() {
                    vec![plain()]
                } else {
                    names
                }
            }
            (Some(dbghelp), _) => {
                // An export names the function only if it starts it: the
                // nearest export below is some other function's.
                let export = dbghelp.symbol(address).filter(|&(_, at)| match start {
                    Some(start) => at >= start && at <= address,
                    None => at <= address && address - at < 0x100,
                });
                match export {
                    Some((name, _)) => {
                        let module = label.rsplit_once('.').map_or(&*label, |(stem, _)| stem);
                        vec![format!("{module}!{name}")]
                    }
                    None => vec![plain()],
                }
            }
        };
        let funcs = names
            .into_iter()
            .map(|name| self.func(name, Some(kind)))
            .collect();
        let line = line.map(|(file, line)| {
            // The last three parts of the path: the crate, `src`, the file.
            let mut parts: Vec<&str> = file.rsplit(['\\', '/']).take(3).collect();
            parts.reverse();
            let text = format!("{}:{line}", parts.join("\\"));
            *self.by_line.entry(text.clone()).or_insert_with(|| {
                self.lines.push(text);
                self.lines.len() as u32 - 1
            })
        });
        Resolved {
            funcs,
            kind: Some(kind),
            line,
        }
    }
}
