//! E6: the title's root arguments and the user-data words translated
//! shaders read from them: a descriptor table's byte offset in its heap, a
//! root constant, and the words the host computes (the address of a buffer
//! view, the view's alignment bias, the base of title memory).

/// A root argument as the title set it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Root {
    /// Not set.
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    /// Root constants, a dword each.
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

/// What a shader's user-data dword asks of its root slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wants {
    /// The byte offset of a descriptor table in its heap.
    Table,
    /// One dword of root constants.
    Constants,
    /// A value the host computes (the slot holds no argument for it): 0 here.
    Host,
    /// Any other kind of root: not a user-data value, so never one here.
    Neither,
}

/// What [`user_value`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserValue {
    /// The dword to give the shader.
    Word(u32),
    /// The table at this address lies in none of the bound heaps: the shader
    /// gets 0.
    OutsideHeaps(u64),
    /// The shader reads an argument the title did not set (or set as
    /// another kind): the shader gets 0.
    NotSet,
}

impl UserValue {
    /// The dword the shader reads: 0 for what is not there.
    pub fn word(self) -> u32 {
        match self {
            UserValue::Word(w) => w,
            UserValue::OutsideHeaps(_) | UserValue::NotSet => 0,
        }
    }
}

/// The user-data value of a root argument, as translated shaders read it: a
/// table's byte offset in its heap, a constant's value. `heap_start` gives
/// the start of the bound heap that holds a table's address (`None`: it
/// lies in none).
pub fn user_value(
    root: Option<&Root>,
    wants: Wants,
    dword: u32,
    heap_start: impl FnOnce(u64) -> Option<u64>,
) -> UserValue {
    match (root, wants) {
        (Some(Root::Table(handle)), Wants::Table) => match heap_start(*handle) {
            Some(start) => UserValue::Word(handle.wrapping_sub(start) as u32),
            None => UserValue::OutsideHeaps(*handle),
        },
        (Some(Root::Constants(c)), Wants::Constants) => {
            UserValue::Word(c.get(dword as usize).copied().unwrap_or(0))
        }
        // The host's own ([`host_word`]): no root argument.
        (_, Wants::Host) => UserValue::Word(0),
        _ => UserValue::NotSet,
    }
}

/// A user-data dword the host computes for a translated shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostWord {
    /// The base of title memory the shader addresses from.
    MemoryBase,
    /// How far into 16 bytes a root view's address begins on its host copy.
    ViewBias,
    /// The low half of a buffer view's title address.
    ViewAddressLow,
    /// The high half of a buffer view's title address.
    ViewAddressHigh,
}

/// What [`host_word`] found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostValue {
    /// The dword to give the shader.
    pub word: u32,
    /// The shader took the address of a buffer view that is not there: the
    /// word is 0.
    pub no_address: bool,
}

/// A user-data dword the host computes (`root` is the title's argument in
/// the shader's slot). `memory_base` gives the base of title memory;
/// `view_bias` the bias of a root view at an address; `buffer_address` the
/// title address of the buffer view at a table entry's address (`None`: no
/// buffer view there).
pub fn host_word(
    which: HostWord,
    root: Option<&Root>,
    dword: u32,
    memory_base: impl FnOnce() -> u32,
    view_bias: impl FnOnce(u64) -> u32,
    buffer_address: impl FnOnce(u64) -> Option<u64>,
) -> HostValue {
    let word = |word| HostValue {
        word,
        no_address: false,
    };
    match which {
        HostWord::MemoryBase => word(memory_base()),
        // The view begins on 16 bytes of the copy the address finds.
        HostWord::ViewBias => word(match root {
            Some(&Root::View(address)) => view_bias(address),
            _ => 0,
        }),
        HostWord::ViewAddressLow | HostWord::ViewAddressHigh => {
            // The title address of the buffer view at that dword of the
            // table.
            let address = match root {
                Some(&Root::Table(table)) => {
                    buffer_address(table + u64::from(dword) * 4).unwrap_or(0)
                }
                _ => 0,
            };
            HostValue {
                word: if which == HostWord::ViewAddressLow {
                    address as u32
                } else {
                    (address >> 32) as u32
                },
                no_address: address == 0,
            }
        }
    }
}

/// A root view's bias: the offset of its address into 16 bytes of the copy
/// it is found in, given the offset of the address from the copy's base.
pub fn view_bias(offset_in_copy: u64) -> u32 {
    (offset_in_copy & 15) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// draw.rs `user_value`: a table gives its byte offset in the heap that
    /// holds it, a table outside every bound heap is named (and reads 0).
    #[test]
    fn vk_cpu_user_value_of_a_table_is_its_heap_offset() {
        let heap = |h: u64| (0x1000..0x2000).contains(&h).then_some(0x1000);
        let v = user_value(Some(&Root::Table(0x1240)), Wants::Table, 0, heap);
        assert_eq!(v, UserValue::Word(0x240));
        assert_eq!(v.word(), 0x240);
        let v = user_value(Some(&Root::Table(0x3000)), Wants::Table, 0, heap);
        assert_eq!(v, UserValue::OutsideHeaps(0x3000));
        assert_eq!(v.word(), 0);
        // The table's own start is offset 0.
        let v = user_value(Some(&Root::Table(0x1000)), Wants::Table, 7, heap);
        assert_eq!(v, UserValue::Word(0));
    }

    /// draw.rs `user_value`: a constant is the dword at that index; one past
    /// the end reads 0.
    #[test]
    fn vk_cpu_user_value_of_constants_is_the_dword() {
        let root = Root::Constants(vec![10, 20, 30]);
        let none = |_| None;
        assert_eq!(
            user_value(Some(&root), Wants::Constants, 2, none),
            UserValue::Word(30)
        );
        assert_eq!(
            user_value(Some(&root), Wants::Constants, 3, none),
            UserValue::Word(0)
        );
        assert_eq!(
            user_value(
                Some(&Root::Constants(Vec::new())),
                Wants::Constants,
                0,
                none
            ),
            UserValue::Word(0)
        );
    }

    /// draw.rs `user_value`: the host's own words and any mismatch (an
    /// argument not set, set as another kind, or a root that is no
    /// user-data value) read 0; only the mismatches are reported.
    #[test]
    fn vk_cpu_user_value_of_a_missing_argument_is_not_set() {
        let none = |_| None;
        for root in [None, Some(Root::None), Some(Root::View(0x10))] {
            assert_eq!(
                user_value(root.as_ref(), Wants::Table, 0, none),
                UserValue::NotSet
            );
            assert_eq!(
                user_value(root.as_ref(), Wants::Constants, 0, none),
                UserValue::NotSet
            );
            assert_eq!(
                user_value(root.as_ref(), Wants::Neither, 0, none),
                UserValue::NotSet
            );
            assert_eq!(
                user_value(root.as_ref(), Wants::Host, 0, none),
                UserValue::Word(0)
            );
        }
        // A table where constants are wanted, and the reverse.
        assert_eq!(
            user_value(Some(&Root::Table(1)), Wants::Constants, 0, |_| Some(0)),
            UserValue::NotSet
        );
        assert_eq!(
            user_value(Some(&Root::Constants(vec![1])), Wants::Table, 0, |_| Some(
                0
            )),
            UserValue::NotSet
        );
    }

    /// draw.rs `host_word`: the halves of a buffer view's title address,
    /// found at the dword of the table; no view there reads 0 and says so.
    #[test]
    fn vk_cpu_host_word_splits_a_view_address() {
        let table = Root::Table(0x4000);
        let at = |a: u64| (a == 0x4000 + 3 * 4).then_some(0x1_2345_6789u64);
        let ask =
            |which, root: Option<&Root>, dword| host_word(which, root, dword, || 0, |_| 0, at);
        let low = ask(HostWord::ViewAddressLow, Some(&table), 3);
        let high = ask(HostWord::ViewAddressHigh, Some(&table), 3);
        assert_eq!((low.word, high.word), (0x2345_6789, 1));
        assert!(!low.no_address && !high.no_address);
        let gone = ask(HostWord::ViewAddressLow, Some(&table), 4);
        assert_eq!((gone.word, gone.no_address), (0, true));
        // Not a table: no address either.
        let gone = ask(HostWord::ViewAddressHigh, Some(&Root::View(0x4000)), 3);
        assert_eq!((gone.word, gone.no_address), (0, true));
        let gone = ask(HostWord::ViewAddressHigh, None, 3);
        assert_eq!((gone.word, gone.no_address), (0, true));
    }

    /// draw.rs `host_word`: the memory base is the host's; the view bias is
    /// asked only for a root view (any other root reads 0).
    #[test]
    fn vk_cpu_host_word_memory_base_and_view_bias() {
        let base = host_word(HostWord::MemoryBase, None, 0, || 0x40, |_| 9, |_| None);
        assert_eq!((base.word, base.no_address), (0x40, false));
        let bias = |root: Option<&Root>| {
            host_word(
                HostWord::ViewBias,
                root,
                0,
                || 0,
                |a| view_bias(a + 5),
                |_| None,
            )
            .word
        };
        assert_eq!(bias(Some(&Root::View(0x100))), 5);
        assert_eq!(bias(Some(&Root::View(0x10c))), 1, "5 + 12 wraps at 16");
        assert_eq!(bias(Some(&Root::Table(0x100))), 0);
        assert_eq!(bias(None), 0);
    }

    /// draw.rs `host_word`: `(gpu - base) & 15`.
    #[test]
    fn vk_cpu_view_bias_keeps_the_low_four_bits() {
        assert_eq!(view_bias(0), 0);
        assert_eq!(view_bias(0x1f), 15);
        assert_eq!(view_bias(0x20), 0);
        assert_eq!(view_bias(u64::MAX), 15);
    }
}
