//! 32-bit x86 Windows calling conventions (PE i386 graphs, IR schema 49).
//!
//! A 32-bit call passes its arguments on the stack, and under `__stdcall`,
//! `__fastcall` and `__thiscall` the callee removes them itself with
//! `ret N` ("Argument passing and naming conventions", Microsoft Learn).
//! The stack pointer after a call therefore depends on the callee, and no
//! value of it can be assumed without evidence. This module reads that
//! evidence, labels where it came from, and models a call only when it
//! fixes the bytes the callee pops:
//!
//! - the callee's own code (observed, [`I386Basis::CalleeCode`]): every
//!   `ret N` of a direct callee with its stack pointer back at the return
//!   address, followed through the callee's pushes, pops, frame pointer and
//!   its own calls, and the registers ECX and EDX it reads before writing
//!   them (`__thiscall`, `__fastcall`). [`annotate`] records it in the
//!   caller's graph as `i386 callee stack:` warnings;
//! - matching near returns after an unresolved call (inferred, PE i386
//!   sweep v187). [`infer_return_pops`] checks a possible stack balance.
//!   A call relying on that balance keeps the decompilation partial;
//! - an `@N` decoration of an import name (observed, [`I386Basis::Decoration`]);
//! - the declared prototype of an import (`WINAPI` is `__stdcall`; inferred
//!   from the prototype database, [`I386Basis::ImportPrototype`]);
//! - the caller removing the bytes it passed right after the call
//!   (`add esp, N`, `pop ecx`; inferred `__cdecl`, [`I386Basis::CallerCleanup`]).
//!
//! The same register evidence fixes a function's own interface: a function
//! whose entry reads ECX or EDX before writing them is `__thiscall` or
//! `__fastcall` (see [`own_convention`]), so its parameter list names those
//! registers and not only the stack words its returns pop. From 0.2.5 a
//! register the function pushes counts by what becomes of the word
//! (`x86_32_words.rs`). A body that
//! reads another register at entry, which no 32-bit convention passes,
//! keeps the convention its returns show; a read of the frame pointer EBP
//! is no such register, because a prologue helper may set it.
//!
//! Where none applies, or the evidence disagrees, the call keeps its opaque
//! effect with a reason saying which. A modeled call is `Effect::AbiCall`
//! under [`CallConvention::I386`], followed, when the callee pops bytes, by
//! the write `esp = esp + N` (see `callee_effects::kept_call`). The caller's
//! stack depth is then followed over its graph with the modeled calls: a
//! return whose stack pointer is not the one at entry, or a join whose paths
//! disagree about it, puts every call of the function back.
//!
//! [`annotate`] also attributes calls and jumps through import address
//! table slots (`call [__imp__X]`, and `call esi` after `mov esi,
//! [__imp__X]` on every path), as the x86-64 graph annotation does for
//! RIP-relative slots.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::analysis::{
    AnalysisProfile, FunctionGraph, InstructionRecord, Limits, i386_table_scope,
};
use crate::image::Image;
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, IrBlock, LiftStatus, Location, RegisterSlice,
    Value,
};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::PeImportTarget;
use crate::x86_32_results::{self, Leaves, Results};

/// Prefix of the graph warning that lists, per direct callee, what its
/// code shows about its stack and register interface.
pub const CALLEE_STACK_WARNING_PREFIX: &str = "i386 callee stack: ";

/// Prefix of the warning that records an indirect call resolved through
/// the vtable of its `this` method's static class.
pub const VIRTUAL_CALL_WARNING_PREFIX: &str = "i386 virtual call: ";

/// Prefix of the warning that records an indirect call whose target is
/// computed but whose caller-side effects Darwin's cdecl fixes.
pub const INDIRECT_CALL_WARNING_PREFIX: &str = "i386 indirect call: ";

thread_local! {
    /// Whether one Mach-O i386 analysis runs with the current i386 rules
    /// (devirtualization and switch-table recovery).
    static CURRENT_I386: Cell<bool> = const { Cell::new(false) };
}

/// Restores the previous Mach-O i386 current-rules scope when dropped.
pub(crate) struct CurrentI386(bool);

impl Drop for CurrentI386 {
    fn drop(&mut self) {
        CURRENT_I386.with(|cell| cell.set(self.0));
    }
}

pub(crate) fn enter_current_i386(active: bool) -> CurrentI386 {
    CurrentI386(CURRENT_I386.with(|cell| cell.replace(active)))
}

pub(crate) fn current_i386() -> bool {
    CURRENT_I386.with(Cell::get)
}

/// The convention of one modeled call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum I386Kind {
    /// Arguments on the stack, removed by the caller.
    Cdecl,
    /// Arguments on the stack, removed by the callee.
    Stdcall,
    /// The first two arguments in ECX and EDX, the rest on the stack,
    /// removed by the callee.
    Fastcall,
    /// `this` in ECX, the arguments on the stack, removed by the callee.
    Thiscall,
    /// The MSVC stack probe (`_alloca_probe`, `__chkstk`): it moves the
    /// stack pointer down by EAX bytes and returns.
    StackProbe,
}

impl I386Kind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cdecl => "i386_cdecl",
            Self::Stdcall => "i386_stdcall",
            Self::Fastcall => "i386_fastcall",
            Self::Thiscall => "i386_thiscall",
            Self::StackProbe => "i386_stack_probe",
        }
    }

    /// The registers a call reads: the stack pointer and the register
    /// arguments.
    pub const fn input_registers(self) -> &'static [&'static str] {
        match self {
            Self::Cdecl | Self::Stdcall => &["esp"],
            Self::Fastcall => &["esp", "ecx", "edx"],
            Self::Thiscall => &["esp", "ecx"],
            Self::StackProbe => &["esp", "eax"],
        }
    }

    /// Integer argument registers in parameter order.
    pub const fn argument_registers(self) -> &'static [&'static str] {
        match self {
            Self::Cdecl | Self::Stdcall | Self::StackProbe => &[],
            Self::Fastcall => &["ecx", "edx"],
            Self::Thiscall => &["ecx"],
        }
    }
}

/// What fixed the convention of a call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum I386Basis {
    /// The callee's returns, read from its code (observed).
    CalleeCode,
    /// The return immediate is observed. The position of the return
    /// address after an inner call is inferred.
    CalleeReturns,
    /// The `@N` of the import's decorated name (observed).
    Decoration,
    /// The import's declared prototype (inferred from the database).
    ImportPrototype,
    /// The caller removes the pushed arguments right after the call
    /// (inferred `__cdecl`).
    CallerCleanup,
    /// The function's own returns (its own interface).
    OwnReturns,
    /// The registers the function's own entry reads (its own interface):
    /// ECX for `__thiscall`, ECX and EDX for `__fastcall`.
    OwnEntry,
    /// The Control Flow Guard check slot the load configuration declares
    /// (observed): `__guard_check_icall_fptr`, called with the target in
    /// ECX and removing nothing.
    GuardCheck,
    /// The target platform's 32-bit x86 ABI (observed): Darwin i386 is
    /// caller-clean (`__cdecl`), so the callee removes nothing and the
    /// caller owns its stack frame.
    PlatformAbi,
}

impl I386Basis {
    pub const fn name(self) -> &'static str {
        match self {
            Self::CalleeCode => "callee ret",
            Self::CalleeReturns => "callee ret, depth unproven",
            Self::Decoration => "decorated name",
            Self::ImportPrototype => "import prototype",
            Self::CallerCleanup => "caller cleanup",
            Self::OwnReturns => "own returns",
            Self::OwnEntry => "own entry registers",
            Self::GuardCheck => "load config guard check",
            Self::PlatformAbi => "platform ABI",
        }
    }
}

/// A modeled 32-bit call.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct I386Call {
    pub kind: I386Kind,
    /// Bytes of arguments the callee removes when it returns (`ret N`).
    pub callee_pops: u16,
    /// Stack argument words the call passes, when the evidence fixes them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_words: Option<u8>,
    pub basis: I386Basis,
    /// The stack argument words that the code of a direct callee is seen to
    /// read, as a mask (bit 0 is the first): one that is missing is not
    /// known to be read. `None` for every other call, and in a graph made
    /// before 0.2.5, which does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reads: Option<u32>,
    /// The code of a direct callee is seen to read EDX at entry and not ECX
    /// (from 0.2.5): ECX has its place in front of an argument, and what the
    /// caller has in it need not be meant for the call.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub edx_alone: bool,
}

// ---------------------------------------------------------------------------
// Evidence about a callee
// ---------------------------------------------------------------------------

/// What a callee's code shows about its interface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CalleeStack {
    /// The `N` of every return, when all agree and each finds the stack
    /// pointer at the return address; otherwise why not.
    pub pops: Result<u16, String>,
    /// A conditional cleanup when `pops` is still `depth-unknown`.
    /// Keep it separate so a nested walk cannot use it as a proven depth
    /// for stack reads, frame restoration or a tail transfer.
    pub inferred_pops: Option<u16>,
    /// v188 can use independently witnessed caller cleanup for a
    /// conditional plain return. Older graph pins lack this word.
    caller_cleanup_first: bool,
    /// A nested walk saw a nonreturning import (possibly via a thunk).
    /// Only used to veto inference in enclosing walks, never serialized.
    noreturn_import: bool,
    /// ECX or EDX read before the callee writes it.
    pub ecx: bool,
    pub edx: bool,
    /// A register outside the conventions' inputs read before it is
    /// written (EAX, EBX, ESI, EDI, EBP), other than to save it. The first
    /// such register, named in the call-site messages; [`Self::others`] has
    /// the whole set.
    pub other: Option<&'static str>,
    /// Every register outside the conventions' inputs read before it is
    /// written, by [`REGISTERS`] bit. The walk fills it; the warning text
    /// names only [`Self::other`], so [`Self::parse`] leaves it empty.
    pub others: u8,
    /// Bytes of stack arguments the callee reads above its return address.
    pub stack_read: u16,
    /// Which of the first 32 stack argument words its code is seen to read,
    /// as a mask (bit 0 is the first): one that is missing is not known to
    /// be read. `None` in a graph made before 0.2.5, which does not say.
    pub reads: Option<u32>,
    /// The address of an argument slot is used as a value: the callee may
    /// read any number of arguments (a variadic callee, a `va_list`).
    pub escapes: bool,
    /// The depth at the returns is only known from the registers the callee
    /// gives back ([`restores`]). What it reads through the stack pointer
    /// behind a call nothing is known of has no known place, and `escapes`
    /// says so.
    pub restored: bool,
    /// The callee is the MSVC stack probe.
    pub probe: bool,
    /// The code of a callee that is one block without branches or calls
    /// ending in its return (observed bytes): a call to it can be composed
    /// exactly (`inline::compose`) when no convention describes it.
    pub straight: Option<Vec<u8>>,
    /// The address is the load configuration's guard check slot (the
    /// entry is a slot, not a callee).
    pub guard: bool,
    /// What the callee leaves for its caller beside EAX, by its code
    /// (`x86_32_results`). Only the 0.2.5 outputs read it.
    pub leaves: Option<Leaves>,
    /// The XMM registers in which its code takes a value (`x86_32_results`),
    /// bit 0 for XMM0. Only the 0.2.5 outputs read it.
    pub taken: u8,
}

impl Default for CalleeStack {
    fn default() -> Self {
        Self {
            pops: Err("not analyzed".to_owned()),
            inferred_pops: None,
            caller_cleanup_first: false,
            noreturn_import: false,
            ecx: false,
            edx: false,
            other: None,
            others: 0,
            stack_read: 0,
            reads: None,
            escapes: false,
            restored: false,
            probe: false,
            straight: None,
            guard: false,
            leaves: None,
            taken: 0,
        }
    }
}

#[path = "x86_32_inline.rs"]
mod inline;
#[path = "x86_32_restores.rs"]
mod restores;
#[path = "x86_32_words.rs"]
mod words;

use restores::{Pointers, Restores, Saves};
use words::{FrameWords, Takes};

/// Distinct callees summarized per function.
const MAX_SUMMARIZED_CALLEES: usize = 128;
/// Levels of nested direct callees a summary follows.
const NESTED_DEPTH: u32 = 2;
/// Bounds of one callee's traversal.
const SUMMARY_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};
/// Summaries one thread keeps per image.
const MAX_CACHED: usize = 1 << 16;
/// Most stack argument words a call is shown with.
const MAX_STACK_WORDS: u16 = 64;

/// The callee summaries one thread keeps for the image it is analysing.
///
/// `image` is that image's [`Image::pe32_evidence_id`], which no other
/// binary has: a thread that goes on to another binary starts over, also
/// when the two have the same layout and entry bytes.
#[derive(Default)]
struct SummaryCache {
    image: u64,
    summaries: HashMap<SummaryKey, CalleeStack>,
    noreturn_slots: HashMap<u64, bool>,
}

/// The entry of a callee, how deep its own callees are read, the analyzer, and
/// whether that follows jump tables.
type SummaryKey = (u64, u32, AnalysisProfile, bool);

thread_local! {
    static CACHE: RefCell<SummaryCache> = RefCell::new(SummaryCache::default());
}

/// The callee summaries of one image, for all its threads.
#[derive(Default)]
pub(crate) struct Summaries {
    /// Those that took in every callee below: as good at any depth from that
    /// many levels on.
    whole: std::sync::Mutex<HashMap<WholeKey, (CalleeStack, u32)>>,
    /// Those that stopped at their depth, each for that depth alone.
    cut: std::sync::RwLock<HashMap<SummaryKey, CalleeStack>>,
}

/// A [`SummaryKey`] without the depth.
type WholeKey = (u64, AnalysisProfile, bool);

/// What a summary holds for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// Any depth from this many levels of callees below the function on: these
    /// were all it has.
    Whole(u32),
    /// The depth it was read to, where the reading stopped.
    Cut,
    /// This thread alone: a failed read or a cancellation cut it, or one of a
    /// callee, short.
    Alone,
}

impl Reach {
    /// What the summary of a caller holds for that has taken in one of a direct
    /// callee.
    fn with_callee(self, below: Self) -> Self {
        match (self, below) {
            (Self::Alone, _) | (_, Self::Alone) => Self::Alone,
            (Self::Cut, _) | (_, Self::Cut) => Self::Cut,
            (Self::Whole(own), Self::Whole(below)) => Self::Whole(own.max(below + 1)),
        }
    }
}

#[cfg(test)]
thread_local! {
    /// How many bodies this thread has summarized.
    static SUMMARIZED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Summaries {
    fn held(&self) -> std::sync::MutexGuard<'_, HashMap<WholeKey, (CalleeStack, u32)>> {
        self.whole.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn get(
        &self,
        target: u64,
        depth: u32,
        profile: AnalysisProfile,
        tables: bool,
    ) -> Option<(CalleeStack, u32)> {
        let held = self.held();
        let known = held.get(&(target, profile, tables))?;
        (known.1 <= depth).then(|| known.clone())
    }

    fn keep(&self, key: WholeKey, summary: &CalleeStack, levels: u32) {
        let mut held = self.held();
        crate::decompile::id_hash::keep(&mut held, MAX_CACHED, key, (summary.clone(), levels));
    }

    fn get_cut(&self, key: &SummaryKey) -> Option<CalleeStack> {
        let held = self.cut.read().unwrap_or_else(|error| error.into_inner());
        held.get(key).cloned()
    }

    fn keep_cut(&self, key: SummaryKey, summary: &CalleeStack) {
        let mut held = self.cut.write().unwrap_or_else(|error| error.into_inner());
        crate::decompile::id_hash::keep(&mut held, MAX_CACHED, key, summary.clone());
    }
}

use crate::pe_metadata::PeImportIndex;

/// The import slots of a PE32 image, read once per image
/// ([`Image::pe32_import_index`]).
pub(crate) fn pe32_imports(image: &Image) -> Option<&PeImportIndex> {
    image.pe32_import_index().map(|index| &**index)
}

impl CalleeStack {
    pub(crate) fn words(&self) -> Vec<String> {
        let mut words = Vec::new();
        if self.probe {
            words.push("probe".to_owned());
            return words;
        }
        if self.guard {
            words.push("guard".to_owned());
            return words;
        }
        match &self.pops {
            Ok(pops) => words.push(format!("ret={pops}")),
            Err(reason) => words.push(format!("unknown={reason}")),
        }
        if let Some(bytes) = self.inferred_pops {
            words.push(format!("unproven={bytes}"));
            if self.caller_cleanup_first {
                words.push("caller-cleanup-first".to_owned());
            }
        }
        if self.ecx {
            words.push("ecx".to_owned());
        }
        if self.edx {
            words.push("edx".to_owned());
        }
        if let Some(other) = self.other {
            words.push(format!("in={other}"));
        }
        if self.stack_read > 0 {
            words.push(format!("args={}", self.stack_read));
        }
        if let Some(reads) = self.reads {
            words.push(format!("reads={reads:#x}"));
        }
        if self.escapes {
            words.push("escapes".to_owned());
        }
        if self.restored {
            words.push("restored".to_owned());
        }
        if let Some(code) = &self.straight {
            words.push(format!(
                "code={}",
                code.iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>()
            ));
        }
        if let Some(leaves) = self.leaves {
            words.push(format!("leaves={}", leaves.word()));
        }
        if self.taken != 0 {
            words.push(format!("xmm={:#x}", self.taken));
        }
        words
    }

    fn parse(words: &[String]) -> Option<Self> {
        let mut summary = Self::default();
        for word in words {
            match word.as_str() {
                "probe" => summary.probe = true,
                "guard" => summary.guard = true,
                "ecx" => summary.ecx = true,
                "edx" => summary.edx = true,
                "escapes" => summary.escapes = true,
                "restored" => summary.restored = true,
                "caller-cleanup-first" => summary.caller_cleanup_first = true,
                word => {
                    if let Some(pops) = word.strip_prefix("ret=") {
                        summary.pops = Ok(pops.parse().ok()?);
                    } else if let Some(reason) = word.strip_prefix("unknown=") {
                        summary.pops = Err(reason.to_owned());
                    } else if let Some(bytes) = word.strip_prefix("unproven=") {
                        let bytes = bytes.parse::<u16>().ok()?;
                        if bytes % 4 != 0 || bytes > MAX_STACK_WORDS * 4 {
                            return None;
                        }
                        summary.inferred_pops = Some(bytes);
                    } else if let Some(register) = word.strip_prefix("in=") {
                        summary.other = Some(register_name(register)?);
                    } else if let Some(bytes) = word.strip_prefix("args=") {
                        summary.stack_read = bytes.parse().ok()?;
                    } else if let Some(mask) = word.strip_prefix("reads=0x") {
                        summary.reads = Some(u32::from_str_radix(mask, 16).ok()?);
                    } else if let Some(hex) = word.strip_prefix("code=") {
                        let code = crate::ir::decode_hex(hex)?;
                        if code.is_empty() || code.len() > inline::MAX_HELPER_BYTES {
                            return None;
                        }
                        summary.straight = Some(code);
                    } else if let Some(leaves) = word.strip_prefix("leaves=") {
                        summary.leaves = Some(Leaves::from_word(leaves)?);
                    } else if let Some(taken) = word.strip_prefix("xmm=0x") {
                        summary.taken = u8::from_str_radix(taken, 16).ok()?;
                    } else {
                        return None;
                    }
                }
            }
        }
        if summary.caller_cleanup_first && summary.inferred_pops != Some(0) {
            return None;
        }
        if summary.inferred_pops.is_some()
            && !matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
        {
            return None;
        }
        Some(summary)
    }
}

fn register_name(name: &str) -> Option<&'static str> {
    REGISTERS
        .iter()
        .map(|(_, name)| *name)
        .find(|known| *known == name)
}

/// The general registers, in the order of [`State::entry`]'s bits.
const REGISTERS: [(Register, &str); 8] = [
    (Register::EAX, "eax"),
    (Register::ECX, "ecx"),
    (Register::EDX, "edx"),
    (Register::EBX, "ebx"),
    (Register::ESP, "esp"),
    (Register::EBP, "ebp"),
    (Register::ESI, "esi"),
    (Register::EDI, "edi"),
];
const ECX: usize = 1;
const EDX: usize = 2;
const ESP: usize = 4;
const EBP: usize = 5;
/// EAX, ECX and EDX: what a call under every convention may change.
const VOLATILE: u8 = 0b111;

fn is_high_byte(register: Register) -> bool {
    matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    )
}

/// The bytes of a register root an 8-, 16- or 32-bit access covers: bit 0
/// is the low byte, bit 1 the high byte (AH, CH, DH, BH).
fn byte_mask(register: Register) -> u8 {
    if is_high_byte(register) {
        return 0b0010;
    }
    match register.size() {
        1 => 0b0001,
        2 => 0b0011,
        _ => 0b1111,
    }
}

fn index_of(register: Register) -> Option<usize> {
    if register == Register::None || !register.is_gpr() {
        return None;
    }
    let full = register.full_register32();
    REGISTERS.iter().position(|(known, _)| *known == full)
}

// ---------------------------------------------------------------------------
// Graph annotation (analysis)
// ---------------------------------------------------------------------------

/// The class a mangled C++ member symbol names, when the model has it.
fn member_class(model: &crate::classes::ClassModel, raw: &str) -> Option<usize> {
    if !raw.starts_with("_Z") {
        return None;
    }
    let symbol = crate::classes::demangle::itanium_symbol(raw)?;
    if symbol.special.is_some() {
        return None;
    }
    model.class(symbol.scope.as_deref()?)
}

/// The class of a mangled member function's `this`, when the symbol names
/// one (not a constructor or destructor) and the class is in the model.
fn entry_class(model: &crate::classes::ClassModel, raw: &str) -> Option<usize> {
    if !raw.starts_with("_Z") {
        return None;
    }
    let symbol = crate::classes::demangle::itanium_symbol(raw)?;
    if symbol.structor.is_some() || symbol.special.is_some() {
        return None;
    }
    model.class(symbol.scope.as_deref()?)
}

/// How Darwin i386 calls move the stack pointer in these walks.
fn caller_clean_step(
    _record: &InstructionRecord,
    instruction: &Instruction,
    _state: &FactState,
) -> CallStep {
    if instruction.op0_kind() == OpKind::NearBranch32
        && instruction.near_branch_target() == instruction.next_ip()
    {
        CallStep::Pops(-4)
    } else {
        CallStep::Pops(0)
    }
}

/// Infer the class of `this`'s pointer fields from direct calls: when a
/// field `[this + offset]` is passed as the `this` argument of a direct
/// call to a class's member function, that field is a pointer to that
/// class (or a class derived from it, which the slot check handles).
fn infer_field_classes(
    classes: &crate::classes::AnalysisClasses,
    graph: &FunctionGraph,
) -> BTreeMap<i64, usize> {
    let model = &classes.model;
    let mut found: BTreeMap<i64, usize> = BTreeMap::new();
    let mut conflicts: BTreeSet<i64> = BTreeSet::new();
    let mut cache: HashMap<u64, Option<usize>> = HashMap::new();
    let _ = fact_walk(
        graph,
        &mut caller_clean_step,
        &mut |record, instruction, state| {
            if record.flow != "call" || instruction.op0_kind() != OpKind::NearBranch32 {
                return;
            }
            let target = instruction.near_branch_target();
            if target == instruction.next_ip() {
                return;
            }
            let class = *cache.entry(target).or_insert_with(|| {
                classes
                    .symbols
                    .get(&target)
                    .and_then(|raw| member_class(model, raw))
            });
            let Some(class) = class else {
                return;
            };
            let Some(esp) = state.esp else {
                return;
            };
            let Some(RegFact::Object(ObjectOrigin::Field(offset))) =
                state.memory.get(&esp).copied()
            else {
                return;
            };
            if conflicts.contains(&offset) {
                return;
            }
            match found.get(&offset) {
                Some(&known) if known != class => {
                    found.remove(&offset);
                    conflicts.insert(offset);
                }
                Some(_) => {}
                None => {
                    found.insert(offset, class);
                }
            }
        },
        &|_| false,
    );
    found
}

/// Resolve a Mach-O i386 method's indirect calls through a vtable when the
/// object is `this` or a pointer field of `this`, the field's class is
/// named by a direct member call, and every class derived from that class
/// in the image has the same slot value. The resolved warning is evidence;
/// a graph partial only for those calls becomes complete, while any other
/// gap keeps it partial.
fn resolve_virtual_calls(image: &Image, graph: &mut FunctionGraph) {
    if image.info.format != "macho"
        || !graph
            .warnings
            .iter()
            .any(|warning| warning.starts_with("unresolved indirect call at "))
    {
        return;
    }
    let Some(classes) = image.analysis_classes() else {
        return;
    };
    let Some(raw) = classes.symbols.get(&graph.entry) else {
        return;
    };
    let Some(entry) = entry_class(&classes.model, raw) else {
        return;
    };
    let fields = infer_field_classes(&classes, graph);
    let mut sites = Vec::new();
    let _ = fact_walk(
        graph,
        &mut caller_clean_step,
        &mut |record, instruction, state| {
            if record.flow != "indirect_call"
                || instruction.code() != Code::Call_rm32
                || instruction.op0_kind() != OpKind::Memory
                || instruction.memory_index() != Register::None
            {
                return;
            }
            let Some(base) = index_of(instruction.memory_base()) else {
                return;
            };
            let Some(RegFact::Vtable(origin)) = state.values[base] else {
                return;
            };
            let class = match origin {
                ObjectOrigin::This => Some(entry),
                ObjectOrigin::Field(offset) => fields.get(&offset).copied(),
            };
            let Some(class) = class else {
                return;
            };
            let displacement = i64::from(instruction.memory_displacement32() as i32);
            if displacement < 0 || displacement % 4 != 0 {
                return;
            }
            sites.push((record.address, (displacement / 4) as usize, class));
        },
        &|_| false,
    );
    sites.sort_unstable();
    sites.dedup();
    let mut resolved = Vec::new();
    for (site, slot, class) in sites {
        if let Some(target) = classes.model.devirtualized_target(class, slot)
            && image.is_executable_address(target)
        {
            resolved.push((site, slot, class, target));
        }
    }
    if resolved.is_empty() {
        return;
    }
    let before_status = graph.status;
    let only_unresolved = graph.warnings.iter().all(|warning| {
        warning.starts_with("unresolved indirect call at ")
            || warning.starts_with(crate::analysis::NORETURN_WARNING_PREFIX)
    });
    let mut all_removed = true;
    let mut evidence = Vec::new();
    for (site, slot, class, target) in &resolved {
        let warning = format!("unresolved indirect call at 0x{site:x}");
        if let Some(position) = graph.warnings.iter().position(|w| *w == warning) {
            graph.warnings.remove(position);
        } else {
            all_removed = false;
        }
        if !graph.call_targets.contains(target) {
            if graph.call_targets.len() < crate::store::MAX_GRAPH_CALL_TARGETS {
                graph.call_targets.push(*target);
            } else {
                all_removed = false;
            }
        }
        let name = &classes.model.classes[*class].name;
        evidence.push(format!(
            "{VIRTUAL_CALL_WARNING_PREFIX}call at 0x{site:x} to 0x{target:x}: slot {slot} of \
             {name}'s vtable, with the same slot in every class derived from it in this image"
        ));
    }
    graph.call_targets.sort_unstable();
    graph.call_targets.dedup();
    let remaining_unresolved = graph
        .warnings
        .iter()
        .any(|warning| warning.starts_with("unresolved indirect call at "));
    if before_status == crate::analysis::AnalysisStatus::Partial
        && only_unresolved
        && all_removed
        && !remaining_unresolved
    {
        graph.status = crate::analysis::AnalysisStatus::Complete;
    }
    graph.warnings.extend(evidence);
    graph.warnings.sort();
    graph.warnings.dedup();
}

/// One i386 guarded switch whose dispatch loads a base register constant
/// and adds a signed 32-bit table entry to it.
struct I386Switch {
    compare_address: u64,
    guard_address: u64,
    jump_address: u64,
    jump_size: u64,
    /// The instruction before which the constant base registers are read.
    fact_address: u64,
    selector: Register,
    /// The register added to each table entry to form a target.
    base: Register,
    /// The register holding the table base in the memory address.
    table_base: Register,
    displacement: i64,
    upper: u32,
    default: u64,
}

/// Recover Mach-O i386 switch tables of the two forms:
///
/// ```text
/// cmp eax, N; ja default
/// ...
/// mov ecx, base; add ecx, [ecx + eax*4 + disp]; jmp ecx
/// ```
///
/// and
///
/// ```text
/// mov eax, [base + eax*4 + disp]; add eax, base; jmp eax
/// ```
///
/// where `base` is a constant register value (typically the PIC base from
/// `call $+5; pop esi`, sometimes spilled to a frame slot), each table entry
/// is a signed 32-bit offset from that base, and the table lies in a
/// read-only file-backed mapping.
/// The comparison before a guard branch: `cmp reg, imm` of any GPR width,
/// allowing straight-line instructions scheduled between them when they do
/// not write the register.
fn i386_compare_before(records: &[InstructionRecord]) -> Option<(Instruction, u32)> {
    let mut factory = InstructionInfoFactory::new();
    let mut between: Vec<Instruction> = Vec::new();
    for record in records.iter().rev().take(8) {
        let instruction = decode(record)?;
        let code = instruction.code();
        if matches!(
            code,
            Code::Cmp_rm8_imm8
                | Code::Cmp_rm8_imm8_82
                | Code::Cmp_AL_imm8
                | Code::Cmp_rm16_imm16
                | Code::Cmp_AX_imm16
                | Code::Cmp_rm16_imm8
                | Code::Cmp_rm32_imm8
                | Code::Cmp_rm32_imm32
                | Code::Cmp_EAX_imm32
        ) && (matches!(instruction.op0_kind(), OpKind::Register | OpKind::Memory))
            && (instruction.op0_kind() != OpKind::Register
                || matches!(instruction.op0_register().size(), 1 | 2 | 4))
        {
            let selector = instruction.op0_register();
            for after in &between {
                if matches!(
                    after.flow_control(),
                    FlowControl::Call | FlowControl::IndirectCall
                ) {
                    return None;
                }
                if instruction.op0_kind() == OpKind::Register
                    && writes_register(&mut factory, after, selector)
                {
                    return None;
                }
            }
            let imm = instruction.immediate(1);
            let upper = match code {
                Code::Cmp_rm8_imm8
                | Code::Cmp_rm8_imm8_82
                | Code::Cmp_AL_imm8
                | Code::Cmp_rm16_imm8
                | Code::Cmp_rm32_imm8 => (imm as u32) & 0xff,
                Code::Cmp_rm16_imm16 | Code::Cmp_AX_imm16 => (imm as u32) & 0xffff,
                _ => imm as u32,
            };
            return Some((instruction, upper));
        }
        between.push(instruction);
    }
    None
}

/// Whether the dispatch's straight-line code includes the instruction: an
/// ordinary next instruction or a position-independent `call $+5`.
fn straight_line(instruction: &Instruction) -> bool {
    instruction.flow_control() == FlowControl::Next
        || (instruction.flow_control() == FlowControl::Call
            && instruction.op0_kind() == OpKind::NearBranch32
            && instruction.near_branch_target() == instruction.next_ip())
}

/// Whether `instruction` writes any byte of `register`.
fn writes_register(
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    register: Register,
) -> bool {
    let target = register.full_register();
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            used.register().full_register() == target
                && matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::ReadWrite
                        | OpAccess::CondWrite
                        | OpAccess::ReadCondWrite
                )
        })
}

/// Whether `index` at the table load holds the guard selector, either
/// directly (a 32-bit compare) or zero-extended by `movzx` from an 8- or
/// 16-bit compare.
fn same_memory(a: &Instruction, b: &Instruction) -> bool {
    a.segment_prefix() == b.segment_prefix()
        && a.memory_base() == b.memory_base()
        && a.memory_index() == b.memory_index()
        && a.memory_index_scale() == b.memory_index_scale()
        && a.memory_displacement32() == b.memory_displacement32()
        && a.memory_size().size() == b.memory_size().size()
}

fn i386_dispatch_index_matches(
    factory: &mut InstructionInfoFactory,
    guard_before: &[Option<Instruction>],
    before: &[Option<Instruction>],
    compare: &Instruction,
    index: Register,
) -> bool {
    if index.size() != 4 || !matches!(compare.op0_kind(), OpKind::Register | OpKind::Memory) {
        return false;
    }
    for instruction in before.iter().flatten() {
        if !straight_line(instruction) {
            return false;
        }
    }
    if compare.op0_kind() == OpKind::Memory {
        let Some(position) = before
            .iter()
            .enumerate()
            .rev()
            .find_map(|(position, instruction)| {
                let instruction = instruction.as_ref()?;
                writes_register(factory, instruction, index).then_some(position)
            })
        else {
            return false;
        };
        let Some(load) = before[position].as_ref() else {
            return false;
        };
        if load.code() != Code::Mov_r32_rm32
            || load.op0_kind() != OpKind::Register
            || load.op0_register().full_register() != index.full_register()
            || load.op1_kind() != OpKind::Memory
            || !same_memory(load, compare)
        {
            return false;
        }
        for instruction in before[..position].iter().flatten() {
            if instruction.op0_kind() == OpKind::Memory && same_memory(instruction, compare) {
                return false;
            }
            for base in [compare.memory_base(), compare.memory_index()] {
                if base != Register::None && writes_register(factory, instruction, base) {
                    return false;
                }
            }
        }
        return true;
    }
    let selector_size = compare.op0_register().size();
    let mut selector = compare.op0_register();
    for _ in 0..4 {
        let Some(position) =
            guard_before
                .iter()
                .enumerate()
                .rev()
                .find_map(|(position, instruction)| {
                    let instruction = instruction.as_ref()?;
                    writes_register(factory, instruction, selector).then_some(position)
                })
        else {
            break;
        };
        let Some(instruction) = guard_before[position].as_ref() else {
            break;
        };
        if matches!(instruction.code(), Code::Mov_r32_rm32 | Code::Mov_rm32_r32)
            && instruction.op0_kind() == OpKind::Register
            && instruction.op0_register().size() == 4
            && instruction.op0_register().full_register() == selector.full_register()
            && instruction.op1_kind() == OpKind::Register
            && instruction.op1_register().size() == 4
        {
            selector = instruction.op1_register();
            continue;
        }
        break;
    }
    let mut current = index;
    let mut cursor = before.len();
    for _ in 0..4 {
        if selector_size == 4
            && current.size() == 4
            && current.full_register() == selector.full_register()
        {
            return !before[..cursor]
                .iter()
                .flatten()
                .any(|instruction| writes_register(factory, instruction, current));
        }
        let Some(position) =
            before[..cursor]
                .iter()
                .enumerate()
                .rev()
                .find_map(|(position, instruction)| {
                    let instruction = instruction.as_ref()?;
                    writes_register(factory, instruction, current).then_some(position)
                })
        else {
            return false;
        };
        let instruction = before[position].as_ref().unwrap();
        if selector_size == 4
            && matches!(instruction.code(), Code::Mov_r32_rm32 | Code::Mov_rm32_r32)
            && instruction.op0_kind() == OpKind::Register
            && instruction.op0_register().size() == 4
            && instruction.op0_register().full_register() == current.full_register()
            && instruction.op1_kind() == OpKind::Register
            && instruction.op1_register().size() == 4
        {
            current = instruction.op1_register();
            cursor = position;
            continue;
        }
        let code_ok = matches!(
            (selector_size, instruction.code()),
            (1, Code::Movzx_r32_rm8) | (2, Code::Movzx_r32_rm16)
        );
        if code_ok
            && instruction.op0_kind() == OpKind::Register
            && instruction.op0_register().size() == 4
            && instruction.op0_register().full_register() == current.full_register()
            && instruction.op1_kind() == OpKind::Register
            && instruction.op1_register().size() == selector_size
            && instruction.op1_register().full_register() == selector.full_register()
        {
            return !before[..position]
                .iter()
                .flatten()
                .any(|instruction| writes_register(factory, instruction, selector));
        }
        return false;
    }
    false
}

pub(crate) fn infer_i386_dispatches(
    image: &Image,
    graph: &FunctionGraph,
) -> Vec<crate::jump_table::Dispatch> {
    use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};
    const MAX_ENTRIES: u32 = 1024;
    if image.info.format != "macho" || image.info.architecture != "i386" {
        return Vec::new();
    }
    let mut factory = InstructionInfoFactory::new();
    let mut candidates = Vec::new();
    for block in &graph.blocks {
        let Some((branch_record, compare_records)) = block.instructions.as_slice().split_last()
        else {
            continue;
        };
        let Some(branch) = decode(branch_record) else {
            continue;
        };
        let compare = i386_compare_before(compare_records);
        let Some((compare, upper)) = compare else {
            continue;
        };
        let guard_before: Vec<Option<Instruction>> = compare_records
            .iter()
            .take_while(|record| record.address != compare.ip())
            .map(decode)
            .collect();
        let (dispatch_start, default_address) = match branch.code() {
            Code::Ja_rel8_32 | Code::Ja_rel32_32 => (branch.next_ip(), branch.near_branch_target()),
            Code::Jbe_rel8_32 | Code::Jbe_rel32_32 => {
                let taken = branch.near_branch_target();
                let fallthrough = branch.next_ip();
                let default = graph
                    .blocks
                    .iter()
                    .find(|block| block.start == fallthrough)
                    .and_then(|block| {
                        let last = block.instructions.last()?;
                        let instruction = decode(last)?;
                        matches!(instruction.flow_control(), FlowControl::UnconditionalBranch)
                            .then(|| instruction.near_branch_target())
                            .or(Some(fallthrough))
                    })
                    .unwrap_or(fallthrough);
                (taken, default)
            }
            _ => continue,
        };
        let Some(dispatch_block) = graph
            .blocks
            .iter()
            .find(|block| block.start == dispatch_start)
        else {
            continue;
        };
        let decoded: Vec<Option<Instruction>> =
            dispatch_block.instructions.iter().map(decode).collect();
        let Some(Some(jump)) = decoded.last() else {
            continue;
        };
        if jump.code() != Code::Jmp_rm32
            || jump.op0_kind() != OpKind::Register
            || jump.op0_register().size() != 4
        {
            continue;
        }
        if decoded[..decoded.len() - 1]
            .iter()
            .flatten()
            .any(|instruction| !straight_line(instruction))
        {
            continue;
        }
        let jump_register = jump.op0_register();
        let Some(add_index) = (0..decoded.len() - 1).rev().find(|&index| {
            decoded[index].as_ref().is_some_and(|instruction| {
                writes_register(&mut factory, instruction, jump_register)
            })
        }) else {
            continue;
        };
        let add = decoded[add_index].as_ref().unwrap();
        if !matches!(add.code(), Code::Add_r32_rm32 | Code::Add_rm32_r32)
            || add.op0_kind() != OpKind::Register
            || add.op0_register().size() != 4
            || add.op0_register() != jump_register
        {
            continue;
        }
        let (fact_address, base, table_base, displacement) = match add.op1_kind() {
            OpKind::Memory => {
                if add.memory_base() == Register::None
                    || add.memory_index() == Register::None
                    || add.memory_index_scale() != 4
                    || add.memory_displ_size() != 4
                    || add.segment_prefix() != Register::None
                {
                    continue;
                }
                if !i386_dispatch_index_matches(
                    &mut factory,
                    &guard_before,
                    &decoded[..add_index],
                    &compare,
                    add.memory_index(),
                ) {
                    continue;
                }
                (
                    add.ip(),
                    add.op0_register(),
                    add.memory_base(),
                    i64::from(add.memory_displacement32() as i32),
                )
            }
            OpKind::Register if add.op1_register().size() == 4 => {
                let base_register = add.op1_register();
                if base_register.full_register() == jump_register.full_register() {
                    continue;
                }
                let Some(load_index) = (0..add_index).rev().find(|&index| {
                    decoded[index].as_ref().is_some_and(|instruction| {
                        writes_register(&mut factory, instruction, jump_register)
                    })
                }) else {
                    continue;
                };
                let load = decoded[load_index].as_ref().unwrap();
                if load.code() != Code::Mov_r32_rm32
                    || load.op0_kind() != OpKind::Register
                    || load.op0_register().size() != 4
                    || load.op0_register() != jump_register
                    || load.op1_kind() != OpKind::Memory
                    || load.memory_base() == Register::None
                    || load.memory_index() == Register::None
                    || load.memory_index_scale() != 4
                    || load.memory_displ_size() != 4
                    || load.segment_prefix() != Register::None
                {
                    continue;
                }
                if decoded[load_index + 1..add_index]
                    .iter()
                    .flatten()
                    .any(|instruction| writes_register(&mut factory, instruction, base_register))
                {
                    continue;
                }
                if !i386_dispatch_index_matches(
                    &mut factory,
                    &guard_before,
                    &decoded[..load_index],
                    &compare,
                    load.memory_index(),
                ) {
                    continue;
                }
                (
                    load.ip(),
                    base_register,
                    load.memory_base(),
                    i64::from(load.memory_displacement32() as i32),
                )
            }
            _ => continue,
        };
        if upper >= MAX_ENTRIES {
            continue;
        }
        candidates.push(I386Switch {
            compare_address: compare.ip(),
            guard_address: branch.ip(),
            jump_address: jump.ip(),
            jump_size: jump.len() as u64,
            fact_address,
            selector: if compare.op0_kind() == OpKind::Register {
                compare.op0_register()
            } else {
                Register::None
            },
            base,
            table_base,
            displacement,
            upper,
            default: default_address,
        });
    }
    if candidates.is_empty() {
        return Vec::new();
    }
    let wanted: BTreeSet<u64> = candidates.iter().map(|c| c.fact_address).collect();
    let mut facts: BTreeMap<u64, [Option<RegFact>; 8]> = BTreeMap::new();
    let _ = fact_walk(
        graph,
        &mut caller_clean_step,
        &mut |record, _instruction, state| {
            if wanted.contains(&record.address) {
                facts.insert(record.address, state.values);
            }
        },
        &|_| false,
    );
    let mut found = Vec::new();
    for candidate in candidates {
        let Some(values) = facts.get(&candidate.fact_address) else {
            continue;
        };
        let base = index_of(candidate.base).and_then(|index| values[index]);
        let table_base = index_of(candidate.table_base).and_then(|index| values[index]);
        let (Some(RegFact::Constant(base)), Some(RegFact::Constant(table_base))) =
            (base, table_base)
        else {
            continue;
        };
        let Some(table_signed) = i64::try_from(table_base)
            .ok()
            .and_then(|base| base.checked_add(candidate.displacement))
        else {
            continue;
        };
        let Ok(table_address) = u64::try_from(table_signed) else {
            continue;
        };
        if table_address > u64::from(u32::MAX) {
            continue;
        }
        let count = candidate.upper as usize + 1;
        let table_read = image.read_static_jump_table(table_address, count * 4);
        let Ok((table_file_offset, bytes)) = table_read else {
            continue;
        };
        let table_end = table_address.saturating_add((count * 4) as u64);
        let jump_end = candidate.jump_address.saturating_add(candidate.jump_size);
        let protected_start = candidate.compare_address.saturating_add(1);
        let valid = |target: u64| {
            image.is_executable_address(target) && !(protected_start..jump_end).contains(&target)
        };
        if !valid(candidate.default) {
            continue;
        }
        let mut entries = Vec::with_capacity(count);
        let mut ok = true;
        for index in 0..count {
            let offset = index * 4;
            let Some(row) = bytes.get(offset..offset + 4) else {
                ok = false;
                break;
            };
            let row: [u8; 4] = row.try_into().unwrap();
            let target = u64::from((base as u32).wrapping_add(u32::from_le_bytes(row)));
            let Some(entry_address) = table_address.checked_add(offset as u64) else {
                ok = false;
                break;
            };
            let Some(file_offset) = table_file_offset.checked_add(offset as u64) else {
                ok = false;
                break;
            };
            if !valid(target) || entry_address >= table_end {
                ok = false;
                break;
            }
            entries.push(JumpTableEntry {
                index: index as u32,
                entry_address,
                file_offset,
                bytes: format!("{:08x}", u32::from_be_bytes(row)),
                target_address: target,
            });
        }
        if !ok {
            continue;
        }
        found.push(Dispatch {
            jump_address: candidate.jump_address,
            protected_start,
            compare_address: candidate.compare_address,
            evidence: JumpTableEvidence {
                encoding: "i386_base_relative_i32".to_owned(),
                selector: if candidate.selector == Register::None {
                    "memory".to_owned()
                } else {
                    format!("{:?}", candidate.selector).to_ascii_lowercase()
                },
                guard_address: candidate.guard_address,
                alternate_guard_address: None,
                index_remap: None,
                selector_proof: None,
                reentry_guards: Vec::new(),
                default_address: Some(candidate.default),
                table_address,
                table_file_offset,
                target_base: (base != table_address).then_some(base),
                entries,
                assumptions: Vec::new(),
            },
        });
    }
    found
}

/// Darwin's platform cdecl fixes the caller-side stack and volatile-register
/// effects of every i386 call, including a call through a computed target.
/// The remaining unresolved indirect calls are therefore evidence rather
/// than gaps; any other warning still keeps the graph partial.
fn account_indirect_calls(graph: &mut FunctionGraph) {
    if !graph
        .warnings
        .iter()
        .any(|warning| warning.starts_with("unresolved indirect call at "))
    {
        return;
    }
    let before_status = graph.status;
    let mut warnings = Vec::new();
    let mut evidence = Vec::new();
    for warning in graph.warnings.drain(..) {
        if let Some(rest) = warning.strip_prefix("unresolved indirect call at ") {
            evidence.push(format!(
                "{INDIRECT_CALL_WARNING_PREFIX}call at {rest}: target is computed, so its \
                 caller-clean cdecl stack and volatile-register effects are modeled; the callee \
                 is not named by this image"
            ));
        } else {
            warnings.push(warning);
        }
    }
    let harmless = |warning: &str| {
        warning.starts_with(crate::analysis::NORETURN_WARNING_PREFIX)
            || warning.starts_with(VIRTUAL_CALL_WARNING_PREFIX)
    };
    if before_status == crate::analysis::AnalysisStatus::Partial
        && warnings.iter().all(|warning| harmless(warning))
    {
        graph.status = crate::analysis::AnalysisStatus::Complete;
    }
    graph.warnings = warnings;
    graph.warnings.extend(evidence);
    graph.warnings.sort();
    graph.warnings.dedup();
}

/// Where an object pointer came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjectOrigin {
    /// The function's first stack argument (`this`).
    This,
    /// A pointer field loaded at this offset from `this`.
    Field(i64),
}

/// What a register or a stack word holds on every path that reaches an
/// instruction, for resolving i386 virtual calls and switch tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegFact {
    /// A pointer to an object, with where it came from.
    Object(ObjectOrigin),
    /// The vtable pointer loaded from that object.
    Vtable(ObjectOrigin),
    /// A constant 32-bit value.
    Constant(u64),
}

/// The most entry-relative stack words one walk remembers.
const MAX_STACK_FACTS: usize = 512;

/// The state the walk follows at one instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FactState {
    /// The stack pointer, relative to its value at entry.
    esp: Option<i64>,
    /// The frame pointer, when it holds an entry-relative stack address.
    ebp: Option<i64>,
    /// Registers that may still hold their value from entry (bit per
    /// [`REGISTERS`] entry).
    entry: u8,
    /// Bytes of each register written on every path, by [`byte_mask`]: a
    /// read of only those bytes reads no entry value. `mov cl, ...` marks
    /// the low byte, `mov ch, ...` the high one, `mov cx, ...` both.
    written_bytes: [u8; 8],
    /// The import slot each register was loaded from on every path, and
    /// the address of the load.
    slots: [Option<(u64, u64)>; 8],
    /// The symbolic value each register holds on every path.
    values: [Option<RegFact>; 8],
    /// The symbolic value of each entry-relative stack word written on
    /// every path.
    memory: BTreeMap<i64, RegFact>,
}

impl FactState {
    fn entry() -> Self {
        Self {
            esp: Some(0),
            ebp: None,
            entry: 0xff,
            written_bytes: [0; 8],
            slots: [None; 8],
            values: [None; 8],
            memory: BTreeMap::new(),
        }
    }

    /// Remember, or forget, the fact of one stack word.
    fn remember(&mut self, offset: i64, value: Option<RegFact>) {
        match value {
            Some(value) => {
                if self.memory.contains_key(&offset) || self.memory.len() < MAX_STACK_FACTS {
                    self.memory.insert(offset, value);
                }
            }
            None => {
                self.memory.remove(&offset);
            }
        }
    }

    /// The join of two states, and whether their stack pointers are both
    /// known and differ.
    fn join(&self, other: &Self) -> (Self, bool) {
        let conflict = matches!((self.esp, other.esp), (Some(a), Some(b)) if a != b);
        let same = |a: Option<i64>, b: Option<i64>| if a == b { a } else { None };
        let mut slots = [None; 8];
        let mut written_bytes = [0; 8];
        let mut values = [None; 8];
        for index in 0..8 {
            if self.slots[index] == other.slots[index] {
                slots[index] = self.slots[index];
            }
            if self.values[index] == other.values[index] {
                values[index] = self.values[index];
            }
            written_bytes[index] = self.written_bytes[index] & other.written_bytes[index];
        }
        let memory = self
            .memory
            .iter()
            .filter(|(offset, value)| other.memory.get(offset) == Some(value))
            .map(|(offset, value)| (*offset, *value))
            .collect();
        (
            Self {
                esp: same(self.esp, other.esp),
                ebp: same(self.ebp, other.ebp),
                entry: self.entry | other.entry,
                written_bytes,
                slots,
                values,
                memory,
            },
            conflict,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FactExitKind {
    Return(u16),
    TailImport(u64),
    TailDirect(u64),
    Unresolved,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
struct FactExit {
    kind: FactExitKind,
    esp: Option<i64>,
}

#[derive(Debug, Default)]
struct FactReport {
    exits: Vec<FactExit>,
    /// Paths that join disagree about a known stack pointer.
    conflict: bool,
    /// Returns found, by address, with the stack pointer there.
    returns: BTreeMap<u64, Option<i64>>,
}

/// Follow the stack pointer, the frame pointer, entry values and loaded
/// import slots over the graph from its entry. `call_step` says what each
/// call does to the stack pointer; `visit` sees every instruction with the
/// state before it, the last time with the final one.
fn fact_walk(
    graph: &FunctionGraph,
    call_step: &mut dyn FnMut(&InstructionRecord, &Instruction, &FactState) -> CallStep,
    visit: &mut dyn FnMut(&InstructionRecord, &Instruction, &FactState),
    is_slot: &dyn Fn(u64) -> bool,
) -> FactReport {
    let mut report = FactReport::default();
    let starts: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&entry) = starts.get(&graph.entry) else {
        report.conflict = true;
        return report;
    };
    let decoded: Vec<Vec<Option<Instruction>>> = graph
        .blocks
        .iter()
        .map(|block| block.instructions.iter().map(decode).collect())
        .collect();
    let mut factory = InstructionInfoFactory::new();
    let mut states: Vec<Option<FactState>> = vec![None; graph.blocks.len()];
    states[entry] = Some(FactState::entry());
    let mut work = vec![entry];
    let mut exits: BTreeMap<u64, FactExit> = BTreeMap::new();
    // Each block's state can only lose information, a bounded number of
    // times; the bound guards the loop all the same.
    let mut budget = graph.blocks.len().saturating_mul(64).max(1024);
    while let Some(block_index) = work.pop() {
        if budget == 0 {
            report.conflict = true;
            break;
        }
        budget -= 1;
        let block = &graph.blocks[block_index];
        let Some(mut state) = states[block_index].clone() else {
            continue;
        };
        let mut last: Option<(&InstructionRecord, Instruction)> = None;
        for (record, instruction) in block.instructions.iter().zip(&decoded[block_index]) {
            let Some(instruction) = instruction else {
                // An instruction that does not decode: nothing is known
                // after it.
                state.esp = None;
                state.ebp = None;
                state.slots = [None; 8];
                state.values = [None; 8];
                last = None;
                continue;
            };
            visit(record, instruction, &state);
            let step = if matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                Some(call_step(record, instruction, &state))
            } else {
                None
            };
            if instruction.flow_control() == FlowControl::Return {
                let kind = match instruction.code() {
                    Code::Retnd => FactExitKind::Return(0),
                    Code::Retnd_imm16 => FactExitKind::Return(instruction.immediate16()),
                    _ => FactExitKind::Unresolved,
                };
                exits.insert(
                    record.address,
                    FactExit {
                        kind,
                        esp: state.esp,
                    },
                );
                report.returns.insert(record.address, state.esp);
            }
            fact_transfer(
                &mut factory,
                &mut state,
                instruction,
                step,
                is_slot,
                record.address,
            );
            last = Some((record, *instruction));
        }
        // A jump that leaves the graph: a tail call.
        if let Some((record, instruction)) = &last
            && matches!(
                instruction.flow_control(),
                FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
            )
            && !block
                .successors
                .iter()
                .any(|successor| starts.contains_key(successor))
        {
            let kind = if let Some(slot) = absolute_slot(instruction) {
                FactExitKind::TailImport(slot)
            } else if instruction.op0_kind() == OpKind::NearBranch32 {
                FactExitKind::TailDirect(instruction.near_branch_target())
            } else if record.pe_import.is_some() {
                FactExitKind::TailImport(
                    record
                        .pe_import
                        .as_ref()
                        .map_or(0, |import| import.use_site.slot_address),
                )
            } else {
                FactExitKind::Unresolved
            };
            // The stack pointer before the jump: the jump does not move it.
            exits.insert(
                record.address,
                FactExit {
                    kind,
                    esp: state.esp,
                },
            );
        }
        for successor in &block.successors {
            let Some(&next) = starts.get(successor) else {
                continue;
            };
            let joined = match &states[next] {
                None => Some(state.clone()),
                Some(existing) => {
                    let (joined, conflict) = existing.join(&state);
                    report.conflict |= conflict;
                    (joined != *existing).then_some(joined)
                }
            };
            if let Some(joined) = joined {
                states[next] = Some(joined);
                work.push(next);
            }
        }
    }
    report.exits = exits.into_values().collect();
    report
}

/// The state after one instruction.
/// The `[esp+N]` or `[ebp+N]` address an instruction reads, relative to
/// the stack pointer at entry.
fn fact_stack_offset(state: &FactState, instruction: &Instruction) -> Option<i64> {
    if instruction.memory_index() != Register::None {
        return None;
    }
    let displacement = i64::from(instruction.memory_displacement32() as i32);
    match instruction.memory_base() {
        Register::ESP => state.esp?.checked_add(displacement),
        Register::EBP => state.ebp?.checked_add(displacement),
        _ => None,
    }
}

/// The fact of a 32-bit immediate operand, or of one whose low 32 bits
/// are an address or constant.
fn fact_immediate_fact(instruction: &Instruction, operand: u32) -> Option<RegFact> {
    match instruction.op_kind(operand) {
        OpKind::Immediate8
        | OpKind::Immediate16
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate32
        | OpKind::Immediate32to64 => Some(RegFact::Constant(u64::from(
            instruction.immediate(operand) as u32,
        ))),
        OpKind::Immediate64 => Some(RegFact::Constant(instruction.immediate(operand))),
        _ => None,
    }
}

/// The fact of a `mov` source operand read as 32 bits.
fn fact_source_fact(instruction: &Instruction, values: &[Option<RegFact>; 8]) -> Option<RegFact> {
    if instruction.op1_kind() == OpKind::Register && instruction.op1_register().size() == 4 {
        return index_of(instruction.op1_register()).and_then(|source| values[source]);
    }
    fact_immediate_fact(instruction, 1)
}

/// The fact of a 32-bit memory load: a stack word if its offset is known,
/// else the vtable or field of an object pointer in the base register.
fn fact_load_fact(
    state: &FactState,
    instruction: &Instruction,
    values: &[Option<RegFact>; 8],
) -> Option<RegFact> {
    if let Some(offset) = fact_stack_offset(state, instruction) {
        return state
            .memory
            .get(&offset)
            .copied()
            .or_else(|| (offset == 4).then_some(RegFact::Object(ObjectOrigin::This)));
    }
    if instruction.memory_index() != Register::None {
        return None;
    }
    let displacement = i64::from(instruction.memory_displacement32() as i32);
    let base = index_of(instruction.memory_base())?;
    match values[base]? {
        RegFact::Object(origin) if displacement == 0 => Some(RegFact::Vtable(origin)),
        RegFact::Object(ObjectOrigin::This) if displacement > 0 => {
            Some(RegFact::Object(ObjectOrigin::Field(displacement)))
        }
        _ => None,
    }
}

fn fact_transfer(
    factory: &mut InstructionInfoFactory,
    state: &mut FactState,
    instruction: &Instruction,
    step: Option<CallStep>,
    is_slot: &dyn Fn(u64) -> bool,
    address: u64,
) {
    let info = factory.info(instruction);
    // Entry values and loaded slots of the registers written.
    let mut written: u8 = 0;
    let mut partly: u8 = 0;
    for used in info.used_registers() {
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        match used.access() {
            OpAccess::Write | OpAccess::ReadWrite => {
                if used.register().size() == 4 {
                    written |= 1 << index;
                } else {
                    partly |= 1 << index;
                    state.written_bytes[index] |= byte_mask(used.register());
                }
            }
            OpAccess::CondWrite | OpAccess::ReadCondWrite => partly |= 1 << index,
            _ => {}
        }
    }
    if let Some(index) = reads_not_counted(ReadRule::Before025, instruction)
        && instruction.mnemonic() == Mnemonic::Mov
    {
        // `mov edi, edi` changes nothing.
        written &= !(1 << index);
    }
    if step.is_some() {
        written |= VOLATILE;
    }
    let values_before = state.values;
    let esp_before = state.esp;
    let ebp_before = state.ebp;
    state.entry &= !written;
    for index in 0..8 {
        if written & (1 << index) != 0 {
            // No byte of the entry value is left on this path. The mask
            // must say so too: paths join it with AND, and a partly
            // written path on the other side would otherwise restore a
            // byte that this path overwrote whole.
            state.written_bytes[index] = 0b1111;
        }
        if (written | partly) & (1 << index) != 0 {
            state.slots[index] = None;
            state.values[index] = None;
        }
    }
    if instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Memory
        && let Some(index) = index_of(instruction.op0_register())
        && instruction.op0_register().size() == 4
        && let Some(slot) = absolute_operand(instruction)
        && is_slot(slot)
    {
        state.slots[index] = Some((slot, address));
    }
    match instruction.mnemonic() {
        Mnemonic::Mov => {
            if instruction.op0_kind() == OpKind::Register
                && instruction.op0_register().size() == 4
                && let Some(destination) = index_of(instruction.op0_register())
            {
                let value = if instruction.op1_kind() == OpKind::Memory {
                    if instruction.memory_size().size() == 4 {
                        fact_load_fact(state, instruction, &values_before)
                    } else {
                        None
                    }
                } else {
                    fact_source_fact(instruction, &values_before)
                };
                state.values[destination] = value;
            } else if instruction.op0_kind() == OpKind::Memory
                && instruction.memory_size().size() == 4
                && let Some(offset) = fact_stack_offset(state, instruction)
            {
                state.remember(offset, fact_source_fact(instruction, &values_before));
            }
        }
        Mnemonic::Pop => {
            if instruction.op0_kind() == OpKind::Register
                && instruction.op0_register().size() == 4
                && let Some(destination) = index_of(instruction.op0_register())
            {
                let value = esp_before.and_then(|esp| state.memory.get(&esp).copied());
                state.values[destination] = value;
            }
        }
        Mnemonic::Push => {
            if let Some(esp) = esp_before {
                let value = if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 4
                {
                    index_of(instruction.op0_register()).and_then(|source| values_before[source])
                } else {
                    fact_immediate_fact(instruction, 0)
                };
                state.remember(esp - 4, value);
            }
        }
        _ => {}
    }
    // The stack and frame pointers.
    if let Some(step) = step {
        let call_next = instruction.op0_kind() == OpKind::NearBranch32
            && instruction.near_branch_target() == instruction.next_ip();
        state.esp = match step {
            CallStep::Pops(pops) => esp_before.map(|esp| esp + pops),
            CallStep::Frame { esp, ebp } => {
                state.ebp = ebp.and_then(|ebp| esp_before.map(|before| before + ebp));
                esp_before.map(|before| before + esp)
            }
            CallStep::Unknown => None,
        };
        if call_next && let Some(esp) = state.esp {
            state.remember(
                esp,
                Some(RegFact::Constant(
                    instruction.next_ip() & u64::from(u32::MAX),
                )),
            );
        }
        return;
    }
    match instruction.mnemonic() {
        Mnemonic::Leave => {
            state.esp = ebp_before.map(|ebp| ebp + 4);
            state.ebp = None;
            return;
        }
        Mnemonic::Enter => {
            if instruction.immediate8_2nd() == 0 {
                let frame = esp_before.map(|esp| esp - 4);
                state.ebp = frame;
                state.esp = frame.map(|frame| frame - i64::from(instruction.immediate16()));
            } else {
                state.esp = None;
                state.ebp = None;
            }
            return;
        }
        _ => {}
    }
    let destination = (instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Register)
        .then(|| instruction.op0_register());
    let writes_esp = written & (1 << ESP) != 0 || partly & (1 << ESP) != 0;
    let writes_ebp = written & (1 << 5) != 0 || partly & (1 << 5) != 0;
    let explicit_esp = destination == Some(Register::ESP) && writes_esp;
    let explicit_ebp = destination == Some(Register::EBP) && writes_ebp;
    let source_register =
        (instruction.op1_kind() == OpKind::Register).then(|| instruction.op1_register());
    let immediate = match instruction.op1_kind() {
        OpKind::Immediate8to32 | OpKind::Immediate32 | OpKind::Immediate8 => {
            Some(i64::from(instruction.immediate(1) as i32))
        }
        _ => None,
    };
    let lea_base = |state_esp: Option<i64>, state_ebp: Option<i64>| {
        if instruction.mnemonic() != Mnemonic::Lea || instruction.memory_index() != Register::None {
            return None;
        }
        let displacement = i64::from(instruction.memory_displacement32() as i32);
        match instruction.memory_base() {
            Register::ESP => state_esp.map(|esp| esp + displacement),
            Register::EBP => state_ebp.map(|ebp| ebp + displacement),
            _ => None,
        }
    };
    if explicit_esp {
        state.esp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Add, None, Some(value)) => esp_before.map(|esp| esp + value),
            (Mnemonic::Sub, None, Some(value)) => esp_before.map(|esp| esp - value),
            (Mnemonic::Mov, Some(Register::EBP), _) => ebp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before),
            _ => None,
        };
    } else if writes_esp {
        // Pushes, pops and the other implicit stack operations. A pop of
        // ESP itself replaces it.
        let increment = i64::from(instruction.stack_pointer_increment());
        state.esp = if increment != 0 && destination != Some(Register::ESP) {
            esp_before.map(|esp| esp + increment)
        } else {
            None
        };
    }
    if explicit_ebp {
        state.ebp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Mov, Some(Register::ESP), _) => esp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before),
            (Mnemonic::Add, None, Some(value)) => ebp_before.map(|ebp| ebp + value),
            (Mnemonic::Sub, None, Some(value)) => ebp_before.map(|ebp| ebp - value),
            _ => None,
        };
    } else if writes_ebp {
        state.ebp = None;
    }
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

/// Attribute the import slots of a PE i386 graph's calls and jumps, and
/// record what the code of each direct callee shows about its interface.
/// The warnings are evidence, not gaps: they mark nothing partial.
pub(crate) fn annotate(image: &Image, graph: &mut FunctionGraph, profile: AnalysisProfile) {
    if !matches!(graph.format.as_str(), "pe" | "macho") || graph.architecture != "i386" {
        return;
    }
    if image.info.format == "macho" && profile == AnalysisProfile::I386CallerCleanup {
        resolve_virtual_calls(image, graph);
        account_indirect_calls(graph);
    }
    if let Some(imports) = pe32_imports(image) {
        attribute_import_slots(graph, imports);
    }
    let guard = image.pe32_guard_check_slot();
    let mut targets = BTreeSet::new();
    // Where jumps leave the function for another one, whose result is this
    // one's too.
    let mut continued = BTreeSet::new();
    let outputs_025 = profile == AnalysisProfile::I386Outputs025;
    let mut guarded = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let Some(instruction) = decode(record) else {
            continue;
        };
        if record.flow == "call" && instruction.op0_kind() == OpKind::NearBranch32 {
            let target = instruction.near_branch_target();
            if target != instruction.next_ip() && image.is_executable_address(target) {
                targets.insert(target);
            }
        }
        if outputs_025 && record.flow == "branch" && instruction.op0_kind() == OpKind::NearBranch32
        {
            let target = instruction.near_branch_target();
            if !graph.blocks.iter().any(|block| block.start == target)
                && image.is_executable_address(target)
            {
                continued.insert(target);
            }
        }
        if record.flow == "indirect_call" && guard.is_some() && absolute_slot(&instruction) == guard
        {
            guarded = true;
        }
    }
    if targets.is_empty() && !guarded && continued.is_empty() {
        return;
    }
    let mut summaries: BTreeMap<u64, Vec<String>> = targets
        .into_iter()
        .take(MAX_SUMMARIZED_CALLEES)
        .map(|target| {
            (
                target,
                summarize(image, target, NESTED_DEPTH, profile).words(),
            )
        })
        .collect();
    for target in continued.into_iter().take(MAX_SUMMARIZED_CALLEES) {
        let summary = summarize(image, target, NESTED_DEPTH, profile);
        if summary.leaves.is_some() || summary.taken != 0 {
            summaries.entry(target).or_insert_with(|| summary.words());
        }
    }
    if let Some(slot) = guard.filter(|_| guarded) {
        summaries.insert(
            slot,
            CalleeStack {
                guard: true,
                ..CalleeStack::default()
            }
            .words(),
        );
    }
    for warning in crate::callee_effects::warnings(CALLEE_STACK_WARNING_PREFIX, &summaries) {
        if !graph.warnings.contains(&warning) {
            graph.warnings.push(warning);
        }
    }
}

/// The callee summaries a graph's warnings record.
pub(crate) fn callee_summaries(graph: &FunctionGraph) -> HashMap<u64, CalleeStack> {
    graph
        .warnings
        .iter()
        .flat_map(|warning| {
            crate::callee_effects::parse_warning(CALLEE_STACK_WARNING_PREFIX, warning)
        })
        .filter_map(|(target, words)| Some((target, CalleeStack::parse(&words)?)))
        .collect()
}

/// Attach the import a call or jump goes through: `call [slot]`, `jmp
/// [slot]`, or `call reg` / `jmp reg` where every path loads the register
/// from the slot (`mov reg, [slot]`) and nothing writes it since.
fn attribute_import_slots(graph: &mut FunctionGraph, imports: &crate::pe_metadata::PeImportIndex) {
    let is_slot = |address: u64| imports.contains_key(&address) || imports.unread(address);
    let mut unread = Vec::new();
    // The register facts at each instruction, from the stack walk.
    let mut loaded: HashMap<u64, (u64, u64)> = HashMap::new();
    let _ = walk(
        ReadRule::Before025,
        graph,
        &mut |_, _, _| CallStep::Unknown,
        &mut |record, instruction, state| {
            if !matches!(record.flow.as_str(), "indirect_call" | "indirect_branch")
                || instruction.op0_kind() != OpKind::Register
            {
                return;
            }
            if let Some(index) = index_of(instruction.op0_register())
                && let Some((slot, load)) = state.slots[index]
                && is_slot(slot)
            {
                loaded.insert(record.address, (slot, load));
            } else {
                loaded.remove(&record.address);
            }
        },
        &is_slot,
        None,
    );
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        if record.pe_import.is_some()
            || !matches!(record.flow.as_str(), "indirect_call" | "indirect_branch")
        {
            continue;
        }
        let Some(instruction) = decode(record) else {
            continue;
        };
        let use_site = match absolute_slot(&instruction) {
            Some(slot) => Some(PeImportUse {
                slot_address: slot,
                load_address: record.address,
                setup_address: None,
            }),
            None => loaded
                .get(&record.address)
                .map(|&(slot, load)| PeImportUse {
                    slot_address: slot,
                    load_address: load,
                    setup_address: None,
                }),
        };
        let Some(use_site) = use_site else {
            continue;
        };
        if let Some(target) = imports.get(&use_site.slot_address) {
            record.pe_import = Some(Box::new(PeImportTransfer { use_site, target }));
        } else if imports.unread(use_site.slot_address) {
            unread.push((record.address, use_site.slot_address));
        }
    }
    if let Some(warning) = imports.unread_warning(&unread) {
        graph.warnings.push(warning);
    }
}

/// The import slot a PE i386 transfer's annotation names, when the graph's
/// bytes show it as [`attribute_import_slots`] found it: `call` / `jmp
/// dword ptr [slot]` at the transfer itself, or `call reg` / `jmp reg`
/// with `mov reg, [slot]` at the annotation's load address. A stored
/// annotation that the bytes do not show gives `None`.
pub(crate) fn witnessed_import_slot(
    blocks: &[crate::analysis::Block],
    record: &InstructionRecord,
) -> Option<u64> {
    let annotation = record.pe_import.as_ref()?;
    let slot = annotation.use_site.slot_address;
    if annotation.target.slot_address != slot || annotation.use_site.setup_address.is_some() {
        return None;
    }
    let transfer = decode(record)?;
    if !matches!(transfer.code(), Code::Call_rm32 | Code::Jmp_rm32) {
        return None;
    }
    match transfer.op0_kind() {
        OpKind::Memory => (absolute_slot(&transfer) == Some(slot)
            && annotation.use_site.load_address == record.address)
            .then_some(slot),
        OpKind::Register => {
            let load = blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .find(|load| load.address == annotation.use_site.load_address)?;
            let mov = decode(load)?;
            (mov.mnemonic() == Mnemonic::Mov
                && mov.op0_kind() == OpKind::Register
                && mov.op0_register() == transfer.op0_register()
                && mov.op1_kind() == OpKind::Memory
                && absolute_operand(&mov) == Some(slot))
            .then_some(slot)
        }
        _ => None,
    }
}

/// The slot of `call dword ptr [slot]` / `jmp dword ptr [slot]` (an
/// absolute address with no segment override).
pub(crate) fn absolute_slot(instruction: &Instruction) -> Option<u64> {
    if !matches!(instruction.code(), Code::Call_rm32 | Code::Jmp_rm32)
        || instruction.op0_kind() != OpKind::Memory
    {
        return None;
    }
    absolute_operand(instruction)
}

pub(crate) fn absolute_operand(instruction: &Instruction) -> Option<u64> {
    (instruction.memory_base() == Register::None
        && instruction.memory_index() == Register::None
        && instruction.memory_size().size() == 4
        && matches!(instruction.segment_prefix(), Register::None | Register::DS)
        && instruction.memory_displ_size() == 4)
        .then(|| u64::from(instruction.memory_displacement32()))
}

pub(crate) fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let mut bytes = [0; 15];
    let length = crate::ir::decode_hex_into(&record.bytes, &mut bytes)?;
    if length == 0 || length != record.size as usize {
        return None;
    }
    let instruction =
        Decoder::with_ip(32, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    (!instruction.is_invalid() && instruction.len() == length).then_some(instruction)
}

/// The summary of the callee at `target`, `depth` levels into its own
/// direct callees.
fn summarize(image: &Image, target: u64, depth: u32, profile: AnalysisProfile) -> CalleeStack {
    summarize_levels(image, target, depth, profile).0
}

/// [`summarize`], with what the summary holds for.
fn summarize_levels(
    image: &Image,
    target: u64,
    depth: u32,
    profile: AnalysisProfile,
) -> (CalleeStack, Reach) {
    let key = image.pe32_evidence_id();
    // A thread can alternate between saved v128, v187 and v188 plans and a
    // new sweep, which alone follows the jump tables of a callee.
    let tables = i386_table_scope::active();
    let shared = image.pe32_summaries();
    if let Some((summary, levels)) = shared.get(target, depth, profile, tables) {
        return (summary, Reach::Whole(levels));
    }
    let cache_key = (target, depth, profile, tables);
    if let Some(summary) = shared.get_cut(&cache_key) {
        return (summary, Reach::Cut);
    }
    let cached = CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if cache.image != key {
            cache.image = key;
            cache.summaries.clear();
            cache.noreturn_slots.clear();
        }
        cache.summaries.get(&cache_key).cloned()
    });
    if let Some(summary) = cached {
        return (summary, Reach::Alone);
    }
    // A summary in progress answers as unknown to a recursive call.
    CACHE.with(|cache| {
        cache.borrow_mut().summaries.insert(
            cache_key,
            CalleeStack {
                pops: Err("recursive".to_owned()),
                ..CalleeStack::default()
            },
        );
    });
    let (summary, mut reach) = summarize_uncached(image, target, depth, profile);
    // What a failed read or a cancellation cut short is this thread's alone.
    if image.capture_failure().is_some() || crate::decompile::cancel::requested() {
        reach = Reach::Alone;
    }
    match reach {
        Reach::Whole(levels) => shared.keep((target, profile, tables), &summary, levels),
        Reach::Cut => shared.keep_cut(cache_key, &summary),
        Reach::Alone => {}
    }
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        if reach != Reach::Alone {
            cache.summaries.remove(&cache_key);
            return;
        }
        crate::decompile::id_hash::keep(
            &mut cache.summaries,
            MAX_CACHED,
            cache_key,
            summary.clone(),
        );
    });
    (summary, reach)
}

fn summarize_uncached(
    image: &Image,
    target: u64,
    depth: u32,
    profile: AnalysisProfile,
) -> (CalleeStack, Reach) {
    #[cfg(test)]
    SUMMARIZED.with(|count| count.set(count.get() + 1));
    let alone = |summary: CalleeStack| (summary, Reach::Whole(0));
    if image
        .read_code(target, PROBE.len())
        .is_ok_and(|bytes| is_stack_probe(&bytes))
    {
        return alone(CalleeStack {
            probe: true,
            pops: Ok(0),
            ..CalleeStack::default()
        });
    }
    // The outputs before 0.2.5 take any address for the cookie's.
    let outputs_025 = profile == AnalysisProfile::I386Outputs025;
    if image.read_code(target, 16).is_ok_and(|bytes| {
        match cookie_check(target, &bytes, outputs_025) {
            Some(compared) => {
                !outputs_025
                    || image
                        .pe32_security_cookie()
                        .is_none_or(|cookie| cookie == compared)
            }
            None => false,
        }
    }) {
        // `__security_check_cookie`: under the assumption that the cookie
        // is intact (as on x86-64), it returns at once with ECX read.
        return alone(CalleeStack {
            pops: Ok(0),
            ecx: true,
            leaves: outputs_025.then_some(Leaves::Kept),
            ..CalleeStack::default()
        });
    }
    let _ends = crate::pe_import_calls::pe32_ends::enter(outputs_025);
    let Ok(code) = crate::analysis::analyze_callee_code(
        image,
        target,
        SUMMARY_LIMITS,
        AnalysisProfile::PreXbeKernelImports,
    ) else {
        return alone(CalleeStack {
            pops: Err("unanalyzed".to_owned()),
            reads: ReadRule::for_graphs(profile).no_words_read(),
            ..CalleeStack::default()
        });
    };
    let graph = code.to_lift();
    let imports = pe32_imports(image);
    let is_slot = |address: u64| imports.is_some_and(|imports| imports.contains_key(&address));
    let guard = image.pe32_guard_check_slot();
    let import_of = |slot: u64| {
        if guard == Some(slot) {
            return Some(ImportEvidence::GUARD_CHECK);
        }
        import_evidence(&imports?.get(&slot)?).ok()
    };
    let mut nested: HashMap<u64, CalleeStack> = HashMap::new();
    let mut reach = Reach::Whole(0);
    let mut nested_of = |address: u64| -> CalleeStack {
        nested
            .entry(address)
            .or_insert_with(|| {
                if depth == 0 {
                    reach = reach.with_callee(Reach::Cut);
                    return CalleeStack {
                        pops: Err("depth".to_owned()),
                        ..CalleeStack::default()
                    };
                }
                let (summary, below) = summarize_levels(image, address, depth - 1, profile);
                reach = reach.with_callee(below);
                summary
            })
            .clone()
    };
    let platform_cdecl = image.info.format == "macho";
    let mut summary = if profile == AnalysisProfile::I386Abi {
        let rule = ReadRule::for_graphs(profile);
        summarize_graph_for(
            rule,
            graph,
            &is_slot,
            &import_of,
            &mut nested_of,
            platform_cdecl,
        )
    } else {
        summarize_with_returns_for(
            profile,
            graph,
            &is_slot,
            &import_of,
            &mut nested_of,
            &|slot| {
                let Some(imports) = imports.filter(|index| index.contains_key(&slot)) else {
                    return false;
                };
                // An import's no-return contract is shared by all callers and
                // profiles of this image. Avoid repeating prototype lookups.
                CACHE.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    if cache.noreturn_slots.len() >= MAX_CACHED {
                        cache.noreturn_slots.clear();
                    }
                    *cache.noreturn_slots.entry(slot).or_insert_with(|| {
                        imports
                            .get(&slot)
                            .is_some_and(|import| noreturn_import(&import))
                    })
                })
            },
            platform_cdecl,
        )
    };
    if summary.pops.is_err() || summary.other.is_some() {
        summary.straight = straight_code(graph);
    }
    if outputs_025 {
        let (results, taken) = Results::of_callee(graph, &mut |_, instruction| {
            if let Some(slot) = absolute_slot(instruction) {
                let import = imports?.get(&slot)?;
                return x86_32_results::left_by_import(&import);
            }
            let direct = instruction.op0_kind() == OpKind::NearBranch32
                && instruction.near_branch_target() != instruction.next_ip();
            direct
                .then(|| nested_of(instruction.near_branch_target()).leaves)
                .flatten()
        });
        summary.leaves = results.leaves;
        summary.taken = taken;
    }
    (summary, reach)
}

/// The bytes of a graph that is one block, entered at its start, with no
/// branch or call before the return that ends it.
fn straight_code(graph: &FunctionGraph) -> Option<Vec<u8>> {
    let [block] = graph.blocks.as_slice() else {
        return None;
    };
    if block.start != graph.entry
        || !block.successors.is_empty()
        || block.instructions.len() > inline::MAX_HELPER_INSTRUCTIONS
        || block.instructions.last()?.flow != "return"
    {
        return None;
    }
    let mut code = Vec::new();
    let mut next = graph.entry;
    for record in &block.instructions {
        if record.address != next || !matches!(record.flow.as_str(), "next" | "return") {
            return None;
        }
        code.extend(crate::ir::decode_hex(&record.bytes)?);
        next = record.address + u64::from(record.size);
    }
    (code.len() <= inline::MAX_HELPER_BYTES).then_some(code)
}

fn call_slot(instruction: &Instruction, state: &State) -> Option<u64> {
    if instruction.op0_kind() == OpKind::Register {
        let index = index_of(instruction.op0_register())?;
        return state.slots[index].map(|(slot, _)| slot);
    }
    absolute_slot(instruction)
}

/// Which reads of a register say nothing of its value ([`reads_not_counted`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadRule {
    /// The rule of the plans made before 0.2.5: `or ecx, -1` and
    /// `lea ecx, [ecx]` read ECX, and a pushed register is not followed.
    Before025,
    /// They do not: the first sets a constant, the second is a filler. What
    /// a push stores counts where the word is read or a call takes it
    /// ([`words`]).
    Outputs025,
}

impl ReadRule {
    /// The rule of a function's own text, by whether its profile has the
    /// output changes of 0.2.5.
    pub(crate) fn for_outputs_025(outputs_025: bool) -> Self {
        match outputs_025 {
            true => Self::Outputs025,
            false => Self::Before025,
        }
    }

    /// The rule of the callee summaries in a graph made under `profile`.
    fn for_graphs(profile: AnalysisProfile) -> Self {
        Self::for_outputs_025(profile == AnalysisProfile::I386Outputs025)
    }

    /// [`CalleeStack::reads`] of a callee whose code is not seen to read a
    /// stack argument.
    fn no_words_read(self) -> Option<u32> {
        (self == Self::Outputs025).then_some(0)
    }
}

/// The summary of one traversed callee. `import_of` gives what is known of
/// an import slot's callee, `nested_of` the summary of a direct callee.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn summarize_graph(
    rule: ReadRule,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> CalleeStack {
    summarize_graph_for(rule, graph, is_slot, import_of, nested_of, false)
}

/// [`summarize_graph`] for an image whose platform ABI fixes the stack
/// effect of every call: Darwin i386 calls are caller-clean, so an unknown
/// callee removes nothing.
fn summarize_graph_for(
    rule: ReadRule,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    platform_cdecl: bool,
) -> CalleeStack {
    let mut summarize = |restores: Option<&Restores>| {
        let modeled = HashMap::new();
        summarize_calls(
            rule,
            graph,
            is_slot,
            import_of,
            nested_of,
            &modeled,
            restores,
            platform_cdecl,
        )
    };
    let summary = summarize(None);
    if rule == ReadRule::Outputs025
        && matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
        && let Some(restores) = Restores::of(graph)
    {
        let restored = summarize(Some(&restores));
        if restored.pops.is_ok() {
            return CalleeStack {
                restored: true,
                ..restored
            };
        }
    }
    summary
}

/// [`summarize_graph`], with what the calls in `modeled` take, by address, and
/// the stack pointer at the pops of `restores`.
#[allow(clippy::too_many_arguments)]
fn summarize_calls(
    rule: ReadRule,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    modeled: &HashMap<u64, Takes>,
    restores: Option<&Restores>,
    platform_cdecl: bool,
) -> CalleeStack {
    let mut summary = CalleeStack {
        reads: rule.no_words_read(),
        ..CalleeStack::default()
    };
    // The entry values of ECX and EDX a body hands on to its callees.
    let mut handed_on = 0;
    let mut factory = InstructionInfoFactory::new();
    let report = walk(
        rule,
        graph,
        &mut |record, instruction, state| {
            let takes = if let Some(takes) = modeled.get(&record.address) {
                *takes
            } else if let Some(import) = call_slot(instruction, state).and_then(import_of) {
                Takes::import(rule, &import)
            } else if instruction.op0_kind() != OpKind::NearBranch32 {
                let mut takes = Takes::UNKNOWN;
                if platform_cdecl {
                    takes.step = CallStep::Pops(0);
                }
                takes
            } else if instruction.near_branch_target() == instruction.next_ip() {
                Takes::NEXT_ADDRESS
            } else {
                let callee = nested_of(instruction.near_branch_target());
                let mut takes = Takes::callee(rule, &callee);
                if platform_cdecl && !callee.probe && callee.pops.is_err() {
                    takes.step = CallStep::Pops(0);
                }
                takes
            };
            handed_on |= takes.entry_values(rule, state);
            takes.step
        },
        &mut |record, instruction, state| {
            // Every path counts, one that never returns too: what an abort
            // reads is an input of the call.
            observe_body(rule, &mut summary, &mut factory, record, instruction, state);
            summary.escapes |= restores.is_some()
                && state.esp.is_none()
                && restores::uses_stack_pointer(instruction);
        },
        is_slot,
        restores,
    );
    summary.ecx |= handed_on & (1 << ECX) != 0;
    summary.edx |= handed_on & (1 << EDX) != 0;
    let mut pops: Option<u16> = None;
    let mut problem: Option<&str> = None;
    if report.conflict {
        problem = Some("join");
    }
    for exit in &report.exits {
        let found = match exit.kind {
            ExitKind::Return(bytes) => Some(bytes),
            ExitKind::TailImport(slot) => {
                // The import reads arguments this body does not: how many
                // is not known here.
                summary.escapes = true;
                let import = import_of(slot);
                if let (Some(reads), Some(import)) = (&mut summary.reads, &import) {
                    *reads |= exit.arguments_left(import.reads);
                    let taken = exit.entry_values(import.registers);
                    summary.ecx |= taken & (1 << ECX) != 0;
                    summary.edx |= taken & (1 << EDX) != 0;
                }
                import.map(|import| import.pops)
            }
            ExitKind::TailDirect(address) => {
                // What the function jumped to reads is read by this one.
                let tail = nested_of(address);
                summary.stack_read = summary.stack_read.max(tail.stack_read);
                summary.escapes |= tail.escapes || tail.pops.is_err();
                if let Some(reads) = &mut summary.reads {
                    // What it reads and this function has set is no input.
                    *reads |= exit.arguments_left(tail.reads.unwrap_or(0));
                    let registers = u8::from(tail.ecx) << ECX | u8::from(tail.edx) << EDX;
                    let taken = exit.entry_values(registers | tail.others);
                    summary.ecx |= taken & (1 << ECX) != 0;
                    summary.edx |= taken & (1 << EDX) != 0;
                    let others = taken & !(1 << ECX | 1 << EDX);
                    summary.others |= others;
                    if summary.other.is_none() && others != 0 {
                        summary.other = Some(REGISTERS[others.trailing_zeros() as usize].1);
                    }
                } else {
                    summary.ecx |= tail.ecx;
                    summary.edx |= tail.edx;
                    if summary.other.is_none() {
                        summary.other = tail.other;
                    }
                    summary.others |= tail.others;
                }
                tail.pops.ok()
            }
            ExitKind::Unresolved => None,
        };
        let Some(found) = found else {
            problem.get_or_insert("tail");
            continue;
        };
        match exit.esp {
            Some(0) => {}
            Some(_) => {
                problem.get_or_insert("unbalanced");
            }
            None => {
                problem.get_or_insert("depth-unknown");
            }
        }
        match pops {
            Some(known) if known != found => {
                problem.get_or_insert("mixed-returns");
            }
            _ => pops = Some(found),
        }
    }
    summary.pops = match (problem, pops) {
        (Some(problem), _) => Err(problem.to_owned()),
        (None, Some(pops)) => Ok(pops),
        (None, None) => Err("no-return".to_owned()),
    };
    summary
}

/// Keep the first walk's evidence intact. In particular, replacing a
/// nonreturning import's conventional pop with an unknown value could
/// hide a conflicting join. Veto the retry instead, also through thunks.
#[cfg_attr(not(test), allow(dead_code))]
fn summarize_with_returns(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    noreturn_slot: &dyn Fn(u64) -> bool,
) -> CalleeStack {
    summarize_with_returns_for(
        profile,
        graph,
        is_slot,
        import_of,
        nested_of,
        noreturn_slot,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn summarize_with_returns_for(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
    noreturn_slot: &dyn Fn(u64) -> bool,
    platform_cdecl: bool,
) -> CalleeStack {
    let blocked = std::cell::Cell::new(false);
    let mut summary = summarize_graph_for(
        ReadRule::for_graphs(profile),
        graph,
        is_slot,
        &|slot| {
            if noreturn_slot(slot) {
                blocked.set(true);
            }
            import_of(slot)
        },
        &mut |target| {
            let nested = nested_of(target);
            if nested.noreturn_import {
                blocked.set(true);
            }
            nested
        },
        platform_cdecl,
    );
    summary.noreturn_import = blocked.get();
    if !summary.noreturn_import && matches!(&summary.pops, Err(reason) if reason == "depth-unknown")
    {
        summary.inferred_pops = infer_return_pops(profile, graph, is_slot, import_of, nested_of);
        summary.caller_cleanup_first = profile.tells_i386_caller_cleanup()
            && summary.inferred_pops == Some(0)
            && !summary.ecx
            && !summary.edx;
    }
    summary
}

/// Retry only a depth-unknown summary, without collecting argument reads
/// at guessed offsets. A normal near return from the original address slot
/// removes its immediate from the caller's arguments. Check that *one*
/// conventional interpretation balances every path: unresolved indirect
/// calls return with no cleanup, and nested conditional summaries remove their
/// stated bytes. Never invent a pop to rescue an unmatched push.
///
/// This is a consistency check. We cannot prove an indirect call returns,
/// preserves the return slot or even follows a standard convention.
fn infer_return_pops(
    profile: AnalysisProfile,
    graph: &FunctionGraph,
    is_slot: &dyn Fn(u64) -> bool,
    import_of: &dyn Fn(u64) -> Option<ImportEvidence>,
    nested_of: &mut dyn FnMut(u64) -> CalleeStack,
) -> Option<u16> {
    // The analyzer marks ordinary indirect calls partial. Any further
    // gap could hide a different exit or a nonreturning call.
    if (graph.status != crate::analysis::AnalysisStatus::Complete && graph.warnings.is_empty())
        || graph
            .warnings
            .iter()
            .any(|warning| !warning.starts_with("unresolved indirect call at "))
    {
        return None;
    }
    let mut valid = true;
    let mut factory = InstructionInfoFactory::new();
    let report = walk(
        ReadRule::for_graphs(profile),
        graph,
        &mut |_, instruction, state| {
            match instruction.code() {
                Code::Call_rm32 => {
                    if let Some(slot) = call_slot(instruction, state) {
                        if let Some(import) = import_of(slot) {
                            return CallStep::Pops(i64::from(import.pops));
                        }
                        if is_slot(slot) {
                            return CallStep::Unknown;
                        }
                    }
                    CallStep::Pops(0)
                }
                Code::Call_rel32_32 => {
                    let target = instruction.near_branch_target();
                    if target == instruction.next_ip() {
                        return CallStep::Pops(-4);
                    }
                    let nested = nested_of(target);
                    if nested.probe {
                        return CallStep::Unknown;
                    }
                    match (nested.pops, nested.inferred_pops) {
                        (Ok(bytes), _) | (_, Some(bytes)) => CallStep::Pops(i64::from(bytes)),
                        // Only v187 assumed a zero pop at the nesting
                        // limit. This direct target was never checked for
                        // probes or noreturn thunks. Enclosing retries
                        // must not inherit a result based on that guess.
                        (Err(reason), _)
                            if reason == "depth" && profile == AnalysisProfile::I386Returns =>
                        {
                            CallStep::Pops(0)
                        }
                        _ => CallStep::Unknown,
                    }
                }
                _ => CallStep::Unknown,
            }
        },
        &mut |_, instruction, state| {
            // Leaving the tracked frame, even transiently, can move the
            // return address. Reject visible writes overlapping its slot.
            // The ordinary frame transfer models only 32-bit ENTER/LEAVE.
            if state.esp.is_none_or(|esp| esp > 0 || esp % 4 != 0)
                || matches!(instruction.code(), Code::Enterw_imm16_imm8 | Code::Leavew)
                // POPAD restores registers from memory, including a
                // possible frame pointer whose value the walk has lost.
                || (profile.tells_i386_caller_cleanup()
                    && matches!(instruction.code(), Code::Pushad | Code::Popad))
            {
                valid = false;
            }
            for memory in factory.info(instruction).used_memory() {
                if matches!(
                    memory.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && let Some(offset) =
                    frame_offset(state, memory.base(), memory.index(), memory.displacement())
                    && offset < 4
                    && offset + memory.memory_size().size() as i64 > 0
                {
                    valid = false;
                }
            }
        },
        is_slot,
        None,
    );
    if !valid || report.conflict {
        return None;
    }
    let mut pops = None;
    for exit in report.exits {
        let (ExitKind::Return(bytes), Some(0)) = (exit.kind, exit.esp) else {
            return None;
        };
        if bytes % 4 != 0 || bytes > MAX_STACK_WORDS * 4 || pops.is_some_and(|n| n != bytes) {
            return None;
        }
        pops = Some(bytes);
    }
    pops
}

/// What one instruction of a summarized body reads.
fn observe_body(
    rule: ReadRule,
    summary: &mut CalleeStack,
    factory: &mut InstructionInfoFactory,
    _record: &InstructionRecord,
    instruction: &Instruction,
    state: &State,
) {
    let info = factory.info(instruction);
    // Registers read before any write on some path.
    let skipped = reads_not_counted(rule, instruction);
    for used in info.used_registers() {
        if !matches!(
            used.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        ) {
            continue;
        }
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        if index == ESP || skipped == Some(index) || state.holds[index] == 0 {
            continue;
        }
        // Bytes the body wrote itself on every path.
        let read = byte_mask(used.register());
        let counted = match rule {
            ReadRule::Before025 => read,
            // `mov cl, [eax]; lea edx, [ecx - 1]` computes with the byte that
            // the body wrote. That the rest is what the register had is how a
            // compiler works with bytes, not an argument.
            ReadRule::Outputs025 => read & read.wrapping_neg(),
        };
        if counted & !state.written_bytes[index] == 0 {
            continue;
        }
        // The register itself, or ECX or EDX behind a pop.
        let held = state.holds[index];
        summary.ecx |= held & (1 << ECX) != 0;
        summary.edx |= held & (1 << EDX) != 0;
        if held & !(1 << ECX | 1 << EDX) != 0 {
            summary.others |= 1 << index;
            summary.other.get_or_insert(REGISTERS[index].1);
        }
    }
    // Stack arguments read, and argument addresses used as values.
    for memory in info.used_memory() {
        let Some(offset) =
            frame_offset(state, memory.base(), memory.index(), memory.displacement())
        else {
            continue;
        };
        let read = matches!(
            memory.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
        );
        if let Some(reads) = &mut summary.reads
            && read
            && words::reads_memory(instruction)
        {
            let size = memory.memory_size().size() as i64;
            *reads |= state.frame.arguments_read(offset, size);
            let held = state.frame.held(offset, size);
            summary.ecx |= held & (1 << ECX) != 0;
            summary.edx |= held & (1 << EDX) != 0;
        }
        if offset < 4 {
            continue;
        }
        if read {
            let end = offset + memory.memory_size().size() as i64 - 4;
            let end = end.clamp(0, i64::from(MAX_STACK_WORDS) * 4) as u16;
            summary.stack_read = summary.stack_read.max(end);
        }
    }
    match instruction.mnemonic() {
        Mnemonic::Lea => {
            if let Some(offset) = frame_offset(
                state,
                instruction.memory_base(),
                instruction.memory_index(),
                u64::from(instruction.memory_displacement32()),
            ) && offset >= 4
            {
                summary.escapes = true;
            }
        }
        Mnemonic::Mov
            if instruction.op1_kind() == OpKind::Register
                && (instruction.op1_register() == Register::ESP
                    || instruction.op1_register() == Register::EBP && state.ebp.is_some())
                && !matches!(instruction.op0_register(), Register::ESP | Register::EBP) =>
        {
            summary.escapes = true;
        }
        Mnemonic::Push
            if instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == Register::ESP =>
        {
            summary.escapes = true;
        }
        _ => {}
    }
}

/// The register an instruction reads without depending on its value: a
/// push (a save, or `push ecx` to make room for a local), a zeroing idiom,
/// `mov edi, edi`, and under [`ReadRule::Outputs025`] also what
/// [`sets_constant`] and [`filler`] know.
fn reads_not_counted(rule: ReadRule, instruction: &Instruction) -> Option<usize> {
    let same = instruction.op_count() == 2
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == instruction.op1_register();
    match instruction.mnemonic() {
        Mnemonic::Push if instruction.op0_kind() == OpKind::Register => {
            index_of(instruction.op0_register())
        }
        Mnemonic::Xor | Mnemonic::Sub | Mnemonic::Sbb | Mnemonic::Mov if same => {
            index_of(instruction.op0_register())
        }
        Mnemonic::And | Mnemonic::Or | Mnemonic::Lea
            if rule == ReadRule::Outputs025
                && (sets_constant(instruction) || filler(instruction)) =>
        {
            index_of(instruction.op0_register())
        }
        _ => None,
    }
}

/// `or reg, -1`, `and reg, 0` and the same on a word of memory: shorter than
/// a `mov` of the constant, and the result is the constant whatever was there.
fn sets_constant(instruction: &Instruction) -> bool {
    let size = match instruction.op0_kind() {
        OpKind::Register => instruction.op0_register().size(),
        OpKind::Memory => instruction.memory_size().size(),
        _ => 0,
    };
    if !matches!(size, 1 | 2 | 4)
        || !matches!(
            instruction.op1_kind(),
            OpKind::Immediate8
                | OpKind::Immediate16
                | OpKind::Immediate32
                | OpKind::Immediate8to16
                | OpKind::Immediate8to32
        )
    {
        return false;
    }
    let ones = u64::MAX >> (64 - 8 * size);
    match instruction.mnemonic() {
        Mnemonic::Or => instruction.immediate(1) & ones == ones,
        Mnemonic::And => instruction.immediate(1) & ones == 0,
        _ => false,
    }
}

/// `lea ecx, [ecx]`, also with a displacement of zero written out: the bytes
/// a compiler puts in front of a loop to align it.
fn filler(instruction: &Instruction) -> bool {
    instruction.mnemonic() == Mnemonic::Lea
        && instruction.memory_index() == Register::None
        && instruction.memory_displacement32() == 0
        && instruction.memory_base() == instruction.op0_register()
}

/// The entry-relative offset of `[base + index + displacement]` when its
/// base is the stack pointer or the frame pointer at a known depth.
fn frame_offset(state: &State, base: Register, index: Register, displacement: u64) -> Option<i64> {
    offset_in_frame(state.esp, state.ebp, base, index, displacement)
}

/// [`frame_offset`] with the stack and the frame pointer at `esp` and `ebp`.
fn offset_in_frame(
    esp: Option<i64>,
    ebp: Option<i64>,
    base: Register,
    index: Register,
    displacement: u64,
) -> Option<i64> {
    if index != Register::None {
        return None;
    }
    let displacement = i64::from(displacement as u32 as i32);
    match base {
        Register::ESP => esp.map(|esp| esp + displacement),
        Register::EBP => ebp.map(|ebp| ebp + displacement),
        _ => None,
    }
}

/// The MSVC stack probe, `_alloca_probe` / `__chkstk` (chkstk.asm): it
/// moves the stack pointer down by EAX bytes, touching each page, and
/// returns. Compared byte for byte, with an optional `bnd` prefix on the
/// branch and the return.
const PROBE: [u8; 40] = [
    0x51, // push ecx
    0x8d, 0x4c, 0x24, 0x04, // lea ecx, [esp+4]
    0x2b, 0xc8, // sub ecx, eax
    0x1b, 0xc0, // sbb eax, eax
    0xf7, 0xd0, // not eax
    0x23, 0xc8, // and ecx, eax
    0x8b, 0xc4, // mov eax, esp
    0x25, 0x00, 0xf0, 0xff, 0xff, // and eax, 0FFFFF000h
    0x3b, 0xc8, // cmp ecx, eax
    0x72, 0x0a, // jb cs30
    0x8b, 0xc1, // mov eax, ecx
    0x59, // pop ecx
    0x94, // xchg eax, esp
    0x8b, 0x00, // mov eax, [eax]
    0x89, 0x04, 0x24, // mov [esp], eax
    0xc3, // ret
    0x2d, 0x00, 0x10, 0x00, 0x00, // sub eax, 1000h
    0x85, // test [eax], eax (first byte)
];

/// MSVC's `__security_check_cookie`: `cmp ecx, [__security_cookie]`, a
/// `jne` to the failure report, and `ret` (each branch and the return
/// optionally with a `bnd` prefix). Newer compilers write the return as
/// `ret 0`, which removes nothing from the stack either; it counts with
/// `zero_pop` (`AnalysisProfile::I386Outputs025`). Returns the address of the
/// word compared with: any function may compare ECX with one, so the caller
/// asks whether it is the cookie the load configuration names.
fn cookie_check(address: u64, bytes: &[u8], zero_pop: bool) -> Option<u64> {
    let mut decoder = Decoder::with_ip(32, bytes, address, DecoderOptions::NONE);
    let compare = decoder.decode();
    let branch = decoder.decode();
    let ret = decoder.decode();
    let known = compare.code() == Code::Cmp_r32_rm32
        && compare.op0_register() == Register::ECX
        && compare.op1_kind() == OpKind::Memory
        && matches!(branch.code(), Code::Jne_rel8_32 | Code::Jne_rel32_32)
        && (ret.code() == Code::Retnd
            || zero_pop && ret.code() == Code::Retnd_imm16 && ret.immediate16() == 0);
    known.then(|| absolute_operand(&compare)).flatten()
}

fn is_stack_probe(bytes: &[u8]) -> bool {
    // The `bnd` forms add one F2 byte before the branch and the return,
    // and the branch then skips one byte more.
    let mut bnd = Vec::with_capacity(PROBE.len() + 2);
    bnd.extend_from_slice(&PROBE[..22]);
    bnd.extend_from_slice(&[0xf2, 0x72, 0x0b]);
    bnd.extend_from_slice(&PROBE[24..33]);
    bnd.extend_from_slice(&[0xf2, 0xc3]);
    bnd.extend_from_slice(&PROBE[34..]);
    bytes.starts_with(&PROBE) || bytes.starts_with(&bnd[..PROBE.len()])
}

// ---------------------------------------------------------------------------
// The stack walk
// ---------------------------------------------------------------------------

/// The state the walk follows at one instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct State {
    /// The stack pointer, relative to its value at entry.
    esp: Option<i64>,
    /// The frame pointer, when it holds an entry-relative stack address.
    ebp: Option<i64>,
    /// Which registers' values from entry each register may hold (a bit per
    /// [`REGISTERS`] entry): its own until it is written, and what a pop
    /// loads ([`words::follow`]).
    holds: [u8; 8],
    /// Bytes of each register written on every path, by [`byte_mask`]: a
    /// read of only those bytes reads no entry value. `mov cl, ...` marks
    /// the low byte, `mov ch, ...` the high one, `mov cx, ...` both.
    written_bytes: [u8; 8],
    /// The import slot each register was loaded from on every path, and
    /// the address of the load.
    slots: [Option<(u64, u64)>; 8],
    /// The words of the frame ([`ReadRule::Outputs025`]).
    frame: FrameWords,
    /// Where the caller's registers are, in a walk with [`Restores`].
    saves: Option<Box<Saves>>,
}

impl State {
    fn entry() -> Self {
        Self {
            esp: Some(0),
            ebp: None,
            holds: std::array::from_fn(|index| 1 << index),
            written_bytes: [0; 8],
            slots: [None; 8],
            frame: FrameWords::default(),
            saves: None,
        }
    }

    /// The join of two states, and whether their stack pointers are both
    /// known and differ.
    fn join(&self, other: &Self) -> (Self, bool) {
        let conflict = matches!((self.esp, other.esp), (Some(a), Some(b)) if a != b);
        let same = |a: Option<i64>, b: Option<i64>| if a == b { a } else { None };
        let mut slots = [None; 8];
        let mut written_bytes = [0; 8];
        let mut holds = self.holds;
        for index in 0..8 {
            holds[index] |= other.holds[index];
            if self.slots[index] == other.slots[index] {
                slots[index] = self.slots[index];
            }
            written_bytes[index] = self.written_bytes[index] & other.written_bytes[index];
        }
        let mut joined = Self {
            esp: same(self.esp, other.esp),
            ebp: same(self.ebp, other.ebp),
            holds,
            written_bytes,
            slots,
            frame: self.frame.join(&other.frame),
            saves: (self.saves.as_ref().zip(other.saves.as_ref()))
                .map(|(saves, other)| Box::new(saves.join(other))),
        };
        if joined.esp.is_none() {
            joined.frame.forget();
        }
        (joined, conflict)
    }
}

/// How a call changes the stack pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CallStep {
    /// The stack pointer after the call is the one before it plus this
    /// (the bytes the callee pops; -4 for a call to the next instruction).
    Pops(i64),
    /// A frame helper: the stack pointer after the call is the one before
    /// it plus `esp`, the frame pointer that plus `ebp` (unknown for `None`).
    Frame { esp: i64, ebp: Option<i64> },
    /// The stack pointer after the call is not known to the walk.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExitKind {
    Return(u16),
    TailImport(u64),
    TailDirect(u64),
    Unresolved,
}

#[derive(Debug, Clone)]
struct Exit {
    kind: ExitKind,
    esp: Option<i64>,
    /// The state before the return or the jump.
    holds: [u8; 8],
    written_bytes: [u8; 8],
    frame: FrameWords,
}

impl Exit {
    fn new(kind: ExitKind, state: &State) -> Self {
        Self {
            kind,
            esp: state.esp,
            holds: state.holds,
            written_bytes: state.written_bytes,
            frame: state.frame.clone(),
        }
    }

    /// Of `reads`, stack arguments the function jumped to reads, the ones
    /// this function still has as its caller left them.
    fn arguments_left(&self, reads: u32) -> u32 {
        match self.esp {
            Some(0) => reads & self.frame.arguments_read(4, 32 * 4),
            _ => 0,
        }
    }

    /// The registers whose entry value the function jumped to takes, of the
    /// `registers` it reads.
    fn entry_values(&self, registers: u8) -> u8 {
        (0..8)
            .filter(|index| registers & (1 << index) != 0 && self.written_bytes[*index] == 0)
            .fold(0, |taken, index| taken | self.holds[index])
    }
}

#[derive(Debug, Default)]
struct Report {
    exits: Vec<Exit>,
    /// Paths that join disagree about a known stack pointer.
    conflict: bool,
    /// Returns found, by address, with the stack pointer there.
    returns: BTreeMap<u64, Option<i64>>,
}

/// Follow the stack pointer, the frame pointer, entry values and loaded
/// import slots over the graph from its entry. `call_step` says what each
/// call does to the stack pointer; `visit` sees every instruction with the
/// state before it, the last time with the final one. At the pops of `restores`
/// the stack pointer is at the word the register was saved in.
fn walk(
    rule: ReadRule,
    graph: &FunctionGraph,
    call_step: &mut dyn FnMut(&InstructionRecord, &Instruction, &State) -> CallStep,
    visit: &mut dyn FnMut(&InstructionRecord, &Instruction, &State),
    is_slot: &dyn Fn(u64) -> bool,
    restores: Option<&Restores>,
) -> Report {
    let mut report = Report::default();
    let starts: HashMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&entry) = starts.get(&graph.entry) else {
        report.conflict = true;
        return report;
    };
    let decoded: Vec<Vec<Option<Instruction>>> = graph
        .blocks
        .iter()
        .map(|block| block.instructions.iter().map(decode).collect())
        .collect();
    let mut factory = InstructionInfoFactory::new();
    let mut states: Vec<Option<State>> = vec![None; graph.blocks.len()];
    states[entry] = Some(State {
        saves: restores.map(|_| Box::new(Saves::entry())),
        ..State::entry()
    });
    let mut work = vec![entry];
    let mut exits: BTreeMap<u64, Exit> = BTreeMap::new();
    // Each block's state can only lose information, a bounded number of
    // times; the bound guards the loop all the same.
    let mut budget = graph.blocks.len().saturating_mul(64).max(1024);
    while let Some(block_index) = work.pop() {
        if budget == 0 {
            report.conflict = true;
            break;
        }
        budget -= 1;
        let block = &graph.blocks[block_index];
        let Some(mut state) = states[block_index].clone() else {
            continue;
        };
        let mut last: Option<(&InstructionRecord, Instruction)> = None;
        for (record, instruction) in block.instructions.iter().zip(&decoded[block_index]) {
            let Some(instruction) = instruction else {
                // An instruction that does not decode: nothing is known
                // after it.
                state.esp = None;
                state.ebp = None;
                state.slots = [None; 8];
                state.frame.forget();
                state.saves = None;
                last = None;
                continue;
            };
            if restores.is_some_and(|restores| restores.is_last(record.address))
                && let Some(word) = state
                    .saves
                    .as_ref()
                    .and_then(|saves| saves.word_of(instruction))
            {
                report.conflict |= state.esp.is_some_and(|esp| esp != word);
                state.esp = Some(word);
            }
            visit(record, instruction, &state);
            let step = if matches!(
                instruction.flow_control(),
                FlowControl::Call | FlowControl::IndirectCall
            ) {
                Some(call_step(record, instruction, &state))
            } else {
                None
            };
            if instruction.flow_control() == FlowControl::Return {
                let kind = match instruction.code() {
                    Code::Retnd => ExitKind::Return(0),
                    Code::Retnd_imm16 => ExitKind::Return(instruction.immediate16()),
                    _ => ExitKind::Unresolved,
                };
                exits.insert(record.address, Exit::new(kind, &state));
                report.returns.insert(record.address, state.esp);
            }
            transfer(
                rule,
                &mut factory,
                &mut state,
                instruction,
                step,
                is_slot,
                record.address,
            );
            last = Some((record, *instruction));
        }
        // A jump that leaves the graph: a tail call.
        if let Some((record, instruction)) = &last
            && matches!(
                instruction.flow_control(),
                FlowControl::UnconditionalBranch | FlowControl::IndirectBranch
            )
            && !block
                .successors
                .iter()
                .any(|successor| starts.contains_key(successor))
        {
            let kind = if let Some(slot) = absolute_slot(instruction) {
                ExitKind::TailImport(slot)
            } else if instruction.op0_kind() == OpKind::NearBranch32 {
                ExitKind::TailDirect(instruction.near_branch_target())
            } else if record.pe_import.is_some() {
                ExitKind::TailImport(
                    record
                        .pe_import
                        .as_ref()
                        .map_or(0, |import| import.use_site.slot_address),
                )
            } else {
                ExitKind::Unresolved
            };
            // The stack pointer before the jump: the jump does not move it.
            exits.insert(record.address, Exit::new(kind, &state));
        }
        for successor in &block.successors {
            let Some(&next) = starts.get(successor) else {
                continue;
            };
            let joined = match &states[next] {
                None => Some(state.clone()),
                Some(existing) => {
                    let (joined, conflict) = existing.join(&state);
                    report.conflict |= conflict;
                    (joined != *existing).then_some(joined)
                }
            };
            if let Some(joined) = joined {
                states[next] = Some(joined);
                work.push(next);
            }
        }
    }
    report.exits = exits.into_values().collect();
    report
}

/// The state after one instruction.
fn transfer(
    rule: ReadRule,
    factory: &mut InstructionInfoFactory,
    state: &mut State,
    instruction: &Instruction,
    step: Option<CallStep>,
    is_slot: &dyn Fn(u64) -> bool,
    address: u64,
) {
    let before = words::Before::from(&*state);
    let pointers = |state: &State| Pointers {
        esp: state.esp,
        ebp: state.ebp,
    };
    let pointers_before = pointers(state);
    transfer_registers(rule, factory, state, instruction, step, is_slot, address);
    if rule == ReadRule::Outputs025 {
        words::follow(state, before, factory, instruction, step);
    }
    let around = (pointers_before, pointers(state));
    if let Some(saves) = &mut state.saves {
        saves.follow(factory, around, instruction, step);
    }
}

/// What one instruction does to the registers.
fn transfer_registers(
    rule: ReadRule,
    factory: &mut InstructionInfoFactory,
    state: &mut State,
    instruction: &Instruction,
    step: Option<CallStep>,
    is_slot: &dyn Fn(u64) -> bool,
    address: u64,
) {
    let info = factory.info(instruction);
    // Entry values and loaded slots of the registers written.
    let mut written: u8 = 0;
    let mut partly: u8 = 0;
    for used in info.used_registers() {
        let Some(index) = index_of(used.register()) else {
            continue;
        };
        match used.access() {
            OpAccess::Write | OpAccess::ReadWrite => {
                if used.register().size() == 4 {
                    written |= 1 << index;
                } else {
                    partly |= 1 << index;
                    state.written_bytes[index] |= byte_mask(used.register());
                }
            }
            // `bsr eax, ecx` leaves EAX as it was only for a zero, which the
            // code around it has ruled out.
            OpAccess::CondWrite
                if rule == ReadRule::Outputs025
                    && matches!(instruction.mnemonic(), Mnemonic::Bsr | Mnemonic::Bsf) =>
            {
                written |= 1 << index;
            }
            OpAccess::CondWrite | OpAccess::ReadCondWrite => partly |= 1 << index,
            _ => {}
        }
    }
    if let Some(index) = reads_not_counted(rule, instruction)
        && matches!(instruction.mnemonic(), Mnemonic::Mov | Mnemonic::Lea)
    {
        // `mov edi, edi` and `lea ecx, [ecx]` change nothing.
        written &= !(1 << index);
    }
    if step.is_some() {
        written |= VOLATILE;
    }
    for index in 0..8 {
        if written & (1 << index) != 0 {
            state.holds[index] = 0;
            // No byte of the entry value is left on this path. The mask
            // must say so too: paths join it with AND, and a partly
            // written path on the other side would otherwise restore a
            // byte that this path overwrote whole.
            state.written_bytes[index] = 0b1111;
        }
        if (written | partly) & (1 << index) != 0 {
            state.slots[index] = None;
        }
    }
    if instruction.mnemonic() == Mnemonic::Mov
        && instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Memory
        && let Some(index) = index_of(instruction.op0_register())
        && instruction.op0_register().size() == 4
        && let Some(slot) = absolute_operand(instruction)
        && is_slot(slot)
    {
        state.slots[index] = Some((slot, address));
    }

    // The stack and frame pointers.
    let esp_before = state.esp;
    let ebp_before = state.ebp;
    if let Some(step) = step {
        state.esp = match step {
            CallStep::Pops(pops) => esp_before.map(|esp| esp + pops),
            CallStep::Frame { esp, ebp } => {
                state.ebp = ebp.and_then(|ebp| esp_before.map(|before| before + ebp));
                esp_before.map(|before| before + esp)
            }
            CallStep::Unknown => None,
        };
        return;
    }
    match instruction.mnemonic() {
        Mnemonic::Leave => {
            state.esp = ebp_before.map(|ebp| ebp + 4);
            state.ebp = None;
            return;
        }
        Mnemonic::Enter => {
            if instruction.immediate8_2nd() == 0 {
                let frame = esp_before.map(|esp| esp - 4);
                state.ebp = frame;
                state.esp = frame.map(|frame| frame - i64::from(instruction.immediate16()));
            } else {
                state.esp = None;
                state.ebp = None;
            }
            return;
        }
        _ => {}
    }
    let destination = (instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Register)
        .then(|| instruction.op0_register());
    let writes_esp = written & (1 << ESP) != 0 || partly & (1 << ESP) != 0;
    let writes_ebp = written & (1 << 5) != 0 || partly & (1 << 5) != 0;
    let explicit_esp = destination == Some(Register::ESP) && writes_esp;
    let explicit_ebp = destination == Some(Register::EBP) && writes_ebp;
    let source_register =
        (instruction.op1_kind() == OpKind::Register).then(|| instruction.op1_register());
    let immediate = match instruction.op1_kind() {
        OpKind::Immediate8to32 | OpKind::Immediate32 | OpKind::Immediate8 => {
            Some(i64::from(instruction.immediate(1) as i32))
        }
        _ => None,
    };
    let lea_base = |state_esp: Option<i64>, state_ebp: Option<i64>| {
        if instruction.mnemonic() != Mnemonic::Lea || instruction.memory_index() != Register::None {
            return None;
        }
        let displacement = i64::from(instruction.memory_displacement32() as i32);
        match instruction.memory_base() {
            Register::ESP => state_esp.map(|esp| esp + displacement),
            Register::EBP => state_ebp.map(|ebp| ebp + displacement),
            _ => None,
        }
    };
    if explicit_esp {
        state.esp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Add, None, Some(value)) => esp_before.map(|esp| esp + value),
            (Mnemonic::Sub, None, Some(value)) => esp_before.map(|esp| esp - value),
            (Mnemonic::Mov, Some(Register::EBP), _) => ebp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before),
            _ => None,
        };
    } else if writes_esp {
        // Pushes, pops and the other implicit stack operations. A pop of
        // ESP itself replaces it.
        let increment = i64::from(instruction.stack_pointer_increment());
        state.esp = if increment != 0 && destination != Some(Register::ESP) {
            esp_before.map(|esp| esp + increment)
        } else {
            None
        };
    }
    if explicit_ebp {
        state.ebp = match (instruction.mnemonic(), source_register, immediate) {
            (Mnemonic::Mov, Some(Register::ESP), _) => esp_before,
            (Mnemonic::Lea, _, _) => lea_base(esp_before, ebp_before),
            (Mnemonic::Add, None, Some(value)) => ebp_before.map(|ebp| ebp + value),
            (Mnemonic::Sub, None, Some(value)) => ebp_before.map(|ebp| ebp - value),
            _ => None,
        };
    } else if writes_ebp {
        state.ebp = None;
    }
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

fn noreturn_import(import: &PeImportTarget) -> bool {
    use crate::decompile::protos::{self, Family, NoReturn};

    import.name.as_ref().is_some_and(|name| {
        crate::analysis::is_noreturn_name(&name.text, false)
            || protos::lookup(Family::Windows, Some(&import.library.text), &name.text)
                .is_some_and(|found| found.prototype.noreturn() == NoReturn::Never)
    })
}

/// What an import's name or prototype says about calls to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ImportEvidence {
    pub kind: I386Kind,
    pub pops: u16,
    pub words: Option<u8>,
    pub basis: I386Basis,
    /// ECX and EDX, by their bits of [`REGISTERS`], where the name says that
    /// arguments come in them.
    pub registers: u8,
    /// The stack words its name or prototype counts, as a mask: of a
    /// variadic function the ones it declares.
    reads: u32,
}

impl ImportEvidence {
    /// The load configuration's guard check: the target in ECX, nothing on
    /// the stack.
    const GUARD_CHECK: Self = Self {
        kind: I386Kind::Thiscall,
        pops: 0,
        words: Some(0),
        basis: I386Basis::GuardCheck,
        registers: 1 << ECX,
        reads: 0,
    };
}

/// The convention of calls to an import, from an `@N` decoration of its
/// name or its declared prototype.
pub(crate) fn import_evidence(import: &PeImportTarget) -> Result<ImportEvidence, String> {
    let Some(name) = import.name.as_ref().map(|name| name.text.as_str()) else {
        return Err("an import by ordinal has no prototype".to_owned());
    };
    let name = name.strip_prefix("__imp_").unwrap_or(name);
    // `@name@N`: __fastcall, N bytes of arguments, the first two dwords
    // in ECX and EDX.
    if let Some(rest) = name.strip_prefix('@')
        && let Some((_, bytes)) = rest.rsplit_once('@')
        && let Ok(bytes) = bytes.parse::<u16>()
    {
        if bytes > 8 || bytes % 4 != 0 {
            return Err(format!(
                "fastcall import {name}: which of its {bytes} argument bytes are on the stack is not known"
            ));
        }
        return Ok(ImportEvidence {
            kind: I386Kind::Fastcall,
            pops: 0,
            words: Some(0),
            basis: I386Basis::Decoration,
            registers: match bytes {
                0 => 0,
                1..=4 => 1 << ECX,
                _ => 1 << ECX | 1 << EDX,
            },
            reads: 0,
        });
    }
    // `_name@N` / `name@N`: __stdcall.
    if let Some((_, bytes)) = name.rsplit_once('@')
        && !bytes.is_empty()
        && bytes.len() <= 5
        && bytes.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(bytes) = bytes.parse::<u16>()
        && bytes % 4 == 0
    {
        return Ok(ImportEvidence {
            kind: I386Kind::Stdcall,
            pops: bytes,
            words: u8::try_from(bytes / 4).ok(),
            basis: I386Basis::Decoration,
            registers: 0,
            reads: words::first_words(u32::from(bytes / 4)),
        });
    }
    use crate::decompile::abi::DeclaredConvention;
    let Some(lookup) = crate::decompile::protos::lookup(
        crate::decompile::protos::Family::Windows,
        Some(&import.library.text),
        name,
    ) else {
        return Err(format!("import {name} has no decoration or prototype"));
    };
    let prototype = lookup.prototype;
    if prototype.is_unprototyped() {
        return Err(format!("import {name} is declared without parameters"));
    }
    let bytes = prototype.stdcall_argument_bytes();
    let reads = words::first_words(prototype.declared_argument_bytes().unwrap_or(0) / 4);
    match (prototype.convention(), prototype.is_variadic()) {
        (DeclaredConvention::C, true) => Ok(ImportEvidence {
            kind: I386Kind::Cdecl,
            pops: 0,
            words: None,
            basis: I386Basis::ImportPrototype,
            registers: 0,
            reads,
        }),
        (DeclaredConvention::C, false) => Ok(ImportEvidence {
            kind: I386Kind::Cdecl,
            pops: 0,
            words: bytes.and_then(|bytes| u8::try_from(bytes / 4).ok()),
            basis: I386Basis::ImportPrototype,
            registers: 0,
            reads,
        }),
        (DeclaredConvention::Stdcall, false) => match bytes {
            Some(bytes) => Ok(ImportEvidence {
                kind: I386Kind::Stdcall,
                pops: u16::try_from(bytes).map_err(|_| "too many argument bytes".to_owned())?,
                words: u8::try_from(bytes / 4).ok(),
                basis: I386Basis::ImportPrototype,
                registers: 0,
                reads,
            }),
            None => Err(format!(
                "stdcall import {name}: a parameter's stack size is not known"
            )),
        },
        (convention, _) => Err(format!(
            "import {name} is declared {}, which is not modeled",
            convention.name()
        )),
    }
}

// ---------------------------------------------------------------------------
// Modeling calls (IR)
// ---------------------------------------------------------------------------

/// The opaque reason a call keeps when its convention is not fixed.
fn unmodeled(reason: impl Into<String>) -> Effect {
    Effect::Opaque {
        reason: format!("32-bit call stack effect is not known: {}", reason.into()),
    }
}

/// Model the calls of a lifted PE i386 function (see the module
/// documentation). `blocks` are the lifted blocks of `graph`, one
/// instruction per record.
pub(crate) fn model_calls(
    graph: &FunctionGraph,
    blocks: &mut [IrBlock],
    schema_version: u32,
) -> usize {
    if !matches!(graph.format.as_str(), "pe" | "macho") || graph.blocks.len() != blocks.len() {
        return 0;
    }
    let platform_cdecl = graph.format == "macho";
    let callees = callee_summaries(graph);
    let mut decisions: HashMap<u64, Result<Decision, String>> = HashMap::new();
    // The constants the pushes right before each call left at the call's
    // stack pointer, by offset.
    let mut pushed: HashMap<u64, Vec<(i64, u32)>> = HashMap::new();
    for (block, lifted) in graph.blocks.iter().zip(blocks.iter()) {
        if block.instructions.len() != lifted.instructions.len() {
            return 0;
        }
        for (index, (record, instruction)) in block
            .instructions
            .iter()
            .zip(&lifted.instructions)
            .enumerate()
        {
            let target = match instruction.effects.as_slice() {
                [Effect::Call { target }, Effect::Opaque { .. }]
                    if instruction.status == LiftStatus::Partial =>
                {
                    target
                }
                _ => continue,
            };
            let next = instruction
                .address
                .wrapping_add(u64::from(instruction.size));
            if matches!(target, ControlTarget::Direct { address } if *address == next) {
                // A call to the next instruction pushes its address: it is
                // no call, and stays as it is.
                continue;
            }
            let cleanup = caller_cleanup(graph, block, index);
            let returns = index + 1 < block.instructions.len() || !block.successors.is_empty();
            // A frame helper no convention describes: its effect is
            // composed from its code instead.
            let straight = match target {
                _ if platform_cdecl => None,
                ControlTarget::Direct { address } if record.pe_import.is_none() => callees
                    .get(address)
                    .filter(|callee| {
                        !callee.probe && (callee.pops.is_err() || callee.other.is_some())
                    })
                    .and_then(|callee| callee.straight.clone())
                    .map(|code| (*address, code)),
                _ => None,
            };
            let decision = match straight {
                Some((entry, code)) if returns => Ok(Decision::Inline(entry, code)),
                _ => decide(target, record, &callees, cleanup, returns, platform_cdecl)
                    .map(Decision::Call),
            };
            if matches!(decision, Ok(Decision::Inline(..))) {
                pushed.insert(record.address, pushes_before(block, index));
            }
            decisions.insert(record.address, decision);
        }
    }
    if decisions.is_empty() {
        return 0;
    }
    // Follow the stack with the modeled calls: every return must find the
    // stack pointer at the return address, and joins must agree. A frame
    // helper's call is composed with what the walk knows at it.
    let mut composed: HashMap<u64, Result<Vec<Effect>, String>> = HashMap::new();
    let report = fact_walk(
        graph,
        &mut |record, instruction, state| match decisions.get(&record.address) {
            Some(Ok(Decision::Call(call))) if call.kind == I386Kind::StackProbe => {
                CallStep::Unknown
            }
            Some(Ok(Decision::Call(call))) => CallStep::Pops(i64::from(call.callee_pops)),
            Some(Ok(Decision::Inline(entry, code))) => {
                let site = inline::CallSite {
                    ebp: state.esp.zip(state.ebp).map(|(esp, ebp)| ebp - esp),
                    pushed: pushed.get(&record.address).cloned().unwrap_or_default(),
                };
                match inline::compose(
                    *entry,
                    code,
                    record.address,
                    record.size,
                    &site,
                    schema_version,
                ) {
                    Ok((effects, esp, ebp)) => {
                        composed.insert(record.address, Ok(effects));
                        CallStep::Frame { esp, ebp }
                    }
                    Err(reason) => {
                        composed.insert(record.address, Err(reason));
                        CallStep::Unknown
                    }
                }
            }
            None if instruction.op0_kind() == OpKind::NearBranch32
                && instruction.near_branch_target() == instruction.next_ip() =>
            {
                CallStep::Pops(-4)
            }
            _ => CallStep::Unknown,
        },
        &mut |_, _, _| {},
        &|_| false,
    );
    let unbalanced = report
        .returns
        .values()
        .any(|esp| matches!(esp, Some(esp) if *esp != 0));
    let failure = if report.conflict {
        Some("the stack depth disagrees where paths join under the modeled calls")
    } else if unbalanced {
        Some(
            "a return does not find the stack pointer at the return address under the modeled calls",
        )
    } else {
        None
    };
    let mut exact = 0;
    for lifted in blocks.iter_mut() {
        for instruction in &mut lifted.instructions {
            let Some(decision) = decisions.get(&instruction.address) else {
                continue;
            };
            let [Effect::Call { target }, Effect::Opaque { .. }] = instruction.effects.as_slice()
            else {
                continue;
            };
            let target = target.clone();
            instruction.effects = match (decision, failure) {
                (Ok(_), Some(failure)) => vec![Effect::Call { target }, unmodeled(failure)],
                (Err(reason), _) => vec![Effect::Call { target }, unmodeled(reason.clone())],
                (Ok(Decision::Call(call)), None) => {
                    if platform_cdecl {
                        instruction.status = LiftStatus::Exact;
                        exact += 1;
                    }
                    modeled(target, *call)
                }
                (Ok(Decision::Inline(entry, _)), None) => {
                    match composed.get(&instruction.address) {
                        Some(Ok(effects)) => {
                            instruction.status = LiftStatus::Exact;
                            exact += 1;
                            effects.clone()
                        }
                        Some(Err(reason)) => vec![
                            Effect::Call { target },
                            unmodeled(format!(
                                "the frame helper 0x{entry:x} cannot be composed: {reason}"
                            )),
                        ],
                        None => vec![
                            Effect::Call { target },
                            unmodeled(format!("the frame helper 0x{entry:x} is not reached")),
                        ],
                    }
                }
            };
        }
    }
    exact
}

/// How one call is modeled.
#[derive(Debug, Clone)]
enum Decision {
    Call(I386Call),
    /// A frame helper at this entry, with its code, composed exactly.
    Inline(u64, Vec<u8>),
}

/// The constants the `push imm` instructions right before the call at
/// `index` leave at the call's stack pointer, by offset from it.
fn pushes_before(block: &crate::analysis::Block, index: usize) -> Vec<(i64, u32)> {
    let mut pushed = Vec::new();
    let mut offset = 0;
    for record in block.instructions[..index].iter().rev() {
        let Some(instruction) = decode(record) else {
            break;
        };
        if !matches!(instruction.code(), Code::Pushd_imm32 | Code::Pushd_imm8) {
            break;
        }
        pushed.push((offset, instruction.immediate(0) as u32));
        offset += 4;
    }
    pushed
}

/// The effects of a modeled call.
fn modeled(target: ControlTarget, call: I386Call) -> Vec<Effect> {
    let mut effects = vec![Effect::AbiCall {
        target,
        convention: CallConvention::I386(call),
        link_address: None,
        go_evidence: None,
    }];
    let esp = || Location::Register {
        slice: RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        },
    };
    let read = |location: Location| Value::Read {
        location: Box::new(location),
    };
    if call.kind == I386Kind::StackProbe {
        let eax = Location::Register {
            slice: RegisterSlice {
                root: "eax".into(),
                low_bit: 0,
                bits: 32,
            },
        };
        effects.push(Effect::Write {
            destination: esp(),
            value: Value::Binary {
                op: BinaryOp::Subtract,
                left: Box::new(read(esp())),
                right: Box::new(read(eax)),
                bits: 32,
            },
            zero_extend_upper: false,
        });
    } else if call.callee_pops > 0 {
        effects.push(stack_pop(call.callee_pops));
    }
    effects
}

/// `esp = esp + bytes`: the bytes a callee removes from the stack.
pub(crate) fn stack_pop(bytes: u16) -> Effect {
    let esp = Location::Register {
        slice: RegisterSlice {
            root: "esp".into(),
            low_bit: 0,
            bits: 32,
        },
    };
    Effect::Write {
        destination: esp.clone(),
        value: Value::Binary {
            op: BinaryOp::Add,
            left: Box::new(Value::Read {
                location: Box::new(esp),
            }),
            right: Box::new(Value::Constant {
                value: u64::from(bytes),
                bits: 32,
            }),
            bits: 32,
        },
        zero_extend_upper: false,
    }
}

/// Whether an effect is one [`modeled`] adds after a call: the stack
/// pointer moved by a constant or, after a stack probe, down by EAX.
pub(crate) fn is_stack_adjustment(effect: &Effect) -> bool {
    let Effect::Write {
        destination: Location::Register { slice },
        value:
            Value::Binary {
                op,
                left,
                right,
                bits: 32,
            },
        zero_extend_upper: false,
    } = effect
    else {
        return false;
    };
    let is = |value: &Value, root: &str| {
        matches!(value, Value::Read { location } if matches!(location.as_ref(),
            Location::Register { slice } if slice.root == root && slice.low_bit == 0 && slice.bits == 32))
    };
    slice.root == "esp"
        && slice.low_bit == 0
        && slice.bits == 32
        && is(left, "esp")
        && match op {
            BinaryOp::Add => matches!(right.as_ref(), Value::Constant { bits: 32, .. }),
            BinaryOp::Subtract => is(right, "eax"),
            _ => false,
        }
}

/// The bytes the caller removes from the stack right after the call:
/// `add esp, N`, `lea esp, [esp+N]`, or one or two `pop` of a volatile
/// register. The next instruction is the one after the call in its block,
/// or the first of its only successor.
fn caller_cleanup(
    graph: &FunctionGraph,
    block: &crate::analysis::Block,
    index: usize,
) -> Option<u16> {
    let following: Vec<&InstructionRecord> = if index + 1 < block.instructions.len() {
        block.instructions[index + 1..].iter().take(2).collect()
    } else {
        match block.successors.as_slice() {
            [next] => graph
                .blocks
                .iter()
                .find(|other| other.start == *next)
                .map(|other| other.instructions.iter().take(2).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    };
    let first = decode(following.first()?)?;
    let is_pop_volatile = |instruction: &Instruction| {
        instruction.code() == Code::Pop_r32
            && matches!(
                instruction.op0_register(),
                Register::ECX | Register::EDX | Register::EAX
            )
    };
    match (first.mnemonic(), first.op0_kind(), first.op0_register()) {
        (Mnemonic::Add, OpKind::Register, Register::ESP)
            if matches!(
                first.op1_kind(),
                OpKind::Immediate8to32 | OpKind::Immediate32
            ) =>
        {
            let bytes = first.immediate(1) as i32;
            (bytes > 0 && bytes % 4 == 0).then(|| bytes as u16)
        }
        (Mnemonic::Lea, OpKind::Register, Register::ESP)
            if first.memory_base() == Register::ESP && first.memory_index() == Register::None =>
        {
            let bytes = first.memory_displacement32() as i32;
            (bytes > 0 && bytes % 4 == 0).then(|| bytes as u16)
        }
        _ if is_pop_volatile(&first) => {
            // `pop ecx` removes one argument; a second pop right after a
            // second.
            let second = following.get(1).and_then(|record| decode(record));
            Some(if second.as_ref().is_some_and(is_pop_volatile) {
                8
            } else {
                4
            })
        }
        _ => None,
    }
}

/// The convention of one call, or why it is not fixed.
fn decide(
    target: &ControlTarget,
    record: &InstructionRecord,
    callees: &HashMap<u64, CalleeStack>,
    cleanup: Option<u16>,
    returns: bool,
    platform_cdecl: bool,
) -> Result<I386Call, String> {
    let words = |bytes: u16| u8::try_from(bytes / 4).ok();
    if platform_cdecl {
        let callee = match target {
            ControlTarget::Direct { address } => callees.get(address),
            _ => None,
        };
        let (pops, stack_words, basis) = match callee {
            Some(callee) if !callee.probe => {
                let pops = callee.pops.as_ref().copied().unwrap_or(0);
                let words_from_callee = if pops > 0 {
                    words(pops)
                } else if !callee.escapes {
                    words(callee.stack_read.div_ceil(4) * 4)
                } else {
                    None
                };
                (
                    pops,
                    words_from_callee,
                    if matches!(callee.pops, Ok(_)) {
                        I386Basis::CalleeCode
                    } else {
                        I386Basis::PlatformAbi
                    },
                )
            }
            _ => (0, None, I386Basis::PlatformAbi),
        };
        return Ok(I386Call {
            kind: if pops > 0 {
                I386Kind::Stdcall
            } else {
                I386Kind::Cdecl
            },
            callee_pops: pops,
            stack_words,
            basis,
            reads: callee.and_then(|callee| callee.reads),
            edx_alone: false,
        });
    }
    // An import, from its name or prototype.
    if let Some(import) = &record.pe_import {
        let evidence = import_evidence(&import.target)?;
        if evidence.pops > 0 && cleanup.is_some_and(|bytes| bytes == evidence.pops) {
            return Err(format!(
                "the {} says the callee removes {} bytes, and the caller removes them too",
                evidence.basis.name(),
                evidence.pops
            ));
        }
        return Ok(I386Call {
            kind: evidence.kind,
            callee_pops: evidence.pops,
            stack_words: evidence.words,
            basis: evidence.basis,
            reads: None,
            edx_alone: false,
        });
    }
    if let ControlTarget::Direct { address } = target {
        let Some(callee) = callees.get(address) else {
            return Err(format!("no evidence about the callee 0x{address:x}"));
        };
        if callee.probe {
            return Ok(I386Call {
                kind: I386Kind::StackProbe,
                callee_pops: 0,
                stack_words: Some(0),
                basis: I386Basis::CalleeCode,
                reads: None,
                edx_alone: false,
            });
        }
        if let Some(other) = callee.other {
            return Err(format!(
                "the callee 0x{address:x} reads {other} at entry, outside the 32-bit conventions"
            ));
        }
        // A graph made before 0.2.5 has no word on what is read.
        let edx_alone = callee.reads.is_some() && callee.edx && !callee.ecx;
        let kind_for = |pops: u16| match (callee.ecx, callee.edx) {
            (true, true) => I386Kind::Fastcall,
            (true, false) => I386Kind::Thiscall,
            (false, true) => I386Kind::Fastcall,
            (false, false) if pops > 0 => I386Kind::Stdcall,
            (false, false) => I386Kind::Cdecl,
        };
        match &callee.pops {
            Ok(pops) => {
                let kind = kind_for(*pops);
                // Stack words: what the callee pops, or for a caller-clean
                // callee what it reads.
                let read = (!callee.escapes)
                    .then(|| words(callee.stack_read.div_ceil(4) * 4))
                    .flatten();
                let stack_words = if *pops > 0 {
                    words(*pops)
                } else if callee.restored {
                    // The caller's own cleanup says how many there are.
                    cleanup.and_then(words).or(read)
                } else {
                    read
                };
                return Ok(I386Call {
                    kind,
                    callee_pops: *pops,
                    stack_words,
                    basis: I386Basis::CalleeCode,
                    reads: callee.reads,
                    edx_alone,
                });
            }
            Err(reason) if reason == "no-return" || !returns => {
                // A callee that never returns: what it pops is never seen.
                return Ok(I386Call {
                    kind: kind_for(0),
                    callee_pops: 0,
                    stack_words: (!callee.escapes)
                        .then(|| words(callee.stack_read.div_ceil(4) * 4))
                        .flatten(),
                    basis: I386Basis::CalleeCode,
                    reads: callee.reads,
                    edx_alone,
                });
            }
            Err(reason) => {
                // A plain return and independently observed caller cleanup
                // describe the same stack effect. The caller's evidence
                // suffices unless the convention needs register arguments.
                let caller_cleanup = cleanup.filter(|_| !callee.ecx && !callee.edx);
                let use_cleanup = callee.caller_cleanup_first && caller_cleanup.is_some();
                if let Some(bytes) = callee.inferred_pops
                    && !use_cleanup
                {
                    // As for a decorated import, do not count the same
                    // cleanup twice, even if a frame reset would hide it.
                    if bytes > 0 && cleanup == Some(bytes) {
                        return Err(format!(
                            "the callee 0x{address:x}'s ret {bytes} (depth unproven) conflicts with caller cleanup"
                        ));
                    }
                    // Reads after an unknown call can be missing. For
                    // caller-clean returns only use the caller's evidence.
                    return Ok(I386Call {
                        kind: kind_for(bytes),
                        callee_pops: bytes,
                        stack_words: if bytes == 0 {
                            cleanup.and_then(words)
                        } else {
                            words(bytes)
                        },
                        basis: I386Basis::CalleeReturns,
                        reads: callee.reads,
                        edx_alone,
                    });
                }
                if let Some(bytes) = caller_cleanup {
                    return Ok(I386Call {
                        kind: I386Kind::Cdecl,
                        callee_pops: 0,
                        stack_words: words(bytes),
                        basis: I386Basis::CallerCleanup,
                        reads: callee.reads,
                        edx_alone,
                    });
                }
                return Err(format!(
                    "the callee 0x{address:x}'s returns are not understood ({reason})"
                ));
            }
        }
    }
    // The load configuration's guard check: the target in ECX, nothing on
    // the stack.
    if let Some(slot) = decode(record).as_ref().and_then(absolute_slot)
        && callees.get(&slot).is_some_and(|callee| callee.guard)
    {
        return Ok(I386Call {
            kind: I386Kind::Thiscall,
            callee_pops: 0,
            stack_words: Some(0),
            basis: I386Basis::GuardCheck,
            reads: None,
            edx_alone: false,
        });
    }
    if !returns {
        return Ok(I386Call {
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: None,
            basis: I386Basis::CallerCleanup,
            reads: None,
            edx_alone: false,
        });
    }
    match cleanup {
        Some(bytes) => Ok(I386Call {
            kind: I386Kind::Cdecl,
            callee_pops: 0,
            stack_words: words(bytes),
            basis: I386Basis::CallerCleanup,
            reads: None,
            edx_alone: false,
        }),
        None => Err("an indirect call with no evidence of who removes its arguments".to_owned()),
    }
}

/// The `// assumes:` text for the conventions of a function's calls when
/// the first is a 32-bit x86 one: each convention with its number of calls
/// and what fixed it, `i386_stdcall 3 (callee ret 2, import prototype 1),
/// i386_cdecl 1 (caller cleanup 1)`. `None` for any other first call, whose
/// line stays as it was.
pub(crate) fn platform_convention() -> CallConvention {
    CallConvention::I386(I386Call {
        kind: I386Kind::Cdecl,
        callee_pops: 0,
        stack_words: None,
        basis: I386Basis::PlatformAbi,
        reads: None,
        edx_alone: false,
    })
}

pub(crate) fn header_conventions(
    conventions: impl Iterator<Item = Option<CallConvention>>,
) -> Option<String> {
    let mut first = true;
    // Kind, then basis, in order of first appearance, with counts.
    let mut kinds: Vec<(I386Kind, usize, Vec<(I386Basis, usize)>)> = Vec::new();
    for convention in conventions {
        let call = match convention {
            Some(CallConvention::I386(call)) => call,
            _ if first => return None,
            _ => continue,
        };
        first = false;
        // The name `@Foo@4` is a `__fastcall`'s, also where the call has the
        // kind that passes ECX alone, or no register (see `tail_convention`).
        let shown = match (call.kind, call.basis) {
            (I386Kind::Stdcall, _) => I386Kind::Stdcall,
            (_, I386Basis::Decoration) => I386Kind::Fastcall,
            (kind, _) => kind,
        };
        let position = match kinds.iter().position(|(kind, ..)| *kind == shown) {
            Some(position) => position,
            None => {
                kinds.push((shown, 0, Vec::new()));
                kinds.len() - 1
            }
        };
        let (_, count, bases) = &mut kinds[position];
        *count += 1;
        match bases.iter_mut().find(|(basis, _)| *basis == call.basis) {
            Some((_, count)) => *count += 1,
            None => bases.push((call.basis, 1)),
        }
    }
    if first {
        return None;
    }
    Some(
        kinds
            .iter()
            .map(|(kind, count, bases)| {
                let bases: Vec<String> = bases
                    .iter()
                    .map(|(basis, count)| format!("{} {count}", basis.name()))
                    .collect();
                format!("{} {count} ({})", kind.name(), bases.join(", "))
            })
            .collect::<Vec<_>>()
            .join(", "),
    )
}

/// The convention a PE i386 function's own interface is summarised under:
/// `__fastcall` or `__thiscall` when its entry reads ECX or EDX before
/// writing them, otherwise `__cdecl` or `__stdcall` after its own returns.
///
/// A function that reads ECX at entry takes it as `this` (`__thiscall`) or
/// as its first argument (`__fastcall`); one that reads EDX too takes both
/// as arguments. A body whose entry reads another register, which no 32-bit
/// convention passes, keeps the convention its returns show: the register
/// evidence is not enough to pick one, and guessing would put an argument
/// list on a function that does not have it. The frame pointer EBP is
/// excepted: a prologue helper may set it without this walk modelling the
/// helper's write.
///
/// Several layers ask for the convention of the function at hand; `known` keeps
/// the answer of the last one.
pub(crate) fn own_convention(
    rule: ReadRule,
    ir: &crate::ir::FunctionIr,
    known: &KnownConvention,
) -> CallConvention {
    let mut pops: Option<u16> = None;
    let mut mixed = false;
    for effect in ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .flat_map(|instruction| &instruction.effects)
    {
        if let Effect::Return { stack_pop_bytes } = effect {
            match pops {
                Some(known) if known != *stack_pop_bytes => mixed = true,
                _ => pops = Some(*stack_pop_bytes),
            }
        }
    }
    let pops = if mixed { 0 } else { pops.unwrap_or(0) };
    let by_returns = if pops > 0 {
        I386Kind::Stdcall
    } else {
        I386Kind::Cdecl
    };
    let modeled = match rule {
        ReadRule::Before025 => Vec::new(),
        ReadRule::Outputs025 => modeled_calls(ir),
    };
    let from = AskedOf {
        rule,
        code: code_of(ir),
        pops,
        modeled,
    };
    if let Some(found) = known.of(&from) {
        return found;
    }
    let modeled = from.modeled.iter().copied().collect();
    let (kind, basis) = match entry_registers(rule, ir, &modeled) {
        Some((true, true)) => (I386Kind::Fastcall, I386Basis::OwnEntry),
        Some((true, false)) => (I386Kind::Thiscall, I386Basis::OwnEntry),
        // EDX without ECX: the second register argument is read, as a
        // callee's summary reads it (see `decide`'s `kind_for`).
        Some((false, true)) => (I386Kind::Fastcall, I386Basis::OwnEntry),
        Some((false, false)) | None => (by_returns, I386Basis::OwnReturns),
    };
    let found = CallConvention::I386(I386Call {
        kind,
        callee_pops: pops,
        stack_words: None,
        basis,
        reads: None,
        edx_alone: false,
    });
    known.keep(from, found);
    found
}

/// The last answer of [`own_convention`] about one graph, for the next layer
/// that asks.
#[derive(Debug, Default)]
pub(crate) struct KnownConvention(std::sync::Mutex<Option<(AskedOf, CallConvention)>>);

/// All that [`own_convention`] reads of a lift.
#[derive(Debug, Clone, PartialEq, Eq)]
struct AskedOf {
    rule: ReadRule,
    code: u64,
    pops: u16,
    modeled: Vec<(u64, Takes)>,
}

impl KnownConvention {
    fn held(&self) -> std::sync::MutexGuard<'_, Option<(AskedOf, CallConvention)>> {
        self.0.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn of(&self, from: &AskedOf) -> Option<CallConvention> {
        let held = self.held();
        held.as_ref()
            .filter(|(known, _)| known == from)
            .map(|(_, found)| *found)
    }

    fn keep(&self, from: AskedOf, found: CallConvention) {
        *self.held() = Some((from, found));
    }
}

impl Clone for KnownConvention {
    fn clone(&self) -> Self {
        Self(std::sync::Mutex::new(self.held().clone()))
    }
}

/// A number for the instructions of `ir` and the ways between them. It tells
/// lifts of one graph apart, whose bytes are the same at the same address, so
/// where the blocks begin and end and a plain mix of the words do: it is asked
/// for more often than the answer it stands for is worked out.
fn code_of(ir: &crate::ir::FunctionIr) -> u64 {
    let mut code = 0_u64;
    let mut add = |word: u64| {
        code = (code.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    };
    add(ir.entry);
    for block in &ir.blocks {
        add(block.start);
        add(block.successors.len() as u64);
        block.successors.iter().copied().for_each(&mut add);
        add(block.instructions.len() as u64);
        add(block.instructions.last().map_or(0, |last| last.address));
    }
    code
}

/// The entry values of ECX and EDX that the function's own body reads,
/// followed exactly as a callee's interface is (see [`summarize_graph`]): a
/// push or zeroing idiom only saves a register, a write of some of the
/// register's bytes leaves the others an entry value, and a call clobbers
/// the volatile registers. Under [`ReadRule::Outputs025`] a call also reads
/// what it takes of the entry values, in a register or in a pushed word, by
/// the convention the lifter gave it ([`Takes::modeled`]). `None` when the
/// body reads another register at entry, or an instruction does not decode:
/// its interface is then not one the model understands. EBP alone is no such
/// register (see below).
fn entry_registers(
    rule: ReadRule,
    ir: &crate::ir::FunctionIr,
    modeled: &HashMap<u64, Takes>,
) -> Option<(bool, bool)> {
    let graph = own_graph(ir)?;
    let mut unknown = |_| CalleeStack {
        pops: Err("depth".to_owned()),
        ..CalleeStack::default()
    };
    let summary = summarize_calls(
        rule,
        &graph,
        &|_| false,
        &|_| None,
        &mut unknown,
        modeled,
        None,
        false,
    );
    // EBP is the frame pointer. A prologue helper (MSVC's __SEH_prolog4,
    // __EH_prolog3) sets it with a call the walk does not model, so a read
    // of EBP is no evidence against the register arguments. Any other
    // register read at entry is outside every 32-bit convention here.
    if (summary.others & !(1 << EBP)) != 0 {
        return None;
    }
    Some((summary.ecx, summary.edx))
}

/// What each modeled call of a lifted function takes, with its address.
fn modeled_calls(ir: &crate::ir::FunctionIr) -> Vec<(u64, Takes)> {
    ir.blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|instruction| {
            let call = instruction.effects.iter().find_map(|effect| match effect {
                Effect::AbiCall {
                    convention: CallConvention::I386(call),
                    ..
                } => Some(call),
                _ => None,
            })?;
            let import = instruction
                .pe_import
                .as_ref()
                .and_then(|import| import_evidence(&import.target).ok());
            Some((instruction.address, Takes::modeled(call, import.as_ref())))
        })
        .collect()
}

/// The instructions of a lifted function as the graph the summary walk
/// reads: the same blocks, successors and bytes, with no imports (a call to
/// an import is opaque to the walk, as it is to an unknown callee).
pub(crate) fn own_graph(ir: &crate::ir::FunctionIr) -> Option<FunctionGraph> {
    let mut blocks = Vec::with_capacity(ir.blocks.len());
    for block in &ir.blocks {
        let mut instructions = Vec::with_capacity(block.instructions.len());
        for instruction in &block.instructions {
            let record = InstructionRecord {
                address: instruction.address,
                size: instruction.size,
                bytes: crate::analysis::RecordBytes::from_hex(instruction.bytes.as_str())?,
                text: String::new(),
                flow: crate::analysis::Flow::default(),
                successors: crate::analysis::Successors::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: instruction.pe_import.clone(),
                xbe_kernel_import: None,
            };
            // An instruction whose bytes do not decode may read any
            // register, so the walks cannot claim the body ignores one.
            decode(&record)?;
            instructions.push(record);
        }
        blocks.push(crate::analysis::Block {
            start: block.start,
            instructions,
            successors: block.successors.as_slice().into(),
        });
    }
    Some(FunctionGraph {
        schema_version: ir.source_schema_version,
        stage: "lifted".to_owned(),
        format: "pe".to_owned(),
        architecture: "i386".to_owned(),
        arm_mode: None,
        entry: ir.entry,
        limits: SUMMARY_LIMITS,
        status: ir.status,
        boundary_confidence: ir.boundary_confidence,
        instruction_count: blocks.iter().map(|block| block.instructions.len()).sum(),
        blocks,
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    })
}

#[cfg(test)]
#[path = "x86_32_abi_tests.rs"]
pub(crate) mod tests;

#[cfg(test)]
#[path = "x86_32_abi_cache_tests.rs"]
mod cache_tests;
