//! Arguments of a 32-bit x86 Windows call (`CallConvention::I386`, IR
//! schema 49; see `crate::x86_32_abi`).
//!
//! The register arguments are the convention's (ECX for `__thiscall`, ECX
//! and EDX for `__fastcall`). The stack arguments are the words at the
//! stack pointer of the call: the values the last stores to those slots
//! before the call wrote (the pushes that set the call up). When the call's
//! evidence fixes how many words it passes, exactly those are shown, and a
//! word whose store is not found makes the argument list incomplete;
//! without it, the stored words from the stack pointer up are shown as a
//! guess.
//!
//! A function that ends in `jmp [slot]` through an import's slot, with the
//! stack pointer where it was at entry, hands its caller's frame to the
//! import: [`import_tail_calls`]. The import reads its arguments where the
//! function has its own, and returns to the function's caller.
//!
//! A word can also be what an earlier call left there, or four bytes the
//! function pushed to get stack ([`mark_leftovers`]).

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BinaryOp, CallConvention, I386Basis, I386Call};

use super::super::hir::{ArgLoc, CallSite, Class, Function, Op, Value, ValueId};
use super::super::origin::{Basis, EMPTY_ORIGIN, InsnIx};
use super::{
    ArgPlace, CallTable, Confidence, Frame, MAX_STACK_ARGUMENTS, MAX_STORE_WALK, RecoveredArg,
    RecoveredCall, Source, entry_stack_offset, entry_value, narrow_argument, register,
    unnamed_may_change,
};

/// Most stack words one call with a fixed count shows.
const MAX_STACK_WORDS: usize = 64;

/// Split `value` into a base value and a constant byte offset through
/// additions and subtractions of constants. Two expressions with the same
/// base differ by the difference of their offsets, even when the base is a
/// stack pointer whose entry offset is not constant (a variable-length
/// frame).
fn peeled_constant_offset(function: &Function, value: ValueId) -> (ValueId, i64) {
    let mut base = value;
    let mut offset = 0_i64;
    for _ in 0..64 {
        let Some(item) = function.values.get(base as usize) else {
            break;
        };
        let constant = |id: ValueId| -> Option<i64> {
            let value = function.values.get(id as usize)?;
            let Op::Const(constant) = &value.op else {
                return None;
            };
            match value.bits {
                32 => Some(i64::from(constant.get() as u32 as i32)),
                64 => Some(constant.get() as u64 as i64),
                _ => None,
            }
        };
        match &item.op {
            Op::Bin(BinaryOp::Add, a, b) => {
                if let Some(c) = constant(*b) {
                    offset = offset.wrapping_add(c);
                    base = *a;
                } else if let Some(c) = constant(*a) {
                    offset = offset.wrapping_add(c);
                    base = *b;
                } else {
                    break;
                }
            }
            Op::Bin(BinaryOp::Subtract, a, b) => {
                if let Some(c) = constant(*b) {
                    offset = offset.wrapping_sub(c);
                    base = *a;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    (base, offset)
}

pub(super) fn arguments(
    function: &Function,
    site: &CallSite,
    words: &[ValueId],
    frame: Option<&Frame>,
    call: I386Call,
    calls_at: &BTreeSet<InsnIx>,
    precomputed: Option<&[(usize, ValueId)]>,
) -> (Vec<RecoveredArg>, Source) {
    let source = match (call.basis, call.stack_words) {
        (I386Basis::ImportPrototype, Some(_)) => Source::Prototype,
        (_, Some(_)) => Source::Summary,
        (_, None) => Source::Heuristic,
    };
    let confidence = match call.basis {
        I386Basis::CallerCleanup | I386Basis::CalleeReturns | I386Basis::PlatformAbi => {
            Confidence::Medium
        }
        _ => Confidence::High,
    };
    let mut args = Vec::new();
    for root in call.kind.argument_registers() {
        let Some(var) = register(function, root) else {
            return (args, source);
        };
        let Some(arg) = site
            .args
            .iter()
            .find(|arg| arg.loc == ArgLoc::Register(var))
        else {
            return (args, source);
        };
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Register(var),
            value: narrow_argument(function, arg.value, calls_at),
            confidence,
            float: None,
        });
    }
    let wanted = match call.stack_words {
        Some(words) => usize::from(words).min(MAX_STACK_WORDS),
        None => MAX_STACK_ARGUMENTS,
    };
    if wanted == 0 {
        return (args, source);
    }
    if !words.is_empty() {
        // A tail call: the words are the ones the jump leaves in place.
        args.extend(
            words
                .iter()
                .enumerate()
                .map(|(index, &value)| RecoveredArg {
                    unknown: false,
                    place: ArgPlace::Stack {
                        offset: (4 * index) as u32,
                    },
                    value,
                    confidence,
                    float: None,
                }),
        );
        return (args, source);
    }
    let Some(frame) = frame else {
        return (args, source);
    };
    let Some(sp_argument) = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(frame.sp))
    else {
        return (args, source);
    };
    let sp_at_call = entry_stack_offset(function, sp_argument.value, frame.sp);
    let sp_base = peeled_constant_offset(function, sp_argument.value);
    // The last store to each word before the call. The walk ends at the
    // previous call, at a join, or at anything else that is not a store.
    // A store that writes part of a word not yet found leaves that word
    // unknown.
    let mut slots: Vec<Option<Option<ValueId>>> = vec![None; wanted];
    let mut memory = site.mem;
    for _ in 0..MAX_STORE_WALK {
        if let Some(store) = string_store(function, memory, frame.sp) {
            // `rep movsd` into an argument that is a structure: its words
            // are not what an earlier store left there.
            let Some((offset, bytes)) = store.bytes else {
                break;
            };
            let relative = offset.wrapping_sub(sp_at_call);
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = 4 * slot as i64;
                if found.is_none() && relative < start + 4 && relative + bytes > start {
                    *found = Some(None);
                }
            }
            memory = store.before;
            continue;
        }
        let Some(Op::Store { mem_in, addr, v }) =
            function.values.get(memory as usize).map(|value| &value.op)
        else {
            break;
        };
        let relative = match (sp_at_call, entry_stack_offset(function, *addr, frame.sp)) {
            (Some(sp), Some(address)) => Some(address.wrapping_sub(sp)),
            _ => {
                let address = peeled_constant_offset(function, *addr);
                (sp_base.0 == address.0).then(|| address.1.wrapping_sub(sp_base.1))
            }
        };
        if let Some(relative) = relative {
            let bytes = i64::from(function.value(*v).bits.div_ceil(8));
            for (slot, found) in slots.iter_mut().enumerate() {
                let start = 4 * slot as i64;
                if found.is_some() || relative >= start + 4 || relative + bytes <= start {
                    continue;
                }
                *found = Some((relative == start && bytes == 4).then_some(*v));
            }
        } else if call.stack_words.is_some() {
            // A store to an address not known to be outside the words may
            // have changed one of them.
            break;
        }
        memory = *mem_in;
    }
    if let Some(precomputed) = precomputed {
        for &(slot, value) in precomputed {
            if let Some(entry) = slots.get_mut(slot)
                && !matches!(entry, Some(Some(_)))
            {
                // A load of the whole word just before the call is the
                // exact value, even where a wider or partial store wrote
                // it as part of another argument.
                *entry = Some(Some(value));
            }
        }
    }
    let confidence = match call.stack_words {
        Some(_) => confidence,
        None => Confidence::Low,
    };
    for (index, slot) in slots.iter().enumerate() {
        let Some(Some(value)) = slot else {
            break;
        };
        // Without a fixed count only words no load reads back are shown.
        if call.stack_words.is_none() {
            let Some(sp) = sp_at_call else {
                break;
            };
            if !frame.is_outgoing(sp + 4 * index as i64, 4) {
                break;
            }
        }
        args.push(RecoveredArg {
            unknown: false,
            place: ArgPlace::Stack {
                offset: (4 * index) as u32,
            },
            value: *value,
            confidence,
            float: None,
        });
    }
    (args, source)
}

/// What a string instruction stores.
struct StringStore {
    /// The memory before it.
    before: ValueId,
    /// The offset of its first byte from the stack pointer at entry and the
    /// number of bytes. `None` where the start, the count or the direction
    /// is not known: any byte may then have changed.
    bytes: Option<(i64, i64)>,
}

/// The string instruction that left the memory `memory`.
fn string_store(function: &Function, memory: ValueId, sp: VarId) -> Option<StringStore> {
    let op = |value: ValueId| function.values.get(value as usize).map(|value| &value.op);
    let intrinsic = match op(memory)? {
        Op::Result { of, .. } => op(*of)?,
        other => other,
    };
    let Op::Intrinsic { name, args } = intrinsic else {
        return None;
    };
    let IntrinsicDef::Effect { effect, reads, .. } = function.intrinsics.get(*name as usize)?
    else {
        return None;
    };
    let Effect::X86String {
        op: operation,
        element_bits,
        repeat,
        ia32: true,
    } = effect.as_ref()
    else {
        return None;
    };
    if !operation.writes_memory() {
        return None;
    }
    let read = |variable: &Variable| {
        let is_it = |var: &VarId| {
            function
                .vars
                .get(usize::from(*var))
                .is_some_and(|var| var.variable == *variable)
        };
        let index = reads.iter().position(is_it)?;
        args.get(index).copied()
    };
    let register = |register: X86Implicit| {
        read(&Variable::Register {
            root: register.root(true).to_owned(),
        })
    };
    let bytes = || {
        let start = entry_stack_offset(function, register(X86Implicit::Di)?, sp)?;
        let count = match repeat {
            X86Repeat::None => 1,
            _ => match op(register(X86Implicit::C)?)? {
                Op::Const(count) => i64::try_from(count.get()).ok()?,
                _ => return None,
            },
        };
        // The convention has the flag clear at entry, and only `std` and
        // `popf` set it.
        let is_upward = match op(read(&Variable::DirectionFlag)?)? {
            Op::Const(flag) => flag.get() == 0,
            Op::LiveIn(_) => true,
            _ => false,
        };
        let bytes = count.checked_mul(i64::from(*element_bits / 8))?;
        is_upward.then_some((start, bytes))
    };
    Some(StringStore {
        before: read(&Variable::Memory)?,
        bytes: bytes(),
    })
}

/// Mark as a guess each stack argument that is what EAX, ECX or EDX held
/// at the entry of the function, where the callee is not known to read the
/// word (from 0.2.5). `push ecx` in front of `push 1; call f; add esp, 8`
/// may be an argument the callee has no use for, or four bytes of stack:
/// the text shows `/*?*/ ecx`, and the register is no parameter for it
/// ([`only_a_leftover`]). A value the function has computed stays as it is: it was
/// computed to be passed.
///
/// ECX in front of the EDX of a callee that reads EDX alone
/// ([`I386Call::edx_alone`]) is a guess whatever it holds, as on x86-64 a
/// register before the last one the callee reads: it has its place in the
/// list for EDX's sake.
pub(in crate::decompile) fn mark_leftovers(function: &Function, table: &mut CallTable) {
    let volatile = ["eax", "ecx", "edx"].map(|root| register(function, root));
    for call in &mut table.calls {
        let Some(CallConvention::I386(convention)) = call.convention else {
            continue;
        };
        for arg in &mut call.args {
            let guess = match arg.place {
                ArgPlace::Stack { offset } => {
                    matches!(function.value(arg.value).op, Op::LiveIn(var)
                        if volatile.contains(&Some(var)))
                        && !convention.reads_word(offset / 4)
                }
                ArgPlace::Register(var) => convention.edx_alone && volatile[1] == Some(var),
            };
            if guess {
                arg.confidence = Confidence::Low;
            }
        }
    }
}

/// Show the low bits alone of an argument of which the function wrote no
/// more, where the rest is what EAX, ECX or EDX held at its entry and `own`,
/// the function's own convention, does not take that register (from 0.2.5).
/// `mov cx, [eax]; push ecx; call f` passes a 16-bit value: a compiler
/// leaves the upper bits of a narrower argument as they are. The text shows
/// the value and, in a comment, where the upper bits come from. A function
/// that takes the register may have meant them, and keeps the whole
/// expression.
pub(in crate::decompile) fn narrow_leftovers(
    function: &Function,
    table: &mut CallTable,
    own: Option<CallConvention>,
) {
    let taken: &[&str] = match own {
        Some(CallConvention::I386(own)) => own.kind.argument_registers(),
        _ => return,
    };
    let left: Vec<VarId> = ["eax", "ecx", "edx"]
        .into_iter()
        .filter(|root| !taken.contains(root))
        .filter_map(|root| register(function, root))
        .collect();
    for call in &mut table.calls {
        if !matches!(call.convention, Some(CallConvention::I386(_))) {
            continue;
        }
        for arg in &mut call.args {
            if let Op::Insert { lo: 0, into, v } = function.value(arg.value).op
                && let Op::LiveIn(var) = function.value(into).op
                && left.contains(&var)
                && function.value(v).class == Class::Int
            {
                arg.value = v;
                call.narrowed.push((arg.place, var));
            }
        }
    }
}

/// Whether the call `id` shows `operand` only as arguments [`mark_leftovers`]
/// marked: it then does not read the register. Before 0.2.5 a stack argument
/// of a call with a fixed count was never a guess.
pub(in crate::decompile) fn only_a_leftover(
    function: &Function,
    id: ValueId,
    call: &RecoveredCall,
    operand: ValueId,
) -> bool {
    let Some(CallConvention::I386(convention)) = call.convention else {
        return false;
    };
    let called = matches!(&function.value(id).op,
        Op::Call(site) if matches!(site.target, Target::Indirect { value } if value == operand));
    let mut shown = call
        .args
        .iter()
        .filter(|arg| arg.value == operand)
        .peekable();
    convention.stack_words.is_some()
        && !called
        && shown.peek().is_some()
        && shown.all(|arg| {
            arg.confidence == Confidence::Low
                && (convention.edx_alone || matches!(arg.place, ArgPlace::Stack { .. }))
        })
}

/// The calls of a recovered table whose fixed argument count is not all
/// shown, by instruction address, with the reason the function is partial
/// for it: an argument the call passes is not in the text.
pub(in crate::decompile) fn unlocated(
    function: &Function,
    table: &super::CallTable,
) -> Vec<(u64, String)> {
    table
        .calls
        .iter()
        .filter(|call| incomplete(call.convention, call.args.len()))
        .filter_map(|call| {
            let address = function.insns.get(call.instruction as usize)?.address;
            Some((
                address,
                "32-bit call arguments are not all located: a stack word the call passes is not shown"
                    .to_owned(),
            ))
        })
        .collect()
}

/// Whether a call with a fixed number of arguments shows fewer.
pub(super) fn incomplete(convention: Option<CallConvention>, shown: usize) -> bool {
    match convention {
        Some(CallConvention::I386(call)) => call.stack_words.is_some_and(|words| {
            shown < call.kind.argument_registers().len() + usize::from(words).min(MAX_STACK_WORDS)
        }),
        _ => false,
    }
}

/// Give the stack arguments of an i386 call whose stores were made in
/// predecessor blocks a value: when the call site is a join, the stores to
/// its outgoing words are not in the memory chain of the call block. A load
/// from the memory state just before the call is the exact word passed,
/// whatever path reached the call, so the argument list is complete without
/// choosing one path's store.
pub(super) fn materialize(function: &mut Function) -> BTreeMap<InsnIx, Vec<(usize, ValueId)>> {
    let mut pending = Vec::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for &call_value in &block.body {
            let value = function.value(call_value);
            let Op::Call(site) = &value.op else {
                continue;
            };
            let Some(CallConvention::I386(call)) = site.convention else {
                continue;
            };
            let Some(words) = call.stack_words else {
                continue;
            };
            let wanted = usize::from(words).min(MAX_STACK_WORDS);
            if wanted == 0 {
                continue;
            }
            let Some(instruction) = function.origins.members(value.origin).first().copied() else {
                continue;
            };
            let Some(sp_root) = super::stack_pointer(CallConvention::I386(call)) else {
                continue;
            };
            let Some(sp_var) = super::register(function, sp_root) else {
                continue;
            };
            let Some(sp_value) = site
                .args
                .iter()
                .find(|arg| arg.loc == ArgLoc::Register(sp_var))
                .map(|arg| arg.value)
            else {
                continue;
            };
            let sp_at_call = super::entry_stack_offset(function, sp_value, sp_var);
            // The slots the existing store walk already finds.
            let sp_base = peeled_constant_offset(function, sp_value);
            let mut found = vec![false; wanted];
            let mut memory = site.mem;
            for _ in 0..super::MAX_STORE_WALK {
                let Some(Op::Store { mem_in, addr, v }) =
                    function.values.get(memory as usize).map(|value| &value.op)
                else {
                    break;
                };
                let relative = match (
                    sp_at_call,
                    super::entry_stack_offset(function, *addr, sp_var),
                ) {
                    (Some(sp), Some(address)) => Some(address.wrapping_sub(sp)),
                    _ => {
                        let address = peeled_constant_offset(function, *addr);
                        (sp_base.0 == address.0).then(|| address.1.wrapping_sub(sp_base.1))
                    }
                };
                if let Some(relative) = relative {
                    let bytes = i64::from(function.value(*v).bits.div_ceil(8));
                    for (slot, found) in found.iter_mut().enumerate() {
                        let start = 4 * slot as i64;
                        if *found || relative >= start + 4 || relative + bytes <= start {
                            continue;
                        }
                        if relative == start && bytes == 4 {
                            *found = true;
                        }
                    }
                } else {
                    break;
                }
                memory = *mem_in;
            }
            if found.iter().all(|found| *found) {
                continue;
            }
            let missing: Vec<usize> = found
                .iter()
                .enumerate()
                .filter_map(|(slot, found)| (!*found).then_some(slot))
                .collect();
            pending.push((
                block_index,
                call_value,
                instruction,
                site.mem,
                sp_value,
                missing,
            ));
        }
    }
    let mut by_instruction: BTreeMap<InsnIx, Vec<(usize, ValueId)>> = BTreeMap::new();
    for (block_index, call_value, instruction, original_mem, sp_value, missing) in pending {
        let first = function.values.len() as ValueId;
        let mut values = Vec::new();
        for slot in missing {
            let offset = (slot * 4) as u128;
            let addr = if offset == 0 {
                sp_value
            } else {
                let constant = function.values.len() as ValueId;
                function.values.push(Value {
                    op: Op::Const(offset.into()),
                    bits: 32,
                    class: Class::Int,
                    origin: EMPTY_ORIGIN,
                    basis: Basis::Derived,
                    uses: 0,
                    tainted: false,
                    rule: None,
                });
                let sum = function.values.len() as ValueId;
                function.values.push(Value {
                    op: Op::Bin(BinaryOp::Add, sp_value, constant),
                    bits: 32,
                    class: Class::Int,
                    origin: EMPTY_ORIGIN,
                    basis: Basis::Derived,
                    uses: 0,
                    tainted: false,
                    rule: None,
                });
                sum
            };
            let load = function.values.len() as ValueId;
            function.values.push(Value {
                op: Op::Load {
                    mem: original_mem,
                    addr,
                },
                bits: 32,
                class: Class::Int,
                origin: EMPTY_ORIGIN,
                basis: Basis::Derived,
                uses: 0,
                tainted: false,
                rule: None,
            });
            values.push((slot, load));
        }
        let last = function.values.len() as ValueId;
        let block = &mut function.blocks[block_index];
        if let Some(position) = block.body.iter().position(|&value| value == call_value) {
            block.body.splice(position..position, first..last);
        } else {
            continue;
        }
        by_instruction.insert(instruction, values);
    }
    by_instruction
}
