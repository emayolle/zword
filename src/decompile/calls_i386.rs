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

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BinaryOp, CallConvention, I386Basis, I386Call};

use super::super::hir::{ArgLoc, CallSite, Class, Function, Op, Value, ValueId};
use super::super::origin::{Basis, EMPTY_ORIGIN, InsnIx};
use super::{
    ArgPlace, Confidence, Frame, MAX_STACK_ARGUMENTS, MAX_STORE_WALK, RecoveredArg, Source,
    entry_stack_offset, narrow_argument, register,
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
    let mut slots: Vec<Option<Option<crate::decompile::hir::ValueId>>> = vec![None; wanted];
    let mut memory = site.mem;
    for _ in 0..MAX_STORE_WALK {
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
        .filter(|call| !call.tail && incomplete(call.convention, call.args.len()))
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
