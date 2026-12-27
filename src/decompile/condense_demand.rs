//! Unknown bits nothing observes.
//!
//! A register a call left unknown is often written in part afterwards and
//! then only read in that part: `mov cl, 1` over what a call left in RCX,
//! with only CL compared or passed on; a call preserving the low half of
//! an AArch64 V8 (D8) and only D8 read again. The merged value then still
//! names the unknown, `(unknown_rcx & ~0xff) | 1`, although no bit of the
//! unknown reaches anything the function computes, stores, compares,
//! returns or passes on.
//!
//! This pass computes, for every value, the bits its readers demand,
//! backwards from everything that observes a value whole (a store, a call,
//! a comparison, an exit, an effect intrinsic) through the operations that
//! read only some bits of an operand (a partial insert, an extract, a
//! mask, a low-bit arithmetic result, a join). An unknown of which no bit
//! is demanded reaches nothing observable: it is replaced by zero, and
//! simplification folds the merges it was part of. An unknown of which
//! some bit is demanded stays as it is. Every value takes part, including
//! values nothing reads any more, so the demand is an over-approximation.

use super::condense_alias::Aliasing;
use super::hir::{Class, Function, IntrinsicDef, Op, Target, Terminator, ValueId};
use crate::ir::{BinaryOp, Effect, Location, RegisterSlice, Value};
use crate::ssa::Variable;

/// Rounds of demand propagation over the function at most; joins around
/// loops settle in a few.
const MAX_ROUNDS: usize = 64;

fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The bits at and below the highest demanded one: what addition,
/// subtraction, multiplication and negation need of their operands.
fn low_fill(demand: u128) -> u128 {
    if demand == 0 {
        0
    } else {
        mask(128 - demand.leading_zeros() as u16)
    }
}

/// Replace every unknown of which no bit is demanded by zero. Returns
/// whether anything changed.
///
/// `float_slices` (profile bit 66) takes an A64 scalar floating-point
/// operation to demand only the operand slices of the registers it reads
/// as operands ([`slice_reads`]).
pub fn run(function: &mut Function, float_slices: bool) -> bool {
    run_with_aliasing(function, float_slices, None, false)
}

/// [`run`], with `aliasing` so a value stored only into this function's
/// private frame slots is demanded only in the bits its loads read, and
/// with `narrow_partial` (32-bit x86) observations of a partially defined
/// register value demand only its defined bits.
pub(crate) fn run_with_aliasing(
    function: &mut Function,
    float_slices: bool,
    aliasing: Option<&Aliasing>,
    narrow_partial: bool,
) -> bool {
    if !function
        .values
        .iter()
        .any(|value| matches!(value.op, Op::Unknown { .. }))
    {
        return false;
    }
    let Some(demand) = demanded_bits_with(function, float_slices, aliasing, narrow_partial) else {
        return false;
    };
    let mut replaced = false;
    for (value, wanted) in function.values.iter_mut().zip(demand) {
        if matches!(value.op, Op::Unknown { .. })
            && value.class == Class::Int
            && wanted == 0
            && value.uses > 0
        {
            value.op = Op::constant(0);
            replaced = true;
        }
    }
    replaced
}

/// Bits each value's readers can observe. A landing pad also needs these
/// masks for entry registers the unwinder restores only in part. No mask
/// is safe to use if propagation did not settle within the bound.
pub(super) fn demanded_bits(function: &Function, float_slices: bool) -> Option<Vec<u128>> {
    demanded_bits_with(function, float_slices, None, false)
}

/// A private frame load mapped to the bits of a store's value it may read:
/// for each byte both touch, the load result bit and the store value bit.
struct FrameDemand {
    load: ValueId,
    store_value: ValueId,
    bytes: smallvec::SmallVec<[(u16, u16); 8]>,
}

/// The private frame loads and stores, and whether an effect that reads
/// memory other than a plain load may observe a private frame store.
fn frame_demands(function: &Function, aliasing: &Aliasing) -> (Vec<FrameDemand>, Vec<bool>, bool) {
    let mut loads = Vec::new();
    let mut stores = Vec::new();
    let mut private = vec![false; function.values.len()];
    let mut full = false;
    for (index, value) in function.values.iter().enumerate() {
        let id = index as ValueId;
        match value.op {
            Op::Load { .. } => {
                if let Some((offset, bytes)) = aliasing.private_stack_range(function, id) {
                    loads.push((id, offset, bytes));
                }
            }
            Op::Store { v, .. } => {
                if let Some((offset, bytes)) = aliasing.private_stack_range(function, id) {
                    stores.push((id, offset, bytes, v));
                    private[index] = true;
                }
            }
            Op::Intrinsic { name, .. } => {
                if let Some(IntrinsicDef::Effect { reads, .. }) =
                    function.intrinsics.get(name as usize)
                    && reads.iter().any(|&var| {
                        function
                            .vars
                            .get(usize::from(var))
                            .is_some_and(|var| var.variable == Variable::Memory)
                    })
                {
                    full = true;
                }
            }
            _ => {}
        }
    }
    let block_count = function.blocks.len();
    let mut where_of: Vec<Option<(usize, usize)>> = vec![None; function.values.len()];
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (position, &value) in block.phis.iter().chain(block.body.iter()).enumerate() {
            if (value as usize) < where_of.len() {
                where_of[value as usize] = Some((block_index, position));
            }
        }
    }
    let successors: Vec<Vec<usize>> = function
        .blocks
        .iter()
        .map(|block| block.succs.iter().map(|&b| b as usize).collect())
        .collect();
    let mut reach_cache: Vec<Option<Vec<bool>>> = vec![None; block_count];
    let mut reaches = |from: usize, to: usize| -> bool {
        if from == to {
            return true;
        }
        if from >= block_count || to >= block_count {
            return false;
        }
        let reach = reach_cache[from].get_or_insert_with(|| {
            let mut seen = vec![false; block_count];
            let mut stack = vec![from];
            seen[from] = true;
            while let Some(block) = stack.pop() {
                for &next in &successors[block] {
                    if !seen[next] {
                        seen[next] = true;
                        stack.push(next);
                    }
                }
            }
            seen
        });
        reach[to]
    };
    let mut demands = Vec::new();
    if !full {
        for &(load, load_at, load_bytes) in &loads {
            let load_place = where_of.get(load as usize).copied().flatten();
            for &(store, store_at, store_bytes, store_value) in &stores {
                let store_place = where_of.get(store as usize).copied().flatten();
                if let (Some((store_block, store_pos)), Some((load_block, load_pos))) =
                    (store_place, load_place)
                {
                    let ordered = if store_block == load_block {
                        store_pos < load_pos
                    } else {
                        reaches(store_block, load_block)
                    };
                    if !ordered {
                        continue;
                    }
                }
                let lo = load_at.max(store_at);
                let hi = (load_at + load_bytes).min(store_at + store_bytes);
                if lo >= hi {
                    continue;
                }
                let mut bytes: smallvec::SmallVec<[(u16, u16); 8]> = smallvec::SmallVec::new();
                for at in lo..hi {
                    let Some(load_bit) = u16::try_from((at - load_at) * 8).ok() else {
                        continue;
                    };
                    let Some(store_bit) = u16::try_from((at - store_at) * 8).ok() else {
                        continue;
                    };
                    if load_bit < 128 && store_bit < 128 {
                        bytes.push((load_bit, store_bit));
                    }
                }
                if !bytes.is_empty() {
                    demands.push(FrameDemand {
                        load,
                        store_value,
                        bytes,
                    });
                }
            }
        }
    }
    (demands, private, full)
}

/// The bits each argument of an effect intrinsic is observed in, where the
/// effect's explicit value operand reads a register slice narrower than the
/// whole register. `None` leaves every argument whole.
fn narrow_effect_args(function: &Function, name: u32) -> Option<Vec<u128>> {
    let IntrinsicDef::Effect { effect, reads, .. } = function.intrinsics.get(name as usize)? else {
        return None;
    };
    let mut masks: Vec<Option<u128>> = vec![None; reads.len()];
    let mut record = |operand: &Value| -> bool {
        let Value::Read { location } = operand else {
            return false;
        };
        let Location::Register { slice } = location.as_ref() else {
            return false;
        };
        let bits = u128::from(slice.bits);
        if bits == 0 || u16::from(slice.low_bit) + u16::from(slice.bits) > 128 {
            return false;
        }
        let mask = if bits >= 128 {
            u128::MAX
        } else {
            ((1u128 << bits) - 1) << slice.low_bit
        };
        let variable = Variable::Register {
            root: slice.root.as_str().to_owned(),
        };
        for (index, &var) in reads.iter().enumerate() {
            if function.vars.get(usize::from(var)).map(|var| &var.variable) == Some(&variable) {
                masks[index] = Some(masks[index].unwrap_or(0) | mask);
                return true;
            }
        }
        false
    };
    match effect.as_ref() {
        Effect::X86WideMultiply { multiplier, .. } => {
            record(multiplier);
        }
        Effect::X86Divide { divisor, .. } => {
            record(divisor);
        }
        _ => return None,
    }
    Some(
        masks
            .into_iter()
            .map(|mask| mask.unwrap_or(u128::MAX))
            .collect(),
    )
}

/// Bits each value defines from its own construction: a partial insert
/// defines only its field and what the value it inserts into defines; a
/// join defines bits all its inputs define; a 32-bit x86 partial register
/// write over a call-clobbered register leaves the other bits undefined.
fn defined_masks(function: &Function) -> Option<Vec<u128>> {
    let count = function.values.len();
    let mut defined = vec![0u128; count];
    for (index, value) in function.values.iter().enumerate() {
        if !matches!(value.op, Op::Unknown { .. }) {
            defined[index] = mask(value.bits);
        }
    }
    for _ in 0..512 {
        let mut changed = false;
        for (index, value) in function.values.iter().enumerate().rev() {
            let computed = match &value.op {
                Op::Unknown { .. } => 0,
                Op::Insert { lo, into, v } => {
                    let field = mask(function.value(*v).bits)
                        .checked_shl(u32::from(*lo))
                        .unwrap_or(0);
                    field | (defined[*into as usize] & !field)
                }
                Op::Extract { lo, v } => {
                    let shifted = defined[*v as usize] >> u32::from(*lo);
                    shifted & mask(value.bits)
                }
                Op::Ext { signed, v } => {
                    let source = mask(function.value(*v).bits);
                    let defined_source = defined[*v as usize] & source;
                    if defined_source == source {
                        mask(value.bits)
                    } else if *signed && defined_source & (1 << (function.value(*v).bits - 1)) != 0
                    {
                        // The sign bit and defined low bits still leave every
                        // upper bit unknown.
                        0
                    } else {
                        defined_source
                    }
                }
                Op::Phi { inputs, .. } => {
                    inputs.iter().fold(mask(value.bits), |bits, &(_, input)| {
                        bits & defined[input as usize]
                    })
                }
                Op::Select { t, f, .. } => defined[*t as usize] & defined[*f as usize],
                Op::Not(v) | Op::Neg(v) => defined[*v as usize] & mask(value.bits),
                _ => mask(value.bits),
            };
            if defined[index] != computed {
                defined[index] = computed;
                changed = true;
            }
        }
        if !changed {
            return Some(defined);
        }
    }
    None
}

fn demanded_bits_with(
    function: &Function,
    float_slices: bool,
    aliasing: Option<&Aliasing>,
    narrow_partial: bool,
) -> Option<Vec<u128>> {
    let (frame_demands, private_stores, frame_full) = match aliasing {
        Some(aliasing) => frame_demands(function, aliasing),
        None => (Vec::new(), vec![false; function.values.len()], false),
    };
    let defined = if narrow_partial {
        defined_masks(function)?
    } else {
        vec![u128::MAX; function.values.len()]
    };
    let cap = |id: ValueId| -> u128 {
        let defined = defined.get(id as usize).copied().unwrap_or(0);
        if defined == 0 { u128::MAX } else { defined }
    };
    let count = function.values.len();
    let mut demand = vec![0u128; count];
    let bits = |id: ValueId| function.values[id as usize].bits;
    let constant = |id: ValueId| match function.values[id as usize].op {
        Op::Const(value) => Some(value.get()),
        _ => None,
    };
    let add = |demand: &mut Vec<u128>, id: ValueId, wanted: u128| -> bool {
        let wanted = wanted & mask(bits(id));
        let slot = &mut demand[id as usize];
        let before = *slot;
        *slot |= wanted;
        *slot != before
    };
    // Exits observe their values whole, except that a 32-bit x86 return
    // of a partially defined register value observes only its defined bits.
    for block in &function.blocks {
        match &block.term {
            Terminator::Return { values, target, .. } if narrow_partial => {
                for &(_, operand) in values {
                    if (operand as usize) < count {
                        add(&mut demand, operand, cap(operand));
                    }
                }
                if let Some(target) = target
                    && (*target as usize) < count
                {
                    add(&mut demand, *target, u128::MAX);
                }
            }
            Terminator::TailCall { site, values } if narrow_partial => {
                if let Target::Indirect { value } = &site.target {
                    add(&mut demand, *value, u128::MAX);
                }
                for arg in &site.args {
                    if (arg.value as usize) < count {
                        add(&mut demand, arg.value, cap(arg.value));
                    }
                }
                for &(_, operand) in values {
                    if (operand as usize) < count {
                        add(&mut demand, operand, cap(operand));
                    }
                }
            }
            term => term.for_each_operand(|operand| {
                if (operand as usize) < count {
                    add(&mut demand, operand, u128::MAX);
                }
            }),
        }
    }
    // The results of each intrinsic, by index, for the merge source of an
    // A64 floating-point operation.
    let mut results: std::collections::HashMap<ValueId, Vec<(u8, ValueId)>> =
        std::collections::HashMap::new();
    if float_slices {
        for (id, value) in function.values.iter().enumerate() {
            if let Op::Result { of, index } = value.op {
                results.entry(of).or_default().push((index, id as ValueId));
            }
        }
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        let mut stored_wanted = vec![0u128; count];
        for demand_entry in &frame_demands {
            let load_wanted = demand[demand_entry.load as usize];
            let mut wanted = 0u128;
            for &(load_bit, store_bit) in &demand_entry.bytes {
                let byte = (load_wanted >> load_bit) & 0xff;
                wanted |= byte.checked_shl(u32::from(store_bit)).unwrap_or(0);
            }
            stored_wanted[demand_entry.store_value as usize] |= wanted;
        }
        // Every value, placed or not, takes part: a value nothing reads
        // can only add demand.
        for (index, value) in function.values.iter().enumerate().rev() {
            let id = index as ValueId;
            // A 32-bit x86 partially defined value (a byte register
            // written over a call-clobbered register) has no defined
            // meaning above the bits it wrote; operations reading it can
            // only use those bits.
            let wanted = if narrow_partial {
                let defined = defined[index];
                if defined == 0 {
                    demand[index]
                } else {
                    demand[index] & defined
                }
            } else {
                demand[index]
            };
            match &value.op {
                Op::Store { mem_in, addr, v } if private_stores[index] && !frame_full => {
                    changed |= add(&mut demand, *addr, u128::MAX);
                    changed |= add(&mut demand, *mem_in, u128::MAX);
                    changed |= add(&mut demand, *v, stored_wanted[*v as usize]);
                }
                Op::Store { mem_in, addr, v } if narrow_partial => {
                    changed |= add(&mut demand, *addr, u128::MAX);
                    changed |= add(&mut demand, *mem_in, u128::MAX);
                    changed |= add(&mut demand, *v, cap(*v));
                }
                Op::Call(site) if narrow_partial => {
                    if let Target::Indirect { value } = &site.target {
                        changed |= add(&mut demand, *value, u128::MAX);
                    }
                    for arg in &site.args {
                        if (arg.value as usize) < count {
                            changed |= add(&mut demand, arg.value, cap(arg.value));
                        }
                    }
                }
                Op::Phi { inputs, .. } => {
                    for &(_, input) in inputs.iter() {
                        changed |= add(&mut demand, input, wanted);
                    }
                }
                Op::Insert { lo, into, v } => {
                    let field = mask(bits(*v)).checked_shl(u32::from(*lo)).unwrap_or(0);
                    changed |= add(&mut demand, *into, wanted & !field);
                    changed |= add(&mut demand, *v, (wanted & field) >> lo);
                }
                Op::Extract { lo, v } => {
                    let part = (wanted & mask(value.bits))
                        .checked_shl(u32::from(*lo))
                        .unwrap_or(0);
                    changed |= add(&mut demand, *v, part);
                }
                Op::Ext { signed, v } => {
                    let width = bits(*v);
                    let mut part = wanted & mask(width);
                    if *signed && wanted & !mask(width) != 0 && width > 0 {
                        part |= 1u128 << (width - 1);
                    }
                    changed |= add(&mut demand, *v, part);
                }
                Op::Not(v) => changed |= add(&mut demand, *v, wanted),
                Op::Neg(v) => changed |= add(&mut demand, *v, low_fill(wanted)),
                Op::Select { c, t, f } => {
                    changed |= add(&mut demand, *c, u128::MAX);
                    changed |= add(&mut demand, *t, wanted);
                    changed |= add(&mut demand, *f, wanted);
                }
                Op::Bin(op, a, b) => {
                    let (a, b) = (*a, *b);
                    match op {
                        BinaryOp::And => match (constant(a), constant(b)) {
                            (_, Some(c)) => changed |= add(&mut demand, a, wanted & c),
                            (Some(c), _) => changed |= add(&mut demand, b, wanted & c),
                            _ => {
                                changed |= add(&mut demand, a, wanted);
                                changed |= add(&mut demand, b, wanted);
                            }
                        },
                        BinaryOp::Or => match (constant(a), constant(b)) {
                            (_, Some(c)) => changed |= add(&mut demand, a, wanted & !c),
                            (Some(c), _) => changed |= add(&mut demand, b, wanted & !c),
                            _ => {
                                changed |= add(&mut demand, a, wanted);
                                changed |= add(&mut demand, b, wanted);
                            }
                        },
                        BinaryOp::Xor => {
                            changed |= add(&mut demand, a, wanted);
                            changed |= add(&mut demand, b, wanted);
                        }
                        BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply => {
                            changed |= add(&mut demand, a, low_fill(wanted));
                            changed |= add(&mut demand, b, low_fill(wanted));
                        }
                        BinaryOp::ShiftLeft if constant(b).is_some_and(|k| k < 128) => {
                            let k = constant(b).unwrap_or(0) as u32;
                            changed |= add(&mut demand, a, wanted >> k);
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                        BinaryOp::ShiftRight if constant(b).is_some_and(|k| k < 128) => {
                            let k = constant(b).unwrap_or(0) as u32;
                            changed |= add(&mut demand, a, wanted.checked_shl(k).unwrap_or(0));
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                        _ => {
                            changed |= add(&mut demand, a, u128::MAX);
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                    }
                }
                // An A64 scalar floating-point operation reads a source
                // register only through its operand slice (D8 of V8).
                Op::Intrinsic { name, args } if float_slices => {
                    let result = merged_result(function, *name)
                        .and_then(|index| {
                            results.get(&id).map(|list| {
                                list.iter()
                                    .filter(|(at, _)| *at == index)
                                    .fold(0, |wanted, (_, value)| wanted | demand[*value as usize])
                            })
                        })
                        .unwrap_or(0);
                    let reads = slice_reads(function, *name, result);
                    for (index, &operand) in args.iter().enumerate() {
                        if (operand as usize) < count {
                            let wanted = reads
                                .as_ref()
                                .and_then(|reads| reads.get(index).copied())
                                .unwrap_or(u128::MAX);
                            changed |= add(&mut demand, operand, wanted);
                        }
                    }
                }
                // A scalar effect whose explicit operand reads a narrow
                // register slice (an 8-bit multiply's source, say) demands
                // only that slice of the register.
                Op::Intrinsic { name, args } if narrow_effect_args(function, *name).is_some() => {
                    let masks = narrow_effect_args(function, *name).unwrap();
                    for (index, &operand) in args.iter().enumerate() {
                        if (operand as usize) < count {
                            let wanted = masks.get(index).copied().unwrap_or(u128::MAX);
                            changed |= add(&mut demand, operand, wanted);
                        }
                    }
                }
                // Everything else reads its operands whole.
                op => {
                    op.for_each_operand(|operand| {
                        if (operand as usize) < count {
                            changed |= add(&mut demand, operand, u128::MAX);
                        }
                    });
                }
            }
        }
        if !changed {
            return Some(demand);
        }
    }
    None
}

/// The bits of each argument an A64 scalar floating-point intrinsic reads,
/// in argument order, or `None` for any other intrinsic. `result` is the
/// demand on the destination register's new value.
///
/// A register read as an operand (`Rn`, `Rm`, `Ra`, or a conversion's
/// source) is read in that slice. The register the result merges into
/// (`merge_from`) supplies only the result's bits above the operation's
/// width, and only when Arm's IsMerging(FPCR) holds; below them the result
/// is the operation's, and without merging the upper bits are zero. So it
/// is read in the upper bits `result` demands. Every other argument (FPCR,
/// FPSR) is read whole.
fn slice_reads(function: &Function, name: u32, result: u128) -> Option<Vec<u128>> {
    let IntrinsicDef::Effect { effect, reads, .. } = function.intrinsics.get(name as usize)? else {
        return None;
    };
    let (operands, merge_from, width): (Vec<&Value>, Option<&RegisterSlice>, u16) =
        match effect.as_ref() {
            Effect::Aarch64Float {
                operands,
                merge_from,
                bits,
                ..
            } => (operands.iter().collect(), merge_from.as_ref(), *bits),
            Effect::Aarch64FloatFixed {
                source,
                merge_from,
                floating_bits,
                ..
            } => (vec![source.as_ref()], merge_from.as_ref(), *floating_bits),
            _ => return None,
        };
    let slices: Vec<&RegisterSlice> = operands
        .iter()
        .filter_map(|operand| match operand {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => Some(slice),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let merged = result & !mask(width);
    Some(
        reads
            .iter()
            .map(|&var| {
                let Some(Variable::Register { root }) =
                    function.vars.get(usize::from(var)).map(|var| &var.variable)
                else {
                    return u128::MAX;
                };
                let merges = merge_from.is_some_and(|slice| slice.root == *root);
                let operand = slices.iter().filter(|slice| slice.root == *root).fold(
                    0u128,
                    |wanted, slice| {
                        wanted
                            | mask(u16::from(slice.bits))
                                .checked_shl(u32::from(slice.low_bit))
                                .unwrap_or(0)
                    },
                );
                if merges {
                    operand | merged
                } else if operand != 0 {
                    operand
                } else {
                    u128::MAX
                }
            })
            .collect(),
    )
}

/// The written register an A64 scalar floating-point intrinsic's
/// `merge_from` names: its result index, or `None`.
fn merged_result(function: &Function, name: u32) -> Option<u8> {
    let IntrinsicDef::Effect { effect, writes, .. } = function.intrinsics.get(name as usize)?
    else {
        return None;
    };
    let merge_from = match effect.as_ref() {
        Effect::Aarch64Float { merge_from, .. } | Effect::Aarch64FloatFixed { merge_from, .. } => {
            merge_from.as_ref()?
        }
        _ => return None,
    };
    writes
        .iter()
        .position(|&var| {
            matches!(function.vars.get(usize::from(var)).map(|var| &var.variable),
                Some(Variable::Register { root }) if *root == merge_from.root)
        })
        .and_then(|index| u8::try_from(index).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::rules::tests::Sketch;
    use crate::ir::{Aarch64FloatOp, RegisterName};

    fn read(root: &str, bits: u8) -> Value {
        Value::Read {
            location: Box::new(Location::Register {
                slice: RegisterSlice {
                    root: RegisterName::from(root),
                    low_bit: 0,
                    bits,
                },
            }),
        }
    }

    fn whole(root: &str) -> RegisterSlice {
        RegisterSlice {
            root: RegisterName::from(root),
            low_bit: 0,
            bits: 128,
        }
    }

    /// V8 after a call: its low half kept, its upper half unknown, as SSA
    /// construction merges them (`Insert { lo: 0, into: unknown, v: low }`).
    fn after_call(sketch: &mut Sketch, root: &str) -> (VarIdOf, ValueId, ValueId) {
        let before = sketch.int(128);
        let Op::LiveIn(var) = sketch.function.value(before).op else {
            panic!("expected the incoming value");
        };
        sketch.function.vars[usize::from(var)].variable = Variable::Register { root: root.into() };
        let low = sketch.op(Op::Extract { lo: 0, v: before }, 64);
        let unknown = sketch.unknown(128);
        let Op::Unknown { cause, .. } = sketch.function.value(unknown).op else {
            panic!("expected the unknown value");
        };
        sketch.function.values[unknown as usize].op = Op::Unknown { var, cause };
        let merged = sketch.op(
            Op::Insert {
                lo: 0,
                into: unknown,
                v: low,
            },
            128,
        );
        (var, unknown, merged)
    }

    type VarIdOf = super::super::hir::VarId;

    /// `fcmp d8, d8` after a call reads only D8, so the upper half of V8
    /// the call left unknown reaches nothing, with bit 66; without it the
    /// comparison reads its argument whole and the unknown stays.
    #[test]
    fn a_float_comparison_demands_only_its_operand_slices() {
        let build = || {
            let mut sketch = Sketch::new();
            let fpcr = sketch.int(64);
            let Op::LiveIn(fpcr_var) = sketch.function.value(fpcr).op else {
                panic!("expected FPCR's incoming value");
            };
            let (v8, unknown, merged) = after_call(&mut sketch, "v8");
            let nzcv = sketch.var(Variable::Nzcv, 0, Class::Flags);
            sketch.function.intrinsics.push(IntrinsicDef::Effect {
                effect: Box::new(Effect::Aarch64Float {
                    op: Aarch64FloatOp::Compare,
                    bits: 64,
                    operands: vec![read("v8", 64), read("v8", 64)],
                    destination: None,
                    merge_from: None,
                }),
                reads: vec![fpcr_var, v8],
                writes: vec![nzcv],
                side_effect: false,
            });
            let compare = sketch.place(
                Op::Intrinsic {
                    name: 0,
                    args: Box::new([fpcr, merged]),
                },
                0,
                Class::Tuple,
            );
            let flags = sketch.place(
                Op::Result {
                    of: compare,
                    index: 0,
                },
                0,
                Class::Flags,
            );
            (sketch.returning(flags), unknown)
        };
        let (mut before, unknown) = build();
        assert!(!run(&mut before, false));
        assert!(matches!(before.value(unknown).op, Op::Unknown { .. }));
        let (mut after, unknown) = build();
        assert!(run(&mut after, true));
        assert_eq!(after.value(unknown).op, Op::constant(0));
    }

    /// `fmul d9, d0, d9` merges the upper half of V9 into its result only
    /// when IsMerging(FPCR) holds: the old V9 is read in D9 and in the upper
    /// bits the result's readers demand. Read as D9 only, the unknown upper
    /// half reaches nothing; returned whole, it stays.
    #[test]
    fn a_merge_source_is_read_in_the_upper_bits_its_result_supplies() {
        let build = |whole_result: bool| {
            let mut sketch = Sketch::new();
            let fpcr = sketch.int(64);
            let Op::LiveIn(fpcr_var) = sketch.function.value(fpcr).op else {
                panic!("expected FPCR's incoming value");
            };
            let v0 = sketch.int(128);
            let Op::LiveIn(v0_var) = sketch.function.value(v0).op else {
                panic!("expected V0's incoming value");
            };
            sketch.function.vars[usize::from(v0_var)].variable =
                Variable::Register { root: "v0".into() };
            let (v9, unknown, merged) = after_call(&mut sketch, "v9");
            sketch.function.intrinsics.push(IntrinsicDef::Effect {
                effect: Box::new(Effect::Aarch64Float {
                    op: Aarch64FloatOp::Multiply,
                    bits: 64,
                    operands: vec![read("v0", 64), read("v9", 64)],
                    destination: Some(whole("v9")),
                    merge_from: Some(whole("v9")),
                }),
                reads: vec![fpcr_var, v0_var, v9],
                writes: vec![v9],
                side_effect: false,
            });
            let product = sketch.place(
                Op::Intrinsic {
                    name: 0,
                    args: Box::new([fpcr, v0, merged]),
                },
                0,
                Class::Tuple,
            );
            let result = sketch.op(
                Op::Result {
                    of: product,
                    index: 0,
                },
                128,
            );
            let observed = if whole_result {
                result
            } else {
                sketch.op(Op::Extract { lo: 0, v: result }, 64)
            };
            (sketch.returning(observed), unknown)
        };
        let (mut low, unknown) = build(false);
        assert!(!run(&mut low.clone(), false));
        assert!(run(&mut low, true));
        assert_eq!(low.value(unknown).op, Op::constant(0));
        let (mut full, unknown) = build(true);
        assert!(!run(&mut full, true));
        assert!(matches!(full.value(unknown).op, Op::Unknown { .. }));
    }
}
