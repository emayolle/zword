//! Scalar effects for 32-bit x86, including explicit FS and GS memory operands.

use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind,
    Register,
};

use super::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, FlagRule,
    I386_ABI_IR_SCHEMA_VERSION, I386_INTEGER_IR_SCHEMA_VERSION, I386_SEGMENT_IR_SCHEMA_VERSION,
    InstructionIr, LiftStatus, Location, RegisterSlice, SelectCondition, Value, X86BitCountOp,
    X86FloatOp, X86Repeat, X86StringOp, X86SystemOp, binary, binary_constant, decode_hex_into,
    location_bits, opaque, operand_immediate, read, unsupported, x86_core,
};
use crate::analysis::InstructionRecord;

#[path = "x86_32_arithmetic.rs"]
mod arithmetic;
#[path = "x86_32_implicit.rs"]
mod implicit;
#[path = "x86_32_shared.rs"]
mod shared;

/// The layers of a semantic profile that change the lift of 32-bit code.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Layers {
    pub(super) leavew: bool,
    /// The outputs of 0.2.5 (profile bit 60): [`implicit`] and [`shared`].
    pub(super) outputs_025: bool,
}

pub(super) fn lift_record(record: &InstructionRecord, schema_version: u32) -> InstructionIr {
    lift_record_with_layers(record, schema_version, Layers::default())
}

pub(super) fn lift_record_with_layers(
    record: &InstructionRecord,
    schema_version: u32,
    layers: Layers,
) -> InstructionIr {
    let mut bytes = [0; 15];
    let Some(length) = decode_hex_into(&record.bytes, &mut bytes) else {
        return opaque(record, "invalid source byte encoding");
    };
    if length == 0 || length > bytes.len() || length != record.size as usize {
        return opaque(
            record,
            "source byte length does not match instruction record",
        );
    }
    let instruction =
        Decoder::with_ip(32, &bytes[..length], record.address, DecoderOptions::NONE).decode();
    if instruction.is_invalid()
        || instruction.len() != length
        || record.address > u64::from(u32::MAX)
    {
        return opaque(
            record,
            "source bytes do not decode to the recorded 32-bit instruction",
        );
    }
    let (status, effects) = if layers.leavew && super::is_x86_leavew(record, &instruction) {
        (
            LiftStatus::Exact,
            x86_core::leave_with_operand(
                full_register("ebp"),
                full_register("esp"),
                register_slice(Register::BP).expect("BP is a general-purpose register"),
            ),
        )
    } else {
        lift(&instruction, schema_version, layers.outputs_025)
    };
    InstructionIr {
        address: record.address,
        size: record.size,
        bytes: record.bytes.as_str().into(),
        status,
        effects,
        pe_import: None,
    }
}

fn lift(instruction: &Instruction, schema_version: u32) -> (LiftStatus, Vec<Effect>) {
    if instruction.has_lock_prefix() {
        return unsupported("atomic or repeat prefix semantics are not modeled");
    }
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION
        && let Some(effects) = lift_string(instruction)
    {
        return (LiftStatus::Exact, effects);
    }
    if instruction.has_rep_prefix() || instruction.has_repne_prefix() {
        return unsupported("atomic or repeat prefix semantics are not modeled");
    }
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION {
        let system = match instruction.code() {
            Code::Ud2 => Some(X86SystemOp::UndefinedOpcode),
            Code::Int3 => Some(X86SystemOp::Breakpoint),
            Code::Hlt => Some(X86SystemOp::Halt),
            Code::Cpuid => Some(X86SystemOp::Cpuid),
            Code::Rdtsc => Some(X86SystemOp::Rdtsc),
            _ => None,
        };
        if let Some(op) = system {
            return (LiftStatus::Exact, vec![Effect::X86System { op }]);
        }
    }
    let operands = Operands {
        instruction,
        model_segments: schema_version >= I386_SEGMENT_IR_SCHEMA_VERSION,
    };
    if is_locked {
        return match shared::lift_atomic(operands) {
            Some(effects) => (LiftStatus::Exact, effects),
            None => shared::bounded(
                instruction,
                "atomic instruction form is not modeled for 32-bit x86",
            ),
        };
    }
    match instruction.flow_control() {
        FlowControl::ConditionalBranch
            if instruction.condition_code() != ConditionCode::None
                && instruction.op0_kind() == OpKind::NearBranch32 =>
        {
            return (
                LiftStatus::Exact,
                vec![Effect::Branch {
                    target: direct_target(instruction),
                    condition: Some(format!("{:?}", instruction.condition_code())),
                }],
            );
        }
        FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
            let target = match (instruction.code(), instruction.op0_kind()) {
                (_, OpKind::NearBranch32) => Some(direct_target(instruction)),
                (Code::Jmp_rm32, OpKind::Register | OpKind::Memory) => operands
                    .value(0, 32)
                    .map(|value| ControlTarget::Indirect { value }),
                _ => None,
            };
            return match target {
                Some(target) => (
                    LiftStatus::Exact,
                    vec![Effect::Branch {
                        target,
                        condition: None,
                    }],
                ),
                None => unsupported("branch target is not modeled"),
            };
        }
        FlowControl::Call if instruction.op0_kind() == OpKind::NearBranch32 => {
            if schema_version >= I386_ABI_IR_SCHEMA_VERSION
                && instruction.near_branch_target() == instruction.next_ip()
            {
                // `call $+5` pushes the address of the next instruction:
                // the position-independent code base, not a call.
                let address = Value::Constant {
                    value: instruction.next_ip() & u64::from(u32::MAX),
                    bits: 32,
                };
                return (
                    LiftStatus::Exact,
                    vec![
                        write(stack_memory("esp", 32, -4), address),
                        adjust_stack_pointer(BinaryOp::Subtract, 4),
                    ],
                );
            }
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: direct_target(instruction),
                    },
                    Effect::Opaque {
                        reason: "32-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        // From IR schema 49 a call through a register or memory operand has
        // the shape of the direct call; `crate::x86_32_abi` models both.
        FlowControl::IndirectCall
            if schema_version >= I386_ABI_IR_SCHEMA_VERSION
                && instruction.code() == Code::Call_rm32 =>
        {
            let Some(value) = operands.value(0, 32) else {
                return unsupported("call target operand is not modeled for 32-bit x86");
            };
            return (
                LiftStatus::Partial,
                vec![
                    Effect::Call {
                        target: ControlTarget::Indirect { value },
                    },
                    Effect::Opaque {
                        reason: "32-bit call stack and ABI effects are not modeled".to_owned(),
                    },
                ],
            );
        }
        FlowControl::Return => {
            let stack_pop_bytes = match instruction.code() {
                Code::Retnd => 0,
                Code::Retnd_imm16 => instruction.immediate16(),
                _ => return unsupported("return form is not modeled for 32-bit x86"),
            };
            return (LiftStatus::Exact, vec![Effect::Return { stack_pop_bytes }]);
        }
        FlowControl::Next => {}
        _ => return unsupported("control flow form is not modeled for 32-bit x86"),
    }

    if schema_version >= I386_ABI_IR_SCHEMA_VERSION
        && let Some(effects) = lift_x87(operands)
    {
        return (LiftStatus::Exact, effects);
    }
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION
        && let Some((status, effects)) = super::x86_simd::lift(instruction)
    {
        return (status, effects);
    }
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION
        && let Some((status, effects)) = super::x86_simd::lift_integer_arithmetic(instruction)
    {
        return (status, effects);
    }
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd::lift_i386_extra(instruction)
    {
        return (LiftStatus::Exact, effects);
    }
    if schema_version >= super::NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd_shuffle::lift(instruction)
    {
        return (LiftStatus::Exact, effects);
    }
    if schema_version >= super::NATIVE_COVERAGE_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd::lift_float(instruction)
    {
        return (LiftStatus::Exact, effects);
    }
    if schema_version >= super::X86_PACKED_CONVERT_IR_SCHEMA_VERSION
        && let Some(effects) = super::x86_simd::lift_packed_convert(instruction)
    {
        return (LiftStatus::Exact, effects);
    }
    let effects = match instruction.mnemonic() {
        Mnemonic::Nop => Some(vec![Effect::Nop]),
        Mnemonic::Pause if schema_version >= I386_ABI_IR_SCHEMA_VERSION => Some(vec![Effect::Nop]),
        Mnemonic::Mov => lift_mov(operands),
        Mnemonic::Movsx | Mnemonic::Movzx => lift_extend(operands),
        Mnemonic::Lea => lift_lea(operands),
        Mnemonic::Push => lift_push(operands),
        Mnemonic::Pop => lift_pop(operands),
        Mnemonic::Leave if instruction.code() == Code::Leaved => Some(lift_leave()),
        Mnemonic::Add => lift_binary(operands, BinaryOp::Add, FlagRule::X86Add, true),
        Mnemonic::Sub => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, true),
        Mnemonic::Cmp => lift_binary(operands, BinaryOp::Subtract, FlagRule::X86Subtract, false),
        Mnemonic::Test => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, false),
        Mnemonic::And => lift_binary(operands, BinaryOp::And, FlagRule::X86Logic, true),
        Mnemonic::Or => lift_binary(operands, BinaryOp::Or, FlagRule::X86Logic, true),
        Mnemonic::Xor => lift_binary(operands, BinaryOp::Xor, FlagRule::X86Logic, true),
        _ if schema_version >= I386_INTEGER_IR_SCHEMA_VERSION => {
            lift_integer(operands, schema_version)
        }
        _ => None,
    };
    match effects {
        Some(effects) => (LiftStatus::Exact, effects),
        None if schema_version >= I386_ABI_IR_SCHEMA_VERSION => x86_core::bounded_opaque(
            instruction,
            "instruction or operand form is not modeled for 32-bit x86",
        ),
        None => unsupported("instruction or operand form is not modeled for 32-bit x86"),
    }
}

/// The x87 top of stack as a binary64 register. x87 carries extended
/// precision, but the forms modeled here load and store C `float` and
/// `double` values, which binary64 represents exactly.
fn st0_slice() -> RegisterSlice {
    RegisterSlice {
        root: "st0".into(),
        low_bit: 0,
        bits: 64,
    }
}

/// A 32- or 64-bit x87 memory operand. The generic operand reader stops at
/// 32 bits, which excludes the `double` forms of `fld`, `fstp` and their
/// integer counterparts.
fn x87_memory(operands: Operands<'_>, bits: u16) -> Option<Location> {
    let instruction = operands.instruction;
    if instruction.op_kind(0) != OpKind::Memory {
        return None;
    }
    let segment = match instruction.segment_prefix() {
        Register::FS if operands.model_segments => Some("fs"),
        Register::GS if operands.model_segments => Some("gs"),
        Register::FS | Register::GS => return None,
        _ => None,
    };
    if instruction.memory_size().size().checked_mul(8)? != usize::from(bits) {
        return None;
    }
    Some(Location::Memory {
        address: effective_address(instruction, segment)?,
        bits,
    })
}

fn x87_load(operands: Operands<'_>, bits: u16) -> Option<Vec<Effect>> {
    let memory = x87_memory(operands, bits)?;
    let value = if bits == 32 {
        Value::X86FloatConvert {
            value: Box::new(read(memory)),
            from_bits: 32,
            to_bits: 64,
        }
    } else {
        read(memory)
    };
    Some(vec![write(
        Location::Register { slice: st0_slice() },
        value,
    )])
}

fn x87_store(operands: Operands<'_>, bits: u16) -> Option<Vec<Effect>> {
    let destination = x87_memory(operands, bits)?;
    let st0 = read(Location::Register { slice: st0_slice() });
    let value = if bits == 32 {
        Value::X86FloatConvert {
            value: Box::new(st0),
            from_bits: 64,
            to_bits: 32,
        }
    } else {
        st0
    };
    Some(vec![write(destination, value)])
}

/// The low 64 bits of a memory slot an x87 extended-precision value uses:
/// st0 holds binary64, so the slot carries that bit pattern in its low
/// 64 bits and the remaining 16 bits stay outside the modeled state.
fn long_double_low(address: EffectiveAddress) -> Location {
    Location::Memory { address, bits: 64 }
}

fn x87_load_long_double(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let Location::Memory { address, .. } = x87_memory(operands, 80)? else {
        return None;
    };
    let value = read(long_double_low(address));
    Some(vec![write(
        Location::Register { slice: st0_slice() },
        value,
    )])
}

fn x87_store_long_double(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let Location::Memory { address, .. } = x87_memory(operands, 80)? else {
        return None;
    };
    let st0 = read(Location::Register { slice: st0_slice() });
    Some(vec![write(long_double_low(address), st0)])
}

fn x87_integer_load(operands: Operands<'_>, bits: u16) -> Option<Vec<Effect>> {
    let memory = x87_memory(operands, bits)?;
    let value = Value::X87Float {
        op: X86FloatOp::FromSigned,
        bits: 64,
        integer_bits: Some(bits),
        left: None,
        source: Box::new(read(memory)),
    };
    Some(vec![write(
        Location::Register { slice: st0_slice() },
        value,
    )])
}

fn x87_integer_store(operands: Operands<'_>, bits: u16, truncate: bool) -> Option<Vec<Effect>> {
    let destination = x87_memory(operands, bits)?;
    let st0 = read(Location::Register { slice: st0_slice() });
    let op = if truncate {
        X86FloatOp::ToSignedTruncate
    } else {
        X86FloatOp::ToSigned
    };
    let value = Value::X87Float {
        op,
        bits: 64,
        integer_bits: Some(bits),
        left: None,
        source: Box::new(st0),
    };
    Some(vec![write(destination, value)])
}

fn x87_memory_operand(operands: Operands<'_>, bits: u16) -> Option<Value> {
    let memory = x87_memory(operands, bits)?;
    let source = read(memory);
    Some(if bits == 32 {
        Value::X86FloatConvert {
            value: Box::new(source),
            from_bits: 32,
            to_bits: 64,
        }
    } else {
        source
    })
}

fn x87_arithmetic(operands: Operands<'_>, op: X86FloatOp, bits: u16) -> Option<Vec<Effect>> {
    let source = x87_memory_operand(operands, bits)?;
    let st0 = read(Location::Register { slice: st0_slice() });
    let value = Value::X87Float {
        op,
        bits: 64,
        integer_bits: None,
        left: Some(Box::new(st0)),
        source: Box::new(source),
    };
    Some(vec![write(
        Location::Register { slice: st0_slice() },
        value,
    )])
}

fn x87_reverse_arithmetic(
    operands: Operands<'_>,
    op: X86FloatOp,
    bits: u16,
) -> Option<Vec<Effect>> {
    let source = x87_memory_operand(operands, bits)?;
    let st0 = read(Location::Register { slice: st0_slice() });
    let value = Value::X87Float {
        op,
        bits: 64,
        integer_bits: None,
        left: Some(Box::new(source)),
        source: Box::new(st0),
    };
    Some(vec![write(
        Location::Register { slice: st0_slice() },
        value,
    )])
}

/// String transfer, store, load, compare and scan instructions in 32-bit
/// mode. Their index and count registers are the 32-bit roots.
fn lift_string(instruction: &Instruction) -> Option<Vec<Effect>> {
    use Code::*;
    use X86StringOp::*;
    let (op, element_bits) = match instruction.code() {
        Movsb_m8_m8 => (Move, 8),
        Movsw_m16_m16 => (Move, 16),
        Movsd_m32_m32 => (Move, 32),
        Stosb_m8_AL => (Store, 8),
        Stosw_m16_AX => (Store, 16),
        Stosd_m32_EAX => (Store, 32),
        Lodsb_AL_m8 => (Load, 8),
        Lodsw_AX_m16 => (Load, 16),
        Lodsd_EAX_m32 => (Load, 32),
        Cmpsb_m8_m8 => (Compare, 8),
        Cmpsw_m16_m16 => (Compare, 16),
        Cmpsd_m32_m32 => (Compare, 32),
        Scasb_AL_m8 => (Scan, 8),
        Scasw_AX_m16 => (Scan, 16),
        Scasd_EAX_m32 => (Scan, 32),
        _ => return None,
    };
    for operand in 0..instruction.op_count() {
        if !matches!(
            instruction.op_kind(operand),
            OpKind::Register
                | OpKind::MemorySegSI
                | OpKind::MemorySegESI
                | OpKind::MemorySegRSI
                | OpKind::MemorySegDI
                | OpKind::MemorySegEDI
                | OpKind::MemorySegRDI
                | OpKind::MemoryESDI
                | OpKind::MemoryESEDI
                | OpKind::MemoryESRDI
        ) {
            return None;
        }
    }
    if op.reads_source_index()
        && matches!(instruction.segment_prefix(), Register::FS | Register::GS)
    {
        return None;
    }
    if instruction.has_lock_prefix() {
        return None;
    }
    let repeat = match (instruction.has_rep_prefix(), instruction.has_repne_prefix()) {
        (false, false) => X86Repeat::None,
        (true, false) if op.compares() => X86Repeat::WhileEqual,
        (true, false) => X86Repeat::Count,
        (false, true) if op.compares() => X86Repeat::WhileNotEqual,
        _ => return None,
    };
    Some(vec![Effect::X86String {
        op,
        element_bits,
        repeat,
    }])
}

fn lift_x87(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    match instruction.code() {
        Code::Fld_m32fp => x87_load(operands, 32),
        Code::Fld_m64fp => x87_load(operands, 64),
        Code::Fld_m80fp => x87_load_long_double(operands),
        Code::Fstp_m32fp => x87_store(operands, 32),
        Code::Fstp_m64fp => x87_store(operands, 64),
        Code::Fstp_m80fp => x87_store_long_double(operands),
        Code::Fild_m16int => x87_integer_load(operands, 16),
        Code::Fild_m32int => x87_integer_load(operands, 32),
        Code::Fild_m64int => x87_integer_load(operands, 64),
        Code::Fistp_m16int => x87_integer_store(operands, 16, false),
        Code::Fistp_m32int => x87_integer_store(operands, 32, false),
        Code::Fistp_m64int => x87_integer_store(operands, 64, false),
        Code::Fisttp_m16int => x87_integer_store(operands, 16, true),
        Code::Fisttp_m32int => x87_integer_store(operands, 32, true),
        Code::Fisttp_m64int => x87_integer_store(operands, 64, true),
        Code::Fadd_m32fp => x87_arithmetic(operands, X86FloatOp::Add, 32),
        Code::Fadd_m64fp => x87_arithmetic(operands, X86FloatOp::Add, 64),
        Code::Fsub_m32fp => x87_arithmetic(operands, X86FloatOp::Subtract, 32),
        Code::Fsub_m64fp => x87_arithmetic(operands, X86FloatOp::Subtract, 64),
        Code::Fsubr_m32fp => x87_reverse_arithmetic(operands, X86FloatOp::Subtract, 32),
        Code::Fsubr_m64fp => x87_reverse_arithmetic(operands, X86FloatOp::Subtract, 64),
        Code::Fmul_m32fp => x87_arithmetic(operands, X86FloatOp::Multiply, 32),
        Code::Fmul_m64fp => x87_arithmetic(operands, X86FloatOp::Multiply, 64),
        Code::Fdiv_m32fp => x87_arithmetic(operands, X86FloatOp::Divide, 32),
        Code::Fdiv_m64fp => x87_arithmetic(operands, X86FloatOp::Divide, 64),
        Code::Fdivr_m32fp => x87_reverse_arithmetic(operands, X86FloatOp::Divide, 32),
        Code::Fdivr_m64fp => x87_reverse_arithmetic(operands, X86FloatOp::Divide, 64),
        Code::Fld_sti if instruction.op0_register() == Register::ST0 => Some(vec![Effect::Nop]),
        Code::Fstp_sti | Code::Fstp_sti_DFD0 | Code::Fstp_sti_DFD8
            if instruction.op0_kind() != OpKind::Register
                || instruction.op0_register() == Register::ST0 =>
        {
            Some(vec![Effect::Nop])
        }
        _ => None,
    }
}

fn lift_integer(operands: Operands<'_>, schema_version: u32) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    use Mnemonic::*;
    if schema_version >= I386_ABI_IR_SCHEMA_VERSION {
        match instruction.mnemonic() {
            Div | Idiv => return lift_divide(operands.instruction),
            Mul => return lift_wide_multiply(operands.instruction),
            Imul if instruction.op_count() == 1 => {
                return lift_wide_multiply(operands.instruction);
            }
            Bt | Bts | Btr | Btc | Popcnt | Lzcnt | Tzcnt => {
                return super::x86_integer_bits::lift(instruction).map(|(_, effects)| effects);
            }
            Bswap => {
                let (status, effects) = super::x86_byte_order::lift(instruction);
                return (status == LiftStatus::Exact).then_some(effects);
            }
            Rol => return x86_core::lift_rotate(instruction, BinaryOp::RotateLeft),
            Ror => return x86_core::lift_rotate(instruction, BinaryOp::RotateRight),
            Rcl => return x86_core::lift_rotate_carry(instruction, true),
            Rcr => return x86_core::lift_rotate_carry(instruction, false),
            Shld => return x86_core::lift_double_shift(instruction, true),
            Shrd => return x86_core::lift_double_shift(instruction, false),
            _ => {}
        }
    }
    match instruction.mnemonic() {
        Inc | Dec | Neg | Not => lift_unary(operands),
        Imul => lift_imul(operands),
        Xchg => lift_xchg(operands),
        Bsf | Bsr => lift_bit_scan(operands),
        Cbw => lift_sign_extension(Register::AL, Register::AX),
        Cwde => lift_sign_extension(Register::AX, Register::EAX),
        Cwd => lift_sign_extension(Register::AX, Register::DX),
        Cdq => lift_sign_extension(Register::EAX, Register::EDX),
        Seto | Setno | Setb | Setae | Sete | Setne | Setbe | Seta | Sets | Setns | Setp | Setnp
        | Setl | Setge | Setle | Setg => lift_conditional(operands, true),
        Cmovo | Cmovno | Cmovb | Cmovae | Cmove | Cmovne | Cmovbe | Cmova | Cmovs | Cmovns
        | Cmovp | Cmovnp | Cmovl | Cmovge | Cmovle | Cmovg => lift_conditional(operands, false),
        _ => arithmetic::lift(operands),
    }
}

fn lift_divide(instruction: &Instruction) -> Option<Vec<Effect>> {
    let bits = match instruction.op0_kind() {
        OpKind::Register => match instruction.op0_register().size() {
            1 => 8,
            2 => 16,
            4 => 32,
            _ => return None,
        },
        OpKind::Memory => u16::try_from(instruction.memory_size().size().checked_mul(8)?).ok()?,
        _ => return None,
    };
    if !matches!(bits, 8 | 16 | 32) {
        return None;
    }
    let divisor = operands_location(instruction, 0)?;
    Some(vec![Effect::X86Divide {
        divisor: read(divisor),
        bits,
        signed: instruction.mnemonic() == Mnemonic::Idiv,
    }])
}

fn lift_wide_multiply(instruction: &Instruction) -> Option<Vec<Effect>> {
    let bits = match instruction.op0_kind() {
        OpKind::Register => match instruction.op0_register().size() {
            1 => 8,
            2 => 16,
            4 => 32,
            _ => return None,
        },
        OpKind::Memory => u16::try_from(instruction.memory_size().size().checked_mul(8)?).ok()?,
        _ => return None,
    };
    if !matches!(bits, 8 | 16 | 32) {
        return None;
    }
    let multiplier = operands_location(instruction, 0)?;
    Some(vec![Effect::X86WideMultiply {
        multiplier: read(multiplier),
        bits,
        signed: instruction.mnemonic() == Mnemonic::Imul,
    }])
}

fn operands_location(instruction: &Instruction, operand: u32) -> Option<Location> {
    let model_segments = true;
    Operands {
        instruction,
        model_segments,
    }
    .location(operand)
}

fn lift_unary(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let value = read(destination.clone());
    let one = Value::Constant { value: 1, bits };
    let (op, left, right, rule) = match instruction.mnemonic() {
        Mnemonic::Inc => (BinaryOp::Add, value, one, Some(FlagRule::X86Increment)),
        Mnemonic::Dec => (BinaryOp::Subtract, value, one, Some(FlagRule::X86Decrement)),
        Mnemonic::Neg => (
            BinaryOp::Subtract,
            Value::Constant { value: 0, bits },
            value,
            Some(FlagRule::X86Subtract),
        ),
        Mnemonic::Not => (
            BinaryOp::Xor,
            value,
            Value::Constant {
                value: u64::from(u32::MAX) >> (32 - bits),
                bits,
            },
            None,
        ),
        _ => return None,
    };
    Some(arithmetic_effects32(destination, op, left, right, rule))
}

fn lift_imul(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let operand_count = instruction.op_count();
    if !matches!(operand_count, 2 | 3) {
        return None;
    }
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let bits = location_bits(&destination);
    let left = operands.value(operand_count - 2, bits)?;
    let right = operands.value(operand_count - 1, bits)?;
    Some(arithmetic_effects32(
        destination,
        BinaryOp::Multiply,
        left,
        right,
        Some(FlagRule::X86SignedMultiply),
    ))
}

fn lift_xchg(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let first = operands.location(0)?;
    let second = operands.location(1)?;
    let (Location::Register { slice: left }, Location::Register { slice: right }) =
        (&first, &second)
    else {
        // The memory form is implicitly locked.
        return None;
    };
    Some(x86_core::exchange_registers(left.clone(), right.clone()))
}

fn lift_bit_scan(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let Location::Register { slice: destination } = operands.location(0)? else {
        return None;
    };
    let source = operands.value(1, u16::from(destination.bits))?;
    let op = if instruction.mnemonic() == Mnemonic::Bsf {
        X86BitCountOp::ForwardScan
    } else {
        X86BitCountOp::ReverseScan
    };
    Some(vec![Effect::X86BitCount {
        op,
        destination,
        source,
    }])
}

fn lift_sign_extension(low: Register, high: Register) -> Option<Vec<Effect>> {
    Some(x86_core::sign_extend_register(
        register_slice(low)?,
        register_slice(high)?,
    ))
}

fn lift_conditional(operands: Operands<'_>, set_byte: bool) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let (when_true, when_false) = if set_byte {
        (
            Value::Constant { value: 1, bits },
            Value::Constant { value: 0, bits },
        )
    } else {
        (operands.value(1, bits)?, read(destination.clone()))
    };
    let condition = SelectCondition::X86 {
        code: format!("{:?}", operands.instruction.condition_code()),
    };
    Some(vec![write(
        destination,
        Value::Select {
            condition,
            when_true: Box::new(when_true),
            when_false: Box::new(when_false),
            bits,
        },
    )])
}

fn lift_mov(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let value = operands.value(1, location_bits(&destination))?;
    Some(vec![write(destination, value)])
}

fn lift_extend(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination @ Location::Register { .. } = operands.location(0)? else {
        return None;
    };
    let source = operands.location(1)?;
    let bits = location_bits(&destination);
    let value = Value::Extend {
        value: Box::new(read(source)),
        bits,
        signed: instruction.mnemonic() == Mnemonic::Movsx,
    };
    Some(vec![write(destination, value)])
}

fn lift_lea(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let destination = operands.location(0)?;
    let address = effective_address(instruction, None)?;
    let bits = location_bits(&destination);
    Some(vec![write(destination, Value::Address { address, bits })])
}

fn lift_binary(
    operands: Operands<'_>,
    op: BinaryOp,
    rule: FlagRule,
    writes_result: bool,
) -> Option<Vec<Effect>> {
    let destination = operands.location(0)?;
    let bits = location_bits(&destination);
    let left = read(destination.clone());
    let right = operands.value(1, bits)?;
    if writes_result {
        Some(arithmetic_effects32(
            destination,
            op,
            left,
            right,
            Some(rule),
        ))
    } else {
        Some(vec![Effect::Flags {
            op,
            rule,
            left,
            right,
            bits,
        }])
    }
}

fn arithmetic_effects32(
    destination: Location,
    op: BinaryOp,
    left: Value,
    right: Value,
    rule: Option<FlagRule>,
) -> Vec<Effect> {
    let bits = location_bits(&destination);
    match rule {
        Some(rule) => vec![
            write(destination, binary(op, left.clone(), right.clone(), bits)),
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits,
            },
        ],
        None => vec![write(destination, binary(op, left, right, bits))],
    }
}

fn lift_push(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = -instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 4) {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let value = operands.value(0, bits)?;
    Some(vec![
        write(stack_memory("esp", bits, -i64::from(bytes)), value),
        adjust_stack_pointer(BinaryOp::Subtract, bytes as u64),
    ])
}

fn lift_pop(operands: Operands<'_>) -> Option<Vec<Effect>> {
    let instruction = operands.instruction;
    let bytes = instruction.stack_pointer_increment();
    if !matches!(bytes, 2 | 4) {
        return None;
    }
    let bits = (bytes * 8) as u16;
    let mut destination = operands.location(0)?;
    if location_bits(&destination) != bits {
        return None;
    }
    let mut effects = Vec::with_capacity(2);
    match &mut destination {
        Location::Register { slice } if slice.root == "esp" => {
            if slice.bits != 32 {
                return None;
            }
            // The load replaces the incremented stack pointer.
        }
        Location::Memory { address, .. } => {
            // POP addresses its destination using the incremented ESP.
            if address.base.as_ref().is_some_and(|base| base.root == "esp") {
                address.displacement += i64::from(bytes);
            }
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
        Location::Register { .. } => {
            effects.push(adjust_stack_pointer(BinaryOp::Add, bytes as u64));
        }
    }
    effects.push(write(destination, read(stack_memory("esp", bits, 0))));
    Some(effects)
}

fn lift_leave() -> Vec<Effect> {
    x86_core::leave(full_register("ebp"), full_register("esp"))
}

fn adjust_stack_pointer(op: BinaryOp, bytes: u64) -> Effect {
    let stack_pointer = Location::Register {
        slice: full_register("esp"),
    };
    write(
        stack_pointer.clone(),
        binary_constant(op, read(stack_pointer), bytes, 32),
    )
}

fn stack_memory(base: &str, bits: u16, displacement: i64) -> Location {
    Location::Memory {
        address: EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            base: Some(full_register(base)),
            index: None,
            index_signed: false,
            scale: 1,
            displacement,
            address_bits: 32,
            linear_bits: None,
            absolute: None,
        }),
        bits,
    }
}

fn write(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

fn direct_target(instruction: &Instruction) -> ControlTarget {
    ControlTarget::Direct {
        address: instruction.near_branch_target(),
    }
}

#[derive(Clone, Copy)]
struct Operands<'a> {
    instruction: &'a Instruction,
    model_segments: bool,
}

impl Operands<'_> {
    fn value(self, operand: u32, bits: u16) -> Option<Value> {
        match self.location(operand) {
            Some(location) => (location_bits(&location) == bits).then(|| read(location)),
            None => operand_immediate(self.instruction, operand, bits),
        }
    }

    fn location(self, operand: u32) -> Option<Location> {
        let instruction = self.instruction;
        match instruction.op_kind(operand) {
            OpKind::Register => Some(Location::Register {
                slice: register_slice(instruction.op_register(operand))?,
            }),
            OpKind::Memory => {
                let address = self.address()?;
                let bits = instruction.memory_size().size().checked_mul(8)?;
                if !matches!(bits, 8 | 16 | 32) {
                    return None;
                }
                Some(Location::Memory {
                    address,
                    bits: bits as u16,
                })
            }
            _ => None,
        }
    }

    /// The address of the operand in memory.
    fn address(self) -> Option<EffectiveAddress> {
        let segment = match self.instruction.segment_prefix() {
            Register::FS if self.model_segments => Some("fs"),
            Register::GS if self.model_segments => Some("gs"),
            Register::FS | Register::GS => return None,
            _ => None,
        };
        effective_address(self.instruction, segment)
    }
}

fn effective_address(instruction: &Instruction, segment: Option<&str>) -> Option<EffectiveAddress> {
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let index = match instruction.memory_index() {
        Register::None => None,
        register => Some(register_slice(register)?),
    };
    let raw_displacement = instruction.memory_displacement32();
    let (address_bits, displacement, absolute) = match base.as_ref().or(index.as_ref()) {
        Some(register) if register.bits == 16 => (16, i64::from(raw_displacement as i16), None),
        Some(register) if register.bits == 32 => (32, i64::from(raw_displacement as i32), None),
        Some(_) => return None,
        None => match instruction.memory_displ_size() {
            2 => (16, 0, Some(u64::from(raw_displacement as u16))),
            4 => (32, 0, Some(u64::from(raw_displacement))),
            _ => return None,
        },
    };
    Some(EffectiveAddress::from(EffectiveAddressParts {
        segment: segment.map(str::to_owned),
        base,
        index,
        index_signed: false,
        scale: instruction.memory_index_scale(),
        displacement,
        address_bits,
        linear_bits: segment.map(|_| 32),
        absolute,
    }))
}

fn register_slice(register: Register) -> Option<RegisterSlice> {
    let root = match register.full_register32() {
        Register::EAX => "eax",
        Register::ECX => "ecx",
        Register::EDX => "edx",
        Register::EBX => "ebx",
        Register::ESP => "esp",
        Register::EBP => "ebp",
        Register::ESI => "esi",
        Register::EDI => "edi",
        _ => return None,
    };
    let bits = (register.size() * 8) as u8;
    if !matches!(bits, 8 | 16 | 32) {
        return None;
    }
    let low_bit = if matches!(
        register,
        Register::AH | Register::CH | Register::DH | Register::BH
    ) {
        8
    } else {
        0
    };
    Some(RegisterSlice {
        root: root.into(),
        low_bit,
        bits,
    })
}

fn full_register(root: &str) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: 32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lift_hex(bytes: &str) -> InstructionIr {
        lift_hex_for_schema(bytes, I386_INTEGER_IR_SCHEMA_VERSION)
    }

    fn lift_hex_for_schema(bytes: &str, schema_version: u32) -> InstructionIr {
        lift_record(
            &InstructionRecord {
                address: 0x401000,
                size: (bytes.len() / 2) as u32,
                bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                jump_table: None,
                go_call: None,
                thumb_it: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
            schema_version,
        )
    }

    #[test]
    fn exchanges_byte_aliases_with_one_root_write_in_the_new_profile() {
        let exchanged = lift_hex("86e0");
        assert_eq!(exchanged.status, LiftStatus::Exact);
        assert!(matches!(
            exchanged.effects.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice },
                value: Value::ByteSwap { bits: 16, lane_bits: 16, .. },
                zero_extend_upper: false,
            }] if slice.root == "eax" && slice.low_bit == 0 && slice.bits == 16
        ));
        let old = lift_hex_for_schema("86e0", crate::ir::I386_IR_SCHEMA_VERSION);
        assert_eq!(old.status, LiftStatus::Opaque);
        assert_eq!(lift_hex("8708").status, LiftStatus::Opaque);
    }

    #[test]
    fn uses_legacy_register_roots_and_preserves_partial_slices() {
        let byte = lift_hex("b47f");
        let word = lift_hex("66b83412");
        let dword = lift_hex("b834120000");
        for (instruction, low_bit, bits) in [(byte, 8, 8), (word, 0, 16), (dword, 0, 32)] {
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::Write {
                    destination: Location::Register { slice },
                    zero_extend_upper: false,
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            assert_eq!(
                (slice.root.as_str(), slice.low_bit, slice.bits),
                ("eax", low_bit, bits)
            );
        }
    }

    #[test]
    fn addresses_wrap_at_the_decoded_width_and_pop_uses_incremented_esp() {
        let absolute = lift_hex("67a134f2");
        let [
            Effect::Write {
                value: Value::Read { location },
                ..
            },
        ] = absolute.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", absolute.effects);
        };
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address.address_bits, 16);
        assert_eq!(address.absolute, Some(0xf234));

        let popped = lift_hex("8f4424fc");
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
            Effect::Write {
                destination:
                    Location::Memory {
                        address: destination,
                        ..
                    },
                value: Value::Read { location },
                ..
            },
        ] = popped.effects.as_slice()
        else {
            panic!("unexpected effects: {:?}", popped.effects);
        };
        assert_eq!(slice.root, "esp");
        let Location::Memory { address, .. } = location.as_ref() else {
            panic!("unexpected operand: {location:?}");
        };
        assert_eq!(address, destination);
        assert_eq!(destination.displacement, 0);
        assert_eq!(destination.address_bits, 32);
    }

    #[test]
    fn keeps_unmodeled_control_and_segment_effects_explicit() {
        assert_eq!(lift_hex("e800000000").status, LiftStatus::Partial);
        assert_eq!(lift_hex("c20c00").status, LiftStatus::Exact);
        assert!(matches!(
            lift_hex("c20c00").effects.as_slice(),
            [Effect::Return {
                stack_pop_bytes: 12
            }]
        ));
        for bytes in [
            "66c3",
            "cb",
            "66ff2d00000000",
            "648b0500000000",
            "e200",
            "665c",
            "90909090909090909090909090909090",
        ] {
            assert_eq!(lift_hex(bytes).status, LiftStatus::Opaque, "{bytes}");
        }
    }

    #[test]
    fn segmented_operands_preserve_offset_width_and_linear_width() {
        for (bytes, segment, address_bits, absolute, base, index, displacement) in [
            ("64a130000000", "fs", 32, Some(0x30), None, None, 0),
            ("6567a134f2", "gs", 16, Some(0xf234), None, None, 0),
            ("64678b40fc", "fs", 16, None, Some("ebx"), Some("esi"), -4),
            ("658b4488fc", "gs", 32, None, Some("eax"), Some("ecx"), -4),
        ] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.bytes, bytes);
            assert_eq!(instruction.status, LiftStatus::Exact);
            let [
                Effect::Write {
                    value: Value::Read { location },
                    ..
                },
            ] = instruction.effects.as_slice()
            else {
                panic!("unexpected effects: {:?}", instruction.effects);
            };
            let Location::Memory { address, bits: 32 } = location.as_ref() else {
                panic!("unexpected operand: {location:?}");
            };
            assert_eq!(address.segment.as_deref(), Some(segment));
            assert_eq!(address.address_bits, address_bits);
            assert_eq!(address.linear_bits, Some(32));
            assert_eq!(address.absolute, absolute);
            assert_eq!(address.displacement, displacement);
            assert_eq!(address.base.as_ref().map(|reg| reg.root.as_str()), base);
            assert_eq!(address.index.as_ref().map(|reg| reg.root.as_str()), index);
            for version in crate::ir::I386_IR_SCHEMA_VERSION..I386_SEGMENT_IR_SCHEMA_VERSION {
                let old = lift_hex_for_schema(bytes, version);
                assert_eq!(old.status, LiftStatus::Opaque);
                assert!(matches!(
                    old.effects.as_slice(),
                    [Effect::Opaque { reason }]
                        if reason == "instruction or operand form is not modeled for 32-bit x86"
                ));
            }
        }
    }

    #[test]
    fn applies_segment_only_to_the_explicit_push_or_pop_operand() {
        let push = lift_hex_for_schema("64ff3424", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(push.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Memory { address: stack, .. },
                value: Value::Read { location },
                ..
            },
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
        ] = push.effects.as_slice()
        else {
            panic!("unexpected push effects: {:?}", push.effects);
        };
        let Location::Memory {
            address: source, ..
        } = location.as_ref()
        else {
            panic!("unexpected push source: {location:?}");
        };
        assert_eq!(slice.root, "esp");
        assert_eq!(stack.segment, None);
        assert_eq!(stack.displacement, -4);
        assert_eq!(source.segment.as_deref(), Some("fs"));
        assert_eq!(source.displacement, 0);

        let pop = lift_hex_for_schema("658f4424fc", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(pop.status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination: Location::Register { slice },
                ..
            },
            Effect::Write {
                destination:
                    Location::Memory {
                        address: destination,
                        ..
                    },
                value: Value::Read { location },
                ..
            },
        ] = pop.effects.as_slice()
        else {
            panic!("unexpected pop effects: {:?}", pop.effects);
        };
        let Location::Memory { address: stack, .. } = location.as_ref() else {
            panic!("unexpected pop source: {location:?}");
        };
        assert_eq!(slice.root, "esp");
        assert_eq!(stack.segment, None);
        assert_eq!(stack.displacement, 0);
        assert_eq!(destination.segment.as_deref(), Some("gs"));
        assert_eq!(destination.displacement, 0);
    }

    #[test]
    fn segment_prefix_does_not_change_lea_or_enable_unsupported_effects() {
        let lea = lift_hex_for_schema("64678d40fc", I386_SEGMENT_IR_SCHEMA_VERSION);
        assert_eq!(lea.status, LiftStatus::Exact);
        assert!(matches!(
            lea.effects.as_slice(),
            [Effect::Write { value: Value::Address { address, .. }, .. }]
                if address.segment.is_none() && address.linear_bits.is_none()
                    && address.address_bits == 16 && address.displacement == -4
        ));

        for bytes in ["648e20", "64a4", "64f0ff00", "648700", "64d320"] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.status, LiftStatus::Opaque, "{bytes}");
        }
        for bytes in ["64ff20", "641110", "64d128", "640f9400", "650f4400"] {
            let instruction = lift_hex_for_schema(bytes, I386_SEGMENT_IR_SCHEMA_VERSION);
            assert_eq!(instruction.status, LiftStatus::Exact, "{bytes}");
        }
        let branch = lift_hex("64ff20");
        assert!(matches!(
            branch.effects.as_slice(),
            [Effect::Opaque { reason }] if reason == "branch target is not modeled"
        ));
    }
    #[test]
    fn x87_memory_loads_and_stores_convert_float_and_double() {
        // fld dword ptr [ebp-0x10]
        let load_float = lift_hex_for_schema("d945f0", I386_ABI_IR_SCHEMA_VERSION);
        assert_eq!(load_float.status, LiftStatus::Exact);
        assert!(matches!(
            load_float.effects.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice },
                value: Value::X86FloatConvert {
                    from_bits: 32,
                    to_bits: 64,
                    ..
                },
                ..
            }] if slice.root == "st0"
        ));
        // fld qword ptr [ebp-0x10]
        let load_double = lift_hex_for_schema("dd45f0", I386_ABI_IR_SCHEMA_VERSION);
        assert_eq!(load_double.status, LiftStatus::Exact);
        assert!(matches!(
            load_double.effects.as_slice(),
            [Effect::Write {
                destination: Location::Register { slice },
                value: Value::Read { .. },
                ..
            }] if slice.root == "st0"
        ));
        // fstp dword ptr [ebp-0x10]
        let store_float = lift_hex_for_schema("d95df0", I386_ABI_IR_SCHEMA_VERSION);
        assert_eq!(store_float.status, LiftStatus::Exact);
        assert!(matches!(
            store_float.effects.as_slice(),
            [Effect::Write {
                destination: Location::Memory { .. },
                value: Value::X86FloatConvert {
                    from_bits: 64,
                    to_bits: 32,
                    ..
                },
                ..
            }]
        ));
        // fstp qword ptr [ebp-0x10]
        let store_double = lift_hex_for_schema("dd5df0", I386_ABI_IR_SCHEMA_VERSION);
        assert_eq!(store_double.status, LiftStatus::Exact);
        assert!(matches!(
            store_double.effects.as_slice(),
            [Effect::Write {
                destination: Location::Memory { .. },
                value: Value::Read { .. },
                ..
            }]
        ));
    }
}
