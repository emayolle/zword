//! VEX/EVEX-encoded AVX operations on the low 128 bits and the high 128
//! bits of YMM registers. Each YMM register is tracked as two 128-bit roots:
//! `xmmN` holds bits 127:0 and `ymmN` holds bits 255:128. A VEX/EVEX 128-bit
//! write clears `ymmN`, and a 256-bit write writes both roots. Masked EVEX
//! and 512-bit operations remain bounded opaque effects.

use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register};

use super::{
    BinaryOp, Effect, EffectiveAddress, LiftStatus, Location, PackedFloatFusedOp, PackedFloatOp,
    RegisterSlice, Value, X86FloatOp, binary, effective_address_with_absolute, read,
    register_slice_for, zero_extends,
};

const HALF_BITS: u16 = 128;
const HALF_BITS_U8: u8 = 128;

pub(super) fn lift(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if !matches!(
        instruction.encoding(),
        EncodingKind::VEX | EncodingKind::EVEX
    ) {
        return None;
    }
    // EVEX masking changes which lanes are written; leave it opaque.
    if instruction.encoding() == EncodingKind::EVEX && instruction.has_op_mask() {
        return None;
    }
    use Mnemonic::*;
    match instruction.mnemonic() {
        // Data movement.
        Vmovaps | Vmovupd | Vmovdqa | Vmovdqu => move_vector(instruction),
        Vmovsd => scalar_move(instruction, 64, false),
        Vmovss => scalar_move(instruction, 32, false),
        Vmovd => scalar_move(instruction, 32, true),
        Vmovq => scalar_move(instruction, 64, true),
        Vzeroupper => Some((LiftStatus::Exact, clear_upper_roots())),
        Vzeroall => Some((LiftStatus::Exact, clear_all_roots())),
        // Packed logic.
        Vxorps | Vxorpd => packed_logic(instruction, BinaryOp::Xor),
        Vandps | Vandpd => packed_logic(instruction, BinaryOp::And),
        Vorps | Vorpd => packed_logic(instruction, BinaryOp::Or),
        // Packed floating-point arithmetic (ps = 32-bit lanes, pd = 64-bit).
        Vaddps | Vaddpd => packed_float(instruction, PackedFloatOp::Add),
        Vsubps | Vsubpd => packed_float(instruction, PackedFloatOp::Subtract),
        Vmulps | Vmulpd => packed_float(instruction, PackedFloatOp::Multiply),
        Vdivps | Vdivpd => packed_float(instruction, PackedFloatOp::Divide),
        Vminps | Vminpd => packed_float(instruction, PackedFloatOp::Minimum),
        Vmaxps | Vmaxpd => packed_float(instruction, PackedFloatOp::Maximum),
        // Scalar floating-point arithmetic.
        Vaddss => scalar_float(instruction, PackedFloatOp::Add, 32),
        Vaddsd => scalar_float(instruction, PackedFloatOp::Add, 64),
        Vsubss => scalar_float(instruction, PackedFloatOp::Subtract, 32),
        Vsubsd => scalar_float(instruction, PackedFloatOp::Subtract, 64),
        Vmulss => scalar_float(instruction, PackedFloatOp::Multiply, 32),
        Vmulsd => scalar_float(instruction, PackedFloatOp::Multiply, 64),
        Vdivss => scalar_float(instruction, PackedFloatOp::Divide, 32),
        Vdivsd => scalar_float(instruction, PackedFloatOp::Divide, 64),
        Vminss => scalar_float(instruction, PackedFloatOp::Minimum, 32),
        Vminsd => scalar_float(instruction, PackedFloatOp::Minimum, 64),
        Vmaxss => scalar_float(instruction, PackedFloatOp::Maximum, 32),
        Vmaxsd => scalar_float(instruction, PackedFloatOp::Maximum, 64),
        Vsqrtss => scalar_sqrt(instruction, 32),
        Vsqrtsd => scalar_sqrt(instruction, 64),
        // Packed conversions.
        Vcvtdq2pd => convert(instruction, X86FloatOp::PackedFromSigned, 64, Some(32)),
        Vcvtdq2ps => convert(instruction, X86FloatOp::PackedFromSigned, 32, Some(32)),
        Vcvtps2pd => convert(instruction, X86FloatOp::PackedWiden, 64, None),
        Vcvtpd2ps => convert(instruction, X86FloatOp::PackedNarrow, 32, None),
        Vcvtps2dq => convert(instruction, X86FloatOp::PackedToSigned, 32, Some(32)),
        Vcvtpd2dq => convert(instruction, X86FloatOp::PackedToSigned, 64, Some(32)),
        Vcvttps2dq => convert(
            instruction,
            X86FloatOp::PackedToSignedTruncate,
            32,
            Some(32),
        ),
        Vcvttpd2dq => convert(
            instruction,
            X86FloatOp::PackedToSignedTruncate,
            64,
            Some(32),
        ),
        // Broadcast a scalar lane across the destination.
        Vbroadcastsd => broadcast(instruction, 64),
        Vbroadcastss => broadcast(instruction, 32),
        // Lane rearrangements, blends, inserts and extracts.
        Vunpcklpd => unpack(instruction, 64, false),
        Vunpckhpd => unpack(instruction, 64, true),
        Vunpcklps => unpack(instruction, 32, false),
        Vunpckhps => unpack(instruction, 32, true),
        Vblendpd => blend(instruction, 64),
        Vblendps => blend(instruction, 32),
        Vinsertps => insertps(instruction),
        Vextractps => extractps(instruction),
        // Insert a 128-bit chunk into a 256-bit vector.
        Vinsertf32x4 | Vinsertf64x2 | Vinserti32x4 | Vinserti64x2 => insert128(instruction),
        // Packed fused multiply-add/subtract.
        Vfmadd132pd | Vfmadd213pd | Vfmadd231pd | Vfmadd132ps | Vfmadd213ps | Vfmadd231ps => {
            fused(instruction, PackedFloatFusedOp::MultiplyAdd)
        }
        Vfmsub132pd | Vfmsub213pd | Vfmsub231pd | Vfmsub132ps | Vfmsub213ps | Vfmsub231ps => {
            fused(instruction, PackedFloatFusedOp::MultiplySubtract)
        }
        // Packed double-precision lane permutation (256-bit only).
        Vpermpd => permpd(instruction),
        _ => None,
    }
}

fn clear_upper_roots() -> Vec<Effect> {
    (0..16).map(zero_high).collect()
}

fn clear_all_roots() -> Vec<Effect> {
    let zero = || Value::Constant {
        value: 0,
        bits: HALF_BITS,
    };
    (0..16)
        .flat_map(|number| {
            [
                whole_write(number, 0, zero()),
                whole_write(number, 1, zero()),
            ]
        })
        .collect()
}

fn register_bits(register: Register) -> Option<u16> {
    if register.number() >= 32 {
        return None;
    }
    if register.is_xmm() {
        Some(128)
    } else if register.is_ymm() {
        Some(256)
    } else {
        None
    }
}

fn root_name(number: usize, half: usize) -> String {
    if half == 0 {
        format!("xmm{number}")
    } else {
        format!("ymm{number}")
    }
}

fn whole_slice(number: usize, half: usize) -> RegisterSlice {
    RegisterSlice {
        root: root_name(number, half).into(),
        low_bit: 0,
        bits: HALF_BITS_U8,
    }
}

fn whole_read(number: usize, half: usize) -> Value {
    read(Location::Register {
        slice: whole_slice(number, half),
    })
}

fn whole_write(number: usize, half: usize, value: Value) -> Effect {
    Effect::Write {
        destination: Location::Register {
            slice: whole_slice(number, half),
        },
        value,
        zero_extend_upper: false,
    }
}

fn zero_high(number: usize) -> Effect {
    whole_write(
        number,
        1,
        Value::Constant {
            value: 0,
            bits: HALF_BITS,
        },
    )
}

fn offset_address(mut address: EffectiveAddress, offset_bits: u16) -> Option<EffectiveAddress> {
    if offset_bits == 0 {
        return Some(address.clone());
    }
    if !offset_bits.is_multiple_of(8) {
        return None;
    }
    let offset = i64::from(offset_bits / 8);
    if let Some(absolute) = address.absolute {
        let mask = if address.address_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << address.address_bits) - 1
        };
        address.absolute = Some(absolute.wrapping_add(offset as u64) & mask);
    } else {
        address.displacement = address.displacement.wrapping_add(offset);
    }
    Some(address.clone())
}

/// A vector operand of 32, 64, 128 or 256 bits: a register view whose low
/// 128 bits are `xmmN` and whose next 128 bits are `ymmN`, or memory.
#[derive(Clone)]
enum VectorOperand {
    Register {
        number: usize,
        bits: u16,
    },
    Memory {
        address: EffectiveAddress,
        bits: u16,
    },
}

impl VectorOperand {
    fn from_operand(instruction: &Instruction, index: u32, expected: Option<u16>) -> Option<Self> {
        match instruction.op_kind(index) {
            OpKind::Register => {
                let register = instruction.op_register(index);
                let bits = register_bits(register)?;
                if expected.is_some_and(|expected| expected != bits) {
                    return None;
                }
                Some(Self::Register {
                    number: register.number(),
                    bits,
                })
            }
            OpKind::Memory => {
                let bits = memory_bits(instruction, index)?;
                if expected.is_some_and(|expected| expected != bits) {
                    return None;
                }
                Some(Self::Memory {
                    address: effective_address_with_absolute(instruction, true)?,
                    bits,
                })
            }
            _ => None,
        }
    }

    fn width(&self) -> u16 {
        match self {
            Self::Register { bits, .. } | Self::Memory { bits, .. } => *bits,
        }
    }

    fn read_bits(&self, offset: u16, bits: u16) -> Option<Value> {
        if bits == 0 || !bits.is_multiple_of(8) || !offset.is_multiple_of(8) {
            return None;
        }
        if u32::from(offset) + u32::from(bits) > u32::from(self.width()) {
            return None;
        }
        match self {
            Self::Register { number, .. } => {
                let half = (offset / HALF_BITS) as usize;
                let local = offset % HALF_BITS;
                if u32::from(local) + u32::from(bits) > u32::from(HALF_BITS) {
                    return None;
                }
                Some(read(Location::Register {
                    slice: RegisterSlice {
                        root: root_name(*number, half).into(),
                        low_bit: local as u8,
                        bits: bits as u8,
                    },
                }))
            }
            Self::Memory { address, .. } => Some(read(Location::Memory {
                address: offset_address(address.clone(), offset)?,
                bits,
            })),
        }
    }

    fn lane(&self, index: u64, lane_bits: u16) -> Option<Value> {
        let offset = index.checked_mul(u64::from(lane_bits))?;
        let offset = u16::try_from(offset).ok()?;
        let value = self.read_bits(offset, lane_bits)?;
        Some(binary(
            BinaryOp::And,
            value,
            lane_mask(lane_bits),
            HALF_BITS,
        ))
    }
}

fn memory_bits(instruction: &Instruction, index: u32) -> Option<u16> {
    if instruction.op_kind(index) != OpKind::Memory {
        return None;
    }
    let bytes = instruction.memory_size().size();
    if bytes == 0 {
        return None;
    }
    u16::try_from(bytes).ok()?.checked_mul(8)
}

fn read_halves(operand: &VectorOperand, width_bits: u16) -> Option<Vec<Value>> {
    if operand.width() != width_bits || !matches!(width_bits, 128 | 256) {
        return None;
    }
    let mut values = Vec::with_capacity(usize::from(width_bits / HALF_BITS));
    let mut offset = 0u16;
    while offset < width_bits {
        values.push(operand.read_bits(offset, HALF_BITS)?);
        offset += HALF_BITS;
    }
    Some(values)
}

fn write_halves(number: usize, width: u16, values: Vec<Value>) -> Option<Vec<Effect>> {
    let expected = usize::from(width / HALF_BITS);
    if values.len() != expected {
        return None;
    }
    let mut effects: Vec<Effect> = values
        .into_iter()
        .enumerate()
        .map(|(half, value)| whole_write(number, half, value))
        .collect();
    if width == 128 {
        effects.push(zero_high(number));
    }
    Some(effects)
}

fn move_vector(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2 {
        return None;
    }
    let dest_is_register = instruction.op0_kind() == OpKind::Register
        && register_bits(instruction.op0_register()).is_some();
    if dest_is_register {
        let register = instruction.op0_register();
        let number = register.number();
        let width = register_bits(register)?;
        let source = VectorOperand::from_operand(instruction, 1, Some(width))?;
        let values = read_halves(&source, width)?;
        let effects = write_halves(number, width, values)?;
        return Some((LiftStatus::Exact, effects));
    }
    if instruction.op0_kind() != OpKind::Memory || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let register = instruction.op1_register();
    let width = register_bits(register)?;
    let source = VectorOperand::Register {
        number: register.number(),
        bits: width,
    };
    let values = read_halves(&source, width)?;
    let address = effective_address_with_absolute(instruction, true)?;
    let effects = match values.as_slice() {
        [value] => vec![Effect::Write {
            destination: Location::Memory {
                address,
                bits: HALF_BITS,
            },
            value: value.clone(),
            zero_extend_upper: false,
        }],
        [first, second] => {
            if address.segment.is_some() {
                return None;
            }
            vec![Effect::StorePair {
                address,
                element_bits: HALF_BITS,
                first: first.clone(),
                second: Box::new(second.clone()),
            }]
        }
        _ => return None,
    };
    Some((LiftStatus::Exact, effects))
}

/// A scalar (32- or 64-bit) operand of a VEX/EVEX instruction: the low bits
/// of an XMM register, a general register, or memory.
fn scalar_location(instruction: &Instruction, index: u32, bits: u8) -> Option<Location> {
    match instruction.op_kind(index) {
        OpKind::Register => {
            let register = instruction.op_register(index);
            if register.is_xmm() {
                let number = register.number();
                if number >= 32 {
                    return None;
                }
                Some(Location::Register {
                    slice: RegisterSlice {
                        root: format!("xmm{number}").into(),
                        low_bit: 0,
                        bits,
                    },
                })
            } else if register.is_vector_register() {
                None
            } else {
                let slice = register_slice_for(instruction, register)?;
                if u16::from(slice.bits) != u16::from(bits) {
                    return None;
                }
                Some(Location::Register { slice })
            }
        }
        OpKind::Memory => Some(Location::Memory {
            address: effective_address_with_absolute(instruction, true)?,
            bits: bits.into(),
        }),
        _ => None,
    }
}

fn scalar_move(
    instruction: &Instruction,
    bits: u8,
    integer: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    // VEX scalar moves with three operands merge two sources; that form is
    // left opaque rather than modeled as a plain move.
    if instruction.op_count() != 2 {
        return None;
    }
    if instruction.op0_kind() == OpKind::Register {
        let register = instruction.op0_register();
        if register.is_vector_register() && !register.is_xmm() {
            return None;
        }
    }
    let into_xmm =
        instruction.op0_kind() == OpKind::Register && instruction.op0_register().is_xmm();
    let clears_upper_xmm = into_xmm && (integer || instruction.op1_kind() == OpKind::Memory);
    let destination_bits = if clears_upper_xmm { HALF_BITS_U8 } else { bits };
    let destination = scalar_location(instruction, 0, destination_bits)?;
    let source = scalar_location(instruction, 1, bits)?;
    let source = read(source);
    let value = if clears_upper_xmm {
        Value::Extend {
            value: Box::new(source),
            bits: HALF_BITS,
            signed: false,
        }
    } else {
        source
    };
    if into_xmm {
        let number = instruction.op0_register().number();
        Some((
            LiftStatus::Exact,
            vec![
                Effect::Write {
                    destination,
                    value,
                    zero_extend_upper: false,
                },
                zero_high(number),
            ],
        ))
    } else {
        let zero_extend_gpr = zero_extends(&destination);
        Some((
            LiftStatus::Exact,
            vec![Effect::Write {
                destination,
                value,
                zero_extend_upper: zero_extend_gpr,
            }],
        ))
    }
}

fn packed_binary(
    instruction: &Instruction,
    make: impl Fn(Value, Value, u16) -> Value,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if !matches!(instruction.op_count(), 2 | 3) || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let (left_idx, right_idx) = if instruction.op_count() >= 3 {
        (1u32, 2u32)
    } else {
        (0u32, 1u32)
    };
    let left = if left_idx == 0 {
        VectorOperand::Register {
            number,
            bits: width,
        }
    } else {
        VectorOperand::from_operand(instruction, left_idx, Some(width))?
    };
    let right = VectorOperand::from_operand(instruction, right_idx, Some(width))?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let offset = half * HALF_BITS;
        let left_value = left.read_bits(offset, HALF_BITS)?;
        let right_value = right.read_bits(offset, HALF_BITS)?;
        effects.push(whole_write(
            number,
            half as usize,
            make(left_value, right_value, HALF_BITS),
        ));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

fn packed_logic(instruction: &Instruction, op: BinaryOp) -> Option<(LiftStatus, Vec<Effect>)> {
    packed_binary(instruction, |left, right, bits| {
        binary(op, left, right, bits)
    })
}

fn packed_float(instruction: &Instruction, op: PackedFloatOp) -> Option<(LiftStatus, Vec<Effect>)> {
    let lane_bits: u16 = if matches!(
        instruction.mnemonic(),
        Mnemonic::Vaddps
            | Mnemonic::Vsubps
            | Mnemonic::Vmulps
            | Mnemonic::Vdivps
            | Mnemonic::Vminps
            | Mnemonic::Vmaxps
    ) {
        32
    } else {
        64
    };
    packed_binary(instruction, |left, right, bits| Value::PackedFloat {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
        lane_bits,
    })
}

fn scalar_float(
    instruction: &Instruction,
    op: PackedFloatOp,
    bits: u8,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if !matches!(instruction.op_count(), 2 | 3) || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_xmm() || destination.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let (left_idx, source_idx) = if instruction.op_count() >= 3 {
        (1u32, 2u32)
    } else {
        (0u32, 1u32)
    };
    let left_register = if left_idx == 0 {
        destination
    } else {
        if instruction.op_kind(left_idx) != OpKind::Register {
            return None;
        }
        let register = instruction.op_register(left_idx);
        if !register.is_xmm() || register.number() >= 32 {
            return None;
        }
        register
    };
    let left = scalar_location(instruction, left_idx, bits)?;
    let source = scalar_location(instruction, source_idx, bits)?;
    let left_full = whole_read(left_register.number(), 0);
    let low = Value::PackedFloat {
        op,
        left: Box::new(read(left)),
        right: Box::new(read(source)),
        bits: bits.into(),
        lane_bits: bits.into(),
    };
    let shift = Value::Constant {
        value: u64::from(bits),
        bits: HALF_BITS,
    };
    let preserved = binary(
        BinaryOp::ShiftRight,
        binary(BinaryOp::ShiftLeft, left_full, shift.clone(), HALF_BITS),
        shift,
        HALF_BITS,
    );
    let value = binary(BinaryOp::Or, preserved, low, HALF_BITS);
    Some((
        LiftStatus::Exact,
        vec![whole_write(number, 0, value), zero_high(number)],
    ))
}

fn scalar_sqrt(instruction: &Instruction, bits: u8) -> Option<(LiftStatus, Vec<Effect>)> {
    if !matches!(instruction.op_count(), 2 | 3) || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_xmm() || destination.number() >= 32 {
        return None;
    }
    let source_idx = if instruction.op_count() >= 3 {
        2u32
    } else {
        1u32
    };
    if instruction.op_count() >= 3 {
        if instruction.op1_kind() != OpKind::Register || instruction.op1_register() != destination {
            return None;
        }
    }
    let source = scalar_location(instruction, source_idx, bits)?;
    let number = destination.number();
    Some((
        LiftStatus::Exact,
        vec![
            Effect::X86Float {
                op: X86FloatOp::SquareRoot,
                bits: bits.into(),
                integer_bits: None,
                register: whole_slice(number, 0),
                source: read(source),
            },
            zero_high(number),
        ],
    ))
}

fn convert(
    instruction: &Instruction,
    op: X86FloatOp,
    bits: u8,
    integer_bits: Option<u8>,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !(destination.is_xmm() || destination.is_ymm()) || destination.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let destination_width = if destination.is_ymm() { 256u16 } else { 128u16 };
    let source = VectorOperand::from_operand(instruction, 1, None)?;
    let source_bits = op.source_bits(bits.into(), integer_bits.map(u16::from))?;
    let narrow = matches!(op, X86FloatOp::PackedNarrow)
        || (matches!(
            op,
            X86FloatOp::PackedToSigned | X86FloatOp::PackedToSignedTruncate
        ) && bits == 64);
    let integer_bits = integer_bits.map(u16::from);
    if destination_width == 256 {
        // Write the high half first: a 128-bit source root can also be the
        // low destination root (vcvtps2pd ymm0, xmm0), and the high effect
        // must read the source before the low effect overwrites it.
        let mut effects = Vec::with_capacity(2);
        for half in (0..2usize).rev() {
            let offset = u16::try_from(half).ok()?.checked_mul(source_bits)?;
            let chunk = source.read_bits(offset, source_bits)?;
            effects.push(Effect::X86Float {
                op,
                bits: bits.into(),
                integer_bits,
                register: whole_slice(number, half),
                source: chunk,
            });
        }
        return Some((LiftStatus::Exact, effects));
    }
    if narrow && source.width() > source_bits {
        let low = source.read_bits(0, source_bits)?;
        let high = source.read_bits(source_bits, source_bits)?;
        let value = Value::PackedFloatConvert {
            op,
            bits: bits.into(),
            low: Box::new(low),
            high: Box::new(high),
        };
        return Some((
            LiftStatus::Exact,
            vec![whole_write(number, 0, value), zero_high(number)],
        ));
    }
    let chunk = source.read_bits(0, source_bits)?;
    Some((
        LiftStatus::Exact,
        vec![
            Effect::X86Float {
                op,
                bits: bits.into(),
                integer_bits,
                register: whole_slice(number, 0),
                source: chunk,
            },
            zero_high(number),
        ],
    ))
}

fn broadcast(instruction: &Instruction, lane_bits: u8) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let source = VectorOperand::from_operand(instruction, 1, None)?;
    let lane = source.read_bits(0, lane_bits.into())?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let value = Value::RepeatLane {
            value: Box::new(lane.clone()),
            bits: HALF_BITS,
            lane_bits: lane_bits.into(),
        };
        effects.push(whole_write(number, half as usize, value));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

/// The value whose lane `i` is lane `picks[i].1` of `picks[i].0`.
fn gather(picks: &[(&VectorOperand, u64)], lane_bits: u16) -> Option<Value> {
    let mut terms = Vec::with_capacity(picks.len());
    for (position, (operand, index)) in picks.iter().enumerate() {
        let lane = operand.lane(*index, lane_bits)?;
        let term = if position == 0 {
            lane
        } else {
            binary(
                BinaryOp::ShiftLeft,
                lane,
                constant((position as u64) * u64::from(lane_bits)),
                HALF_BITS,
            )
        };
        terms.push(term);
    }
    Some(or_all(terms))
}

/// Interleave the low or high lanes of the two sources within each 128-bit
/// lane, first source lane first.
fn unpack(
    instruction: &Instruction,
    lane_bits: u16,
    high: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let left = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let right = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let lanes_per_half = HALF_BITS / lane_bits;
    let half_lanes = lanes_per_half / 2;
    let first = if high { half_lanes } else { 0 };
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for index in 0..halves {
        let base = u64::from(index) * u64::from(lanes_per_half);
        let mut picks = Vec::with_capacity(2 * usize::from(half_lanes));
        for k in 0..half_lanes {
            let global = base + u64::from(first + k);
            picks.push((&left, global));
            picks.push((&right, global));
        }
        let value = gather(&picks, lane_bits)?;
        effects.push(whole_write(number, index as usize, value));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

/// VBLENDPD/VBLENDPS: choose each lane from the second source when its
/// immediate bit is one and from the first source otherwise.
fn blend(instruction: &Instruction, lane_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let left = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let right = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let imm = immediate(instruction, 3)?;
    let lanes_per_half = HALF_BITS / lane_bits;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for index in 0..halves {
        let base = u64::from(index) * u64::from(lanes_per_half);
        let picks = (0..u64::from(lanes_per_half))
            .map(|lane| {
                let global = base + lane;
                let source = if (imm >> global) & 1 == 0 {
                    &left
                } else {
                    &right
                };
                (source, global)
            })
            .collect::<Vec<_>>();
        let value = gather(&picks, lane_bits)?;
        effects.push(whole_write(number, index as usize, value));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

/// VINSERTPS: copy the first source, insert one 32-bit lane chosen by
/// imm8[7:6] and imm8[5:4], then clear the lanes its zero mask names.
fn insertps(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4
        || instruction.op0_kind() != OpKind::Register
        || instruction.op1_kind() != OpKind::Register
    {
        return None;
    }
    let destination = instruction.op0_register();
    let source1 = instruction.op1_register();
    if !destination.is_xmm() || !source1.is_xmm() {
        return None;
    }
    if destination.number() >= 32 || source1.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let imm = immediate(instruction, 3)?;
    let source_lane = (imm >> 6) & 3;
    let destination_lane = (imm >> 4) & 3;
    let zero_mask = imm & 0xF;
    let source = match instruction.op_kind(2) {
        OpKind::Register => {
            let register = instruction.op2_register();
            if !register.is_xmm() || register.number() >= 32 {
                return None;
            }
            read(Location::Register {
                slice: RegisterSlice {
                    root: format!("xmm{}", register.number()).into(),
                    low_bit: (source_lane * 32) as u8,
                    bits: 32,
                },
            })
        }
        OpKind::Memory => read(Location::Memory {
            address: effective_address_with_absolute(instruction, true)?,
            bits: 32,
        }),
        _ => return None,
    };
    let source = Value::Extend {
        value: Box::new(source),
        bits: HALF_BITS,
        signed: false,
    };
    let base = VectorOperand::Register {
        number: source1.number(),
        bits: 128,
    };
    let mut terms = Vec::with_capacity(4);
    for lane in 0..4u64 {
        let value = if zero_mask & (1 << lane) != 0 {
            constant(0)
        } else if lane == destination_lane {
            source.clone()
        } else {
            base.lane(lane, 32)?
        };
        let term = if lane == 0 {
            value
        } else {
            binary(BinaryOp::ShiftLeft, value, constant(lane * 32), HALF_BITS)
        };
        terms.push(term);
    }
    Some((
        LiftStatus::Exact,
        vec![whole_write(number, 0, or_all(terms)), zero_high(number)],
    ))
}

/// VEXTRACTPS: store one 32-bit lane of a source XMM register to a
/// general register (zero-extended) or memory.
fn extractps(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let source = instruction.op1_register();
    if !source.is_xmm() || source.number() >= 32 {
        return None;
    }
    let number = source.number();
    let imm = immediate(instruction, 2)?;
    let lane = imm & 3;
    let value = read(Location::Register {
        slice: RegisterSlice {
            root: format!("xmm{number}").into(),
            low_bit: (lane * 32) as u8,
            bits: 32,
        },
    });
    let effect = match instruction.op0_kind() {
        OpKind::Register => {
            let slice = register_slice_for(instruction, instruction.op0_register())?;
            let destination = Location::Register { slice };
            let bits = match &destination {
                Location::Register { slice } => u16::from(slice.bits),
                Location::Memory { .. } => return None,
            };
            if bits < 32 {
                return None;
            }
            let value = if bits > 32 {
                Value::Extend {
                    value: Box::new(value),
                    bits,
                    signed: false,
                }
            } else {
                value
            };
            let zero_extend_upper = zero_extends(&destination);
            Effect::Write {
                destination,
                value,
                zero_extend_upper,
            }
        }
        OpKind::Memory => Effect::Write {
            destination: Location::Memory {
                address: effective_address_with_absolute(instruction, true)?,
                bits: 32,
            },
            value,
            zero_extend_upper: false,
        },
        _ => return None,
    };
    Some((LiftStatus::Exact, vec![effect]))
}

fn insert128(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_ymm() || destination.number() >= 32 {
        return None;
    }
    if instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let source1_register = instruction.op1_register();
    if !source1_register.is_ymm() || source1_register.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let source1 = VectorOperand::Register {
        number: source1_register.number(),
        bits: 256,
    };
    let source2 = VectorOperand::from_operand(instruction, 2, Some(128))?;
    let chunk = source2.read_bits(0, HALF_BITS)?;
    let imm = immediate(instruction, 3)?;
    let lane = imm & 3;
    if lane > 1 {
        return None;
    }
    let low = if lane == 0 {
        chunk.clone()
    } else {
        source1.read_bits(0, HALF_BITS)?
    };
    let high = if lane == 1 {
        chunk
    } else {
        source1.read_bits(HALF_BITS, HALF_BITS)?
    };
    Some((
        LiftStatus::Exact,
        vec![whole_write(number, 0, low), whole_write(number, 1, high)],
    ))
}

fn fused(instruction: &Instruction, op: PackedFloatFusedOp) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    use Mnemonic::*;
    let (lane_bits, left_role, right_role, addend_role) = match instruction.mnemonic() {
        Vfmadd132pd | Vfmsub132pd => (64, Role::Destination, Role::Source2, Role::Source1),
        Vfmadd213pd | Vfmsub213pd => (64, Role::Destination, Role::Source1, Role::Source2),
        Vfmadd231pd | Vfmsub231pd => (64, Role::Source1, Role::Source2, Role::Destination),
        Vfmadd132ps | Vfmsub132ps => (32, Role::Destination, Role::Source2, Role::Source1),
        Vfmadd213ps | Vfmsub213ps => (32, Role::Destination, Role::Source1, Role::Source2),
        Vfmadd231ps | Vfmsub231ps => (32, Role::Source1, Role::Source2, Role::Destination),
        _ => return None,
    };
    let destination_operand = VectorOperand::Register {
        number,
        bits: width,
    };
    let source1 = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let source2 = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let offset = half * HALF_BITS;
        let read_role = |role: Role| -> Option<Value> {
            let operand = match role {
                Role::Destination => &destination_operand,
                Role::Source1 => &source1,
                Role::Source2 => &source2,
            };
            operand.read_bits(offset, HALF_BITS)
        };
        let value = Value::PackedFloatFused {
            op,
            left: Box::new(read_role(left_role)?),
            right: Box::new(read_role(right_role)?),
            addend: Box::new(read_role(addend_role)?),
            bits: HALF_BITS,
            lane_bits,
        };
        effects.push(whole_write(number, half as usize, value));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

fn permpd(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    if register_bits(destination)? != 256 {
        return None;
    }
    let source = VectorOperand::from_operand(instruction, 1, Some(256))?;
    let imm = immediate(instruction, 2)?;
    let mut effects = Vec::with_capacity(2);
    for half in 0..2usize {
        let mut terms = Vec::with_capacity(2);
        for lane in 0..2u64 {
            let position = (half as u64) * 2 + lane;
            let index = (imm >> (2 * position)) & 3;
            let value = source.lane(index, 64)?;
            let term = if lane == 0 {
                value
            } else {
                binary(BinaryOp::ShiftLeft, value, constant(lane * 64), HALF_BITS)
            };
            terms.push(term);
        }
        effects.push(whole_write(number, half, or_all(terms)));
    }
    Some((LiftStatus::Exact, effects))
}

#[derive(Clone, Copy)]
enum Role {
    Destination,
    Source1,
    Source2,
}

fn or_all(mut terms: Vec<Value>) -> Value {
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        let mut iter = terms.into_iter();
        while let Some(left) = iter.next() {
            next.push(match iter.next() {
                Some(right) => binary(BinaryOp::Or, left, right, HALF_BITS),
                None => left,
            });
        }
        terms = next;
    }
    terms.pop().unwrap_or_else(|| constant(0))
}

fn constant(value: u64) -> Value {
    Value::Constant {
        value,
        bits: HALF_BITS,
    }
}

fn lane_mask(lane_bits: u16) -> Value {
    if lane_bits >= 64 {
        constant(u64::MAX)
    } else {
        constant((1u64 << lane_bits) - 1)
    }
}

fn immediate(instruction: &Instruction, operand: u32) -> Option<u64> {
    (instruction.op_kind(operand) == OpKind::Immediate8)
        .then(|| u64::from(instruction.immediate8()))
}

#[cfg(test)]
mod tests {
    use super::super::{
        FunctionIr, InstructionRecord, IrBlock, NATIVE_COVERAGE_IR_SCHEMA_VERSION,
        lift_record_for_schema,
    };
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};
    use crate::decompile::eval;
    use iced_x86::{Decoder, DecoderOptions};

    const SEED: u64 = 0x5eed_1234;

    fn decode(bytes: &[u8]) -> Instruction {
        let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE);
        let instruction = decoder.decode();
        assert!(!instruction.is_invalid());
        assert_eq!(instruction.len(), bytes.len());
        instruction
    }

    fn exact(bytes: &[u8]) -> Vec<Effect> {
        let (status, effects) = lift(&decode(bytes)).expect("supported AVX instruction");
        assert_eq!(status, LiftStatus::Exact);
        effects
    }

    fn record(bytes: &[u8]) -> InstructionRecord {
        InstructionRecord {
            address: 0x1000,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::smallvec![0x1000 + bytes.len() as u64],
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn run(bytes: &[u8]) -> (eval::Machine, eval::Machine) {
        let lifted = lift_record_for_schema(&record(bytes), NATIVE_COVERAGE_IR_SCHEMA_VERSION);
        assert_eq!(lifted.status, LiftStatus::Exact, "{bytes:02x?}");
        let ir = FunctionIr {
            schema_version: NATIVE_COVERAGE_IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: 0x1000,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            blocks: vec![IrBlock {
                start: 0x1000,
                successors: Vec::new(),
                instructions: vec![lifted],
            }],
            exact_count: 1,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let after = eval::run_ir(&ir, SEED, 4).expect("modeled").machine;
        (eval::Machine::new(SEED), after)
    }

    fn reg(machine: &eval::Machine, root: &str) -> u128 {
        machine.register(root).expect("known register")
    }

    fn lane(value: u128, index: u32, bits: u32) -> u128 {
        (value >> (index * bits)) & ((1u128 << bits) - 1)
    }

    fn assemble(lanes: &[u128], bits: u32) -> u128 {
        lanes
            .iter()
            .enumerate()
            .fold(0, |acc, (i, lane)| acc | (lane << (i as u32 * bits)))
    }

    #[test]
    fn vex_moves_and_packed_arithmetic_lift() {
        // vmovaps [rsp], xmm6
        exact(&[0xc5, 0xf8, 0x29, 0x34, 0x24]);
        // vxorpd xmm3, xmm3, xmm3 clears the high root.
        let effects = exact(&[0xc5, 0xe1, 0x57, 0xdb]);
        assert!(matches!(
            effects.as_slice(),
            [Effect::Write { destination: Location::Register { slice: low }, .. },
             Effect::Write { destination: Location::Register { slice: high }, value: Value::Constant { value: 0, .. }, .. }]
                if low.root == "xmm3" && high.root == "ymm3"
        ));
        // vaddpd ymm17, ymm17, ymm17 (EVEX, unmasked): both 128-bit roots.
        let effects = exact(&[0x62, 0xa1, 0xf5, 0x20, 0x58, 0xc9]);
        assert!(matches!(
            effects.as_slice(),
            [Effect::Write { destination: Location::Register { slice: low }, .. },
             Effect::Write { destination: Location::Register { slice: high }, .. }]
                if low.root == "xmm17" && low.bits == 128
                    && high.root == "ymm17" && high.bits == 128
        ));
        // vsubpd ymm16, ymm2, ymm6 (EVEX)
        exact(&[0x62, 0xe1, 0xed, 0x28, 0x5c, 0xc6]);
        // vmovupd [rcx], ymm0 stores both halves as one StorePair.
        let effects = exact(&[0xc5, 0xfd, 0x11, 0x01]);
        assert!(matches!(
            effects.as_slice(),
            [Effect::StorePair {
                element_bits: 128,
                ..
            }]
        ));
    }

    #[test]
    fn vex_conversions_and_broadcast_lift() {
        // vcvtps2pd ymm0, xmm0: two packed conversions, one per root. The
        // high root comes first so its source read precedes the low write.
        let effects = exact(&[0xc5, 0xfc, 0x5a, 0xc0]);
        assert!(matches!(
            effects.as_slice(),
            [Effect::X86Float { register: high, source: high_source, .. },
             Effect::X86Float { register: low, source: low_source, .. }]
                if high.root == "ymm0"
                    && low.root == "xmm0"
                    && matches!(high_source, Value::Read { location }
                        if matches!(location.as_ref(), Location::Register { slice }
                            if slice.root == "xmm0" && slice.low_bit == 64 && slice.bits == 64))
                    && matches!(low_source, Value::Read { location }
                        if matches!(location.as_ref(), Location::Register { slice }
                            if slice.root == "xmm0" && slice.low_bit == 0 && slice.bits == 64))
        ));
        // vbroadcastsd ymm1, qword ptr [rcx+18h] writes both halves.
        let effects = exact(&[0xc4, 0xe2, 0x7d, 0x19, 0x49, 0x18]);
        assert!(matches!(
            effects.as_slice(),
            [Effect::Write { destination: Location::Register { slice: low }, .. },
             Effect::Write { destination: Location::Register { slice: high }, .. }]
                if low.root == "xmm1" && high.root == "ymm1"
        ));
        // vzeroupper clears the high roots of ymm0 to ymm15.
        let effects = exact(&[0xc5, 0xf8, 0x77]);
        assert_eq!(effects.len(), 16);
        assert!(effects.iter().all(|effect| matches!(
            effect,
            Effect::Write {
                destination: Location::Register { slice },
                value: Value::Constant { value: 0, .. },
                ..
            } if slice.root.starts_with("ymm")
        )));
    }

    #[test]
    fn permpd_permutes_qword_lanes() {
        // vpermpd ymm18, ymm5, 0C9h (EVEX, unmasked) and ymm3, ymm2 (VEX).
        for bytes in [
            &[0x62, 0xe3, 0xfd, 0x28, 0x01, 0xd5, 0xc9][..],
            &[0xc4, 0xe3, 0xfd, 0x01, 0xda, 0xc9][..],
        ] {
            let effects = exact(bytes);
            assert_eq!(effects.len(), 2);
        }
        // A masked EVEX form stays opaque.
        assert!(lift(&decode(&[0x62, 0xe3, 0xfd, 0x29, 0x01, 0xd5, 0xc9])).is_none());
    }

    #[test]
    fn vex_lane_rearrangements_inserts_and_extracts_evaluate() {
        // vunpcklpd xmm1, xmm0, xmm2 clears the high root.
        let (before, after) = run(&[0xc5, 0xf9, 0x14, 0xca]);
        let left = reg(&before, "xmm0");
        let right = reg(&before, "xmm2");
        assert_eq!(
            reg(&after, "xmm1"),
            assemble(&[lane(left, 0, 64), lane(right, 0, 64)], 64)
        );
        assert_eq!(reg(&after, "ymm1"), 0);
        // vblendpd ymm2, ymm1, ymm3, 2: lane0 from ymm1, lane1 from ymm3;
        // the upper half uses immediate bits 2 and 3 (both zero, from ymm1).
        let (before, after) = run(&[0xc4, 0xe3, 0x75, 0x0d, 0xd3, 0x02]);
        let left = reg(&before, "xmm1");
        let right = reg(&before, "xmm3");
        assert_eq!(
            reg(&after, "xmm2"),
            assemble(&[lane(left, 0, 64), lane(right, 1, 64)], 64)
        );
        let high_left = reg(&before, "ymm1");
        assert_eq!(
            reg(&after, "ymm2"),
            assemble(&[lane(high_left, 0, 64), lane(high_left, 1, 64)], 64)
        );
        // vinsertps xmm0, xmm0, xmm2, 0x60: source lane 1 into lane 2.
        let (before, after) = run(&[0xc4, 0xe3, 0x79, 0x21, 0xc2, 0x60]);
        let base = reg(&before, "xmm0");
        let source = reg(&before, "xmm2");
        assert_eq!(
            reg(&after, "xmm0"),
            assemble(
                &[
                    lane(base, 0, 32),
                    lane(base, 1, 32),
                    lane(source, 1, 32),
                    lane(base, 3, 32),
                ],
                32
            )
        );
        assert_eq!(reg(&after, "ymm0"), 0);
        // The zero mask clears the inserted lane when it names it.
        let (before, after) = run(&[0xc4, 0xe3, 0x79, 0x21, 0xc2, 0x64]);
        let base = reg(&before, "xmm0");
        assert_eq!(
            reg(&after, "xmm0"),
            assemble(
                &[lane(base, 0, 32), lane(base, 1, 32), 0, lane(base, 3, 32)],
                32
            ),
        );
        // vinsertps xmm0, xmm0, dword ptr [rdx+8], 0x20
        let (before, after) = run(&[0xc4, 0xe3, 0x79, 0x21, 0x42, 0x08, 0x20]);
        let base = reg(&before, "xmm0");
        let address = (reg(&before, "rdx") as u64).wrapping_add(8);
        let loaded = before.load(address, 32).expect("seeded memory");
        assert_eq!(
            reg(&after, "xmm0"),
            assemble(
                &[
                    lane(base, 0, 32),
                    lane(base, 1, 32),
                    loaded,
                    lane(base, 3, 32)
                ],
                32
            ),
        );
        // vextractps dword ptr [r9+4], xmm1, 1
        let (before, after) = run(&[0xc4, 0xc3, 0x79, 0x17, 0x49, 0x04, 0x01]);
        let source = reg(&before, "xmm1");
        let address = (reg(&before, "r9") as u64).wrapping_add(4);
        assert_eq!(after.load(address, 32), Some(lane(source, 1, 32)));
        // vextractps eax, xmm1, 1 zero-extends to rax.
        let (before, after) = run(&[0xc4, 0xe3, 0x79, 0x17, 0xc8, 0x01]);
        let source = reg(&before, "xmm1");
        assert_eq!(reg(&after, "rax"), lane(source, 1, 32));
    }

    #[test]
    fn packed_fma_selects_operands_by_encoding_digits() {
        use super::super::{PackedFloatFusedOp, packed_float_fused_eval};
        // vfmsub231pd ymm17, ymm0, ymm18: dest = ymm0 * ymm18 - ymm17.
        let (before, after) = run(&[0x62, 0xa2, 0xfd, 0x28, 0xba, 0xca]);
        for (name, result) in [("xmm17", "xmm"), ("ymm17", "ymm")] {
            let expected = packed_float_fused_eval(
                PackedFloatFusedOp::MultiplySubtract,
                reg(&before, &format!("{result}0")),
                reg(&before, &format!("{result}18")),
                reg(&before, &format!("{result}17")),
                128,
                64,
            )
            .unwrap();
            assert_eq!(reg(&after, name), expected);
        }
        // vfmadd213pd ymm1, ymm16, ymm2: dest = ymm1 * ymm16 + ymm2.
        let (before, after) = run(&[0x62, 0xf2, 0xfd, 0x20, 0xa8, 0xca]);
        for (name, result) in [("xmm1", "xmm"), ("ymm1", "ymm")] {
            let expected = packed_float_fused_eval(
                PackedFloatFusedOp::MultiplyAdd,
                reg(&before, &format!("{result}1")),
                reg(&before, &format!("{result}16")),
                reg(&before, &format!("{result}2")),
                128,
                64,
            )
            .unwrap();
            assert_eq!(reg(&after, name), expected);
        }
    }

    #[test]
    fn packed_fma_rounds_each_lane_once() {
        // (1 + eps)^2 - (1 + 2 eps) = eps^2 exactly with one rounding;
        // rounding the product first would lose eps^2 and give zero.
        let eps = f64::EPSILON;
        let a = 1.0 + eps;
        let addend = -(1.0 + 2.0 * eps);
        let lane = |value: f64| u128::from(value.to_bits());
        let left = lane(a);
        let right = lane(a);
        let addend = lane(addend);
        let result = super::super::packed_float_fused_eval(
            super::super::PackedFloatFusedOp::MultiplyAdd,
            left,
            right,
            addend,
            128,
            64,
        )
        .unwrap();
        assert_eq!(result as u64, (eps * eps).to_bits());
    }

    #[test]
    fn insert_128_bit_lane_replaces_the_selected_half() {
        // vinsertf32x4 ymm4, ymm4, xmm17, 1: lane 1 replaces the high half.
        let (before, after) = run(&[0x62, 0xb3, 0x5d, 0x28, 0x18, 0xe1, 0x01]);
        assert_eq!(reg(&after, "xmm4"), reg(&before, "xmm4"));
        assert_eq!(reg(&after, "ymm4"), reg(&before, "xmm17"));
        // vinsertf32x4 ymm4, ymm4, xmm17, 0: lane 0 replaces the low half.
        let (before, after) = run(&[0x62, 0xb3, 0x5d, 0x28, 0x18, 0xe1, 0x00]);
        assert_eq!(reg(&after, "xmm4"), reg(&before, "xmm17"));
        assert_eq!(reg(&after, "ymm4"), reg(&before, "ymm4"));
    }

    #[test]
    fn vector_moves_track_both_halves_and_clear_high_roots() {
        // vmovupd ymm0, [rcx] loads each 128-bit half into its own root.
        let (before, after) = run(&[0xc5, 0xfd, 0x10, 0x01]);
        let address = reg(&before, "rcx") as u64;
        let low = before.load(address, 128).expect("seeded memory");
        let high = before
            .load(address.wrapping_add(16), 128)
            .expect("seeded memory");
        assert_eq!(reg(&after, "xmm0"), low);
        assert_eq!(reg(&after, "ymm0"), high);
        // vmovupd [rcx], ymm0 stores both halves.
        let (before, after) = run(&[0xc5, 0xfd, 0x11, 0x01]);
        let address = reg(&before, "rcx") as u64;
        assert_eq!(after.load(address, 128), Some(reg(&before, "xmm0")));
        assert_eq!(
            after.load(address.wrapping_add(16), 128),
            Some(reg(&before, "ymm0"))
        );
        // vmovsd xmm17, qword ptr [rcx] clears the upper half.
        let (before, after) = run(&[0x62, 0xe1, 0xff, 0x08, 0x10, 0x09]);
        let address = reg(&before, "rcx") as u64;
        let loaded = before.load(address, 64).expect("seeded memory");
        assert_eq!(reg(&after, "xmm17"), loaded);
        assert_eq!(reg(&after, "ymm17"), 0);
    }

    #[test]
    fn packed_operations_compute_each_half_independently() {
        use super::super::{PackedFloatOp, packed_float_eval};
        // vsubpd ymm16, ymm2, ymm6 (EVEX).
        let (before, after) = run(&[0x62, 0xe1, 0xed, 0x28, 0x5c, 0xc6]);
        for (root, half) in [("xmm16", "xmm"), ("ymm16", "ymm")] {
            let expected = packed_float_eval(
                PackedFloatOp::Subtract,
                reg(&before, &format!("{half}2")),
                reg(&before, &format!("{half}6")),
                128,
                64,
            )
            .unwrap();
            assert_eq!(reg(&after, root), expected);
        }
        // vaddpd ymm17, ymm17, ymm17.
        let (before, after) = run(&[0x62, 0xa1, 0xf5, 0x20, 0x58, 0xc9]);
        for root in ["xmm17", "ymm17"] {
            let value = reg(&before, root);
            let expected = packed_float_eval(PackedFloatOp::Add, value, value, 128, 64).unwrap();
            assert_eq!(reg(&after, root), expected);
        }
    }

    #[test]
    fn broadcast_repeats_the_lane_in_both_halves() {
        // vbroadcastsd ymm1, qword ptr [rcx+18h]
        let (before, after) = run(&[0xc4, 0xe2, 0x7d, 0x19, 0x49, 0x18]);
        let address = (reg(&before, "rcx") as u64).wrapping_add(0x18);
        let lane = before.load(address, 64).expect("seeded memory");
        let expected = lane | (lane << 64);
        assert_eq!(reg(&after, "xmm1"), expected);
        assert_eq!(reg(&after, "ymm1"), expected);
    }

    #[test]
    fn narrow_conversion_combines_both_source_halves() {
        use super::super::X86FloatOp;
        // vcvtpd2ps xmm1, ymm1: four doubles to four floats in xmm1.
        let (before, after) = run(&[0xc5, 0xfd, 0x5a, 0xc9]);
        let expected = super::super::x86_packed_convert_pair(
            X86FloatOp::PackedNarrow,
            32,
            reg(&before, "xmm1"),
            reg(&before, "ymm1"),
        )
        .unwrap();
        assert_eq!(reg(&after, "xmm1"), expected);
        assert_eq!(reg(&after, "ymm1"), 0);
    }

    #[test]
    fn permpd_selects_qword_lanes_from_the_source() {
        // vpermpd ymm3, ymm2, 0C9h: lanes [1, 2, 0, 3].
        let (before, after) = run(&[0xc4, 0xe3, 0xfd, 0x01, 0xda, 0xc9]);
        let low = reg(&before, "xmm2");
        let high = reg(&before, "ymm2");
        assert_eq!(
            reg(&after, "xmm3"),
            assemble(&[lane(low, 1, 64), lane(high, 0, 64)], 64)
        );
        assert_eq!(
            reg(&after, "ymm3"),
            assemble(&[lane(low, 0, 64), lane(high, 1, 64)], 64)
        );
        // vpermpd ymm18, ymm5, 0C9h (EVEX, unmasked).
        let (before, after) = run(&[0x62, 0xe3, 0xfd, 0x28, 0x01, 0xd5, 0xc9]);
        let low = reg(&before, "xmm5");
        let high = reg(&before, "ymm5");
        assert_eq!(
            reg(&after, "xmm18"),
            assemble(&[lane(low, 1, 64), lane(high, 0, 64)], 64)
        );
        assert_eq!(
            reg(&after, "ymm18"),
            assemble(&[lane(low, 0, 64), lane(high, 1, 64)], 64)
        );
        // vpermpd ymm2, ymm3, 0D2h: lanes [2, 0, 1, 3].
        let (before, after) = run(&[0xc4, 0xe3, 0xfd, 0x01, 0xd3, 0xd2]);
        let low = reg(&before, "xmm3");
        let high = reg(&before, "ymm3");
        assert_eq!(
            reg(&after, "xmm2"),
            assemble(&[lane(high, 0, 64), lane(low, 0, 64)], 64)
        );
        assert_eq!(
            reg(&after, "ymm2"),
            assemble(&[lane(low, 1, 64), lane(high, 1, 64)], 64)
        );
    }

    #[test]
    fn vzeroupper_clears_high_roots_and_preserves_low_roots() {
        let (before, after) = run(&[0xc5, 0xf8, 0x77]);
        for number in [0u32, 1, 15] {
            assert_eq!(
                reg(&after, &format!("xmm{number}")),
                reg(&before, &format!("xmm{number}"))
            );
            assert_eq!(reg(&after, &format!("ymm{number}")), 0);
        }
        // Registers above 15 are not cleared by VZEROUPPER.
        assert_eq!(reg(&after, "ymm16"), reg(&before, "ymm16"));
    }
}
