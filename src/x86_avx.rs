//! VEX/EVEX-encoded AVX operations on the low 128 bits of XMM registers.
//! The slice models data movement, packed/scalar floating-point arithmetic
//! and logic, lane rearrangements, conversions and FMA; masked EVEX,
//! permutations and 256-bit operations remain bounded opaque effects.

use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register};

use super::{
    BinaryOp, Effect, LiftStatus, Location, PackedFloatFusedOp, PackedFloatOp, RegisterSlice,
    Value, X86FloatOp, binary, effective_address_with_absolute, read, register_slice_for,
    zero_extends,
};

const XMM_BITS: u8 = 128;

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
        Vmovaps | Vmovupd | Vmovdqa | Vmovdqu => move_xmm(instruction, XMM_BITS),
        Vmovsd => scalar_move(instruction, 64, false),
        Vmovss => scalar_move(instruction, 32, false),
        Vmovd => scalar_move(instruction, 32, true),
        Vmovq => scalar_move(instruction, 64, true),
        Vzeroupper => Some((LiftStatus::Exact, vec![Effect::Nop])),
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
        Vaddss => scalar_float(instruction, X86FloatOp::Add, 32),
        Vaddsd => scalar_float(instruction, X86FloatOp::Add, 64),
        Vsubss => scalar_float(instruction, X86FloatOp::Subtract, 32),
        Vsubsd => scalar_float(instruction, X86FloatOp::Subtract, 64),
        Vmulss => scalar_float(instruction, X86FloatOp::Multiply, 32),
        Vmulsd => scalar_float(instruction, X86FloatOp::Multiply, 64),
        Vdivss => scalar_float(instruction, X86FloatOp::Divide, 32),
        Vdivsd => scalar_float(instruction, X86FloatOp::Divide, 64),
        Vminss => scalar_float(instruction, X86FloatOp::Minimum, 32),
        Vminsd => scalar_float(instruction, X86FloatOp::Minimum, 64),
        Vmaxss => scalar_float(instruction, X86FloatOp::Maximum, 32),
        Vmaxsd => scalar_float(instruction, X86FloatOp::Maximum, 64),
        Vsqrtss => scalar_float(instruction, X86FloatOp::SquareRoot, 32),
        Vsqrtsd => scalar_float(instruction, X86FloatOp::SquareRoot, 64),
        // Packed conversions (128-bit lane view).
        Vcvtdq2pd => packed_convert(instruction, X86FloatOp::PackedFromSigned, 64, Some(32), 64),
        Vcvtdq2ps => packed_convert(instruction, X86FloatOp::PackedFromSigned, 32, Some(32), 128),
        Vcvtps2pd => packed_convert(instruction, X86FloatOp::PackedWiden, 64, None, 64),
        Vcvtpd2ps => packed_convert(instruction, X86FloatOp::PackedNarrow, 32, None, 128),
        Vcvtps2dq => packed_convert(instruction, X86FloatOp::PackedToSigned, 32, Some(32), 128),
        Vcvtpd2dq => packed_convert(instruction, X86FloatOp::PackedToSigned, 64, Some(32), 128),
        Vcvttps2dq => packed_convert(
            instruction,
            X86FloatOp::PackedToSignedTruncate,
            32,
            Some(32),
            128,
        ),
        Vcvttpd2dq => packed_convert(
            instruction,
            X86FloatOp::PackedToSignedTruncate,
            64,
            Some(32),
            128,
        ),
        // Broadcast a scalar lane across the low 128 bits.
        Vbroadcastsd => broadcast(instruction, 64),
        Vbroadcastss => broadcast(instruction, 32),
        // Lane rearrangements, blends, inserts and extracts (low 128 bits).
        Vunpcklpd => unpack(instruction, 64, false),
        Vunpckhpd => unpack(instruction, 64, true),
        Vunpcklps => unpack(instruction, 32, false),
        Vunpckhps => unpack(instruction, 32, true),
        Vblendpd => blend(instruction, 64),
        Vblendps => blend(instruction, 32),
        Vinsertps => insertps(instruction),
        Vextractps => extractps(instruction),
        // Insert a 128-bit chunk into a 256- or 512-bit vector. Only the low
        // 128 bits are tracked: those change only when the chunk is lane 0.
        Vinsertf32x4 | Vinsertf64x2 | Vinserti32x4 | Vinserti64x2 => insert128(instruction),
        // Packed fused multiply-add/subtract (the low 128 bits of the three
        // operands).
        Vfmadd132pd | Vfmadd213pd | Vfmadd231pd | Vfmadd132ps | Vfmadd213ps | Vfmadd231ps => {
            fused(instruction, PackedFloatFusedOp::MultiplyAdd)
        }
        Vfmsub132pd | Vfmsub213pd | Vfmsub231pd | Vfmsub132ps | Vfmsub213ps | Vfmsub231ps => {
            fused(instruction, PackedFloatFusedOp::MultiplySubtract)
        }
        _ => None,
    }
}

fn move_xmm(instruction: &Instruction, bits: u8) -> Option<(LiftStatus, Vec<Effect>)> {
    // VEX move is always reg/mem or mem/reg; destination may be either side.
    let (dest_idx, src_idx) =
        if instruction.op0_kind() == OpKind::Register && is_vector(instruction.op0_register()) {
            (0u32, 1u32)
        } else {
            (1u32, 0u32)
        };
    let destination = operand(instruction, dest_idx, bits)?;
    let source = read(operand(instruction, src_idx, bits)?);
    let zero_extend_upper = zero_extends(&destination);
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination,
            value: source,
            zero_extend_upper,
        }],
    ))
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
    let into_xmm =
        instruction.op0_kind() == OpKind::Register && is_vector(instruction.op0_register());
    let clears_upper_xmm = into_xmm && (integer || instruction.op1_kind() == OpKind::Memory);
    let destination_bits = if clears_upper_xmm { XMM_BITS } else { bits };
    let destination = operand(instruction, 0, destination_bits)?;
    let source = read(operand(instruction, 1, bits)?);
    let value = if clears_upper_xmm {
        Value::Extend {
            value: Box::new(source),
            bits: XMM_BITS.into(),
            signed: false,
        }
    } else {
        source
    };
    let zero_extend_gpr = !into_xmm && zero_extends(&destination);
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination,
            value,
            zero_extend_upper: zero_extend_gpr,
        }],
    ))
}

fn packed_logic(instruction: &Instruction, op: BinaryOp) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination_reg = instruction.op0_register();
    if vector_number(destination_reg).is_none() {
        return None;
    }
    let (left_idx, right_idx) = if instruction.op_count() >= 3 {
        (1u32, 2u32)
    } else {
        (0u32, 1u32)
    };
    for idx in [left_idx, right_idx] {
        if instruction.op_kind(idx) == OpKind::Register {
            let r = instruction.op_register(idx);
            if (is_vector(r)) && r.number() >= 32 {
                return None;
            }
        }
    }
    let destination = Location::Register {
        slice: xmm(destination_reg, XMM_BITS),
    };
    let left_loc = if left_idx == 0 {
        destination.clone()
    } else {
        operand(instruction, left_idx, XMM_BITS)?
    };
    let source = operand(instruction, right_idx, XMM_BITS)?;
    let value = binary(op, read(left_loc), read(source), XMM_BITS.into());
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination,
            value,
            zero_extend_upper: false,
        }],
    ))
}

fn packed_float(instruction: &Instruction, op: PackedFloatOp) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if vector_number(destination).is_none() {
        return None;
    }
    let (left_idx, right_idx) = if instruction.op_count() >= 3 {
        (1u32, 2u32)
    } else {
        (0u32, 1u32)
    };
    for idx in [left_idx, right_idx] {
        if instruction.op_kind(idx) == OpKind::Register {
            let r = instruction.op_register(idx);
            if is_vector(r) && r.number() >= 32 {
                return None;
            }
        }
    }
    let destination_loc = Location::Register {
        slice: xmm(destination, XMM_BITS),
    };
    let left_loc = if left_idx == 0 {
        destination_loc.clone()
    } else {
        operand(instruction, left_idx, XMM_BITS)?
    };
    let source = operand(instruction, right_idx, XMM_BITS)?;
    let mn = instruction.mnemonic();
    let lane_bits: u16 = if matches!(
        mn,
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
    let value = Value::PackedFloat {
        op,
        left: Box::new(read(left_loc)),
        right: Box::new(read(source)),
        bits: XMM_BITS.into(),
        lane_bits,
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: destination_loc,
            value,
            zero_extend_upper: false,
        }],
    ))
}

fn scalar_float(
    instruction: &Instruction,
    op: X86FloatOp,
    bits: u8,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if vector_number(destination).is_none() {
        return None;
    }
    let src_idx = if instruction.op_count() >= 3 {
        2u32
    } else {
        1u32
    };
    if instruction.op_kind(src_idx) == OpKind::Register {
        let r = instruction.op_register(src_idx);
        if is_vector(r) && r.number() >= 32 {
            return None;
        }
    }
    let source = operand(instruction, src_idx, bits)?;
    Some((
        LiftStatus::Exact,
        vec![Effect::X86Float {
            op,
            bits: bits.into(),
            integer_bits: None,
            register: xmm(destination, XMM_BITS),
            source: read(source),
        }],
    ))
}

fn packed_convert(
    instruction: &Instruction,
    op: X86FloatOp,
    bits: u8,
    integer_bits: Option<u8>,
    source_bits: u8,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if vector_number(destination).is_none() {
        return None;
    }
    if instruction.op1_kind() == OpKind::Register {
        let r = instruction.op1_register();
        if is_vector(r) && r.number() >= 32 {
            return None;
        }
    }
    let source = operand(instruction, 1, source_bits)?;
    Some((
        LiftStatus::Exact,
        vec![Effect::X86Float {
            op,
            bits: bits.into(),
            integer_bits: integer_bits.map(u16::from),
            register: xmm(destination, XMM_BITS),
            source: read(source),
        }],
    ))
}

fn broadcast(instruction: &Instruction, lane_bits: u8) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if vector_number(destination).is_none() {
        return None;
    }
    if instruction.op1_kind() == OpKind::Register {
        let r = instruction.op1_register();
        if is_vector(r) && r.number() >= 32 {
            return None;
        }
    }
    let source = operand(instruction, 1, lane_bits)?;
    let value = Value::RepeatLane {
        value: Box::new(read(source)),
        bits: XMM_BITS.into(),
        lane_bits: lane_bits.into(),
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: Location::Register {
                slice: xmm(destination, XMM_BITS),
            },
            value,
            zero_extend_upper: false,
        }],
    ))
}

const XMM_WIDTH: u16 = 128;

/// A VEX/EVEX source operand seen as lanes of the low 128 bits of a vector
/// register, or of a 128-bit memory read.
enum Lanes {
    Register(Register),
    Memory(Location),
}

impl Lanes {
    fn of(instruction: &Instruction, operand: u32) -> Option<Self> {
        match instruction.op_kind(operand) {
            OpKind::Register => {
                let register = instruction.op_register(operand);
                vector_number(register)?;
                Some(Self::Register(register))
            }
            OpKind::Memory => Some(Self::Memory(Location::Memory {
                address: effective_address_with_absolute(instruction, true)?,
                bits: XMM_WIDTH,
            })),
            _ => None,
        }
    }

    /// Lane `index` of `lane_bits`, zero-extended to 128 bits.
    fn lane(&self, index: u64, lane_bits: u16) -> Option<Value> {
        let low_bit = index * u64::from(lane_bits);
        if low_bit + u64::from(lane_bits) > u64::from(XMM_WIDTH) {
            return None;
        }
        let value = match self {
            Self::Register(register) => {
                let number = vector_number(*register)?;
                read(Location::Register {
                    slice: RegisterSlice {
                        root: format!("xmm{}", number).into(),
                        low_bit: low_bit as u8,
                        bits: lane_bits as u8,
                    },
                })
            }
            Self::Memory(location) => {
                let whole = read(location.clone());
                if low_bit == 0 {
                    whole
                } else {
                    binary(BinaryOp::ShiftRight, whole, constant(low_bit), XMM_WIDTH)
                }
            }
        };
        Some(binary(
            BinaryOp::And,
            value,
            lane_mask(lane_bits),
            XMM_WIDTH,
        ))
    }
}

/// Interleave the low or high lanes of the two sources, first source lane
/// first: VPUNPCKL*/VPUNPCKH* with VEX's three-operand form.
fn unpack(
    instruction: &Instruction,
    lane_bits: u16,
    high: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 {
        return None;
    }
    let destination = vector_destination(instruction)?;
    let left = Lanes::of(instruction, 1)?;
    let right = Lanes::of(instruction, 2)?;
    let half = (XMM_WIDTH / lane_bits) / 2;
    let first = if high { half } else { 0 };
    let mut picks = Vec::with_capacity(2 * usize::from(half));
    for k in 0..half {
        picks.push((&left, u64::from(first + k)));
        picks.push((&right, u64::from(first + k)));
    }
    let value = gather(&picks, lane_bits)?;
    Some((
        LiftStatus::Exact,
        vec![write_destination(destination, value)],
    ))
}

/// VBLENDPD/VBLENDPS: choose each lane from the second source when its
/// immediate bit is one and from the first source otherwise.
fn blend(instruction: &Instruction, lane_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 {
        return None;
    }
    let destination = vector_destination(instruction)?;
    let left = Lanes::of(instruction, 1)?;
    let right = Lanes::of(instruction, 2)?;
    let imm = immediate(instruction, 3)?;
    let lanes = u64::from(XMM_WIDTH / lane_bits);
    let picks = (0..lanes)
        .map(|lane| {
            if (imm >> lane) & 1 == 0 {
                (&left, lane)
            } else {
                (&right, lane)
            }
        })
        .collect::<Vec<_>>();
    let value = gather(&picks, lane_bits)?;
    Some((
        LiftStatus::Exact,
        vec![write_destination(destination, value)],
    ))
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
    vector_number(destination)?;
    vector_number(source1)?;
    let imm = immediate(instruction, 3)?;
    let source_lane = (imm >> 6) & 3;
    let destination_lane = (imm >> 4) & 3;
    let zero_mask = imm & 0xF;
    let source = match instruction.op_kind(2) {
        OpKind::Register => {
            let register = instruction.op2_register();
            if !register.is_xmm() {
                return None;
            }
            let number = vector_number(register)?;
            read(Location::Register {
                slice: RegisterSlice {
                    root: format!("xmm{}", number).into(),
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
        bits: XMM_WIDTH,
        signed: false,
    };
    let base = Lanes::Register(source1);
    let mut terms = Vec::with_capacity(4);
    for lane in 0..4u64 {
        // The zero mask is applied after the insertion.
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
            binary(BinaryOp::ShiftLeft, value, constant(lane * 32), XMM_WIDTH)
        };
        terms.push(term);
    }
    Some((
        LiftStatus::Exact,
        vec![write_destination(destination, or_all(terms))],
    ))
}

/// VEXTRACTPS: store one 32-bit lane of a source XMM register to a
/// general register (zero-extended) or memory.
fn extractps(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let source = instruction.op1_register();
    if !source.is_xmm() {
        return None;
    }
    let number = vector_number(source)?;
    let imm = immediate(instruction, 2)?;
    let lane = imm & 3;
    let value = read(Location::Register {
        slice: RegisterSlice {
            root: format!("xmm{}", number).into(),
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

fn vector_destination(instruction: &Instruction) -> Option<Register> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let register = instruction.op0_register();
    vector_number(register)?;
    Some(register)
}

fn write_destination(register: Register, value: Value) -> Effect {
    Effect::Write {
        destination: Location::Register {
            slice: xmm(register, XMM_BITS),
        },
        value,
        zero_extend_upper: false,
    }
}

/// The value whose lane `i` is lane `picks[i].1` of `picks[i].0`.
fn gather(picks: &[(&Lanes, u64)], lane_bits: u16) -> Option<Value> {
    let mut terms = Vec::with_capacity(picks.len());
    for (position, (lanes, index)) in picks.iter().enumerate() {
        let lane = lanes.lane(*index, lane_bits)?;
        let term = if position == 0 {
            lane
        } else {
            binary(
                BinaryOp::ShiftLeft,
                lane,
                constant((position as u64) * u64::from(lane_bits)),
                XMM_WIDTH,
            )
        };
        terms.push(term);
    }
    Some(or_all(terms))
}

fn or_all(mut terms: Vec<Value>) -> Value {
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        let mut iter = terms.into_iter();
        while let Some(left) = iter.next() {
            next.push(match iter.next() {
                Some(right) => binary(BinaryOp::Or, left, right, XMM_WIDTH),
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
        bits: XMM_WIDTH,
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

fn insert128(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !(destination.is_ymm() || destination.is_zmm()) {
        return None;
    }
    vector_number(destination)?;
    let imm = immediate(instruction, 3)?;
    let lane = imm & 3;
    if destination.is_ymm() && lane > 1 {
        return None;
    }
    let value = if lane == 0 {
        read(operand(instruction, 2, XMM_BITS)?)
    } else {
        // Lane 0 keeps the low 128 bits of the first source.
        read(operand(instruction, 1, XMM_BITS)?)
    };
    Some((
        LiftStatus::Exact,
        vec![write_destination(destination, value)],
    ))
}

fn fused(instruction: &Instruction, op: PackedFloatFusedOp) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    vector_number(destination)?;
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
    let destination_loc = Location::Register {
        slice: xmm(destination, XMM_BITS),
    };
    let source1 = operand(instruction, 1, XMM_BITS)?;
    let source2 = operand(instruction, 2, XMM_BITS)?;
    let role = |role: Role| -> Location {
        match role {
            Role::Destination => destination_loc.clone(),
            Role::Source1 => source1.clone(),
            Role::Source2 => source2.clone(),
        }
    };
    let value = Value::PackedFloatFused {
        op,
        left: Box::new(read(role(left_role))),
        right: Box::new(read(role(right_role))),
        addend: Box::new(read(role(addend_role))),
        bits: XMM_WIDTH,
        lane_bits,
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: destination_loc,
            value,
            zero_extend_upper: false,
        }],
    ))
}

#[derive(Clone, Copy)]
enum Role {
    Destination,
    Source1,
    Source2,
}

fn is_vector(register: Register) -> bool {
    register.is_xmm() || register.is_ymm()
}

fn vector_number(register: Register) -> Option<usize> {
    if is_vector(register) && register.number() < 32 {
        Some(register.number())
    } else {
        None
    }
}

fn operand(instruction: &Instruction, index: u32, bits: u8) -> Option<Location> {
    match instruction.op_kind(index) {
        OpKind::Register => {
            let register = instruction.op_register(index);
            let slice = if let Some(number) = vector_number(register) {
                RegisterSlice {
                    root: format!("xmm{}", number).into(),
                    low_bit: 0,
                    bits,
                }
            } else {
                register_slice_for(instruction, register).filter(|slice| slice.bits == bits)?
            };
            Some(Location::Register { slice })
        }
        OpKind::Memory => Some(Location::Memory {
            address: effective_address_with_absolute(instruction, true)?,
            bits: bits.into(),
        }),
        _ => None,
    }
}

fn xmm(register: Register, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("xmm{}", register.number()).into(),
        low_bit: 0,
        bits,
    }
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
        // vxorpd xmm3, xmm3, xmm3
        exact(&[0xc5, 0xe1, 0x57, 0xdb]);
        // vaddpd ymm17, ymm17, ymm17 (EVEX, unmasked): the low 128 bits map
        // to the xmm17 root.
        let effects = exact(&[0x62, 0xa1, 0xf5, 0x20, 0x58, 0xc9]);
        assert!(matches!(
            effects.as_slice(),
            [Effect::Write { destination: Location::Register { slice }, .. }]
                if slice.root == "xmm17" && slice.bits == 128
        ));
        // vsubpd ymm16, ymm2, ymm6 (EVEX)
        exact(&[0x62, 0xe1, 0xed, 0x28, 0x5c, 0xc6]);
    }

    #[test]
    fn vex_conversions_and_broadcast_lift() {
        // vcvtps2pd ymm0, xmm0
        exact(&[0xc5, 0xfc, 0x5a, 0xc0]);
        // vbroadcastsd ymm1, qword ptr [rcx+18h]
        exact(&[0xc4, 0xe2, 0x7d, 0x19, 0x49, 0x18]);
        // vzeroupper
        let effects = exact(&[0xc5, 0xf8, 0x77]);
        assert!(matches!(effects.as_slice(), [Effect::Nop]));
    }

    #[test]
    fn permutations_stay_opaque() {
        // vpermpd ymm18, ymm5, 0C9h: no lane-permutation value exists yet.
        assert!(lift(&decode(&[0x62, 0xe3, 0xfd, 0x28, 0x01, 0xd5, 0xc9])).is_none());
    }

    #[test]
    fn vex_lane_rearrangements_inserts_and_extracts_evaluate() {
        // vunpcklpd xmm1, xmm0, xmm2
        let (before, after) = run(&[0xc5, 0xf9, 0x14, 0xca]);
        let left = reg(&before, "xmm0");
        let right = reg(&before, "xmm2");
        assert_eq!(
            reg(&after, "xmm1"),
            assemble(&[lane(left, 0, 64), lane(right, 0, 64)], 64)
        );
        // vblendpd ymm2, ymm1, ymm3, 2: lane0 from ymm1, lane1 from ymm3.
        let (before, after) = run(&[0xc4, 0xe3, 0x75, 0x0d, 0xd3, 0x02]);
        let left = reg(&before, "xmm1");
        let right = reg(&before, "xmm3");
        assert_eq!(
            reg(&after, "xmm2"),
            assemble(&[lane(left, 0, 64), lane(right, 1, 64)], 64)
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
        let expected = packed_float_fused_eval(
            PackedFloatFusedOp::MultiplySubtract,
            reg(&before, "xmm0"),
            reg(&before, "xmm18"),
            reg(&before, "xmm17"),
            128,
            64,
        )
        .unwrap();
        assert_eq!(reg(&after, "xmm17"), expected);
        // vfmadd213pd ymm1, ymm16, ymm2: dest = ymm1 * ymm16 + ymm2.
        let (before, after) = run(&[0x62, 0xf2, 0xfd, 0x20, 0xa8, 0xca]);
        let expected = packed_float_fused_eval(
            PackedFloatFusedOp::MultiplyAdd,
            reg(&before, "xmm1"),
            reg(&before, "xmm16"),
            reg(&before, "xmm2"),
            128,
            64,
        )
        .unwrap();
        assert_eq!(reg(&after, "xmm1"), expected);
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
    fn insert_128_bit_lane_keeps_or_replaces_low_128_bits() {
        // vinsertf32x4 ymm4, ymm4, xmm17, 1: lane 1 leaves lane 0 alone.
        let (before, after) = run(&[0x62, 0xb3, 0x5d, 0x28, 0x18, 0xe1, 0x01]);
        assert_eq!(reg(&after, "xmm4"), reg(&before, "xmm4"));
        // vinsertf32x4 ymm4, ymm4, xmm17, 0: lane 0 is replaced by xmm17.
        let (before, after) = run(&[0x62, 0xb3, 0x5d, 0x28, 0x18, 0xe1, 0x00]);
        assert_eq!(reg(&after, "xmm4"), reg(&before, "xmm17"));
    }
}
