//! VEX/EVEX-encoded AVX operations on the low 128 bits and the high 128
//! bits of YMM registers. Each YMM register is tracked as two 128-bit roots:
//! `xmmN` holds bits 127:0 and `ymmN` holds bits 255:128. A VEX/EVEX 128-bit
//! write clears `ymmN`, and a 256-bit write writes both roots. Masked EVEX
//! and 512-bit operations remain bounded opaque effects.

use iced_x86::{EncodingKind, Instruction, Mnemonic, OpKind, Register};

use super::{
    BinaryOp, Effect, EffectiveAddress, LiftStatus, Location, PackedBinaryOp, PackedFloatFusedOp,
    PackedFloatOp, RegisterSlice, Value, X86FloatOp, binary, effective_address_with_absolute, read,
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
    use Mnemonic::*;
    if instruction.encoding() == EncodingKind::EVEX && instruction.has_op_mask() {
        return match instruction.mnemonic() {
            Vmovaps | Vmovupd | Vmovapd | Vmovups | Vmovdqa | Vmovdqu | Vmovdqu8 | Vmovdqu16
            | Vmovdqu32 | Vmovdqu64 => masked_move_vector(instruction),
            Vcmpps | Vcmppd => compare_float_to_mask(instruction),
            Vpcmpeqd | Vpcmpgtd => pcmp_dispatch(
                instruction,
                if instruction.mnemonic() == Vpcmpeqd {
                    PackedBinaryOp::CompareEqual
                } else {
                    PackedBinaryOp::CompareGreaterSigned
                },
            ),
            Vgatherdps | Vpgatherdd => gather_load(instruction, 32),
            Vgatherqps => gather_load(instruction, 64),
            Vscatterdps => scatter(instruction, 32),
            Vscatterqps => scatter(instruction, 64),
            _ => None,
        };
    }
    match instruction.mnemonic() {
        // Data movement.
        Vmovaps | Vmovupd | Vmovdqa | Vmovdqu | Vmovups | Vmovdqu8 | Vmovdqu16 | Vmovdqu32
        | Vmovdqu64 => move_vector(instruction),
        Vmovsd => scalar_move(instruction, 64, false),
        Vmovss => scalar_move(instruction, 32, false),
        Vmovd => scalar_move(instruction, 32, true),
        Vmovq => scalar_move(instruction, 64, true),
        Vmovlps => scalar_store_lane(instruction, 0),
        Vmovhps => scalar_store_lane(instruction, 64),
        Vzeroupper => Some((LiftStatus::Exact, clear_upper_roots())),
        Vzeroall => Some((LiftStatus::Exact, clear_all_roots())),
        // Packed logic.
        Vxorps | Vxorpd | Vpxor | Vpxord | Vpxorq => packed_logic(instruction, BinaryOp::Xor),
        Vandps | Vandpd | Vpand => packed_logic(instruction, BinaryOp::And),
        Vorps | Vorpd | Vpor => packed_logic(instruction, BinaryOp::Or),
        Vandnps => packed_andnot(instruction),
        Vpcmpeqd => pcmp_dispatch(instruction, PackedBinaryOp::CompareEqual),
        Vpcmpgtd => pcmp_dispatch(instruction, PackedBinaryOp::CompareGreaterSigned),
        // Packed floating-point arithmetic (ps = 32-bit lanes, pd = 64-bit).
        Vaddps | Vaddpd => packed_float(instruction, PackedFloatOp::Add),
        Vsubps | Vsubpd => packed_float(instruction, PackedFloatOp::Subtract),
        Vmulps | Vmulpd => packed_float(instruction, PackedFloatOp::Multiply),
        Vdivps | Vdivpd => packed_float(instruction, PackedFloatOp::Divide),
        Vminps | Vminpd => packed_float(instruction, PackedFloatOp::Minimum),
        Vmaxps | Vmaxpd => packed_float(instruction, PackedFloatOp::Maximum),
        Vsqrtps => packed_sqrt(instruction, 32),
        Vcmpps | Vcmppd => packed_float_compare(instruction),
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
        Vbroadcasti128 => broadcast128(instruction),
        Vpbroadcastb => broadcast(instruction, 8),
        Vpbroadcastw => broadcast(instruction, 16),
        Vpbroadcastd => broadcast(instruction, 32),
        Vpbroadcastq => broadcast(instruction, 64),
        // Packed zero extension.
        Vpmovzxbd => zero_extend_lanes(instruction, 8, 32),
        Vpmovzxwd => zero_extend_lanes(instruction, 16, 32),
        Vpmovzxdq => zero_extend_lanes(instruction, 32, 64),
        Vpmovzxbw => zero_extend_lanes(instruction, 8, 16),
        // Lane rearrangements, blends, inserts and extracts.
        Vunpcklpd => unpack(instruction, 64, false),
        Vunpckhpd => unpack(instruction, 64, true),
        Vunpcklps => unpack(instruction, 32, false),
        Vunpckhps => unpack(instruction, 32, true),
        Vshufpd => shufpd(instruction),
        Vblendpd => blend(instruction, 64),
        Vblendps => blend(instruction, 32),
        Vpblendd => blend(instruction, 32),
        Vpblendw => blend(instruction, 16),
        Vinsertps => insertps(instruction),
        Vextractps => extract_lane(instruction, 32),
        Vpextrb => extract_lane(instruction, 8),
        Vpextrw => extract_lane(instruction, 16),
        Vpextrd => extract_lane(instruction, 32),
        Vpextrq => extract_lane(instruction, 64),
        Vpinsrb => insert_lane(instruction, 8),
        Vpinsrw => insert_lane(instruction, 16),
        Vpinsrd => insert_lane(instruction, 32),
        Vpinsrq => insert_lane(instruction, 64),
        Vmovmskps => movmskps(instruction),
        Vpslld => packed_shift_left(instruction, 32),
        Vpsllw => packed_shift_left(instruction, 16),
        Vpsllq => packed_shift_left(instruction, 64),
        Vpermd => permd(instruction),
        Vpermi2d => permute_two_dwords(instruction, false),
        Vpermt2d => permute_two_dwords(instruction, true),
        Vpshufb => shuffle_bytes(instruction),
        Vshufi64x2 => shufi64x2(instruction),
        Vgatherdps | Vpgatherdd => gather_load(instruction, 32),
        Vgatherqps => gather_load(instruction, 64),
        Vmaskmovps => masked_move(instruction, 32),
        Vscatterdps => scatter(instruction, 32),
        Vscatterqps => scatter(instruction, 64),
        Vtestps | Vtestpd => vtest(instruction),
        Kmovq => k_movq(instruction),
        Kmovd => k_movd(instruction),
        Kxnorw => k_logic(instruction, 16, KLogic::Xnor),
        Korb => k_logic(instruction, 8, KLogic::Or),
        Kortestb => k_test(instruction, 8),
        Kortestw => k_test(instruction, 16),
        Kshiftrb => k_shift_right(instruction, 8),
        Kshiftrw => k_shift_right(instruction, 16),
        // Insert or extract a 128-bit chunk of a 256-bit vector.
        Vinsertf128 | Vinserti128 | Vinsertf32x4 | Vinsertf64x2 | Vinserti32x4 | Vinserti64x2 => {
            insert128(instruction)
        }
        Vextractf128 | Vextracti128 => extract128(instruction),
        Vperm2f128 | Vperm2i128 => perm2f128(instruction),
        // Packed fused multiply-add/subtract.
        Vfmadd132pd | Vfmadd213pd | Vfmadd231pd | Vfmadd132ps | Vfmadd213ps | Vfmadd231ps => {
            fused(instruction, PackedFloatFusedOp::MultiplyAdd)
        }
        Vfmsub132pd | Vfmsub213pd | Vfmsub231pd | Vfmsub132ps | Vfmsub213ps | Vfmsub231ps => {
            fused(instruction, PackedFloatFusedOp::MultiplySubtract)
        }
        Vfnmadd132pd | Vfnmadd213pd | Vfnmadd231pd | Vfnmadd132ps | Vfnmadd213ps | Vfnmadd231ps => {
            fused(instruction, PackedFloatFusedOp::NegativeMultiplyAdd)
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
        broadcast: Option<u16>,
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
                let memory_bits = memory_bits(instruction, index)?;
                if instruction.is_broadcast() {
                    let bits = expected?;
                    if bits <= memory_bits {
                        return None;
                    }
                    return Some(Self::Memory {
                        address: effective_address_with_absolute(instruction, true)?,
                        bits,
                        broadcast: Some(memory_bits),
                    });
                }
                if expected.is_some_and(|expected| expected != memory_bits) {
                    return None;
                }
                Some(Self::Memory {
                    address: effective_address_with_absolute(instruction, true)?,
                    bits: memory_bits,
                    broadcast: None,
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
            Self::Memory {
                address, broadcast, ..
            } => {
                if let Some(lane_bits) = broadcast {
                    if bits < *lane_bits || bits % lane_bits != 0 {
                        return None;
                    }
                    let lane = read(Location::Memory {
                        address: address.clone(),
                        bits: *lane_bits,
                    });
                    if bits == *lane_bits {
                        return Some(lane);
                    }
                    return Some(Value::RepeatLane {
                        value: Box::new(lane),
                        bits,
                        lane_bits: *lane_bits,
                    });
                }
                Some(read(Location::Memory {
                    address: offset_address(address.clone(), offset)?,
                    bits,
                }))
            }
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

/// VMOVLPS/VMOVHPS memory store: write one 64-bit lane of an XMM register.
fn scalar_store_lane(instruction: &Instruction, low_bit: u8) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2
        || instruction.op0_kind() != OpKind::Memory
        || instruction.op1_kind() != OpKind::Register
    {
        return None;
    }
    let register = instruction.op1_register();
    if !register.is_xmm() || register.number() >= 32 {
        return None;
    }
    let value = read(Location::Register {
        slice: RegisterSlice {
            root: format!("xmm{}", register.number()).into(),
            low_bit,
            bits: 64,
        },
    });
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: Location::Memory {
                address: effective_address_with_absolute(instruction, true)?,
                bits: 64,
            },
            value,
            zero_extend_upper: false,
        }],
    ))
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

fn packed_andnot(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    let one = constant(1);
    let high = binary(BinaryOp::ShiftLeft, one.clone(), constant(64), HALF_BITS);
    let all_ones = binary(BinaryOp::Subtract, high, one, HALF_BITS);
    packed_binary(instruction, |left, right, bits| {
        let inverted = binary(BinaryOp::Xor, left, all_ones.clone(), bits);
        binary(BinaryOp::And, inverted, right, bits)
    })
}

fn packed_integer_compare(
    instruction: &Instruction,
    op: PackedBinaryOp,
    lane_bits: u16,
) -> Option<(LiftStatus, Vec<Effect>)> {
    packed_binary(instruction, |left, right, bits| Value::PackedBinary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
        lane_bits,
    })
}

fn packed_sqrt(instruction: &Instruction, lane_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let source = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let value = source.read_bits(half * HALF_BITS, HALF_BITS)?;
        effects.push(whole_write(
            number,
            half as usize,
            Value::PackedFloat {
                op: PackedFloatOp::SquareRoot,
                left: Box::new(value.clone()),
                right: Box::new(value),
                bits: HALF_BITS,
                lane_bits,
            },
        ));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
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

fn packed_float_compare(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    if is_mask_register(instruction.op0_register()) {
        return compare_float_to_mask(instruction);
    }
    if instruction.op_count() != 4 {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let left = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let right = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let imm = immediate(instruction, 3)? as u8;
    let op = match imm {
        0x00 => PackedFloatOp::Equal,
        0x01 => PackedFloatOp::Less,
        0x02 => PackedFloatOp::LessEqual,
        0x03 => PackedFloatOp::Unordered,
        0x04 => PackedFloatOp::NotEqual,
        0x05 => PackedFloatOp::NotLess,
        0x06 => PackedFloatOp::NotLessEqual,
        0x07 => PackedFloatOp::Ordered,
        0x0c => PackedFloatOp::NotEqualOrdered,
        _ => return None,
    };
    let lane_bits = if matches!(instruction.mnemonic(), Mnemonic::Vcmpps) {
        32
    } else {
        64
    };
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let offset = half * HALF_BITS;
        let left_value = left.read_bits(offset, HALF_BITS)?;
        let right_value = right.read_bits(offset, HALF_BITS)?;
        effects.push(whole_write(
            number,
            half as usize,
            Value::PackedFloat {
                op,
                left: Box::new(left_value),
                right: Box::new(right_value),
                bits: HALF_BITS,
                lane_bits,
            },
        ));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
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
    let lane = match instruction.op_kind(1) {
        OpKind::Register if !instruction.op1_register().is_vector_register() => {
            let slice = register_slice_for(instruction, instruction.op1_register())?;
            let slice = RegisterSlice {
                root: slice.root,
                low_bit: 0,
                bits: lane_bits,
            };
            read(Location::Register { slice })
        }
        _ => {
            let source = VectorOperand::from_operand(instruction, 1, None)?;
            source.read_bits(0, lane_bits.into())?
        }
    };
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

fn broadcast128(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let source = VectorOperand::from_operand(instruction, 1, Some(HALF_BITS))?;
    let value = source.read_bits(0, HALF_BITS)?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        effects.push(whole_write(number, half as usize, value.clone()));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

fn zero_extend_lanes(
    instruction: &Instruction,
    source_lane_bits: u16,
    destination_lane_bits: u16,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if source_lane_bits >= destination_lane_bits
        || destination_lane_bits % source_lane_bits != 0
        || instruction.op_count() < 2
        || instruction.op0_kind() != OpKind::Register
    {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let lanes = width / destination_lane_bits;
    let source_bits = lanes * source_lane_bits;
    let source = VectorOperand::from_operand(instruction, 1, None)?;
    if source.width() < source_bits {
        return None;
    }
    let lanes_per_half = HALF_BITS / destination_lane_bits;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let mut terms = Vec::with_capacity(usize::from(lanes_per_half));
        for lane in 0..lanes_per_half {
            let index = u64::from(half) * u64::from(lanes_per_half) + u64::from(lane);
            let value = source.lane(index, source_lane_bits)?;
            let term = if lane == 0 {
                value
            } else {
                binary(
                    BinaryOp::ShiftLeft,
                    value,
                    constant(u64::from(lane) * u64::from(destination_lane_bits)),
                    HALF_BITS,
                )
            };
            terms.push(term);
        }
        effects.push(whole_write(number, half as usize, or_all(terms)));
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

/// VSHUFPD: within each 128-bit lane, the low quadword comes from the first
/// source and the high quadword from the second, indexed by the immediate.
fn shufpd(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let left = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let right = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let imm = immediate(instruction, 3)?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let base = u64::from(half) * 2;
        let low_pick = base + ((imm >> (2 * half)) & 1);
        let high_pick = base + ((imm >> (2 * half + 1)) & 1);
        let picks = [(&left, low_pick), (&right, high_pick)];
        let value = gather(&picks, 64)?;
        effects.push(whole_write(number, half as usize, value));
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

/// VEXTRACTPS/VPEXTRB/W/D/Q: store one lane of a source XMM register to a
/// general register (zero-extended) or memory.
fn extract_lane(instruction: &Instruction, lane_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let source = instruction.op1_register();
    if !source.is_xmm() || source.number() >= 32 {
        return None;
    }
    let number = source.number();
    let imm = immediate(instruction, 2)?;
    let lanes = 128 / u64::from(lane_bits);
    let lane = imm % lanes;
    let value = read(Location::Register {
        slice: RegisterSlice {
            root: format!("xmm{number}").into(),
            low_bit: (lane * u64::from(lane_bits)) as u8,
            bits: lane_bits as u8,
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
            if bits < lane_bits {
                return None;
            }
            let value = if bits > lane_bits {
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
                bits: lane_bits,
            },
            value,
            zero_extend_upper: false,
        },
        _ => return None,
    };
    Some((LiftStatus::Exact, vec![effect]))
}

/// VPINSRB/W/D/Q: copy the first source XMM register and replace one lane
/// with the low bits of a general-register or memory source.
fn insert_lane(instruction: &Instruction, lane_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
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
    let lanes = 128 / u64::from(lane_bits);
    let destination_lane = imm % lanes;
    let source = match instruction.op_kind(2) {
        OpKind::Register => {
            let slice = register_slice_for(instruction, instruction.op2_register())?;
            read(Location::Register {
                slice: RegisterSlice {
                    root: slice.root,
                    low_bit: 0,
                    bits: lane_bits as u8,
                },
            })
        }
        OpKind::Memory => read(Location::Memory {
            address: effective_address_with_absolute(instruction, true)?,
            bits: lane_bits,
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
    let mut terms = Vec::with_capacity(lanes as usize);
    for lane in 0..lanes {
        let value = if lane == destination_lane {
            source.clone()
        } else {
            base.lane(lane, lane_bits)?
        };
        let term = if lane == 0 {
            value
        } else {
            binary(
                BinaryOp::ShiftLeft,
                value,
                constant(lane * u64::from(lane_bits)),
                HALF_BITS,
            )
        };
        terms.push(term);
    }
    Some((
        LiftStatus::Exact,
        vec![whole_write(number, 0, or_all(terms)), zero_high(number)],
    ))
}

/// VMOVMSKPS: collect the sign bit of each 32-bit lane into a general register.
fn movmskps(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2
        || instruction.op0_kind() != OpKind::Register
        || instruction.op1_kind() != OpKind::Register
    {
        return None;
    }
    let source = instruction.op1_register();
    let width = register_bits(source)?;
    let slice = register_slice_for(instruction, instruction.op0_register())?;
    let destination = Location::Register { slice };
    let bits = match &destination {
        Location::Register { slice } => u16::from(slice.bits),
        Location::Memory { .. } => return None,
    };
    if !matches!(bits, 32 | 64) {
        return None;
    }
    let lanes = width / 32;
    if lanes > bits {
        return None;
    }
    let mut terms = Vec::with_capacity(usize::from(lanes));
    for lane in 0..u64::from(lanes) {
        let offset = lane * 32 + 31;
        let half = (offset / u64::from(HALF_BITS)) as usize;
        let local = (offset % u64::from(HALF_BITS)) as u8;
        let sign = read(Location::Register {
            slice: RegisterSlice {
                root: root_name(source.number(), half).into(),
                low_bit: local,
                bits: 1,
            },
        });
        let sign = Value::Extend {
            value: Box::new(sign),
            bits,
            signed: false,
        };
        let term = if lane == 0 {
            sign
        } else {
            binary(BinaryOp::ShiftLeft, sign, constant(lane), bits)
        };
        terms.push(term);
    }
    let value = or_all_width(terms, bits);
    let zero_extend_upper = zero_extends(&destination);
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination,
            value,
            zero_extend_upper,
        }],
    ))
}

/// VPSLLW/D/Q with an immediate count.
fn packed_shift_left(
    instruction: &Instruction,
    lane_bits: u16,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let source = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let amount = u8::try_from(immediate(instruction, 2)?).ok()?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let value = source.read_bits(half * HALF_BITS, HALF_BITS)?;
        effects.push(whole_write(
            number,
            half as usize,
            Value::PackedShiftLeft {
                value: Box::new(value),
                bits: HALF_BITS,
                lane_bits,
                amount,
            },
        ));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
}

/// VPERMD: permute eight 32-bit lanes under the indices in the first source.
fn permd(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_ymm() || destination.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let indices = VectorOperand::from_operand(instruction, 1, Some(256))?;
    let source = VectorOperand::from_operand(instruction, 2, Some(256))?;
    let low_source = source.read_bits(0, HALF_BITS)?;
    let high_source = source.read_bits(HALF_BITS, HALF_BITS)?;
    let mut values = Vec::with_capacity(2);
    for half in 0..2usize {
        let index_half = indices.read_bits((half as u16) * HALF_BITS, HALF_BITS)?;
        values.push(Value::PackedPermuteDwords {
            indices: Box::new(index_half),
            low: Box::new(low_source.clone()),
            high: Box::new(high_source.clone()),
        });
    }
    let mut values = values.into_iter();
    let first_value = values.next()?;
    let second_value = values.next()?;
    Some((
        LiftStatus::Exact,
        vec![Effect::WritePair {
            first: Location::Register {
                slice: whole_slice(number, 0),
            },
            first_value: Box::new(first_value),
            second: Location::Register {
                slice: whole_slice(number, 1),
            },
            second_value: Box::new(second_value),
        }],
    ))
}

/// VPSHUFB: shuffle bytes within each 128-bit lane under the control operand.
fn shuffle_bytes(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let number = destination.number();
    let width = register_bits(destination)?;
    let value_operand = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let control_operand = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let halves = width / HALF_BITS;
    let mut effects = Vec::with_capacity(usize::from(halves) + 1);
    for half in 0..halves {
        let offset = half * HALF_BITS;
        let value = value_operand.read_bits(offset, HALF_BITS)?;
        let control = control_operand.read_bits(offset, HALF_BITS)?;
        effects.push(whole_write(
            number,
            half as usize,
            Value::PackedShuffleBytes {
                value: Box::new(value),
                control: Box::new(control),
            },
        ));
    }
    if width == HALF_BITS {
        effects.push(zero_high(number));
    }
    Some((LiftStatus::Exact, effects))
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

/// VEXTRACTF128/VEXTRACTI128: write one 128-bit lane of a YMM register to
/// an XMM register or memory.
fn extract128(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let source = instruction.op1_register();
    if !source.is_ymm() || source.number() >= 32 {
        return None;
    }
    let imm = immediate(instruction, 2)?;
    let lane = (imm & 1) as usize;
    let value = whole_read(source.number(), lane);
    match instruction.op0_kind() {
        OpKind::Register => {
            let destination = instruction.op0_register();
            if !destination.is_xmm() || destination.number() >= 32 {
                return None;
            }
            let number = destination.number();
            Some((
                LiftStatus::Exact,
                vec![whole_write(number, 0, value), zero_high(number)],
            ))
        }
        OpKind::Memory => Some((
            LiftStatus::Exact,
            vec![Effect::Write {
                destination: Location::Memory {
                    address: effective_address_with_absolute(instruction, true)?,
                    bits: HALF_BITS,
                },
                value,
                zero_extend_upper: false,
            }],
        )),
        _ => None,
    }
}

/// VPERM2F128/VPERM2I128: select each 128-bit destination lane from either
/// source lane, or zero it, as controlled by the immediate.
fn perm2f128(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_ymm() || destination.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let source1 = VectorOperand::from_operand(instruction, 1, Some(256))?;
    let source2 = VectorOperand::from_operand(instruction, 2, Some(256))?;
    let imm = immediate(instruction, 3)?;
    let select = |control: u64, zero_bit: u64| -> Option<Value> {
        if (imm >> zero_bit) & 1 != 0 {
            return Some(constant(0));
        }
        let selector = (imm >> control) & 3;
        let (source, half) = match selector {
            0 => (&source1, 0),
            1 => (&source1, 1),
            2 => (&source2, 0),
            _ => (&source2, 1),
        };
        source.read_bits(half * HALF_BITS, HALF_BITS)
    };
    let low = select(0, 3)?;
    let high = select(4, 7)?;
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
        Vfmadd132pd | Vfmsub132pd | Vfnmadd132pd => {
            (64, Role::Destination, Role::Source2, Role::Source1)
        }
        Vfmadd213pd | Vfmsub213pd | Vfnmadd213pd => {
            (64, Role::Destination, Role::Source1, Role::Source2)
        }
        Vfmadd231pd | Vfmsub231pd | Vfnmadd231pd => {
            (64, Role::Source1, Role::Source2, Role::Destination)
        }
        Vfmadd132ps | Vfmsub132ps | Vfnmadd132ps => {
            (32, Role::Destination, Role::Source2, Role::Source1)
        }
        Vfmadd213ps | Vfmsub213ps | Vfnmadd213ps => {
            (32, Role::Destination, Role::Source1, Role::Source2)
        }
        Vfmadd231ps | Vfmsub231ps | Vfnmadd231ps => {
            (32, Role::Source1, Role::Source2, Role::Destination)
        }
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

fn register_roots(register: Register) -> Option<Vec<RegisterSlice>> {
    let bits = register_bits(register)?;
    let halves = bits / HALF_BITS;
    Some(
        (0..halves)
            .map(|half| whole_slice(register.number(), half as usize))
            .collect(),
    )
}

/// VGATHERDPS/VGATHERQPS/VPGATHERDD.
fn gather_load(instruction: &Instruction, index_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op0_kind() != OpKind::Register
        || instruction.op1_kind() != OpKind::Memory
        || !instruction.is_vsib()
    {
        return None;
    }
    let destination = instruction.op0_register();
    let destination_width = register_bits(destination)?;
    let element_bits = 32u16;
    let elements = destination_width / element_bits;
    let index_register = instruction.memory_index();
    let index_width = register_bits(index_register)?;
    if index_width != elements * index_bits {
        return None;
    }
    let (mask, opmask) = if instruction.op_count() == 3
        && instruction.op2_kind() == OpKind::Register
        && instruction.encoding() != EncodingKind::EVEX
    {
        let mask = instruction.op2_register();
        if register_bits(mask)? != destination_width {
            return None;
        }
        (register_roots(mask)?, None)
    } else if instruction.op_count() == 2
        && instruction.encoding() == EncodingKind::EVEX
        && instruction.has_op_mask()
    {
        let mask = instruction.op_mask();
        if mask == Register::K0 {
            return None;
        }
        let slice = mask_register(mask)?;
        (Vec::new(), Some(Box::new(slice)))
    } else {
        return None;
    };
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice_for(instruction, register)?),
    };
    let scale = u8::try_from(instruction.memory_index_scale()).ok()?;
    if !matches!(scale, 1 | 2 | 4 | 8) {
        return None;
    }
    Some((
        LiftStatus::Exact,
        vec![Effect::X86Gather {
            base,
            displacement: instruction.memory_displacement64() as i64,
            scale,
            index_bits,
            element_bits,
            index: register_roots(index_register)?.into_boxed_slice(),
            mask: mask.into_boxed_slice(),
            opmask,
            destination: register_roots(destination)?.into_boxed_slice(),
        }],
    ))
}

/// AVX-512 VSCATTERDPS/VSCATTERQPS.
fn scatter(instruction: &Instruction, index_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2
        || instruction.op0_kind() != OpKind::Memory
        || instruction.op1_kind() != OpKind::Register
        || !instruction.is_vsib()
        || !instruction.has_op_mask()
    {
        return None;
    }
    let mask = instruction.op_mask();
    if mask == Register::K0 {
        return None;
    }
    let data = instruction.op1_register();
    let data_width = register_bits(data)?;
    let element_bits = 32u16;
    let elements = data_width / element_bits;
    let index_register = instruction.memory_index();
    if register_bits(index_register)? != elements * index_bits {
        return None;
    }
    let base = match instruction.memory_base() {
        Register::None => None,
        register => Some(register_slice_for(instruction, register)?),
    };
    let scale = u8::try_from(instruction.memory_index_scale()).ok()?;
    if !matches!(scale, 1 | 2 | 4 | 8) {
        return None;
    }
    Some((
        LiftStatus::Exact,
        vec![Effect::X86Scatter {
            base,
            displacement: instruction.memory_displacement64() as i64,
            scale,
            index_bits,
            element_bits,
            index: register_roots(index_register)?.into_boxed_slice(),
            mask: Box::new(mask_register(mask)?),
            data: register_roots(data)?.into_boxed_slice(),
        }],
    ))
}

/// VMASKMOVPS load or store.
fn masked_move(instruction: &Instruction, element_bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let mask = instruction.op1_register();
    let mask_width = register_bits(mask)?;
    let store = instruction.op0_kind() == OpKind::Memory;
    let (data_register, memory_index) = if store {
        if instruction.op2_kind() != OpKind::Register {
            return None;
        }
        (instruction.op2_register(), 0u32)
    } else {
        if instruction.op0_kind() != OpKind::Register || instruction.op2_kind() != OpKind::Memory {
            return None;
        }
        (instruction.op0_register(), 2u32)
    };
    if register_bits(data_register)? != mask_width {
        return None;
    }
    let address = effective_address_with_absolute(instruction, memory_index == 0)?;
    Some((
        LiftStatus::Exact,
        vec![Effect::X86MaskedMove {
            store,
            address,
            element_bits,
            mask: register_roots(mask)?.into_boxed_slice(),
            opmask: None,
            zeroing: !store,
            data: register_roots(data_register)?.into_boxed_slice(),
        }],
    ))
}

fn is_mask_register(register: Register) -> bool {
    matches!(
        register,
        Register::K0
            | Register::K1
            | Register::K2
            | Register::K3
            | Register::K4
            | Register::K5
            | Register::K6
            | Register::K7
    )
}

fn mask_register(register: Register) -> Option<RegisterSlice> {
    let number = match register {
        Register::K0 => 0,
        Register::K1 => 1,
        Register::K2 => 2,
        Register::K3 => 3,
        Register::K4 => 4,
        Register::K5 => 5,
        Register::K6 => 6,
        Register::K7 => 7,
        _ => return None,
    };
    Some(RegisterSlice {
        root: format!("k{number}").into(),
        low_bit: 0,
        bits: 64,
    })
}

fn opmask_slice(instruction: &Instruction) -> Option<Option<RegisterSlice>> {
    if instruction.encoding() != EncodingKind::EVEX || !instruction.has_op_mask() {
        return Some(None);
    }
    let register = instruction.op_mask();
    if register == Register::K0 {
        return Some(None);
    }
    Some(Some(mask_register(register)?))
}

fn mask_bit_value(mask: &RegisterSlice, bit: u16) -> Option<Value> {
    if u32::from(mask.low_bit) + u32::from(bit) >= 64 {
        return None;
    }
    Some(Value::Extend {
        value: Box::new(read(Location::Register {
            slice: RegisterSlice {
                root: mask.root.clone(),
                low_bit: mask.low_bit + bit as u8,
                bits: 1,
            },
        })),
        bits: 64,
        signed: false,
    })
}

fn all_ones_128() -> Value {
    let one = constant(1);
    let high = binary(BinaryOp::ShiftLeft, one.clone(), constant(64), HALF_BITS);
    binary(BinaryOp::Subtract, high, one, HALF_BITS)
}

fn extract_half_lane(value: &Value, offset: u16, lane_bits: u16) -> Value {
    let shifted = if offset == 0 {
        value.clone()
    } else {
        binary(
            BinaryOp::ShiftRight,
            value.clone(),
            constant(u64::from(offset)),
            HALF_BITS,
        )
    };
    binary(BinaryOp::And, shifted, lane_mask(lane_bits), HALF_BITS)
}

fn mask_lanes(
    value: &Value,
    old: Option<&Value>,
    mask: &RegisterSlice,
    lane_bits: u16,
    base_lane: u16,
    zeroing: bool,
) -> Option<Value> {
    if !matches!(lane_bits, 8 | 16 | 32 | 64) || HALF_BITS % lane_bits != 0 {
        return None;
    }
    let lanes = HALF_BITS / lane_bits;
    let all_ones = all_ones_128();
    let mut terms = Vec::with_capacity(usize::from(lanes));
    for lane in 0..lanes {
        let offset = lane * lane_bits;
        let lane_value = extract_half_lane(value, offset, lane_bits);
        let kbit = mask_bit_value(mask, base_lane + lane)?;
        let keep = binary(
            BinaryOp::Subtract,
            Value::Constant {
                value: 0,
                bits: HALF_BITS,
            },
            kbit,
            HALF_BITS,
        );
        let selected = if zeroing {
            binary(BinaryOp::And, lane_value, keep, HALF_BITS)
        } else {
            let old = old?;
            let old_lane = extract_half_lane(old, offset, lane_bits);
            let cleared = binary(BinaryOp::Xor, keep.clone(), all_ones.clone(), HALF_BITS);
            let kept = binary(BinaryOp::And, lane_value, keep, HALF_BITS);
            let preserved = binary(BinaryOp::And, old_lane, cleared, HALF_BITS);
            binary(BinaryOp::Or, kept, preserved, HALF_BITS)
        };
        let term = if offset == 0 {
            selected
        } else {
            binary(
                BinaryOp::ShiftLeft,
                selected,
                constant(u64::from(offset)),
                HALF_BITS,
            )
        };
        terms.push(term);
    }
    Some(or_all(terms))
}

fn masked_move_vector(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2 {
        return None;
    }
    let mask = match opmask_slice(instruction)? {
        Some(mask) => mask,
        None => return move_vector(instruction),
    };
    let zeroing = instruction.zeroing_masking();
    let element_bits: u16 = match instruction.mnemonic() {
        Mnemonic::Vmovaps | Mnemonic::Vmovups | Mnemonic::Vmovdqu32 => 32,
        Mnemonic::Vmovapd | Mnemonic::Vmovupd | Mnemonic::Vmovdqu64 => 64,
        Mnemonic::Vmovdqu8 => 8,
        Mnemonic::Vmovdqu16 => 16,
        _ => return None,
    };
    if instruction.op0_kind() == OpKind::Memory {
        if instruction.op1_kind() != OpKind::Register {
            return None;
        }
        let source = instruction.op1_register();
        register_bits(source)?;
        let address = effective_address_with_absolute(instruction, true)?;
        return Some((
            LiftStatus::Exact,
            vec![Effect::X86MaskedMove {
                store: true,
                address,
                element_bits,
                mask: Box::new([]),
                opmask: Some(Box::new(mask)),
                zeroing: false,
                data: register_roots(source)?.into_boxed_slice(),
            }],
        ));
    }
    if instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    let width = register_bits(destination)?;
    let number = destination.number();
    if instruction.op1_kind() == OpKind::Memory {
        let address = effective_address_with_absolute(instruction, true)?;
        let mut effects = vec![Effect::X86MaskedMove {
            store: false,
            address,
            element_bits,
            mask: Box::new([]),
            opmask: Some(Box::new(mask)),
            zeroing,
            data: register_roots(destination)?.into_boxed_slice(),
        }];
        if width == HALF_BITS {
            effects.push(zero_high(number));
        }
        return Some((LiftStatus::Exact, effects));
    }
    if instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let source = instruction.op1_register();
    if register_bits(source)? != width {
        return None;
    }
    let source = VectorOperand::Register {
        number: source.number(),
        bits: width,
    };
    let halves = width / HALF_BITS;
    let lanes_per_half = HALF_BITS / element_bits;
    let mut values = Vec::with_capacity(usize::from(halves));
    for half in 0..halves {
        let value = source.read_bits(half * HALF_BITS, HALF_BITS)?;
        let old = if zeroing {
            None
        } else {
            Some(whole_read(number, half as usize))
        };
        values.push(mask_lanes(
            &value,
            old.as_ref(),
            &mask,
            element_bits,
            u16::from(half) * lanes_per_half,
            zeroing,
        )?);
    }
    let effects = write_halves(number, width, values)?;
    Some((LiftStatus::Exact, effects))
}

fn compare_float_to_mask(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 {
        return None;
    }
    let imm = immediate(instruction, 3)? as u8;
    let op = match imm {
        0x00 => PackedFloatOp::Equal,
        0x01 => PackedFloatOp::Less,
        0x02 => PackedFloatOp::LessEqual,
        0x03 => PackedFloatOp::Unordered,
        0x04 => PackedFloatOp::NotEqual,
        0x05 => PackedFloatOp::NotLess,
        0x06 => PackedFloatOp::NotLessEqual,
        0x07 => PackedFloatOp::Ordered,
        0x0c => PackedFloatOp::NotEqualOrdered,
        _ => return None,
    };
    let element_bits = if instruction.mnemonic() == Mnemonic::Vcmpps {
        32
    } else {
        64
    };
    mask_compare(instruction, element_bits, Some(op), None)
}

fn pcmp_dispatch(
    instruction: &Instruction,
    op: PackedBinaryOp,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op0_kind() == OpKind::Register && is_mask_register(instruction.op0_register()) {
        return mask_compare(instruction, 32, None, Some(op));
    }
    packed_integer_compare(instruction, op, 32)
}

fn mask_compare(
    instruction: &Instruction,
    element_bits: u16,
    float_op: Option<PackedFloatOp>,
    integer_op: Option<PackedBinaryOp>,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op0_kind() != OpKind::Register || instruction.op1_kind() != OpKind::Register {
        return None;
    }
    let destination = mask_register(instruction.op0_register())?;
    let source = instruction.op1_register();
    let width = register_bits(source)?;
    let left = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let right = VectorOperand::from_operand(instruction, 2, Some(width))?;
    let opmask = opmask_slice(instruction)?;
    let zeroing = opmask.is_some() && instruction.zeroing_masking();
    let lanes = width / element_bits;
    let mut terms = Vec::with_capacity(usize::from(lanes));
    for lane in 0..lanes {
        let offset = lane * element_bits;
        let left_lane = left.read_bits(offset, element_bits)?;
        let right_lane = right.read_bits(offset, element_bits)?;
        let result = if let Some(op) = float_op {
            Value::PackedFloat {
                op,
                left: Box::new(left_lane),
                right: Box::new(right_lane),
                bits: element_bits,
                lane_bits: element_bits,
            }
        } else {
            Value::PackedBinary {
                op: integer_op?,
                left: Box::new(left_lane),
                right: Box::new(right_lane),
                bits: 64,
                lane_bits: 32,
            }
        };
        let shift = u64::from(if float_op.is_some() {
            element_bits - 1
        } else {
            31
        });
        let mut bit = binary(
            BinaryOp::ShiftRight,
            result,
            Value::Constant {
                value: shift,
                bits: 64,
            },
            64,
        );
        bit = binary(
            BinaryOp::And,
            bit,
            Value::Constant { value: 1, bits: 64 },
            64,
        );
        if let Some(mask) = &opmask {
            let kbit = mask_bit_value(mask, lane)?;
            if zeroing {
                bit = binary(BinaryOp::And, bit, kbit, 64);
            } else {
                let old = mask_bit_value(&destination, lane)?;
                let keep = binary(BinaryOp::And, bit, kbit.clone(), 64);
                let clear = binary(
                    BinaryOp::Xor,
                    kbit,
                    Value::Constant { value: 1, bits: 64 },
                    64,
                );
                let preserved = binary(BinaryOp::And, old, clear, 64);
                bit = binary(BinaryOp::Or, keep, preserved, 64);
            }
        }
        if lane > 0 {
            bit = binary(
                BinaryOp::ShiftLeft,
                bit,
                Value::Constant {
                    value: u64::from(lane),
                    bits: 64,
                },
                64,
            );
        }
        terms.push(bit);
    }
    let value = or_all_width(terms, 64);
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: Location::Register { slice: destination },
            value,
            zero_extend_upper: false,
        }],
    ))
}

fn mask_root_value(slice: &RegisterSlice) -> Value {
    read(Location::Register {
        slice: slice.clone(),
    })
}

fn mask_write(slice: RegisterSlice, value: Value) -> (LiftStatus, Vec<Effect>) {
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: Location::Register { slice },
            value,
            zero_extend_upper: false,
        }],
    )
}

fn k_movq(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2 {
        return None;
    }
    match (instruction.op0_kind(), instruction.op1_kind()) {
        (OpKind::Register, OpKind::Register) => {
            let destination = mask_register(instruction.op0_register())?;
            let source = mask_register(instruction.op1_register())?;
            Some(mask_write(destination, mask_root_value(&source)))
        }
        _ => None,
    }
}

fn k_movd(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2 {
        return None;
    }
    match (instruction.op0_kind(), instruction.op1_kind()) {
        (OpKind::Register, OpKind::Register) => {
            if is_mask_register(instruction.op0_register()) {
                let destination = mask_register(instruction.op0_register())?;
                let slice = register_slice_for(instruction, instruction.op1_register())?;
                let source = RegisterSlice {
                    root: slice.root,
                    low_bit: 0,
                    bits: 32,
                };
                let value = mask_root_value(&source);
                Some(mask_write(destination, value))
            } else {
                let destination = register_slice_for(instruction, instruction.op0_register())?;
                let source = mask_register(instruction.op1_register())?;
                let destination = Location::Register { slice: destination };
                let bits = match &destination {
                    Location::Register { slice } => u16::from(slice.bits),
                    Location::Memory { .. } => return None,
                };
                if !matches!(bits, 32 | 64) {
                    return None;
                }
                let low = read(Location::Register {
                    slice: RegisterSlice {
                        root: source.root,
                        low_bit: 0,
                        bits: 32,
                    },
                });
                let value = if bits > 32 {
                    Value::Extend {
                        value: Box::new(low),
                        bits,
                        signed: false,
                    }
                } else {
                    low
                };
                let zero_extend_upper = zero_extends(&destination);
                Some((
                    LiftStatus::Exact,
                    vec![Effect::Write {
                        destination,
                        value,
                        zero_extend_upper,
                    }],
                ))
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum KLogic {
    Or,
    Xnor,
}

fn k_logic(instruction: &Instruction, bits: u16, op: KLogic) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 {
        return None;
    }
    let destination = mask_register(instruction.op0_register())?;
    let left = mask_register(instruction.op1_register())?;
    let right = mask_register(instruction.op2_register())?;
    let mask = Value::Constant {
        value: if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        },
        bits: 64,
    };
    let a = binary(BinaryOp::And, mask_root_value(&left), mask.clone(), 64);
    let b = binary(BinaryOp::And, mask_root_value(&right), mask.clone(), 64);
    let value = match op {
        KLogic::Or => binary(BinaryOp::Or, a, b, 64),
        KLogic::Xnor => binary(BinaryOp::Xor, binary(BinaryOp::Xor, a, b, 64), mask, 64),
    };
    Some(mask_write(destination, value))
}

fn k_test(instruction: &Instruction, bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2 {
        return None;
    }
    let left = mask_register(instruction.op0_register())?;
    let right = mask_register(instruction.op1_register())?;
    let low = |slice: &RegisterSlice| -> Value {
        read(Location::Register {
            slice: RegisterSlice {
                root: slice.root.clone(),
                low_bit: 0,
                bits: bits as u8,
            },
        })
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Flags {
            op: BinaryOp::Or,
            rule: crate::ir::FlagRule::X86KorTest,
            left: low(&left),
            right: low(&right),
            bits,
        }],
    ))
}

fn k_shift_right(instruction: &Instruction, bits: u16) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 {
        return None;
    }
    let destination = mask_register(instruction.op0_register())?;
    let source = mask_register(instruction.op1_register())?;
    let amount = immediate(instruction, 2)?;
    let mask = Value::Constant {
        value: if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        },
        bits: 64,
    };
    let value = binary(BinaryOp::And, mask_root_value(&source), mask, 64);
    let value = binary(
        BinaryOp::ShiftRight,
        value,
        Value::Constant {
            value: amount,
            bits: 64,
        },
        64,
    );
    Some(mask_write(destination, value))
}

fn vtest(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let source = instruction.op0_register();
    let width = register_bits(source)?;
    let left = VectorOperand::from_operand(instruction, 0, Some(width))?;
    let right = VectorOperand::from_operand(instruction, 1, Some(width))?;
    let element_bits = if instruction.mnemonic() == Mnemonic::Vtestps {
        32u16
    } else {
        64u16
    };
    let lanes = width / element_bits;
    let sign_mask = |operand: &VectorOperand| -> Option<Value> {
        let mut terms = Vec::with_capacity(usize::from(lanes));
        for lane in 0..lanes {
            let value = operand.lane(u64::from(lane), element_bits)?;
            let mut bit = binary(
                BinaryOp::ShiftRight,
                value,
                Value::Constant {
                    value: u64::from(element_bits - 1),
                    bits: 64,
                },
                64,
            );
            bit = binary(
                BinaryOp::And,
                bit,
                Value::Constant { value: 1, bits: 64 },
                64,
            );
            if lane > 0 {
                bit = binary(
                    BinaryOp::ShiftLeft,
                    bit,
                    Value::Constant {
                        value: u64::from(lane),
                        bits: 64,
                    },
                    64,
                );
            }
            terms.push(bit);
        }
        Some(or_all_width(terms, 64))
    };
    let left_mask = sign_mask(&left)?;
    let right_mask = sign_mask(&right)?;
    Some((
        LiftStatus::Exact,
        vec![Effect::Flags {
            op: BinaryOp::And,
            rule: crate::ir::FlagRule::X86SignTest,
            left: left_mask,
            right: right_mask,
            bits: 64,
        }],
    ))
}

fn permute_two_dwords(
    instruction: &Instruction,
    table_in_destination: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 3 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_ymm() || destination.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let first = VectorOperand::from_operand(instruction, 1, Some(256))?;
    let second = VectorOperand::from_operand(instruction, 2, Some(256))?;
    let destination_operand = VectorOperand::Register { number, bits: 256 };
    let (indices, table1, table2) = if table_in_destination {
        (&first, &destination_operand, &second)
    } else {
        (&destination_operand, &first, &second)
    };
    let sources = [
        table1.read_bits(0, HALF_BITS)?,
        table1.read_bits(HALF_BITS, HALF_BITS)?,
        table2.read_bits(0, HALF_BITS)?,
        table2.read_bits(HALF_BITS, HALF_BITS)?,
    ];
    let low_indices = indices.read_bits(0, HALF_BITS)?;
    let high_indices = indices.read_bits(HALF_BITS, HALF_BITS)?;
    let low = Value::PackedPermuteTwoDwords {
        indices: Box::new(low_indices),
        sources: Box::new(sources.clone()),
    };
    let high = Value::PackedPermuteTwoDwords {
        indices: Box::new(high_indices),
        sources: Box::new(sources),
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::WritePair {
            first: Location::Register {
                slice: whole_slice(number, 0),
            },
            first_value: Box::new(low),
            second: Location::Register {
                slice: whole_slice(number, 1),
            },
            second_value: Box::new(high),
        }],
    ))
}

fn shufi64x2(instruction: &Instruction) -> Option<(LiftStatus, Vec<Effect>)> {
    if instruction.op_count() != 4 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = instruction.op0_register();
    if !destination.is_ymm() || destination.number() >= 32 {
        return None;
    }
    let number = destination.number();
    let left = VectorOperand::from_operand(instruction, 1, Some(256))?;
    let right = VectorOperand::from_operand(instruction, 2, Some(256))?;
    let imm = immediate(instruction, 3)?;
    let low = left.read_bits(((imm & 1) * u64::from(HALF_BITS)) as u16, HALF_BITS)?;
    let high = right.read_bits((((imm >> 1) & 1) * u64::from(HALF_BITS)) as u16, HALF_BITS)?;
    Some((
        LiftStatus::Exact,
        vec![Effect::WritePair {
            first: Location::Register {
                slice: whole_slice(number, 0),
            },
            first_value: Box::new(low),
            second: Location::Register {
                slice: whole_slice(number, 1),
            },
            second_value: Box::new(high),
        }],
    ))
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

fn or_all(terms: Vec<Value>) -> Value {
    or_all_width(terms, HALF_BITS)
}

fn or_all_width(mut terms: Vec<Value>, bits: u16) -> Value {
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        let mut iter = terms.into_iter();
        while let Some(left) = iter.next() {
            next.push(match iter.next() {
                Some(right) => binary(BinaryOp::Or, left, right, bits),
                None => left,
            });
        }
        terms = next;
    }
    terms
        .pop()
        .unwrap_or_else(|| Value::Constant { value: 0, bits })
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
    fn permd_permutes_dwords_through_both_source_roots() {
        fn expected(before: &eval::Machine, index: &str, source: &str) -> (u128, u128) {
            let index_low = reg(before, &format!("xmm{index}"));
            let index_high = reg(before, &format!("ymm{index}"));
            let source_low = reg(before, &format!("xmm{source}"));
            let source_high = reg(before, &format!("ymm{source}"));
            let pick = |position: usize| -> u128 {
                let control = if position < 4 {
                    lane(index_low, position as u32, 32)
                } else {
                    lane(index_high, (position - 4) as u32, 32)
                };
                let selected = (control & 7) as u32;
                if selected < 4 {
                    lane(source_low, selected, 32)
                } else {
                    lane(source_high, selected - 4, 32)
                }
            };
            (
                assemble(&[pick(0), pick(1), pick(2), pick(3)], 32),
                assemble(&[pick(4), pick(5), pick(6), pick(7)], 32),
            )
        }
        // vpermd ymm0,ymm0,ymm5: destination and indices alias.
        let (before, after) = run(&[0xc4, 0xe2, 0x7d, 0x36, 0xc5]);
        let (low, high) = expected(&before, "0", "5");
        assert_eq!(reg(&after, "xmm0"), low);
        assert_eq!(reg(&after, "ymm0"), high);
        // vpermd ymm2,ymm4,ymm2: destination and source alias.
        let (before, after) = run(&[0xc4, 0xe2, 0x5d, 0x36, 0xd2]);
        let (low, high) = expected(&before, "4", "2");
        assert_eq!(reg(&after, "xmm2"), low);
        assert_eq!(reg(&after, "ymm2"), high);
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
