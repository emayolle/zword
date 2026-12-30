//! The 32-bit x86 PIC base register a function computes with `call $+5;
//! pop reg` (Mach-O i386, and any other i386 PIC code that writes its GOT or
//! image base that way).
//!
//! The state is deliberately small and allocation-free: the scanners run it
//! once per decoded instruction, so its common path is a couple of register
//! checks.

use iced_x86::{
    FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};

/// The tracking of a `call $+5; pop reg` (or `mov reg, [esp]`) base register.
#[derive(Default)]
pub(crate) struct Pic32 {
    /// The address a `call $+5` pushed, until the next instruction takes it.
    pending: Option<u64>,
    /// The 32-bit general register that holds the PIC base and its value.
    base: Option<(Register, u64)>,
}

impl Pic32 {
    pub(crate) fn reset(&mut self) {
        self.pending = None;
        self.base = None;
    }

    /// The target of a memory operand based on the PIC register, if this
    /// instruction has one. Called before [`Self::advance`].
    pub(crate) fn memory_target(&self, instruction: &Instruction) -> Option<u64> {
        let (register, base) = self.base?;
        if instruction.memory_base() != register
            || instruction.memory_index() != Register::None
            || matches!(instruction.segment_prefix(), Register::FS | Register::GS)
        {
            return None;
        }
        let target = (base as u32).wrapping_add(instruction.memory_displacement32());
        Some(u64::from(target))
    }

    /// Follow the PIC base state over one decoded instruction. Call after
    /// reading the instruction's own operands.
    pub(crate) fn advance(
        &mut self,
        instruction: &Instruction,
        factory: &mut InstructionInfoFactory,
    ) {
        let mnemonic = instruction.mnemonic();
        let pending = self.pending.take();
        // `call $+5; pop reg` and `call $+5; mov reg, [esp]`: take the
        // pushed return address as the base.
        if let Some(pc) = pending {
            if mnemonic == Mnemonic::Pop
                && instruction.op0_kind() == OpKind::Register
                && instruction.op0_register().size() == 4
                && let Some(register) = gpr32(instruction.op0_register())
            {
                self.base = Some((register, pc));
                return;
            }
            if mnemonic == Mnemonic::Mov
                && instruction.op_count() == 2
                && instruction.op0_kind() == OpKind::Register
                && instruction.op1_kind() == OpKind::Memory
                && instruction.memory_base() == Register::ESP
                && instruction.memory_index() == Register::None
                && instruction.memory_displacement32() == 0
                && !matches!(instruction.segment_prefix(), Register::FS | Register::GS)
                && let Some(register) = gpr32(instruction.op0_register())
            {
                self.base = Some((register, pc));
                return;
            }
        }
        // `call $+5` pushes the next address. Remember it for the pop or
        // stack load right after.
        if instruction.flow_control() == FlowControl::Call
            && instruction.op0_kind() == OpKind::NearBranch32
            && instruction.near_branch_target() == instruction.next_ip()
        {
            self.pending = Some(instruction.next_ip() & u64::from(u32::MAX));
            return;
        }
        // Calls preserve EBX, ESI, EDI and EBP in i386 cdecl; the volatile
        // registers lose the base.
        if matches!(
            instruction.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) {
            if self.base.is_some_and(|(register, _)| {
                matches!(register, Register::EAX | Register::ECX | Register::EDX)
            }) {
                self.base = None;
            }
            return;
        }
        let Some((base_register, base)) = self.base else {
            return;
        };
        // `add/sub reg, imm` adjusts the known base.
        if matches!(mnemonic, Mnemonic::Add | Mnemonic::Sub)
            && instruction.op_count() == 2
            && instruction.op0_kind() == OpKind::Register
            && gpr32(instruction.op0_register()) == Some(base_register)
            && let Some(immediate) = immediate(instruction, 1)
        {
            let updated = if mnemonic == Mnemonic::Add {
                (base as u32).wrapping_add(immediate)
            } else {
                (base as u32).wrapping_sub(immediate)
            };
            self.base = Some((base_register, u64::from(updated)));
            return;
        }
        // `mov dest, src` of two registers copies or drops the base.
        if mnemonic == Mnemonic::Mov
            && instruction.op_count() == 2
            && instruction.op0_kind() == OpKind::Register
            && instruction.op1_kind() == OpKind::Register
            && instruction.op0_register().size() == 4
            && instruction.op1_register().size() == 4
            && let (Some(destination), Some(source)) = (
                gpr32(instruction.op0_register()),
                gpr32(instruction.op1_register()),
            )
        {
            if destination == base_register && source == base_register {
                return;
            }
            if source == base_register {
                self.base = Some((destination, base));
                return;
            }
            if destination == base_register {
                self.base = None;
                return;
            }
        }
        if implicitly_writes(instruction, base_register)
            || (mentions_register(instruction, base_register)
                && writes_register(instruction, base_register, factory))
        {
            self.base = None;
        }
    }
}

fn gpr32(register: Register) -> Option<Register> {
    match register.full_register32() {
        register @ (Register::EAX
        | Register::ECX
        | Register::EDX
        | Register::EBX
        | Register::ESP
        | Register::EBP
        | Register::ESI
        | Register::EDI) => Some(register),
        _ => None,
    }
}

fn mentions_register(instruction: &Instruction, register: Register) -> bool {
    (0..instruction.op_count()).any(|index| {
        instruction.op_kind(index) == OpKind::Register
            && gpr32(instruction.op_register(index)) == Some(register)
    })
}

fn writes_register(
    instruction: &Instruction,
    register: Register,
    factory: &mut InstructionInfoFactory,
) -> bool {
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            gpr32(used.register()) == Some(register)
                && matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::ReadWrite
                        | OpAccess::CondWrite
                        | OpAccess::ReadCondWrite
                )
        })
}

fn implicitly_writes(instruction: &Instruction, register: Register) -> bool {
    use Register::{EAX, EBP, EBX, ECX, EDI, EDX, ESI, ESP};
    match instruction.mnemonic() {
        Mnemonic::Cpuid => matches!(register, EAX | EBX | ECX | EDX),
        Mnemonic::Rdtsc => matches!(register, EAX | EDX),
        Mnemonic::Mul | Mnemonic::Imul | Mnemonic::Div | Mnemonic::Idiv
            if instruction.op_count() == 1 =>
        {
            matches!(register, EAX | EDX)
        }
        Mnemonic::Cwd | Mnemonic::Cdq => register == EDX,
        Mnemonic::Popad => true,
        Mnemonic::Leave | Mnemonic::Enter => matches!(register, EBP | ESP),
        Mnemonic::Loop | Mnemonic::Loope | Mnemonic::Loopne => register == ECX,
        _ => {
            matches!(register, ESI | EDI | ECX)
                && (instruction.has_rep_prefix() || instruction.has_repne_prefix())
        }
    }
}

fn immediate(instruction: &Instruction, operand: u32) -> Option<u32> {
    match instruction.op_kind(operand) {
        OpKind::Immediate8 => Some(u32::from(instruction.immediate8())),
        OpKind::Immediate8to32 => Some(instruction.immediate8to32() as u32),
        OpKind::Immediate16 => Some(u32::from(instruction.immediate16())),
        OpKind::Immediate32 => Some(instruction.immediate32()),
        _ => None,
    }
}
