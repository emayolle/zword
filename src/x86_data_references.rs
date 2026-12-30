use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory,
    InstructionInfoOptions, Mnemonic, OpAccess, OpKind, Register,
};

use crate::{analysis::InstructionRecord, ir::decode_hex_into};

use super::{DataUse, ReferenceKind};
use crate::x86_pic::Pic32;

pub(super) struct Detector {
    instruction_info: InstructionInfoFactory,
    pic: Pic32,
}

impl Default for Detector {
    fn default() -> Self {
        Self {
            instruction_info: InstructionInfoFactory::new(),
            pic: Pic32::default(),
        }
    }
}

impl Detector {
    pub(super) fn find(&mut self, record: &InstructionRecord) -> Option<DataUse> {
        // RIP addressing needs at least an opcode, a ModRM byte, and a disp32.
        let size = record.size as usize;
        let mut bytes = [0; 15];
        if !(6..=bytes.len()).contains(&size)
            || record.bytes.byte_len() != size
            || decode_hex_into(&record.bytes, &mut bytes) != Some(size)
        {
            return None;
        }

        let mut decoder =
            Decoder::with_ip(64, &bytes[..size], record.address, DecoderOptions::NONE);
        let instruction = decoder.decode();
        if instruction.len() != size {
            return None;
        }
        let kind = self.kind(&instruction)?;

        let offsets = decoder.get_constant_offsets(&instruction);
        let displacement_size = offsets.displacement_size();
        if displacement_size != 4 {
            return None;
        }
        let offset = offsets.displacement_offset();
        let displacement = i32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?);
        let next_ip = record.address.checked_add(u64::from(record.size))?;
        let target = next_ip.checked_add_signed(i64::from(displacement))?;
        Some(DataUse {
            target,
            kind,
            bytes,
            setup: None,
        })
    }
}

impl Detector {
    pub(super) fn reset(&mut self) {
        self.pic.reset();
    }

    /// A data reference of an i386 instruction, with the PIC base state
    /// carried across the function's instructions. Advances the state for
    /// every decoded instruction, including a `call $+5` and the `pop` that
    /// takes its address.
    pub(super) fn find_32(&mut self, record: &InstructionRecord) -> Option<DataUse> {
        let flow = record.flow.as_str();
        if !matches!(flow, "next" | "call" | "indirect_call") {
            return None;
        }
        let size = record.size as usize;
        let mut bytes = [0; 15];
        if !(1..=bytes.len()).contains(&size)
            || record.bytes.byte_len() != size
            || decode_hex_into(&record.bytes, &mut bytes) != Some(size)
        {
            return None;
        }
        let mut decoder =
            Decoder::with_ip(32, &bytes[..size], record.address, DecoderOptions::NONE);
        let instruction = decoder.decode();
        if instruction.is_invalid() || instruction.len() != size {
            return None;
        }
        if flow != "next" {
            self.pic.advance(&instruction, &mut self.instruction_info);
            return None;
        }
        let found = self.data_use_32(&instruction, bytes);
        self.pic.advance(&instruction, &mut self.instruction_info);
        found
    }

    fn data_use_32(&mut self, instruction: &Instruction, bytes: [u8; 15]) -> Option<DataUse> {
        if instruction.is_invalid()
            || instruction.flow_control() != FlowControl::Next
            || matches!(instruction.segment_prefix(), Register::FS | Register::GS)
            || instruction.has_op_mask()
        {
            return None;
        }
        let memory_operand = instruction
            .op_kinds()
            .position(|kind| kind == OpKind::Memory)? as u32;
        let target = if instruction.is_ip_rel_memory_operand() {
            instruction.ip_rel_memory_address()
        } else if instruction.memory_base() == Register::None
            && instruction.memory_index() == Register::None
        {
            u64::from(instruction.memory_displacement32())
        } else {
            self.pic.memory_target(instruction)?
        };
        let kind = self.kind_of_memory(instruction, memory_operand)?;
        Some(DataUse {
            target,
            kind,
            bytes,
            setup: None,
        })
    }

    /// How a fallthrough instruction uses its RIP-relative memory operand,
    /// if it has one that names a fixed data address.
    pub(super) fn kind(&mut self, instruction: &Instruction) -> Option<ReferenceKind> {
        if instruction.is_invalid()
            || instruction.flow_control() != FlowControl::Next
            || instruction.memory_base() != Register::RIP
            || matches!(instruction.segment_prefix(), Register::FS | Register::GS)
            || instruction.has_op_mask()
        {
            return None;
        }
        let memory_operand = instruction
            .op_kinds()
            .position(|kind| kind == OpKind::Memory)? as u32;
        self.kind_of_memory(instruction, memory_operand)
    }

    fn kind_of_memory(
        &mut self,
        instruction: &Instruction,
        memory_operand: u32,
    ) -> Option<ReferenceKind> {
        Some(match instruction.mnemonic() {
            Mnemonic::Lea => ReferenceKind::DataAddress,
            // Cache management can name a cache line without accessing the operand as data.
            Mnemonic::Clflush | Mnemonic::Clflushopt | Mnemonic::Clwb => return None,
            // A register bit index can select a different memory location from the encoded base.
            Mnemonic::Bt | Mnemonic::Btc | Mnemonic::Btr | Mnemonic::Bts
                if instruction.op1_kind() == OpKind::Register =>
            {
                return None;
            }
            _ => {
                let options = InstructionInfoOptions::NO_MEMORY_USAGE
                    | InstructionInfoOptions::NO_REGISTER_USAGE;
                let info = self.instruction_info.info_options(instruction, options);
                match info.op_access(memory_operand) {
                    OpAccess::Read => ReferenceKind::DataRead,
                    OpAccess::Write => ReferenceKind::DataWrite,
                    OpAccess::ReadWrite => ReferenceKind::DataReadWrite,
                    _ => return None,
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instruction(address: u64, bytes: &str) -> InstructionRecord {
        InstructionRecord {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
            text: "mov rax, [rip+1234h]".into(),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            jump_table: None,
            go_call: None,
            thumb_it: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    #[test]
    fn classifies_rip_operands_from_bytes_and_uses_end_of_instruction() {
        let mut detector = Detector::default();
        for (bytes, kind, target) in [
            ("488d0510000000", ReferenceKind::DataAddress, 0x1017),
            ("488b05f0ffffff", ReferenceKind::DataRead, 0x0ff7),
            ("c7051000000078563412", ReferenceKind::DataWrite, 0x101a),
            ("83051000000001", ReferenceKind::DataReadWrite, 0x1017),
        ] {
            let found = detector.find(&instruction(0x1000, bytes)).unwrap();
            assert_eq!(found.kind, kind, "{bytes}");
            assert_eq!(found.target, target, "{bytes}");
            let evidence = found.bytes[..bytes.len() / 2]
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            assert_eq!(evidence, bytes);
            assert!(found.setup.is_none());
        }
    }

    #[test]
    fn excludes_unresolved_and_non_access_operands() {
        let mut detector = Detector::default();
        for bytes in [
            "4881c078563412",       // add rax, imm32
            "488b05100000",         // truncated displacement
            "488b051000000090",     // mov followed by nop
            "488b80f0ffffff",       // mov rax, [rax+disp32]
            "67488b0510000000",     // mov rax, [eip+disp32]
            "64488b0510000000",     // mov rax, fs:[rip+disp32]
            "65488b0510000000",     // mov rax, gs:[rip+disp32]
            "ff1510000000",         // indirect call
            "0f1f0510000000",       // nop [rip+disp32]
            "0f180510000000",       // prefetchnta [rip+disp32]
            "0fae3d10000000",       // clflush [rip+disp32]
            "480fab0d10000000",     // bts [rip+disp32], rcx
            "62f17e496f0510000000", // masked vmovdqu32 zmm0{k1}, [rip+disp32]
        ] {
            assert!(
                detector.find(&instruction(0x1000, bytes)).is_none(),
                "{bytes}"
            );
        }

        let mut wrong_size = instruction(0x1000, "488b0510000000");
        wrong_size.size = 6;
        assert!(detector.find(&wrong_size).is_none());
        for (address, bytes) in [
            (0, "488b05f0ffffff"),
            (u64::MAX - 7, "488b0510000000"),
            (u64::MAX, "488b0500000000"),
        ] {
            assert!(detector.find(&instruction(address, bytes)).is_none());
        }
    }

    fn record(address: u64, bytes: &str, flow: &'static str) -> InstructionRecord {
        InstructionRecord {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
            text: String::new(),
            flow: flow.into(),
            successors: smallvec::SmallVec::new(),
            jump_table: None,
            go_call: None,
            thumb_it: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    #[test]
    fn i386_pic_base_resolves_lea_and_memory_uses() {
        let mut detector = Detector::default();
        // call $+5; pop ebx; lea eax, [ebx+0x1b]
        assert!(
            detector
                .find_32(&record(0x1000, "e800000000", "call"))
                .is_none()
        );
        assert!(detector.find_32(&record(0x1005, "5b", "next")).is_none());
        let lea = detector
            .find_32(&record(0x1006, "8d831b000000", "next"))
            .expect("the PIC lea is a data address");
        assert_eq!(lea.target, 0x1020);
        assert_eq!(lea.kind, ReferenceKind::DataAddress);

        // add ebx, 4; mov ecx, [ebx]
        assert!(
            detector
                .find_32(&record(0x100c, "83c304", "next"))
                .is_none()
        );
        let load = detector
            .find_32(&record(0x100f, "8b0b", "next"))
            .expect("the adjusted base resolves");
        assert_eq!(load.target, 0x1009);
        assert_eq!(load.kind, ReferenceKind::DataRead);

        // A call preserves EBX: mov eax, [ebx] still resolves after it.
        assert!(
            detector
                .find_32(&record(0x1011, "e800000000", "call"))
                .is_none()
        );
        let after_call = detector
            .find_32(&record(0x1016, "8b03", "next"))
            .expect("EBX survives a cdecl call");
        assert_eq!(after_call.target, 0x1009);

        // Writing EBX drops the base.
        assert!(
            detector
                .find_32(&record(0x1018, "bb78563412", "next"))
                .is_none()
        );
        assert!(detector.find_32(&record(0x101d, "8b03", "next")).is_none());
    }

    #[test]
    fn i386_absolute_memory_operands_are_data_references() {
        let mut detector = Detector::default();
        let row = detector
            .find_32(&record(0x1000, "a120810408", "next"))
            .expect("mov eax, [0x08048120]");
        assert_eq!(row.target, 0x0804_8120);
        assert_eq!(row.kind, ReferenceKind::DataRead);
    }
}
