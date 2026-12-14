#!/usr/bin/env python3
"""Read and decode PrimReport from STM32N657 SRAM over SWD HOTPLUG."""

import argparse
import re
import struct
import subprocess
import sys


def strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def find_symbol(elf_path: str, symbol: str) -> int:
    out = subprocess.check_output(["arm-none-eabi-nm", elf_path], text=True)
    m = re.search(rf"^([0-9a-fA-F]+)\s+\w\s+{re.escape(symbol)}$", out, re.M)
    if not m:
        raise RuntimeError(f"Symbol '{symbol}' not found in {elf_path}")
    return int(m.group(1), 16)


def read_sram_words(addr: int, nbytes: int) -> bytes:
    out = subprocess.check_output(
        [
            "stm32_programmer_cli",
            "-c",
            "port=SWD",
            "mode=HOTPLUG",
            "-r32",
            hex(addr),
            hex(nbytes),
        ],
        text=True,
    )
    words = []
    for line in strip_ansi(out).splitlines():
        m = re.match(r"^0x[0-9a-fA-F]+\s*:\s*(.*)$", line.strip())
        if m:
            words.extend(int(x, 16) for x in m.group(1).split())
    return struct.pack("<" + "I" * len(words), *words)


def main() -> int:
    parser = argparse.ArgumentParser(description="Decode PrimReport via SWD HOTPLUG")
    parser.add_argument("elf", help="Path to built Template_FSBL.elf")
    parser.add_argument("--runs", type=int, default=64, help="Benchmark iterations")
    args = parser.parse_args()

    addr = find_symbol(args.elf, "report")
    raw = read_sram_words(addr, 0xE0)

    fmt = "<38I16B16B9I"
    vals = struct.unpack(fmt, raw[: struct.calcsize(fmt)])

    names = [
        "stage", "hz", "error",
        "ge_true_val", "ge_false_val", "eq_true_val",
        "not_sample_in", "not_sample_out",
        "err_ge", "err_eq", "err_lt", "err_le", "err_gt",
        "err_and", "err_or", "err_xor",
        "err_not_logical", "err_not_bitwise", "err_affine",
        "err_fused_std", "err_fused_fast", "err_mve",
        "lif3_ok", "err_lif3_spike", "err_lif3_vnext",
        "cyc_lif3_fast", "cyc_lif3_mve",
        "err_nc_fused", "err_nc_lif3_spike", "err_nc_lif3_vnext",
        "cyc_nc_fused_300", "cyc_nc_lif3_300",
        "clk_boost_ok", "err_boost_fused", "err_boost_lif3_spike",
        "err_boost_lif3_vnext", "cyc_nc_fused_800", "cyc_nc_lif3_800",
    ]
    hz = vals[1] or 600_000_000
    print(f"report @ {hex(addr)}  (CPU = {hz / 1e6:.1f} MHz)")
    print("-" * 68)
    for k, v in zip(names, vals[:38]):
        if "val" in k or "sample" in k:
            print(f"{k:22s} = {v} (0x{v:02x})")
        elif k.startswith("cyc_"):
            per = v / args.runs
            print(f"{k:22s} = {v:10d} total | {per:8.1f} cyc | {per / (hz / 1e6):6.2f} us")
        else:
            print(f"{k:22s} = {v}")

    bench_names = [
        "cyc_scalar", "cyc_mve", "cyc_npu_std", "cyc_npu_fast",
        "fast_clean", "fast_trig", "fast_wait", "fast_clr", "fast_inval",
    ]
    print("-" * 68)
    for k, v in zip(bench_names, vals[38 + 32 :]):
        per = v / args.runs
        print(f"{k:22s} = {v:10d} total | {per:8.1f} cyc | {per / (hz / 1e6):6.2f} us")
    return 0


if __name__ == "__main__":
    sys.exit(main())
