"""Read the live SRAM report via SWD HOTPLUG. Does not reset or flash the board."""
import argparse
from functools import lru_cache
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

ELF = Path('Template_FSBL.elf')
HEADER = struct.Struct('<9I')
ROW = struct.Struct('<23I')
METHODS = ('scalar', 'MVE', 'standard', 'fast')
CASES = ((64, 64, 64, 9), (16, 64, 64, 9), (64, 16, 64, 8), (24, 37, 29, 9))


def read_memory(address, size):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'sram.bin'
        cmd = ['stm32_programmer_cli', '-c', 'port=SWD', 'mode=HOTPLUG',
               '-u', hex(address), str(size), str(target)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=15)
        if proc.returncode or not target.exists() or target.stat().st_size != size:
            raise SystemExit(re.sub(r'\x1b\[[0-9;]*m', '', proc.stdout))
        return target.read_bytes()


def matrix(count, seed):
    a = []
    for _ in range(count):
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        a.append((seed >> 24) - 128)
    return a


@lru_cache(None)
def reference(m, k, n, shift, seed):
    x = matrix(m * k, 0x13579bdf)
    w = matrix(n * k, seed)
    y = bytearray()
    for i in range(m):
        for j in range(n):
            dot = sum(x[i*k+t] * w[j*k+t] for t in range(k))
            y.append(max(-128, min(dot >> shift, 127)) & 255)
    return bytes(y)


def check_packed(m, k, n, y):
    """Reconstruct the DMA stream by iteration order, not the firmware's index formula."""
    x = matrix(m * k, 0x13579bdf)
    w = matrix(n * k, 0xdeadbeef)

    def activation(a, channels):
        return bytes(a[i*channels+j] & 255 if j < channels else 0
                     for base in range(0, channels, 16) for i in range(m)
                     for j in range(base, base + 16))

    weights = bytes(w[j*k+t] & 255 if j < n and t < k else 0
                    for nb in range(0, n, 16) for kb in range(0, k, 16)
                    for j in range(nb, nb + 16) for t in range(kb, kb + 16))
    errors = 0
    for name, address, expected in (('X', 0x34270000, activation(x, k)),
                                    ('W', 0x342e0000, weights),
                                    ('Y', 0x34271000, activation(y, n))):
        packed = read_memory(address, len(expected))
        diff = sum(a != b for a, b in zip(packed, expected))
        print(f'last packed {name} vs host: {diff}/{len(packed)} different bytes')
        errors += diff
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elf', type=Path, default=ELF)
    args = parser.parse_args()
    nm = subprocess.check_output(['arm-none-eabi-nm', '-S', args.elf], text=True)
    symbol = next(line for line in nm.splitlines() if line.endswith(' B report'))
    print(symbol)
    addr, size = (int(v, 16) for v in symbol.split()[:2])
    data = read_memory(addr, size)
    magic, stage, error, row, method, iteration, running, warmup, runs = HEADER.unpack_from(data)
    print(f'magic={magic:08x} stage={stage:04x} error_line={error} row={row} '
          f'method={method} iter={iteration} SE9={running:08x} warmup={warmup} runs={runs}')
    if magic != 0x43415632 or (warmup, runs) != (8, 64) or stage not in (0x600d, 0xdead):
        raise SystemExit('No completed report for this firmware')
    rows = list(ROW.iter_unpack(data[HEADER.size:]))
    valid = stage == 0x600d and not error and len(rows) == 2 * len(CASES)
    for index, result in enumerate(rows):
        cpu, npu, ram, m, k, n, shift = result[:7]
        if (m, k, n, shift) != CASES[index % len(CASES)] or not cpu:
            valid = False
            break
        ticks, crc, errors = result[7:11], result[11:15], result[15:19]
        changed, changed_err, low, high = result[19:]
        original = reference(m, k, n, shift, 0x2468ace0)
        updated = reference(m, k, n, shift, 0xdeadbeef)
        print(f'{cpu/1e6:g}/{npu/1e6:g}/{ram/1e6:g} MHz  {m}x{k}x{n} >>{shift} '
              f'[-128,+127]={low},{high} host={zlib.crc32(original):08x} '
              f'changed={changed:08x}/{zlib.crc32(updated):08x} err={changed_err}')
        clocks = (300000000, 400000000) if index < len(CASES) else (800000000, 600000000)
        valid &= cpu == 600000000 and (npu, ram) == clocks
        valid &= (changed == zlib.crc32(updated) != crc[0] and not changed_err
                  and (low, high) == (original.count(128), original.count(127)) and min(low, high) > 0)
        for name, total, signature, err in zip(METHODS, ticks, crc, errors):
            cycles = total / runs
            us = cycles * 1e6 / cpu
            rate = m * k * n / (us * 1000) if us else 0
            print(f'  {name:8s} {cycles:10.2f} cyc {us:9.3f} us {rate:7.3f} GMAC/s '
                  f'{2*rate:7.3f} GOPS crc={signature:08x} err={err}')
            valid &= total > 0 and not err and signature == zlib.crc32(original)
    if not valid:
        raise SystemExit('FAIL')
    if check_packed(m, k, n, updated):
        raise SystemExit('FAIL')
    print('PASS')


if __name__ == '__main__':
    main()
