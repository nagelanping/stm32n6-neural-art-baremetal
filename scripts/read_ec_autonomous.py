"""Validate the EC SRAM run, including the live EC program, via SWD HOTPLUG."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

import numpy as np

ELF = Path('Template_FSBL.elf')
ECASM = os.environ.get('ECASM', '/opt/ST/STEdgeAI/4.1/Utilities/linux/ecasm')
STEPS, RUNS, SIZE = 16, 64, 4096
HEADER, RESULT = struct.Struct('<13I'), struct.Struct('<23I')


def require(ok, message):
    if not ok:
        raise SystemExit(f'FAIL: {message}')


def read_memory(address, size):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / 'sram.bin'
        cmd = ['stm32_programmer_cli', '-c', 'port=SWD', 'mode=HOTPLUG',
               '-u', hex(address), str(size), str(target)]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=20)
        if proc.returncode or not target.exists() or target.stat().st_size != size:
            raise SystemExit(re.sub(r'\x1b\[[0-9;]*m', '', proc.stdout))
        return target.read_bytes()


def matrix(seed, rows=64):
    data = np.empty(rows*64, dtype=np.int32)
    for i in range(data.size):
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        data[i] = (seed >> 24) - 128
    return data.reshape(rows, 64)


def m16(a):
    return a.astype(np.int8).reshape(-1, 4, 16).transpose(1, 0, 2).tobytes()


def reference(w):
    s = (matrix(0x13579bdf) >= 0).astype(np.int32)
    v = matrix(0x98765432)
    th = 48 + (matrix(0xabcdef01) & 31)
    for _ in range(STEPS):
        prev_s, prev_v = s, v
        current = ((s @ w.T) >> 2).clip(-128, 127)
        cand = ((3*v + 4*current) >> 2).clip(-128, 127)
        s = (cand >= th).astype(np.int32)
        v = (cand - 64*s).clip(-128, 127)
    return tuple(map(m16, (s, prev_s, v, prev_v)))


def check_bytes(name, actual, expected):
    diff = sum(a != b for a, b in zip(actual, expected, strict=True))
    print(f'{name}: {diff}/{len(expected)} different bytes')
    require(not diff, name)


def check_blob(blob):
    require(struct.unpack_from('<2I', blob) == (0xca057a7a, 1345), 'EC prefix')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'swd.blob'
        path.write_bytes(blob)
        text = subprocess.check_output([ECASM, '[b]', path, '-a', '-i'], text=True)
        asm = re.findall(r'^\s*\d+ (\w+ .*)$', text, re.M)
        require(len(asm) == 657 and asm[-1] == 'stop 0x0', 'EC instruction count or stop')
        # Reassemble the disassembly independently, including the EC blob prefix.
        src = Path(tmp) / 'check.asm'
        src.write_text('\n'.join(asm)+'\n')
        subprocess.run([ECASM, '[a]', src, '-b'], check=True, stdout=subprocess.PIPE)
        check_bytes('ecasm round trip', Path(str(src)+'.bin').read_bytes(), blob)
    order = (14, 13, 25, 24, 23, 5, 6, 18, 17, 16, 15, 7, 10, 12, 9, 11)
    for t in range(STEPS):
        step = asm[t*41:(t+1)*41]
        src, dst = (t & 1)*SIZE, (1 - (t & 1))*SIZE
        s, v = 0x34290000, 0x34220000
        addr = [(u, s+src+1024*i) for i, u in enumerate((10, 12, 9, 11))]
        addr += [(5, v+src), (13, s+dst), (14, v+dst)]
        require(step[:7] == [f'write {u} 2 {a:#x}' for u, a in addr], f'ADDR step {t}')
        require(step[23:25] == [f'poll {u} 0 [31] 0x0 100' for u in (13, 14)], 'poll')
        for j, u in enumerate(order):
            en = int(asm[7+j].split()[-1], 0)
            require(en & 3 == 1 and step[7+j] == f'write {u} 0 {en:#x}' and
                    step[25+j] == f'write {u} 0 {en+1:#x}', f'CTRL step {t} page {u}')
    print(f'ecasm: 624 Write, 32 Poll, 1 Stop; blob CRC32={zlib.crc32(blob):08x}')


def timing(row, clocks, crcs, w):
    cpu, npu, ram, dots, direct, ec, kick, alone, both, parallel, busy, es, ev, ep = row[:14]
    require((cpu, npu, ram) == tuple(x*10**6 for x in (600, *clocks)), 'clock tree')
    require(not (es or ev or ep) and row[14:18] == crcs, 'SNN or CPU result')
    short_dots, short_both, short_cpu, short_busy = row[19:]
    require(0 < short_dots < dots <= 92*64 and
            min(direct, ec, kick, alone, both, parallel, short_both, short_cpu) > 0, 'counters')
    products = (matrix(0x31415926, (dots+63)//64) @ w.T).ravel()[:dots].astype('<i4').tobytes()
    require(row[18] == zlib.crc32(products), 'MVE CRC')
    print(f'M55/NPU/RAM={cpu/1e6:g}/{npu/1e6:g}/{ram/1e6:g} MHz; {dots} dots x 64, '
          f'MVE CRC32={row[18]:08x}, errors S/V/MVE={es}/{ev}/{ep}')
    for name, total in [('direct', direct), ('EC', ec), ('kick', kick), ('M55', alone),
                        ('both', both), ('M55 within both', parallel)]:
        us = total/RUNS/(cpu/1e6)
        step = f' {us/STEPS:.4f} us/step' if name in ('direct', 'EC') else ''
        print(f'  {name:16s} {total/RUNS:11.3f} cycles {us:9.4f} us{step}')
    overlap = (ec+alone-both)/min(ec, alone)
    print(f'  direct/EC={direct/ec:.4f}x overlap={overlap:.3%} '
          f'both/max-1={both/max(ec, alone)-1:+.3%} M55 delta={parallel/alone-1:+.3%} '
          f'EC busy after MVE={busy}/{RUNS}')
    print(f'  control: {short_dots} dots M55={short_cpu/RUNS/(cpu/1e6):.4f} us '
          f'both={short_both/RUNS/(cpu/1e6):.4f} us EC busy after MVE={short_busy}/{RUNS} '
          f'wall vs EC alone={short_both/ec-1:+.3%}')
    require(busy == 0 and short_busy == RUNS, 'EC completion not bracketed by MVE controls')
    return products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elf', type=Path, default=ELF)
    args = parser.parse_args()
    nm = subprocess.check_output(['arm-none-eabi-nm', '-S', args.elf], text=True)
    symbols = {}
    for line in nm.splitlines():
        if re.search(r' B (report|captures|products)$', line):
            print(line)
            symbols[line.split()[-1]] = tuple(int(x, 16) for x in line.split()[:2])
    addr, size = symbols['report']
    require(size == HEADER.size + 2*RESULT.size, 'report size')
    data = read_memory(addr, size)
    magic, stage, error, it, running, warm, runs, steps, base, length, ctrl, irq, bc = HEADER.unpack_from(data)
    print(f'SWD HOTPLUG: magic={magic:08x} stage={stage:04x} error_line={error} iter={it} '
          f'running={running:x} warmup={warm} runs={runs} steps={steps}')
    print(f'EC ADDR={base:08x} size={length} CTRL={ctrl:08x} IRQ={irq:08x} BC={bc:08x}')
    require((magic, stage, error, running, warm, runs, steps, irq, ctrl >> 31) ==
            (0x45434131, 0x600d, 0, 0, 8, RUNS, STEPS, 0, 0), 'incomplete or failed report')
    require((base, length, bc) == (0x342e8000, 5388, 657), 'EC location/size/instruction count')
    check_blob(read_memory(base, length))
    w = matrix(0x2468ace0)
    states = reference(w)
    crcs = tuple(map(zlib.crc32, states))
    require(crcs[::2] == (0xd9a70607, 0xdfbd69ae), 'Phase 3 CRC')
    print('S16/S15/V16/V15:', ' '.join(f'{c:08x}' for c in crcs))
    caps = read_memory(*symbols['captures'])
    require(len(caps) == 16*SIZE, 'capture size')
    for i, clocks in enumerate(((300, 400), (800, 600))):
        row = RESULT.unpack_from(data, HEADER.size + i*RESULT.size)
        products = timing(row, clocks, crcs, w)
        for j, mode in enumerate(('EC', 'both')):
            for k, name in enumerate(('S16+S15', 'V16+V15')):
                off = (4*i+2*j+k)*2*SIZE
                check_bytes(f'  {mode} {name}', caps[off:off+2*SIZE], states[2*k]+states[2*k+1])
    check_bytes('live S @34290000', read_memory(0x34290000, 2*SIZE), states[0]+states[1])
    check_bytes('live V @34220000', read_memory(0x34220000, 2*SIZE), states[2]+states[3])
    check_bytes('live MVE', read_memory(symbols['products'][0], len(products)), products)
    print('PASS')


if __name__ == '__main__':
    main()
