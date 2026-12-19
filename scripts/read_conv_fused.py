"""Read a completed conv_fused SRAM run via SWD HOTPLUG and verify it with NumPy."""
import argparse
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import zlib

import numpy as np

ELF = Path('Template_FSBL.elf')
ROWS = (64, 256, 512, 1024)
STEPS, RUNS = 16, 64
CPU_MHZ = 600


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


def require(ok, message):
    if not ok:
        raise SystemExit(f'FAIL: {message}')


def matrix(seed, rows=64):
    data = np.empty(rows*64, dtype=np.int32)
    for i in range(data.size):
        seed = (1664525 * seed + 1013904223) & 0xffffffff
        data[i] = (seed >> 24) - 128
    return data.reshape(rows, 64)


def m16(a):
    return a.astype(np.int8).reshape(-1, 4, 16).transpose(1, 0, 2).tobytes()


def weights(w):
    return w.astype(np.int8).reshape(4, 16, 4, 16).transpose(0, 2, 1, 3).tobytes()


def check_bytes(name, addr, expected):
    actual = read_memory(addr, len(expected))
    diff = sum(a != b for a, b in zip(actual, expected))
    print(f'{name:12s} 0x{addr:08x} vs host: {diff}/{len(actual)} different bytes')
    require(not diff, name)


def check_crc(name, actual, expected):
    for i, (crc, buf) in enumerate(zip(actual, expected, strict=True), 1):
        host = zlib.crc32(buf)
        require(crc == host, f'{name} step {i}: board={crc:08x} host={host:08x}')
    print(f'{name}: {len(actual)}/{STEPS} CRC32 match, first={actual[0]:08x} last={actual[-1]:08x}')


def gemm(data, x, w):
    y = ((x @ w.T) >> 9).clip(-128, 127)
    for rows, row in zip(ROWS, struct.iter_unpack('<7I', data), strict=True):
        require(row[0] == rows, 'GEMM shape')
        for i, mode in enumerate(('standard', 'fast')):
            cyc = row[1+i] / RUNS
            errors, crc = row[3+i], row[5+i]
            require(cyc > 0 and not errors and crc == zlib.crc32(m16(y[:rows])), f'M={rows} {mode}')
            us = cyc / CPU_MHZ
            rate = rows*64*64 / (us*1000)
            print(f'M={rows:4d} {mode:8s} {cyc:9.2f} cyc {us:8.3f} us {rate:7.3f} GMAC/s '
                  f'{2*rate:7.3f} GOPS crc={crc:08x} err={errors}')
    check_bytes('X1024', 0x34270000, m16(x))
    check_bytes('W0', 0x342e0000, weights(w))
    check_bytes('Y1024', 0x34200000, m16(y))


def learning(row, x, w):
    ticks, update, loop, err_y, err_w, clips = row[:6]
    require(min(ticks, update, loop) > 0 and not (err_y or err_w), 'learning counters')
    n = np.arange(64)
    clipped = 0
    ys, ws = [], []
    for t in range(STEPS):
        y = ((x @ w.T) >> 9).clip(-128, 127)
        k = (n + 5*t) % 64
        delta = np.where(np.signbit(x[t, k]) == np.signbit(y[t, n]), 16, -16)
        new = w[n, k] + delta
        w[n, k] = new.clip(-128, 127)
        clipped += np.count_nonzero(w[n, k] != new)
        ys.append(m16(y))
        ws.append(weights(w))
    require(clips == clipped > 0, 'learning saturation')
    print(f'Learning: err_y={err_y} err_w={err_w} clipped={clips} loop={loop/CPU_MHZ:.3f} us')
    for name, total in [('GEMM', ticks), ('update', update), ('continuous', loop)]:
        print(f'  {name:10s} {total/STEPS:9.2f} cyc {total/STEPS/CPU_MHZ:8.3f} us/step')
    check_crc('Y', row[6:6+STEPS], ys)
    check_crc('W', row[6+STEPS:], ws)
    check_bytes('learning Y', 0x34211000, ys[-1])
    check_bytes('learning W', 0x342e2000, ws[-1])


def fusion(data, x, w):
    s = (x >= 0).astype(np.int32)
    v = matrix(0x98765432)
    th = 48 + (matrix(0xabcdef01) & 31)
    spikes, volts, fired = [], [], []
    ties = 0
    for _ in range(STEPS):
        current = ((s @ w.T) >> 2).clip(-128, 127)
        cand = ((3*v + 4*current) >> 2).clip(-128, 127)
        s = (cand >= th).astype(np.int32)
        v = (cand - 64*s).clip(-128, 127)
        spikes.append(m16(s))
        volts.append(m16(v))
        fired.append(int(s.sum()))
        ties += np.count_nonzero(cand == th)
    print(f'Host spikes={fired}, V_cand==V_th: {ties}')
    require(min(fired) > 0 and ties > 0, 'inactive test sequence')
    for clocks, row in zip(((300, 400), (800, 600)), struct.iter_unpack('<42I', data), strict=True):
        cpu, npu, ram, scalar, mve, single, loop, err_s, err_v, err_mve = row[:10]
        require((cpu, npu, ram) == tuple(i*10**6 for i in (CPU_MHZ, *clocks)), 'clocks')
        require(min(scalar, mve, single, loop) > 0 and not (err_s or err_v or err_mve), 'fusion counters')
        print(f'Fusion {cpu/1e6:g}/{npu/1e6:g}/{ram/1e6:g} MHz err_s={err_s} err_v={err_v} err_mve={err_mve}')
        for name, cyc in [('scalar', scalar/STEPS), ('MVE', mve/STEPS),
                          ('single', single/RUNS), ('loop', loop/STEPS)]:
            print(f'  {name:7s} {cyc:11.2f} cyc {cyc/CPU_MHZ:9.3f} us/step')
        print(f'  16 steps {loop/CPU_MHZ:.3f} us, vs scalar {scalar/loop:.2f}x vs MVE {mve/loop:.2f}x')
        check_crc('S', row[10:10+STEPS], spikes)
        check_crc('V', row[10+STEPS:], volts)
    check_bytes('S16 + S15', 0x34290000, spikes[-1]+spikes[-2])
    check_bytes('V16 + V15', 0x34220000, volts[-1]+volts[-2])
    check_bytes('synapses', 0x342e4000, weights(w))
    check_bytes('threshold', 0x342e6000, m16(th))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elf', type=Path, default=ELF)
    args = parser.parse_args()
    nm = subprocess.check_output(['arm-none-eabi-nm', '-S', args.elf], text=True)
    symbol = next(line for line in nm.splitlines() if line.endswith(' B report'))
    print(symbol)
    addr, size = (int(v, 16) for v in symbol.split()[:2])
    require(size == 4*(8 + 7*len(ROWS) + 38 + 2*42), 'report size')
    data = read_memory(addr, size)
    magic, stage, error, iteration, running, warmup, runs, steps = struct.unpack_from('<8I', data)
    print(f'magic={magic:08x} stage={stage:04x} error_line={error} iter={iteration} '
          f'running={running:03x} warmup={warmup} runs={runs} steps={steps}')
    require((magic, stage, error, running, warmup, runs, steps) ==
            (0x43464632, 0x600d, 0, 0, 8, RUNS, STEPS), 'incomplete or failed report')
    x = matrix(0x13579bdf, max(ROWS))
    w = matrix(0x2468ace0)
    offset = 32 + 28*len(ROWS)
    gemm(data[32:offset], x, w)
    learning(struct.unpack_from('<38I', data, offset), x[:64], w.copy())
    fusion(data[offset+38*4:], x[:64], w)
    print('PASS')


if __name__ == '__main__':
    main()
