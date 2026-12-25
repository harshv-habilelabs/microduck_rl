"""uart_latency_test.py - find out WHERE the time goes in one servo read on this port.

Put it next to st3215.py and run (one servo connected is enough):
    python3 uart_latency_test.py --port /dev/ttyS3 --id 6

It never moves a servo (it only reads the present position).
Times a servo read in pieces, two ways:
  A) the way st3215.py does it:  reset_input_buffer, write, flush (tcdrain), read reply
  B) the same without flush()
"""
import argparse
import sys
import time

import st3215 as st


def stat(name, xs):
    xs = sorted(xs)
    print(f"  {name:34s} min {xs[0]*1e3:6.2f}   median {xs[len(xs)//2]*1e3:6.2f}   max {xs[-1]*1e3:6.2f} ms")


def run(ser, pkt, n, use_flush):
    t_reset, t_write, t_flush, t_first, t_rest, t_total, bad = [], [], [], [], [], [], 0
    for _ in range(n):
        a = time.perf_counter()
        ser.reset_input_buffer()
        b = time.perf_counter()
        ser.write(pkt)
        c = time.perf_counter()
        if use_flush:
            ser.flush()
        d = time.perf_counter()
        first = ser.read(1)          # first byte of the reply
        e = time.perf_counter()
        rest = ser.read(7)           # reply to a 2-byte READ is 8 bytes in total
        f = time.perf_counter()
        if len(first) != 1 or len(rest) != 7:
            bad += 1
            continue
        t_reset.append(b - a)
        t_write.append(c - b)
        t_flush.append(d - c)
        t_first.append(e - d)
        t_rest.append(f - e)
        t_total.append(f - a)
    return t_reset, t_write, t_flush, t_first, t_rest, t_total, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--id", type=int, required=True, help="ID of a connected ST3215")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("-n", type=int, default=100, help="reads per test")
    args = ap.parse_args()

    bot = st.ST3215(args.port, args.baud, timeout=0.05)
    ser = bot.ser
    if not bot.ping(args.id):
        sys.exit(f"Servo {args.id} does not answer on {args.port}.")
    print(f"{args.port} @ {args.baud}, servo {args.id}, {args.n} reads each\n")
    pkt = bot._packet(args.id, st.READ, [st.ADDR_PRESENT, 2])

    t0 = time.perf_counter()
    for _ in range(args.n):
        bot.position(args.id)
    per_call = (time.perf_counter() - t0) / args.n
    print(f"st3215.position() as used by the script: {per_call*1e3:.2f} ms per read\n")

    for label, flush in (("A) with flush()", True), ("B) without flush()", False)):
        r = run(ser, pkt, args.n, flush)
        print(label + (f"   (failed reads: {r[6]})" if r[6] else ""))
        if not r[5]:
            print("  no successful reads\n")
            continue
        stat("reset_input_buffer", r[0])
        stat("write", r[1])
        stat("flush (wait for TX done)", r[2])
        stat("wait for FIRST reply byte", r[3])
        stat("read remaining 7 bytes", r[4])
        stat("TOTAL per read", r[5])
        print()

    print("How to read this: the biggest line is where the time goes.\n"
          "  flush large        -> tcdrain is slow on this UART; skipping it (B) is the fix.\n"
          "  first byte large   -> the UART delays delivering received bytes (driver/DMA/FIFO).\n"
          "  remaining bytes large -> bytes arrive in slow bursts (FIFO trigger level).\n"
          "Paste this whole output.")
    bot.close()


if __name__ == "__main__":
    main()
