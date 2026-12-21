"""Time of the cut-head decoding on the Cortex-M55: load the decode benchmark build and read its results.

The decode benchmark build of the application (make APP_DECODE_BENCH=1, see README.md) decodes stored network outputs
with cut_decode/yolo_cut_decode.c and prints the CPU cycles per configuration on the ST-LINK serial port ("@DEC ...").
This script, in development mode (JP1 on 1, JP2 on 2, as for the benchmark; no camera needed):
  1. connects once under reset,
  2. loads the ELF into SRAM with ST's GDB server, like app_e2e_run.py, and runs it to the start of the benchmark
     (the hardware is initialized by then, so the RAM of the NPU is switched on),
  3. writes the test data of tools/decode_bench_data.py into that RAM at 0x342C0000 with the debugger and lets the
     firmware run on (nothing is written to the flash),
  4. reads the lines up to "@DEC end", checks the detections against the PC values and writes results/decode_bench.json.
usage: decode_bench_run.py [--data variants/decode_bench/decode_bench_data.bin] [--elf PATH] [--dry-run]
Needs pyserial: run it with the .bbvenv environment of the board benchmark.
"""
import argparse, glob, hashlib, json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import app_e2e_run as E

W = E.W
DATA_ADDR = 0x342C0000      # BENCH_DATA_ADDR in app_decode_bench.c
DATA_MAX = 0x343C0000 - DATA_ADDR
ELF = E.APP / "build_decodebench" / "Application" / "NUCLEO-N657X0-Q" / "Project.elf"
INIT = re.compile(r"@DEC init cpu_hz=(\d+) reps=(\d+) iou_milli=(\d+) max_keep=(\d+) magic=(\w+)")
RUN = re.compile(r"@DEC run size=(\d+) img=(\d+) layout=(\w+) opt=(\w+) conf_milli=(\d+) pass=(-?\d+) keep=(-?\d+) sum=(\d+) init=(\d+) "
                 r"warm=(\d+)/(\d+)/(\d+) cold=(\d+)/(\d+)/(\d+) nms=(\d+)/(\d+)/(\d+)")


def main():
    """Start the decode benchmark build on the board, write the test data into its RAM, read the "@DEC" lines, compare
    them with the PC values and write results/decode_bench.json (times converted from CPU cycles to us)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default=str(W / "variants" / "decode_bench" / "decode_bench_data.bin"))
    ap.add_argument("--elf", default=str(ELF))
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--dry-run", action="store_true", help="print the commands, touch neither board nor files")
    a = ap.parse_args()
    dry = a.dry_run
    out, res = W / "variants" / "decode_bench", W / "results" / "decode_bench.json"
    elf, data = Path(a.elf), Path(a.data)
    if not elf.exists() or b"@DEC init" not in elf.read_bytes():
        sys.exit(f"{E.rel(elf)} is missing or not a decode benchmark build; build it with: make -C {E.rel(E.APP)} -j2 SCR_LIB_SCREEN_ITF=UVCL APP_DECODE_BENCH=1")
    expected = json.loads(data.with_suffix(".json").read_text())
    plog = out / "programmer.log"
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))
    print(f"serial port: {ports[0] if ports else '(none found)'} at {E.BAUD} baud")
    if E.run([E.PROG, "-c", "port=SWD", "mode=UR", "ap=1"], plog, dry):
        sys.exit("Board does not answer: check the ST-LINK cable (CN9) and the jumpers (JP1 on 1, JP2 on 2)")
    E.run([E.PROG, "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], plog, dry, check=False)
    if data.stat().st_size > DATA_MAX:
        sys.exit(f"{E.rel(data)} is larger than the {DATA_MAX // 1024} KiB reserved for it")
    # Same start as app_e2e_run.py, but stop at the benchmark and write the test data into the RAM before it runs.
    E.gdb_script = lambda elf: "\n".join(["set pagination off", "set confirm off", f"target remote 127.0.0.1:{E.GDB_PORT}", "load",
                                          "tbreak app_decode_bench_run", "continue", f"restore {data} binary {DATA_ADDR:#x}",
                                          f"x/2wx {DATA_ADDR:#x}", "detach", "quit", ""])
    if dry:
        E.ram_load(elf, out, dry)
        return
    if not ports:
        sys.exit("No ST-LINK serial port /dev/cu.usbmodem* found")
    reader = E.Reader(ports[0], out / "serial.log")
    reader.start()
    if E.ram_load(elf, out, dry):
        sys.exit(2)
    t0 = time.time()
    while time.time() - t0 < a.timeout and not any("@DEC end" in s for _, s in reader.lines):
        time.sleep(0.5)
    reader.stop = True
    reader.join(timeout=2)
    text = [s for _, s in reader.lines]
    init = next((m for s in text if (m := INIT.search(s))), None)
    if init is None or init.group(5) != "ok" or not any("@DEC end" in s for s in text):
        sys.exit(f"benchmark did not finish, see {out / 'serial.log'}")
    # us(): CPU cycles to microseconds, with the CPU clock that the firmware reports
    hz = int(init.group(1)); us = lambda c: round(int(c) * 1e6 / hz, 1)
    # PC values by (image size, image number, threshold in thousandths)
    exp = {(s["size"], int(i), int(m)): v for s in expected["sets"] for i, d in s["images"].items() for m, v in d.items()}
    runs, bad = [], 0
    for s in text:
        if m := RUN.search(s):
            # t: nine cycle counts, min/mean/max of the warm decoding, the cold decoding and the NMS
            size, img, layout, opt, cm, npass, keep, chk, tinit, *t = m.groups()
            e = exp[(int(size), int(img), int(cm))]
            ok = (int(npass), int(keep), int(chk)) == (e["pass"], e["keep"], e["sum"])
            bad += not ok
            t = [us(x) for x in t]
            runs.append({"size": int(size), "image": int(img), "layout": layout, "opt": opt, "conf": int(cm) / 1000,
                         "anchors_passing": int(npass), "detections_after_nms": int(keep), "same_as_pc": ok, "init_us": us(tinit),
                         "decode_warm_us": dict(zip(("min", "mean", "max"), t[0:3])), "decode_cold_us": dict(zip(("min", "mean", "max"), t[3:6])),
                         "nms_us": dict(zip(("min", "mean", "max"), t[6:9]))})
    result = {
        "what": "cut-head decoding (cut_decode/yolo_cut_decode.c) on the Cortex-M55 of the NUCLEO-N657X0-Q, on stored INT8 network outputs "
                "of the board benchmark; decoding alone, without camera and without running the network",
        "firmware": E.rel(elf), "firmware_sha256": hashlib.sha256(elf.read_bytes()).hexdigest()[:16],
        "cpu_hz": hz, "repetitions": int(init.group(2)), "nms_iou": int(init.group(3)) / 1000, "nms_max_keep": int(init.group(4)),
        "unit": "us",
        "definitions": {
            "init_us": "ycd_init: the two 256-entry tables per scale, once per model and threshold (not per image)",
            "decode_warm_us": "ycd_decode, repeated back to back (tensors in the data cache)",
            "decode_cold_us": "ycd_decode after the tensors were removed from the data cache, as after an inference",
            "nms_us": "ycd_nms on the decoded detections",
            "opt": "Os: compiled like the application; O3: the same source compiled with -O3",
            "layout": "memory layout of the tensors, chw or hwc; the tensors lie in AXISRAM3/4, the RAM of the NPU activations",
            "same_as_pc": "anchors passing, detections after NMS and a checksum over anchors and classes equal the PC run of the same C code"},
        "sets": [{k: v for k, v in s.items() if k != "images"} | {"images": [int(i) for i in s["images"]]} for s in expected["sets"]],
        "all_same_as_pc": bad == 0, "runs": runs}
    res.write_text(json.dumps(result, indent=1))
    print(f"{len(runs)} runs, {bad} differ from the PC, cpu {hz / 1e6:.0f} MHz -> {E.rel(res)}")
    for r in runs:
        if r["conf"] == 0.25:
            print(f"  {r['size']} px img {r['image']:3d} {r['layout']} {r['opt']}: pass {r['anchors_passing']:3d}  decode cold {r['decode_cold_us']['mean']:8.1f} us  "
                  f"warm {r['decode_warm_us']['mean']:8.1f} us  nms {r['nms_us']['mean']:6.1f} us  {'ok' if r['same_as_pc'] else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
