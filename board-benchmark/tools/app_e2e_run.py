"""End-to-end timing of the camera application on the NUCLEO-N657X0-Q: load the timing build, read its summaries.

The timing build of the application (make APP_TIMING_LOG=1, see README.md) measures every frame of the camera loop
with the CPU cycle counter and prints one summary per 100 frames on the ST-LINK serial port (lines "@E2E ...").
This script starts that firmware and turns the summaries into one JSON file.

--mode ram (default) uses development mode, the same jumpers as the INT8 benchmark (JP1 on 1, JP2 on 2):
  1. connect once in under-reset mode (in development mode the programmer does not find the processor otherwise),
  2. reset, then write the model data to the external flash at 0x70380000 (the benchmark uses 0x71000000 and up,
     so both stay in the flash side by side; --skip-model-flash skips this step when the data is already there),
  3. start ST's GDB server, load the application ELF into SRAM with arm-none-eabi-gdb and let it run from main,
     the same way ST's n6_loader starts the benchmark firmware,
  4. read --windows summaries after --skip warm-up summaries (the first one contains the 4 s welcome screen).
--mode flash writes FSBL, signed application and model data instead; then JP2 goes to 1 and the board is power-cycled.
--capture-only only reads the serial port. --dry-run prints every command and touches neither board nor files.

usage: app_e2e_run.py [--name NAME] [--windows 5] [--skip 1] [--mode ram|flash] [--skip-model-flash]
                      [--capture-only] [--uvc-open] [--elf PATH] [--model-hex PATH] [--dry-run]
Result: results/app_e2e_<name>.json; raw serial log and tool logs in variants/app_e2e/<name>/ (not in git).
Needs pyserial: run it with the .bbvenv environment of the board benchmark (see run_variant.sh).
"""
import argparse, glob, hashlib, json, math, re, shlex, subprocess, sys, threading, time
from pathlib import Path

W = Path(__file__).resolve().parents[1]                       # board-benchmark/
REPO = W.parent
APP = REPO / "Application" / "NUCLEO-N657X0-Q"
TIMING_OUT = APP / "build_timing" / "Application" / "NUCLEO-N657X0-Q"
CFG = json.loads((W / "cfg" / "config.json").read_text())     # paths of the ST tools, shared with n6_loader
PROG = Path(CFG["cubeProgrammerCLI_binary_path"])
LOADER = PROG.parent / "ExternalLoader" / "MX25UM51245G_STM32N6570-NUCLEO.stldr"
GDBSERVER = Path(CFG["gdb_server_path"]) / "ST-LINK_gdbserver"
GDB = Path(CFG["gcc_binary_path"]) / "arm-none-eabi-gdb"
GDB_PORT = 61234
BAUD = 115200      # CONSOLE_Config() in main.c; the timing build keeps the application's UART settings
MARKER = b"@E2E init"  # only the timing build contains this text

STAT = re.compile(r"@E2E (\w+) n=(\d+) min=([-\d.]+) mean=([-\d.]+) max=([-\d.]+) sd=([-\d.]+)")
WIN = re.compile(r"@E2E window=(\d+) frames=(\d+) cpu_hz=(\d+) tick_ms=(\d+) cyc_ms=([-\d.]+)")
DETS = re.compile(r"@E2E dets n=(\d+) min=(\d+) mean=([-\d.]+) max=(\d+)")
END = re.compile(r"@E2E end window=(\d+)")
INIT = re.compile(r"@E2E init cpu_hz=(\d+) window=(\d+)")
MODEL = re.compile(r"NN model: (\S+)")
STAGES = ["isp", "capture", "pre", "infer", "post", "display"]
SPANS = ["loop", "latency", "period"]


def rel(p):
    """Path relative to the repository, so the JSON holds no local folder names."""
    try:
        return str(Path(p).resolve().relative_to(REPO))
    except ValueError:
        return Path(p).name


def show(cmd):
    """Print one command the way it would be typed in a shell."""
    print("+", " ".join(shlex.quote(str(c)) for c in cmd), flush=True)


def run(cmd, log, dry, check=True):
    """Run one tool call, append its output to log. CubeProgrammer sometimes reports errors with exit code 0."""
    show(cmd)
    if dry:
        return 0
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(log, "a") as f:
        f.write("+ " + " ".join(str(c) for c in cmd) + "\n" + r.stdout + "\n")
    bad = r.returncode != 0 or re.search(r"^\s*Error", r.stdout, re.M | re.I)
    if bad and check:
        print("\n".join(r.stdout.splitlines()[-6:]))
    return 1 if bad else 0


def prog(*args):
    """CubeProgrammer command (as a list) for the external flash: SWD hotplug connection, flash loader, then args."""
    # ap=1 is the access port of the Cortex-M55 (n6_loader uses the same)
    return [PROG, "-q", "-c", "port=SWD", "mode=hotplug", "ap=1", "--extload", LOADER, *args]


def gdb_script(elf):
    """GDB commands that load the program into SRAM and start it. The ELF itself is given on the gdb command line."""
    # Same steps as ST's gdb_n6_template.gdb: load the ELF into SRAM, run to main, then detach so the program runs on.
    return "\n".join(["set pagination off", "set confirm off", f"target remote 127.0.0.1:{GDB_PORT}", "load",
                      "tbreak main", "commands", "  detach", "  quit", "end", "continue", ""])


def ram_load(elf, out, dry):
    """Start ST's GDB server, load the ELF into SRAM with gdb and let it run. Returns 0, or 1 if the start failed.

    The logs gdbserver.log and gdb.log go to the folder out.
    """
    script = out / "load.gdb"
    srv = [GDBSERVER, "-d", "--frequency", "2000", "--apid", "1", "-v", "--port-number", str(GDB_PORT),
           "-cp", PROG.parent]
    show(srv + ["&"])
    show([GDB, "-batch", "-x", script, elf])
    if dry:
        print(f"--- {rel(script)} (written in a real run)\n{gdb_script(elf)}---")
        return 0
    script.write_text(gdb_script(elf))
    slog = open(out / "gdbserver.log", "w")
    server = subprocess.Popen([str(c) for c in srv], stdout=slog, stderr=subprocess.STDOUT)
    # Wait until the server listens. Its output may reach the file only in blocks, so after 5 s a server that is
    # still running is taken as ready (n6_loader does not wait at all).
    t0 = time.time()
    while "Waiting for debugger connection" not in (out / "gdbserver.log").read_text(errors="replace"):
        if server.poll() is not None:
            print("GDB server stopped, see", out / "gdbserver.log")
            return 1
        if time.time() - t0 > 5:
            break
        time.sleep(0.2)
    try:
        r = subprocess.run([str(GDB), "-batch", "-x", str(script), str(elf)], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, timeout=180)
        text = r.stdout
    except subprocess.TimeoutExpired as e:
        text = (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        text += "\n(timeout: the program did not reach main within 180 s)"
    (out / "gdb.log").write_text(text)
    try:
        server.wait(timeout=10)       # the server ends by itself when gdb detaches
    except subprocess.TimeoutExpired:
        server.terminate()
    # A good start prints the load ("Transfer rate"), the stop at main and "[Inferior 1 (Remote target) detached]".
    if "Transfer rate" not in text or "detached" not in text:
        print("ELF load failed, see", out / "gdb.log")
        print("\n".join(text.splitlines()[-8:]))
        return 1
    return 0


class Reader(threading.Thread):
    """Reads the serial port line by line into serial.log and keeps the arrival time of every summary end."""

    def __init__(self, port, log, fresh=False):
        """Open the port at BAUD. fresh=True first drops what was sent before this call (see below)."""
        super().__init__(daemon=True)
        import serial
        self.ser = serial.Serial(port, BAUD, timeout=0.5)
        if fresh:
            # The application already runs: drop the backlog first, otherwise old summaries (possibly of another scene)
            # come first and arrive all at once, which also spoils the host check. The ST-LINK keeps its own buffer and
            # sends it after the port is opened, so read until the line has been quiet for 1.5 s (a summary comes
            # every 6.7 s at 15 frames per second).
            last = t0 = time.monotonic()
            while time.monotonic() - last < 1.5 and time.monotonic() - t0 < 30:
                if self.ser.read(4096):
                    last = time.monotonic()
        self.log, self.lines, self.stop = open(log, "w"), [], False

    def run(self):
        """Thread body: store (arrival time in s, text) for every line until stop is set, then close the port."""
        buf = b""
        while not self.stop:
            buf += self.ser.read(4096)
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                text = line.decode(errors="replace").rstrip("\r")
                self.lines.append((time.monotonic(), text))
                self.log.write(text + "\n")
                self.log.flush()
        self.ser.close()


def parse(lines):
    """Group the @E2E lines into windows. Returns (windows, init, model)."""
    wins, cur, init, model = [], None, {}, None
    for t, s in lines:
        if m := MODEL.search(s):
            model = m.group(1)
        if m := INIT.search(s):
            init = {"cpu_hz": int(m.group(1)), "frames_per_window": int(m.group(2))}
        elif m := WIN.search(s):
            cur = {"window": int(m.group(1)), "frames": int(m.group(2)), "cpu_hz": int(m.group(3)),
                   "tick_ms": int(m.group(4)), "cyc_ms": float(m.group(5)), "stats": {}, "chars": len(s) + 1}
        elif cur is not None and (m := STAT.search(s)):
            n, mn, mean, mx, sd = int(m.group(2)), *map(float, m.group(3, 4, 5, 6))
            cur["stats"][m.group(1)] = {"n": n, "min": mn, "mean": mean, "max": mx, "sd": sd}
            cur["chars"] += len(s) + 1
        elif cur is not None and (m := DETS.search(s)):
            cur["dets"] = {"n": int(m.group(1)), "min": int(m.group(2)), "mean": float(m.group(3)),
                           "max": int(m.group(4))}
            cur["chars"] += len(s) + 1
        elif cur is not None and (m := END.search(s)):
            cur["chars"] += len(s) + 1
            cur["host_end_s"] = t
            wins.append(cur)
            cur = None
    return wins, init, model


def pool(parts):
    """Combine per-window statistics (n, min, mean, max, sd) into one."""
    parts = [p for p in parts if p["n"] > 0]
    n = sum(p["n"] for p in parts)
    if n == 0:
        return {"n": 0}
    mean = sum(p["n"] * p["mean"] for p in parts) / n
    # Sum of squares around the common mean: the spread inside every window plus the spread of the window means.
    ss = sum((p["n"] - 1) * p["sd"] ** 2 + p["n"] * (p["mean"] - mean) ** 2 for p in parts)
    return {"n": n, "min": min(p["min"] for p in parts), "mean": mean, "max": max(p["max"] for p in parts),
            "sd": math.sqrt(ss / (n - 1)) if n > 1 else 0.0}


def summarize(wins, used, init, model, a, elf):
    """Build the result from the used windows: pooled stage and span times in us, frames per second, detections
    per frame and the two clock checks (in ms)."""
    st = {k: pool([w["stats"][k] for w in used if k in w["stats"]]) for k in STAGES + SPANS}
    dets = [w["dets"] for w in used if "dets" in w]
    nd = sum(d["n"] for d in dets)
    # Clock check: SysTick (ms) and cycle counter cover the same span per window. A cycle counter that stopped
    # while the CPU slept in WFE would show up here as cyc_ms clearly below tick_ms.
    clock = [{"window": w["window"], "tick_ms": w["tick_ms"], "cyc_ms": w["cyc_ms"]} for w in used]
    # Host check with the PC clock: between two summary ends lie the counted periods of the second window (cyc_ms),
    # the loop of its last frame and the printing of its summary at BAUD (10 bits per character). The residual
    # should stay within the latency jitter of the USB serial link (a few ms).
    host = []
    for prev, w in zip(wins, wins[1:]):
        if w in used and w["window"] == prev["window"] + 1:
            dt = (w["host_end_s"] - prev["host_end_s"]) * 1000
            expect = w["cyc_ms"] + w["stats"]["loop"]["mean"] / 1000 + w["chars"] * 10 / BAUD * 1000
            host.append({"window": w["window"], "host_ms": round(dt, 1), "expected_ms": round(expect, 1),
                         "residual_ms": round(dt - expect, 1)})
    period = st["period"].get("mean")
    return {
        "name": a.name, "mode": a.mode, "uvc_stream_open": a.uvc_open, "model": model,
        "firmware": rel(elf), "firmware_sha256": hashlib.sha256(Path(elf).read_bytes()).hexdigest()[:16],
        "cpu_hz": init.get("cpu_hz") or (used[0]["cpu_hz"] if used else None),
        "frames_per_window": init.get("frames_per_window") or (used[0]["frames"] if used else None),
        "windows_used": [w["window"] for w in used], "windows_skipped": [w["window"] for w in wins if w not in used],
        "unit": "us",
        "stages_us": {k: st[k] for k in STAGES},
        "spans_us": {k: st[k] for k in SPANS},
        "fps": 1e6 / period if period else None,
        "detections": {"n": nd, "min": min(d["min"] for d in dets), "mean": sum(d["n"] * d["mean"] for d in dets) / nd,
                       "max": max(d["max"] for d in dets)} if nd else None,
        "clock_check": clock, "host_check": host,
        "windows": [{k: v for k, v in w.items() if k != "host_end_s"} for w in used],
        "stage_definitions": {
            "isp": "loop start to the end of CameraPipeline_IspUpdate (ISP statistics, AE/AWB)",
            "capture": "NN snapshot request until the DCMIPP frame-end interrupt has delivered the frame",
            "pre": "crop to the network input and cache maintenance (empty when the camera pitch fits the input)",
            "infer": "Run_Inference: all epochs on the NPU and the software epochs on the CPU",
            "post": "app_postprocess_run: decoding, score filter, NMS, masks",
            "display": "Display_NetworkOutput: drawing boxes, masks and text, cache clean, layer reload",
            "loop": "sum of the six stages (loop start to display done)",
            "latency": "frame received to display done: the processing delay of one camera frame on the board",
            "period": "loop start to next loop start: one frame of throughput; the period containing a summary print is left out"}}


def main():
    """Parse the arguments, write and start the firmware (unless --capture-only), read the summaries, write the JSON."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--name", default="yolov8n_256_seg_coco", help="result name: results/app_e2e_<name>.json")
    ap.add_argument("--windows", type=int, default=5, help="summaries to keep (100 frames each)")
    ap.add_argument("--skip", type=int, default=1, help="first summaries to drop (welcome screen, exposure settling)")
    ap.add_argument("--mode", choices=["ram", "flash"], default="ram")
    ap.add_argument("--elf", default=str(TIMING_OUT / "Project.elf"))
    ap.add_argument("--app-hex", default=str(TIMING_OUT / "Project_sign.hex"), help="signed application (--mode flash)")
    ap.add_argument("--model-hex", default=str(REPO / "Model" / "NUCLEO-N657X0-Q" / "network_data.hex"))
    ap.add_argument("--fsbl-hex", default=str(REPO / "FSBL" / "ai_fsbl.hex"))
    ap.add_argument("--skip-model-flash", action="store_true", help="model data already at 0x70380000")
    ap.add_argument("--capture-only", action="store_true", help="the application already runs: only read the port")
    ap.add_argument("--uvc-open", action="store_true", help="note in the result that the USB video stream was open")
    ap.add_argument("--timeout", type=float, default=0, help="seconds to wait for the summaries (0: from --windows)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, touch neither board nor files")
    a = ap.parse_args()
    dry = a.dry_run
    out = W / "variants" / "app_e2e" / a.name
    res = W / "results" / f"app_e2e_{a.name}.json"

    elf = Path(a.elf)
    if not elf.exists() or MARKER not in elf.read_bytes():
        msg = f"{rel(elf)} is missing or not a timing build; build it with: make -C {rel(APP)} -j2 APP_TIMING_LOG=1"
        if not dry:
            sys.exit(msg)
        print("WARNING:", msg)
    for p in [PROG, LOADER, GDBSERVER, GDB] + [Path(x) for x in (a.model_hex, a.fsbl_hex)]:
        if not Path(p).exists():
            print("WARNING: not found:", p)
    if not dry:
        out.mkdir(parents=True, exist_ok=True)
    plog = out / "programmer.log"
    ports = sorted(glob.glob("/dev/cu.usbmodem*"))  # the name changes after a USB re-plug: take the first ST-LINK port
    print(f"serial port: {ports[0] if ports else '(none found)'} at {BAUD} baud, 8N1")

    reader = None
    if not a.capture_only:
        # Development mode: connect once under reset, as before every benchmark series.
        if run([PROG, "-c", "port=SWD", "mode=UR", "ap=1"], plog, dry):
            sys.exit("Board does not answer: check the ST-LINK cable (CN9) and the jumpers (JP1 on 1, JP2 on 2)")
        # Reset as n6_loader does before it writes the external flash. This step prints "Unable to get core ID"
        # also in good runs (see any n6_loader.log), so its result is not checked.
        run([PROG, "-q", "-c", "port=SWD", "mode=powerdown", "freq=2000", "ap=1"], plog, dry, check=False)
        hexes = [a.fsbl_hex, a.app_hex] if a.mode == "flash" else []
        if not a.skip_model_flash:
            hexes.append(a.model_hex)
        for h in hexes:   # .hex files carry their flash addresses (FSBL 0x70000000, app 0x70100000, model 0x70380000)
            if run(prog("--download", h, "--verify"), plog, dry):
                sys.exit(f"Writing {rel(h)} failed, see {plog}")
        if a.mode == "ram":
            if not dry:
                if not ports:
                    sys.exit("No ST-LINK serial port /dev/cu.usbmodem* found")
                reader = Reader(ports[0], out / "serial.log")  # open before the start, so the boot header is kept
                reader.start()
            if ram_load(elf, out, dry):
                sys.exit(2)
        else:
            print("Flash written. Now set JP2 to position 1 (JP1 stays on 1) and power-cycle the board "
                  "(unplug and replug CN9). Then press Enter.")
            if not dry:
                input()
                ports = sorted(glob.glob("/dev/cu.usbmodem*"))

    need = a.skip + a.windows
    timeout = a.timeout or 60 + need * 30
    print(f"capture: {need} summaries ({a.skip} dropped), at most {timeout:.0f} s")
    if dry:
        print(f"result: {rel(res)}; logs: {rel(out)}/")
        return
    if reader is None:
        if not ports:
            sys.exit("No ST-LINK serial port /dev/cu.usbmodem* found")
        reader = Reader(ports[0], out / "serial.log", fresh=a.capture_only)
        reader.start()
    t0 = time.time()
    try:
        while time.time() - t0 < timeout:
            wins = parse(reader.lines)[0]
            print(f"\r{len(wins)}/{need} summaries, {time.time() - t0:.0f} s", end="", flush=True)
            if len(wins) >= need:
                break
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    reader.stop = True
    reader.join(timeout=2)
    print()
    wins, init, model = parse(reader.lines)
    used = wins[a.skip:a.skip + a.windows]
    if not used:
        sys.exit(f"No summary received, see {out / 'serial.log'} (timing build loaded? camera connected?)")
    r = summarize(wins, used, init, model, a, elf)
    res.write_text(json.dumps(r, indent=1))
    (out / "result.json").write_text(json.dumps(r, indent=1))
    print(f"{'stage':10s} {'mean':>10s} {'sd':>8s} {'min':>10s} {'max':>10s}   us, {r['spans_us']['period']['n']} periods")
    for k, s in list(r["stages_us"].items()) + list(r["spans_us"].items()):
        if s["n"]:
            print(f"{k:10s} {s['mean']:10.1f} {s['sd']:8.1f} {s['min']:10.1f} {s['max']:10.1f}")
    print(f"fps {r['fps']:.2f}  detections/frame {r['detections']['mean']:.2f}  model {model}")
    for c in r["clock_check"]:
        print(f"clock check window {c['window']}: SysTick {c['tick_ms']} ms, cycle counter {c['cyc_ms']:.1f} ms")
    for h in r["host_check"]:
        print(f"host check window {h['window']}: PC {h['host_ms']} ms, expected {h['expected_ms']} ms")
    print("result:", rel(res))
    if len(used) < a.windows:
        sys.exit(f"only {len(used)} of {a.windows} summaries received")


if __name__ == "__main__":
    main()
