# End-to-end check of the GPU / CPU mode selector in the React UI plus the
# dead-proxy fallback of worker.js. Exits non-zero on the first failure.
#
#   node server.mjs &            # restart after every wasm/frontend rebuild (it caches)
#   uv run --with playwright python bench/test_ui_modes.py [--url http://localhost:8080] [--shots DIR]
#
# WebKit (has a WebGPU adapter): default mode GPU, CPU proof bytes == GPU
# proof bytes for SHA-256 / Keccak Chain / ECDSA, mode persists across reload,
# GPU re-enabled without reload.
# WebKit without navigator.gpu (Linux): lands on CPU, all three tabs prove +
# verify in CPU mode; the GPU, cross-mode and dead-proxy checks are skipped.
# Chromium (no adapter): lands on CPU with the reason shown, GPU segment
# disabled. Dead proxy: init with a 2 s op timeout, hang the proxy, the prove
# fails with `gpu proxy unresponsive`, the next prove runs on the CPU.

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

PANEL = "[role=tabpanel]"
SHA_RE = re.compile(r"Proof file hash: ([0-9a-f]{64})")

DEAD_PROXY_JS = """
async ({ iters }) => {
    const worker = new Worker('/worker.js', { type: 'module' });
    const pending = new Map();
    worker.onmessage = (e) => {
        const r = pending.get(e.data.type) || (e.data.type === 'error' && pending.get('*'));
        if (r) { pending.clear(); r(e.data); }
    };
    const wait = (type) => new Promise((resolve) => { pending.set(type, resolve); pending.set('*', resolve); });
    const send = (type, data, reply) => { const p = wait(reply); worker.postMessage({ type, data }); return p; };
    const init = await send('init', { numThreads: 4, gpu: true, gpuTimeoutMs: 2000 }, 'init-done');
    if (init.type === 'error') throw new Error(init.error);
    const [program, elf] = await Promise.all(['sha2_chain_program.bin', 'sha2_chain.elf'].map((f) => fetch(`/${f}?ui-test`).then((r) => r.arrayBuffer())));
    const loaded = wait('program-loaded');
    worker.postMessage({ type: 'load-program', data: { program: 'sha2-chain', programPreprocessing: program, elfBytes: elf } }, [program, elf]);
    await loaded;
    worker.postMessage({ type: 'hang-gpu-proxy' });
    const input = Array.from(new Uint8Array(32).fill(5));
    const t0 = performance.now();
    const dead = await send('prove', { program: 'sha2-chain', input, numIters: iters }, 'prove-done');
    const deadMs = performance.now() - t0;
    const again = await send('prove', { program: 'sha2-chain', input, numIters: iters }, 'prove-done');
    let valid = null;
    if (again.type === 'prove-done') {
        const v = await send('verify', { program: 'sha2-chain', proof: again.proof, programIo: again.programIo, verifierPreprocessing: again.verifierPreprocessing }, 'verify-done');
        valid = v.valid;
    }
    worker.terminate();
    return { init: init.gpu, dead: { type: dead.type, error: dead.error, gpu: dead.gpu, ms: deadMs }, again: { type: again.type, error: again.error, gpuStatus: again.gpuStatus, valid } };
}
"""


def check(cond, msg):
    if not cond:
        sys.stderr.write(f"FAIL: {msg}\n")
        sys.exit(1)
    sys.stderr.write(f"ok: {msg}\n")


def wait_ready(page):
    page.wait_for_function("() => document.querySelector('#status')?.classList.contains('ready')")


def mode_button(page, **role):
    return page.get_by_role("group", name="Prover mode").get_by_role("button", **role)


def checked_label(page):
    return mode_button(page, pressed=True).inner_text().strip()


def open_details(page):
    page.get_by_role("button", name="Details").click()


def check_cpu_switch(browser, url):
    page = browser.new_page()
    page.add_init_script("""
        window.Worker = class {
            postMessage({type, data}) {
                if (type === 'init') this.onmessage({data: {type: 'init-done', gpu: {status: 'ok'}}});
                if (type === 'set-gpu' && !data.enabled) {
                    window.ackCpu = () => this.onmessage({data: {type: 'gpu-status', gpu: {status: 'disabled'}}});
                }
            }
            terminate() {}
        };
    """)
    page.goto(url, wait_until="domcontentloaded")
    wait_ready(page)
    mode_button(page, name="CPU only").click()
    page.wait_for_function("typeof window.ackCpu === 'function'")
    generate = page.locator(f"{PANEL} .prove-btn")
    check(generate.is_disabled(), "Generate waits for the CPU mode acknowledgement")
    page.evaluate("window.ackCpu()")
    wait_ready(page)
    check(checked_label(page) == "CPU only", "CPU mode selected")
    check(generate.is_enabled(), "Generate available in CPU mode")
    page.close()


def mock_prover(page, overrides):
    page.add_init_script("localStorage.setItem('jolt-prover-mode', 'cpu')")
    page.route(
        "**/pkg/jolt_wasm_prover.js",
        lambda route: route.fulfill(
            content_type="text/javascript",
            body=f"""
                export {{default}} from './jolt_wasm_prover.js?original';
                export * from './jolt_wasm_prover.js?original';
                {overrides}
            """,
        ),
    )


def gpu_page(browser, url, *, fail_shader=False):
    page = browser.new_page()
    mock_prover(
        page,
        """
        Object.defineProperty(navigator, 'gpu', {value: {}});
        let stage2 = true;
        export function set_gpu_stage2_enabled(on) { stage2 = on; }
        export function gpu_selftest() { return '{"status":"ok"}'; }
        export function get_trace_json() { return JSON.stringify({stage2}); }

        globalThis.Worker = class extends Worker {
            constructor(url, options) {
                if (url !== '/gpu-proxy.js') {
                    super(url, options);
                    return;
                }
                const script = `
                    import "${new URL(url, location)}";
                    const device = new EventTarget();
                    device.createBuffer = () => ({});
                    device.lost = new Promise(resolve => {
                        const channel = new BroadcastChannel('test-gpu-loss');
                        channel.onmessage = () => resolve({message: 'fixture device lost'});
                    });
                    const adapter = {limits: {}, requestDevice: () => {
                        if (FAIL_SHADER) throw new Error('requested a device before shaders loaded');
                        return device;
                    }};
                    Object.defineProperty(navigator, 'gpu', {value: {requestAdapter: () => adapter}});
                    self.fetch = async () => new Response('', {status: FAIL_SHADER ? 503 : 200});
                `;
                super(URL.createObjectURL(new Blob([script], {type: 'text/javascript'})), options);
            }
        };
        """.replace("FAIL_SHADER", "true" if fail_shader else "false"),
    )
    page.goto(url, wait_until="domcontentloaded")
    wait_ready(page)
    check(checked_label(page) == "CPU only", "saved CPU mode restored")
    mode_button(page, name="GPU").click()
    wait_ready(page)
    return page


def check_shader_failure(browser, url):
    page = gpu_page(browser, url, fail_shader=True)
    open_details(page)
    check(
        "503" in page.get_by_text("GPU unavailable:").inner_text(), "shader failure before device acquisition"
    )
    check(checked_label(page) == "CPU only" and mode_button(page, name="GPU").is_disabled(), "CPU fallback")
    page.close()


def check_gpu_reenable(browser, url):
    page = gpu_page(browser, url)
    check(checked_label(page).startswith("GPU"), "GPU enabled from saved CPU mode")
    open_details(page)
    with page.expect_download() as trace:
        page.locator(f"{PANEL} .trace-btn").click()
    check(json.loads(trace.value.path().read_text(encoding="utf-8"))["stage2"], "GPU includes stage 2")
    mode_button(page, name="CPU only").click()
    mode_button(page, name="CPU only", pressed=True).wait_for()
    page.evaluate("new BroadcastChannel('test-gpu-loss').postMessage('lose')")
    page.get_by_text("GPU unavailable: fixture device lost").wait_for()
    check(mode_button(page, name="GPU").is_disabled(), "lost device cannot reuse the cached self-test")
    check(page.locator(f"{PANEL} .prove-btn").is_enabled(), "CPU remains available")
    page.close()


def check_load_trap(browser, url):
    page = browser.new_page()
    mock_prover(
        page,
        "export class WasmProver { constructor() { throw new WebAssembly.RuntimeError('unreachable'); } }",
    )
    page.goto(url, wait_until="domcontentloaded")
    wait_ready(page)
    generate = page.locator(f"{PANEL} .prove-btn")
    generate.click()
    page.locator("#status.error").wait_for()
    check("The prover crashed" in page.locator("body").inner_text(), "load trap asks for a reload")
    check(generate.is_disabled() and mode_button(page, name="CPU only").is_disabled(), "controls disabled")
    page.close()


def check_trace_during_load(browser, url):
    page = browser.new_page()
    mock_prover(
        page,
        """
        export class WasmProver {}
        export function get_trace_json() { throw new Error('synthetic trace failure'); }
        """,
    )
    page.add_init_script("""
        window.replies = [];
        window.proves = [];
        window.Worker = class extends Worker {
            constructor(...args) {
                super(...args);
                this.addEventListener('message', e => {
                    if (e.data.type === 'init-done') return;
                    e.stopImmediatePropagation();
                    replies.push(() => this.onmessage(e));
                    console.debug(`held reply ${replies.length}: ${e.data.type}`);
                });
            }
            postMessage(message, transfer) {
                if (message.type !== 'prove') return super.postMessage(message, transfer);
                proves.push([message.data.program, message.data.input]);
            }
        };
    """)
    page.goto(url, wait_until="domcontentloaded")
    wait_ready(page)
    page.locator("#sha2-message").fill("a")
    open_details(page)
    with page.expect_console_message(lambda msg: msg.text == "held reply 1: error"):
        page.locator(f"{PANEL} .trace-btn").click()
    generate = page.locator(f"{PANEL} .prove-btn")
    with page.expect_console_message(lambda msg: msg.text == "held reply 2: program-loaded"):
        generate.click()
    page.evaluate("replies.shift()()")
    page.get_by_text("synthetic trace failure").wait_for()
    check(generate.is_disabled() and mode_button(page, name="GPU").is_disabled(), "load still owns controls")
    check(not page.evaluate("proves.length"), "no dispatch before load acknowledgement")
    page.evaluate("replies.shift()()")
    page.wait_for_function("() => proves.length")
    check(page.evaluate("proves") == [["sha2", list(b"a")]], "Generate dispatched once after trace failure")
    page.close()


def mock_worker_page(browser, url):
    """Every reply waits for `answer(overrides)`; `asked` lists the requests."""
    page = browser.new_page()
    page.add_init_script("""
        window.asked = [];
        window.Worker = class {
            constructor() {
                window.answer = (overrides) => {
                    const {type, data} = asked.at(-1);
                    const reply = {
                        'load-program': {type: 'program-loaded', program: data.program},
                        prove: {
                            type: 'prove-done', program: data.program, proof: new Uint8Array(8), proofSize: 8,
                            numCycles: 1, paddedCycles: 1024, traceMs: 1, setupMs: 1, proveMs: 1, elapsed: 3,
                            gpuStatus: 'ok', gpuCommit: '', gpuDigitRange: '', gpuStage2: '', peakMemory: 1,
                        },
                        verify: {type: 'verify-done', program: data.program, valid: true, elapsed: 1},
                    }[type];
                    this.onmessage({data: {...reply, ...overrides}});
                };
            }
            postMessage(message) {
                if (message.type === 'init') this.onmessage({data: {type: 'init-done', gpu: {status: 'ok'}}});
                else asked.push(message);
            }
            terminate() {}
        };
    """)
    page.goto(url, wait_until="domcontentloaded")
    wait_ready(page)
    return page


def answer(page, request, overrides=None):
    page.wait_for_function("(type) => asked.at(-1)?.type === type", arg=request)
    page.evaluate("(overrides) => { answer(overrides); asked.push({}); }", overrides or {})


def check_inputs(browser, url):
    page = mock_worker_page(browser, url)
    generate = page.locator(f"{PANEL} .prove-btn")
    message = page.locator("#sha2-message")
    message.fill("x" * 2049)
    page.get_by_text("1 byte too long. The limit is 2,048 bytes.").wait_for()
    check(generate.is_disabled(), "a message over the limit cannot be proved")
    message.fill("my own text")
    select_tab(page, "Keccak Chain")
    iterations = page.locator("#keccak-iters")
    iterations.fill("")
    page.get_by_text("Enter a whole number from 1 to 100.").wait_for()
    check(iterations.input_value() == "" and generate.is_disabled(), "a cleared number stays empty")
    select_tab(page, "SHA-256")
    check(message.input_value() == "my own text", "the message survives a change of program")
    generate.click()
    answer(page, "load-program")
    page.wait_for_function("() => asked.at(-1).type === 'prove'")
    check(
        page.evaluate("asked.at(-1).data.input") == list(b"my own text"), "the message in the box is proved"
    )
    page.close()


def check_result(browser, url):
    page = mock_worker_page(browser, url)
    shown = page.locator(f"{PANEL} .view:not([inert]) .result")
    generate = page.locator(f"{PANEL} .prove-btn")
    generate.focus()
    page.keyboard.press("Enter")
    answer(page, "load-program")
    page.get_by_role("heading", name="Proving SHA-256").wait_for()
    page.keyboard.press("Enter")
    page.wait_for_function("() => asked.at(-1).type === 'prove'")
    check(
        page.evaluate("asked.filter((m) => m.type === 'prove').length") == 1, "a second press starts nothing"
    )
    select_tab(page, "Keccak Chain")
    page.get_by_text("Waiting for SHA-256 to finish.").wait_for()
    check(generate.is_disabled() and not shown.count(), "another program waits and shows no progress")
    select_tab(page, "SHA-256")
    primary = page.locator(f"{PANEL} .primary")
    primary.focus()
    answer(page, "prove")
    page.get_by_role("heading", name="Proof generated").wait_for()
    page.keyboard.press("Enter")
    answer(page, "verify", {"valid": False})
    page.get_by_role("heading", name="Proof is not valid").wait_for()
    check(page.locator("#status.ready").count() == 1, "an invalid proof leaves the prover ready")
    check(primary.evaluate("(e) => e === document.activeElement"), "the pressed button keeps the focus")
    page.locator("#sha2-message").fill("something else")
    page.get_by_role("heading", name="This result is for the previous message").wait_for()
    check(page.locator(f"{PANEL} .verify-btn").count() == 0, "only the shown input can be verified")
    page.locator("#sha2-message").fill("Hello, world!")
    page.get_by_role("heading", name="Proof is not valid").wait_for()
    generate.click()
    answer(page, "prove", {"type": "error", "request": "prove", "error": "raw failure"})
    page.locator(PANEL).get_by_text("Could not generate the proof. Try again.").wait_for()
    open_details(page)
    page.get_by_text("Error: raw failure").wait_for()
    check(generate.is_enabled(), "a failed proof can be tried again")
    page.close()


def check_messages(browser, url):
    page = mock_worker_page(browser, url)
    generate = page.locator(f"{PANEL} .prove-btn")
    subject = page.locator(f"{PANEL} .subject")
    page.locator("#sha2-message").fill("one\ntwo\n" * 40)
    generate.click()
    page.locator("#status.proving").wait_for()
    answer(page, "load-program")
    answer(page, "prove")
    page.get_by_role("heading", name="Proof generated").wait_for()
    check(subject.bounding_box()["height"] < 30, "a message with line breaks stays on one line")
    page.locator("#sha2-message").fill(" \n ")
    generate.click()
    subject.get_by_text("Blank message").wait_for()

    stopped = page.locator(PANEL).get_by_text(re.compile("^The GPU stopped responding"))
    gpu = {"status": "unavailable", "reason": "dead proxy"}
    answer(page, "prove", {"type": "error", "request": "prove", "error": "gpu proxy", "gpu": gpu})
    page.get_by_text("Try again: proofs now run on the CPU.").first.wait_for()
    check(stopped.count() == 1, "the lost GPU is reported once")
    generate.click()
    stopped.get_by_text("so proofs run on the CPU").wait_for()
    check(stopped.count() == 1, "the note returns when the message is gone")
    answer(page, "prove")
    page.get_by_role("heading", name="Proof generated").wait_for()

    select_tab(page, "ECDSA")
    generate.click()
    answer(page, "load-program", {"type": "error", "error": "unreachable", "trapped": "ecdsa"})
    crash = page.locator(f"{PANEL} .view:not([inert]) .trouble")
    for name in ("ECDSA", "Keccak Chain", "SHA-256"):
        select_tab(page, name)
        check(
            "The prover crashed" in crash.inner_text() and crash.get_by_role("button").is_enabled(),
            f"{name} reports the crash and offers the reload",
        )
    check(page.locator(f"{PANEL} .view:not([inert]) .result").count() == 1, "a finished result stays")
    page.close()


def check_unsupported(browser, url):
    page = browser.new_page()
    page.add_init_script("Object.defineProperty(window, 'crossOriginIsolated', {value: false})")
    page.goto(url, wait_until="domcontentloaded")
    page.get_by_role("heading", name="This browser cannot run the prover").wait_for()
    check(page.locator("button, input, textarea").count() == 0, "an unsupported browser gets no controls")
    page.close()


def prove(page):
    seen = len(SHA_RE.findall(page.locator(f"{PANEL} .output").text_content()))
    page.locator(f"{PANEL} .prove-btn").click()
    page.wait_for_function(
        f"(n) => (document.querySelector('{PANEL} .output')?.textContent.match(/Proof file hash: [0-9a-f]{{64}}/g) || []).length > n",
        arg=seen,
    )
    sha = SHA_RE.findall(page.locator(f"{PANEL} .output").text_content())[-1]
    mode = page.locator(f"{PANEL} [data-proof-mode]").get_attribute("data-proof-mode")
    return sha, mode


def verify(page, label):
    panel = page.locator(PANEL)
    panel.locator(".verify-btn").click()
    result = panel.get_by_role("heading", name=re.compile(r"^Proof is (not )?valid$"))
    result.wait_for()
    check(result.inner_text() == "Proof is valid", f"{label}: proof verified in the UI")


def select_tab(page, name):
    page.get_by_role("tab", name=name).click()
    page.wait_for_selector(f"{PANEL} .prove-btn")


def no_overflow(page):
    return page.evaluate("() => document.documentElement.scrollWidth <= document.documentElement.clientWidth")


def shoot(page, shots, name):
    if not shots:
        return
    Path(shots).mkdir(parents=True, exist_ok=True)
    for width in (375, 1440):
        page.set_viewport_size({"width": width, "height": 900})
        page.wait_for_timeout(300)
        check(no_overflow(page), f"no horizontal overflow at {width}px ({name})")
        page.screenshot(path=Path(shots) / f"{name}-{width}.png", full_page=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("BENCH_URL", "http://localhost:8080"))
    ap.add_argument("--shots", default=None, help="directory for 375/1440 px screenshots")
    ap.add_argument("--iters", type=int, default=17, help="sha2-chain iterations for the dead-proxy prove")
    ap.add_argument("--smoke", action="store_true", help="prove and verify SHA-256 in Chromium CPU mode only")
    args = ap.parse_args()

    with sync_playwright() as p:
        if args.smoke:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(args.url, wait_until="domcontentloaded")
            wait_ready(page)
            mode_button(page, name="CPU only").click()
            select_tab(page, "SHA-256")
            _, mode = prove(page)
            check(mode == "cpu", "SHA-256 proof ran in CPU mode")
            verify(page, "SHA-256 CPU")
            browser.close()
            return

        browser = p.webkit.launch(headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        context.set_default_timeout(600_000)

        def open_page():
            page = context.new_page()
            page.on(
                "console",
                lambda m: (
                    sys.stderr.write(f"[webkit] {m.text}\n")
                    if m.text.startswith("[gpu") or "error" in m.type
                    else None
                ),
            )
            page.goto(args.url, wait_until="domcontentloaded")
            wait_ready(page)
            return page

        page = open_page()
        webgpu = page.evaluate("() => 'gpu' in navigator")
        if not webgpu:
            sys.stderr.write(
                "skip: GPU, cross-mode and dead-proxy checks (this WebKit has no navigator.gpu)\n"
            )
            check(checked_label(page) == "CPU only", "webkit without WebGPU lands on CPU")
            for tab in ("SHA-256", "Keccak Chain", "ECDSA"):
                select_tab(page, tab)
                _, mode = prove(page)
                check(mode == "cpu", f"{tab} proof ran in CPU mode (badge {mode})")
                verify(page, f"{tab} CPU")
            shoot(page, args.shots, "webkit-cpu")
        else:
            check(checked_label(page).startswith("GPU"), f"default mode is GPU ({checked_label(page)})")
            check(page.locator("text=GPU unavailable").count() == 0, "no unavailability reason shown")
            check(
                page.evaluate("() => localStorage.getItem('jolt-prover-mode')") is None,
                "default mode leaves localStorage untouched",
            )
            sha_gpu, mode = prove(page)
            check(mode == "gpu", f"first proof ran in GPU mode (badge {mode})")
            verify(page, "SHA-256 GPU")
            select_tab(page, "Keccak Chain")
            keccak_gpu, mode = prove(page)
            check(mode == "gpu", f"Keccak Chain proof ran in GPU mode (badge {mode})")
            verify(page, "Keccak Chain GPU")
            select_tab(page, "ECDSA")
            ecdsa_gpu, mode = prove(page)
            check(mode == "gpu", f"ECDSA proof ran in GPU mode (badge {mode})")
            verify(page, "ECDSA GPU")

            mode_button(page, name="CPU only").click()
            mode_button(page, name="CPU only", pressed=True).wait_for()
            ecdsa_cpu, mode = prove(page)
            check(mode == "cpu", f"ECDSA proof ran in CPU mode (badge {mode})")
            check(ecdsa_cpu == ecdsa_gpu, f"ECDSA CPU proof bytes == GPU proof bytes ({ecdsa_cpu[:16]})")
            verify(page, "ECDSA CPU")
            shoot(page, args.shots, "webkit-ecdsa")
            select_tab(page, "Keccak Chain")
            keccak_cpu, mode = prove(page)
            check(mode == "cpu", f"Keccak Chain proof ran in CPU mode (badge {mode})")
            check(
                keccak_cpu == keccak_gpu,
                f"Keccak Chain CPU proof bytes == GPU proof bytes ({keccak_cpu[:16]})",
            )
            verify(page, "Keccak Chain CPU")
            select_tab(page, "SHA-256")
            sha_cpu, mode = prove(page)
            check(mode == "cpu", f"second SHA-256 proof ran in CPU mode (badge {mode})")
            check(sha_cpu == sha_gpu, f"SHA-256 CPU proof bytes == GPU proof bytes ({sha_cpu[:16]})")
            verify(page, "SHA-256 CPU")
            shoot(page, args.shots, "webkit-cpu")
            check(
                page.evaluate("() => localStorage.getItem('jolt-prover-mode')") == "cpu",
                "choice persisted as 'cpu'",
            )

            # A fresh page in the same context stands in for a reload: WebKit crashes when a
            # second 4 GB wasm memory is instantiated in a page whose first worker just died.
            page.close()
            page = open_page()
            check(checked_label(page) == "CPU only", "mode restored from localStorage in a new page")

            mode_button(page, name="GPU").click()
            mode_button(page, name="GPU", pressed=True).wait_for()
            wait_ready(page)
            sha_gpu2, mode = prove(page)
            check(
                mode == "gpu" and sha_gpu2 == sha_gpu,
                f"GPU re-enabled without reload, proof identical ({mode})",
            )
            shoot(page, args.shots, "webkit-gpu")
        page.close()
        browser.close()

        browser = p.chromium.launch(headless=True)
        check_inputs(browser, args.url)
        check_result(browser, args.url)
        check_messages(browser, args.url)
        check_unsupported(browser, args.url)
        check_cpu_switch(browser, args.url)
        check_shader_failure(browser, args.url)
        check_gpu_reenable(browser, args.url)
        check_load_trap(browser, args.url)
        check_trace_during_load(browser, args.url)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        page.set_default_timeout(600_000)
        page.goto(args.url, wait_until="domcontentloaded")
        wait_ready(page)
        check(checked_label(page) == "CPU only", "chromium without an adapter lands on CPU")
        check(mode_button(page, name="GPU").is_disabled(), "GPU segment disabled")
        reason = page.locator("text=GPU unavailable").text_content()
        check(bool(reason), f"reason shown: {reason}")
        shoot(page, args.shots, "chromium")
        page.close()
        browser.close()

        if webgpu:
            browser = p.webkit.launch(headless=True)
            page = browser.new_page()
            page.set_default_timeout(600_000)
            page.on(
                "console", lambda m: sys.stderr.write(f"[dead] {m.text}\n") if m.type == "error" else None
            )
            page.goto(args.url, wait_until="domcontentloaded")
            t0 = time.time()
            r = page.evaluate(DEAD_PROXY_JS, {"iters": args.iters})
            sys.stderr.write(f"dead-proxy: {r}\n")
            check(r["init"]["status"] == "ok", "dead-proxy session started with the GPU on")
            check(
                r["dead"]["type"] == "error" and "gpu proxy unresponsive" in (r["dead"]["error"] or ""),
                f"prove failed with the timeout error in {r['dead']['ms'] / 1000:.1f}s",
            )
            check(r["dead"]["ms"] < 10_000, "time to error under 10 s")
            check(
                (r["dead"]["gpu"] or {}).get("status") == "unavailable",
                "error carries gpu.status unavailable",
            )
            check(
                r["again"]["type"] == "prove-done"
                and r["again"]["gpuStatus"] == "unavailable"
                and r["again"]["valid"] is True,
                f"next prove in the same session ran on the CPU and verified ({time.time() - t0:.0f}s total)",
            )
            page.close()
            browser.close()
    print("test_ui_modes: all checks passed")


if __name__ == "__main__":
    main()
