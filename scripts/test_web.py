#!/usr/bin/env python3
"""Run compushady's browser tests in headless Chrome (Chrome for Testing).

Two layers, both by default:
  rust  crates/compushady/tests/portable built for wasm32 and run by wasm-bindgen-test-runner
  js    the npm package's test page (js/test/index.html), driven over WebDriver (--no-build:
        with the js/dist already there)

The browser and its chromedriver are downloaded once (pinned version, or --chrome-version)
into third_party/chrome-for-testing/. WebGPU runs on:
  --adapter gpu          the machine's GPU (Vulkan on Linux, D3D12 on Windows, Metal on macOS)
  --adapter swiftshader  the CPU (SwiftShader): no GPU needed, slow, for correctness only

  python scripts/test_web.py --adapter swiftshader
  python scripts/test_web.py --adapter gpu --layer rust -- buffer::
  python scripts/test_web.py --adapter swiftshader --layer js --backend webgl2
--backend webgl2 runs both layers on WebGL2 (tests needing compute or storage are skipped).
--browser firefox runs the js layer in the installed Firefox (needs geckodriver on the PATH),
--browser safari in Safari: the page opens in a tab, which stays, and posts its result back.
Arguments after `--` go to wasm-bindgen-test-runner (a test name filter).

Needs the wasm32-unknown-unknown target, a wasm-bindgen-test-runner matching the
wasm-bindgen version in Cargo.lock (`cargo install wasm-bindgen-cli --version <it>`), and
Node.js for the js layer's build.
"""

import argparse
import functools
import http.server
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROME_VERSION = "159.0.8154.112"
CFT_URL = "https://storage.googleapis.com/chrome-for-testing-public/{version}/{platform}/{name}-{platform}.zip"
WASM_TARGET = "wasm32-unknown-unknown"
# The features the browser build uses (compushady-wasm's): no native backends or compilers.
FEATURES = "webgpu,webgl2,naga,onnx"


def cft_platform():
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if sys.platform == "win32":
        return "win64"
    if sys.platform == "darwin":
        return "mac-arm64" if arm else "mac-x64"
    return "linux-arm64" if arm else "linux64"


def chrome_paths(base, plat):
    if plat.startswith("win"):
        chrome = os.path.join(base, "chrome-" + plat, "chrome.exe")
        driver = os.path.join(base, "chromedriver-" + plat, "chromedriver.exe")
    elif plat.startswith("mac"):
        app = "Google Chrome for Testing"
        chrome = os.path.join(base, "chrome-" + plat, app + ".app", "Contents", "MacOS", app)
        driver = os.path.join(base, "chromedriver-" + plat, "chromedriver")
    else:
        chrome = os.path.join(base, "chrome-" + plat, "chrome")
        driver = os.path.join(base, "chromedriver-" + plat, "chromedriver")
    return chrome, driver


def fetch_chrome(version):
    """Chrome for Testing and its chromedriver, downloaded once: their paths."""
    plat = cft_platform()
    base = os.path.join(ROOT, "third_party", "chrome-for-testing", version, plat)
    chrome, driver = chrome_paths(base, plat)
    if os.path.exists(chrome) and os.path.exists(driver):
        return chrome, driver
    os.makedirs(base, exist_ok=True)
    for name in ("chrome", "chromedriver"):
        url = CFT_URL.format(version=version, platform=plat, name=name)
        archive = os.path.join(base, name + ".zip")
        print("downloading " + url, flush=True)
        with urllib.request.urlopen(url) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out)
        if plat.startswith("win"):
            with zipfile.ZipFile(archive) as z:
                z.extractall(base)
        else:
            # unzip keeps the executable bits and the symbolic links of the macOS bundle.
            subprocess.check_call(["unzip", "-q", "-o", archive, "-d", base])
        os.remove(archive)
    if not (os.path.exists(chrome) and os.path.exists(driver)):
        sys.exit("Chrome for Testing {} unpacked without {} or {}".format(version, chrome, driver))
    return chrome, driver


def chrome_args(adapter, headless):
    args = ["--enable-unsafe-webgpu", "--no-first-run", "--no-default-browser-check", "--disable-dev-shm-usage"]
    if headless:
        args.append("--headless=new")
    if adapter == "swiftshader":
        # WebGPU and WebGL (ANGLE) both on SwiftShader.
        args += ["--use-webgpu-adapter=swiftshader", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
    else:
        args.append("--ignore-gpu-blocklist")
        if sys.platform.startswith("linux"):
            # Dawn over Vulkan, with no display server needed.
            args += ["--enable-features=Vulkan", "--use-angle=vulkan"]
    if sys.platform.startswith("linux"):
        args.append("--no-sandbox")
    return args


def capabilities(chrome, adapter, headless):
    return {"goog:chromeOptions": {"binary": chrome, "args": chrome_args(adapter, headless)}}


def wasm_bindgen_version():
    with open(os.path.join(ROOT, "Cargo.lock"), encoding="utf-8") as f:
        m = re.search(r'name = "wasm-bindgen"\nversion = "([^"]+)"', f.read())
    return m.group(1) if m else None


def check_runner():
    runner = shutil.which("wasm-bindgen-test-runner")
    wanted = wasm_bindgen_version()
    install = "cargo install wasm-bindgen-cli --version {}".format(wanted)
    if runner is None:
        sys.exit("wasm-bindgen-test-runner not found: " + install)
    have = subprocess.run([runner, "--version"], stdout=subprocess.PIPE, universal_newlines=True).stdout.split()
    if wanted and (len(have) < 2 or have[-1] != wanted):
        sys.exit("wasm-bindgen-test-runner is {}, Cargo.lock has wasm-bindgen {}: {}".format(" ".join(have), wanted, install))
    return runner


def build_rust_tests(backend):
    """The wasm32 test modules of crates/compushady/tests/portable, for one browser API."""
    cmd = ["cargo", "test", "-p", "compushady", "--target", WASM_TARGET, "--no-default-features", "--features", FEATURES,
           "--test", "portable", "--no-run", "--message-format=json-render-diagnostics"]
    print("building: " + " ".join(cmd), flush=True)
    env = dict(os.environ, COMPUSHADY_TEST_WEB_BACKEND=backend)
    proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, universal_newlines=True, env=env)
    if proc.returncode != 0:
        sys.exit("the wasm32 tests did not build")
    wasm = []
    for line in proc.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("executable") and msg["target"]["name"] == "portable":
            wasm.append(msg["executable"])
    if not wasm:
        sys.exit("cargo built no portable test module")
    return wasm


def run_rust(chrome, driver, adapter, timeout, extra, backend):
    runner = check_runner()
    failed = False
    for wasm in build_rust_tests(backend):
        # The runner reads webdriver.json from its working directory.
        with tempfile.TemporaryDirectory(prefix="cs-webdriver-") as work:
            with open(os.path.join(work, "webdriver.json"), "w", encoding="utf-8") as f:
                json.dump(capabilities(chrome, adapter, headless=True), f)
            env = dict(os.environ, CHROMEDRIVER=driver, WASM_BINDGEN_TEST_TIMEOUT=str(timeout))
            print("running {} on {}, {}".format(os.path.basename(wasm), adapter, backend), flush=True)
            if subprocess.call([runner, wasm] + extra, cwd=work, env=env) != 0:
                failed = True
    return not failed


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    # Connections are kept: with a new one for each file of the ONNX suite the local ports run out.
    protocol_version = "HTTP/1.1"
    # Or the body of each file waits 40 ms on Linux, for the browser to acknowledge the headers.
    disable_nagle_algorithm = True
    extensions_map = dict(http.server.SimpleHTTPRequestHandler.extensions_map, **{".wasm": "application/wasm", ".js": "text/javascript", ".mjs": "text/javascript"})

    # Directories outside js/, by the first part of the path: the ONNX files of the tests.
    mounts = {}
    # Each request has its own thread.
    report_lock = threading.Lock()

    def handle(self):
        try:
            super().handle()
        except ConnectionError:
            pass  # the browser has closed

    def translate_path(self, path):
        name = path.split("?")[0].split("/")[1]
        if name not in self.mounts:
            return super().translate_path(path)
        rest = super().translate_path(path[len(name) + 1:])
        return self.mounts[name] + rest[len(self.directory):]

    def log_message(self, *args):
        pass

    def do_POST(self):
        """The result of a page opened with ?report=/report."""
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        report = json.loads(body.decode("utf-8"))
        # Requests may arrive out of order: the log only grows, and a title is the end.
        with self.report_lock:
            last = self.server.report
            if last is None or (not last["title"] and len(report["log"]) >= len(last["log"])):
                self.server.report = report
        self.send_response(204)
        self.end_headers()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WebDriver:
    """The few WebDriver commands the page test needs, over the HTTP API of chromedriver or
    geckodriver."""

    def __init__(self, driver, caps):
        self.port = free_port()
        self.proc = subprocess.Popen([driver, "--port={}".format(self.port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.url = "http://127.0.0.1:{}".format(self.port)
        deadline = time.time() + 30
        while True:
            try:
                self.call("GET", "/status")
                break
            except OSError:
                if time.time() > deadline:
                    self.proc.kill()
                    raise
                time.sleep(0.2)
        self.session = self.call("POST", "/session", {"capabilities": {"alwaysMatch": caps}})["sessionId"]

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode()).get("value")

    def command(self, method, path, body=None):
        return self.call(method, "/session/{}{}".format(self.session, path), body)

    def script(self, source):
        return self.command("POST", "/execute/sync", {"script": source, "args": []})

    def script_async(self, source):
        return self.command("POST", "/execute/async", {"script": source, "args": []})

    def close(self):
        try:
            self.command("DELETE", "")
        finally:
            self.proc.kill()


def run_safari(url, server, timeout):
    """The page in a Safari tab. Safari's WebDriver needs a setting the user has to change, so
    the page posts its result to the server instead."""
    if sys.platform != "darwin":
        sys.exit("Safari runs on macOS only")
    server.report = None
    subprocess.check_call(["open", "-g", "-a", "Safari", url + "&report=/report"])
    deadline = time.time() + timeout
    while not (server.report and server.report["title"]) and time.time() < deadline:
        time.sleep(0.2)
    if server.report is None:
        print("FAIL the test page did not answer in {}s".format(timeout))
        return False
    print(server.report["browser"])
    print(server.report["log"], end="")
    if not server.report["title"]:
        print("FAIL the test page did not finish in {}s".format(timeout))
    return server.report["title"].startswith("PASS")


def firefox_capabilities(headless):
    return {"moz:firefoxOptions": {"args": ["-headless"] if headless else [], "prefs": {"webgl.force-enabled": True}}}


def run_js(browser, chrome, driver, adapter, timeout, release, headless, build, query):
    if build:
        cmd = ["node", "build.mjs"] + ([] if release else ["--debug"])
        print("building: " + " ".join(cmd), flush=True)
        if subprocess.call(cmd, cwd=os.path.join(ROOT, "js")) != 0:
            sys.exit("the npm package did not build")
    port = free_port()
    url = "http://127.0.0.1:{}/test/index.html?{}".format(port, urllib.parse.urlencode(query))
    handler = functools.partial(QuietHandler, directory=os.path.join(ROOT, "js"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if browser == "safari":
        try:
            return run_safari(url, server, timeout)
        finally:
            server.shutdown()
    web = WebDriver(driver, firefox_capabilities(headless) if browser == "firefox" else capabilities(chrome, adapter, headless))
    try:
        web.command("POST", "/url", {"url": url})
        # What the browser's WebGPU runs on, from its adapter's own info.
        adapter_info = web.script_async(
            "const done = arguments[arguments.length - 1];"
            "(navigator.gpu ? navigator.gpu.requestAdapter({powerPreference: 'high-performance'}) : Promise.resolve(null))"
            ".then(a => done(a ? [a.info.vendor, a.info.architecture, a.info.description].filter(s => s).join(' / ') : 'none'),"
            " e => done('error: ' + e))")
        print("adapter: {}".format(adapter_info), flush=True)
        deadline = time.time() + timeout
        title = ""
        while time.time() < deadline:
            title = web.script("return document.title") or ""
            if title.startswith(("PASS", "FAIL")):
                break
            time.sleep(0.5)
        log = web.script("return document.getElementById('log').textContent") or ""
        print(log, end="" if log.endswith("\n") else "\n")
        if not title.startswith(("PASS", "FAIL")):
            print("FAIL the test page did not finish in {}s".format(timeout))
            return False
        return title.startswith("PASS")
    finally:
        web.close()
        server.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", choices=("gpu", "swiftshader"), default="gpu")
    parser.add_argument("--layer", choices=("all", "rust", "js"), default="all")
    parser.add_argument("--chrome-version", default=CHROME_VERSION)
    parser.add_argument("--timeout", type=int, default=300, help="seconds per test module or page")
    parser.add_argument("--release", action="store_true", help="js layer: test the optimized package build")
    parser.add_argument("--headed", action="store_true", help="js layer: show the browser window")
    parser.add_argument("--backend", choices=("webgpu", "webgl2"), default="webgpu", help="the browser API to test")
    parser.add_argument("--browser", choices=("chrome", "firefox", "safari"), default="chrome", help="js layer: the browser")
    parser.add_argument("--no-build", action="store_true", help="js layer: test the js/dist there is")
    parser.add_argument("--onnx-models", metavar="DIR", help="js layer: also run the models scripts/onnx_models.py wrote there")
    parser.add_argument("--onnx-cases", metavar="DIR", help="js layer: also run the cases scripts/onnx_conformance.py wrote there")
    parser.add_argument("--onnx-suite", metavar="DIR", help="js layer: also run the whole suite scripts/onnx_suite.py wrote there")
    parser.add_argument("--filter", default="", help="js layer: only the tests with this in their name")
    parser.add_argument("extra", nargs="*", help="after --: arguments for wasm-bindgen-test-runner")
    args = parser.parse_args()

    if args.browser == "chrome":
        chrome, driver = fetch_chrome(args.chrome_version)
    else:
        if args.layer != "js":
            parser.error("--browser {} runs the js layer only (--layer js)".format(args.browser))
        chrome, driver = None, shutil.which("geckodriver")
        if args.browser == "firefox" and driver is None:
            sys.exit("geckodriver not found on the PATH")
    query = {"backend": args.backend, "filter": args.filter}
    for name, directory in (("onnx-models", args.onnx_models), ("onnx-cases", args.onnx_cases), ("onnx-suite", args.onnx_suite)):
        if directory:
            QuietHandler.mounts[name] = os.path.abspath(directory)
            query[name.replace("-", "_")] = "/" + name
    QuietHandler.mounts["onnx-cases-refused.txt"] = os.path.join(ROOT, "crates", "compushady", "tests", "onnx_refused.txt")
    results = []
    if args.layer in ("all", "rust"):
        results.append(("rust", run_rust(chrome, driver, args.adapter, args.timeout, args.extra, args.backend)))
    if args.layer in ("all", "js"):
        results.append(("js", run_js(args.browser, chrome, driver, args.adapter, args.timeout, args.release, not args.headed, not args.no_build, query)))
    for name, ok in results:
        print("{:5} {}".format(name, "ok" if ok else "FAILED"))
    sys.exit(0 if all(ok for _, ok in results) else 1)


if __name__ == "__main__":
    main()
