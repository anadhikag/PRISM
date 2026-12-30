import { chromium } from "playwright";
import { preview } from "vite";
import assert from "node:assert/strict";
const server = await preview({ preview: { host: "127.0.0.1", port: 4188 } });
const url = server.resolvedUrls.local[0];
const browser = await chromium.launch();
const errors = [];
const dir = "qa-output";
const viewport = { width: 1366, height: 768 };
function monitor(p) {
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (m) => {
        if (m.type() === "error") errors.push(m.text());
    });
    p.on("requestfailed", (r) => errors.push(r.url()));
    p.on("response", (r) => {
        if (r.status() >= 400) errors.push(r.url());
    });
    p.setDefaultTimeout(7000);
}
try {
    const p = await browser.newPage({
        viewport,
        recordVideo: { dir, size: viewport },
    });
    monitor(p);
    const video = p.video();
    const shot = (name) => p.screenshot({ path: dir + "/" + name + ".png" });
    const click = (text) => p.getByRole("link", { name: text }).click();
    await p.goto(url);
    await p.waitForSelector(".opening");
    const start = Date.now();
    for (const [ms, name] of [
        [530, "prism"],
        [1290, "incoming"],
        [2040, "refraction"],
        [3400, "assembly"],
        [5400, "landing"],
    ]) {
        await p.waitForTimeout(Math.max(0, start + ms - Date.now()));
        await shot(name);
    }
    const wave = () => p.locator(".wave").first().getAttribute("d");
    const d = await wave();
    await p.waitForTimeout(950);
    assert.notEqual(await wave(), d);
    for (const [action, name] of [
        ["How It Works", "how"],
        ["Meet the Team", "team"],
    ]) {
        await click(action);
        await p.waitForTimeout(465);
        await shot(name);
        await p.waitForTimeout(950);
        await click("Back");
        await p.waitForSelector(".home");
        await p.waitForTimeout(850);
    }
    await p.close();
    await video.saveAs(dir + "/PRISM.webm");
    await video.delete();
    const q = await browser.newPage({ viewport });
    monitor(q);
    await q.goto(url);
    await q.waitForSelector(".opening");
    await q.setViewportSize({ width: 390, height: 844 });
    await q.keyboard.press("Tab");
    assert.equal(
        await q.evaluate(() => document.activeElement.textContent),
        "Skip intro",
    );
    await q.keyboard.press("Enter");
    await q.waitForSelector(".home");
    await q.reload();
    await q.waitForSelector(".home");
    for (const [width, height] of [
        [1920, 1080],
        [1440, 900],
        [1366, 768],
        [1280, 720],
        [768, 1024],
        [390, 844],
        [360, 800],
    ]) {
        await q.setViewportSize({ width, height });
        await q.waitForTimeout(200);
        const dims = await q.evaluate(() => [
            document.documentElement.scrollWidth,
            document.documentElement.scrollHeight,
        ]);
        console.log(width, height, dims);
        assert.deepEqual(dims, [width, height]);
        await q.screenshot({ path: dir + "/" + width + ".png" });
    }
    await q.locator('[href="#team"]').click();
    await q.waitForSelector(".info");
    await q.waitForTimeout(450);
    await q.goBack();
    await q.waitForSelector(".home");
    await q.waitForTimeout(450);
    await q.goForward();
    await q.waitForSelector(".info");
    await q.waitForTimeout(450);
    await q.goBack();
    const lab = q.locator("nav a").first();
    assert.equal(await lab.getAttribute("href"), "/studio");
    await q.route("**/studio", (r) =>
        r.fulfill({ status: 200, contentType: "text/plain", body: "QA" }),
    );
    await lab.click();
    assert.equal(q.url(), url + "studio");
    const r = await browser.newPage({ reducedMotion: "reduce" });
    monitor(r);
    await r.goto(url);
    await r.waitForSelector(".home");
    await r.emulateMedia({ reducedMotion: "no-preference" });
    await r.addInitScript(() =>
        Object.defineProperty(window, "sessionStorage", {
            get() {
                throw Error("blocked");
            },
        }),
    );
    await r.reload();
    await r.waitForSelector(".opening");
    await r.keyboard.press("Escape");
    await r.waitForSelector(".home");
    assert.deepEqual(errors, []);
    console.log("Browser checks passed");
} finally {
    await browser.close();
    server.httpServer.close();
}
