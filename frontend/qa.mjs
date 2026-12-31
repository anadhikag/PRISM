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
    const sizes = [
        [1920, 1080],
        [1440, 900],
        [1366, 768],
        [1280, 720],
        [768, 1024],
        [390, 844],
        [360, 800],
    ];
    const portraits = ["Anadhika Goswami", "Joel Anthony D'silva", "Sandhya S"];
    const social = [
        "anadhikag",
        "anadhika-goswami",
        "joel-dsilva",
        "joeldsilva12/",
        "Sandhya1281",
        "sandhya-s-516619352/",
    ].map(
        (id, i) =>
            (i % 2 ? "https://www.linkedin.com/in/" : "https://github.com/") +
            id,
    );
    const mobile = await browser.newPage({ reducedMotion: "reduce" });
    monitor(mobile);
    for (const page of ["team", "how"]) {
        await mobile.goto(url + "#" + page);
        await mobile.waitForSelector(page === "team" ? ".profiles" : ".guide");
        for (const [width, height] of sizes) {
            await mobile.setViewportSize({ width, height });
            await mobile.waitForTimeout(220);
            if (page === "how")
                assert.ok(
                    await mobile
                        .locator("header")
                        .evaluate((e) => e.offsetHeight < 82),
                );
            assert.equal(
                await mobile.evaluate(
                    () => document.documentElement.scrollWidth,
                ),
                width,
                page + width,
            );
            if (page === "team") {
                assert.deepEqual(
                    await mobile.locator(".profiles h2").allInnerTexts(),
                    portraits,
                );
                assert.deepEqual(
                    await mobile
                        .locator(".profiles a")
                        .evaluateAll((els) => els.map((a) => a.href)),
                    social,
                );
                assert.ok(
                    await mobile
                        .locator(".profiles img")
                        .evaluateAll((els) =>
                            els.every((img) => img.naturalWidth === 1254),
                        ),
                );
                if (width >= 1280) {
                    assert.equal(
                        await mobile.evaluate(
                            () => document.documentElement.scrollHeight,
                        ),
                        height,
                    );
                    for (const item of ["img", "h2", "strong", "ul", "div"]) {
                        const rows = await mobile
                            .locator(".profiles article>" + item)
                            .evaluateAll((els) =>
                                els.map((e) => e.getBoundingClientRect().top),
                            );
                        if (item === "img")
                            assert.ok(
                                Math.max(...rows) - Math.min(...rows) < 18,
                            );
                        else assert.equal(new Set(rows).size, 1);
                    }
                }
            }
            await mobile.screenshot({
                path: dir + "/" + page + width + ".png",
                fullPage: page === "team",
            });
        }
    }
    await mobile.locator(".jump").selectOption("references");
    await mobile.waitForSelector("#references");
    await mobile.reload();
    await mobile.waitForSelector("#ref-1");
    assert.ok(
        await mobile
            .locator("#references")
            .evaluate((e) => e.getBoundingClientRect().top < 120),
    );
    await mobile.goto(url + "#how/style");
    await mobile.waitForTimeout(300);
    await mobile.screenshot({ path: dir + "/mobile-science.png" });
    await mobile.setViewportSize({ width: 640, height: 360 });
    await mobile.waitForTimeout(300);
    assert.equal(
        await mobile.evaluate(() => document.documentElement.scrollWidth),
        640,
    );
    await mobile.close();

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
    const wait = (ms) => p.waitForTimeout(ms);
    await click("Meet the Team");
    await p.waitForFunction(() => {
        const n = document.querySelector(".leaving");
        return n?.inert && Number(getComputedStyle(n).opacity) < 0.01;
    });
    await wait(1350);
    await shot("team");
    for (const img of await p.locator(".profiles img").all()) {
        await img.hover();
        await wait(870);
    }
    await click("Back");
    await wait(1600);
    await click("How It Works");
    await wait(1650);
    await shot("overview");
    async function scroll(selector, name) {
        await p
            .locator(selector)
            .first()
            .evaluate((n) =>
                window.scrollBy({
                    top: n.getBoundingClientRect().top - 92,
                    behavior: "smooth",
                }),
            );
        await wait(1650);
        if (name) await shot(name);
    }
    await scroll(".optic", "sticky");
    await p.getByRole("button", { name: "Speaker" }).click();
    await wait(980);
    for (const id of [
        "science",
        "experiment",
        "research",
        "applications",
        "start",
        "references",
        "overview",
    ]) {
        const link = p.locator('.rail a[href="#how/' + id + '"]');
        await link.click();
        await wait(2150);
        assert.equal(await link.getAttribute("aria-current"), "location", id);
        await shot(id === "overview" ? "section01" : id);
        if (id === "science") {
            await scroll("#content figure", "wer");
            assert.match(
                await p.locator("#content output").innerText(),
                /33.33%/,
            );
            await p.getByText("Deletion · 1").click();
            await wait(1000);
            await p.locator("#content select").selectOption("0");
            assert.match(
                await p.locator("#content output").innerText(),
                /44.44%/,
            );
            await wait(1000);
            for (const [part, val, expected] of [
                ["speaker", 60, "0.500"],
                ["style", 3, "1.1892"],
                ["background", 10, "0.3162"],
            ]) {
                await scroll("#" + part + " figure");
                if (part === "background")
                    await p
                        .getByText("Cathedral", { exact: true })
                        .first()
                        .click();
                await p.locator("#" + part + " input").fill(String(val));
                await wait(1100);
                assert.ok(
                    (
                        await p.locator("#" + part + " output").innerText()
                    ).includes(expected),
                );
                await shot(part);
            }
        }
        if (id === "experiment") await scroll("#experiment h3", "comparison");
        if (id === "research") await scroll("#research figure", "evaluation");
        if (id === "applications") await scroll("#samsung", "samsung");
        if (id === "start") {
            await scroll("#start article:nth-of-type(3)", "walkthrough");
            await scroll("#start article:last-of-type", "export");
        }
    }
    await p.locator("#content sup a").first().click();
    await wait(1900);
    assert.ok(p.url().endsWith("#how/ref-1"));
    await click("Back");
    await wait(1500);
    await p.waitForSelector(".home");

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
    await q.waitForSelector(".home");
    await q.waitForTimeout(550);
    await q.evaluate(() => {
        location.hash = "team";
        setTimeout(() => (location.hash = "how"), 60);
        setTimeout(() => (location.hash = "home"), 120);
    });
    await q.waitForTimeout(940);
    await q.waitForSelector(".home:not([inert])");
    const lab = q.locator(".home nav a").first();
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
