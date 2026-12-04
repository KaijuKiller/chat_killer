// Turn the HTML screens written by the readme_screens test into the PNG
// images used by the README.
//
//   CK_SCREEN_DIR=/tmp/shots cargo test --release -- --ignored readme_screens
//   CK_SCREEN_DIR=/tmp/shots cargo test --release --features agent -- --ignored readme_screens
//   node tools/screenshots.js /tmp/shots docs/screenshots
//
// Needs Playwright with Chromium. Every *.html in the input folder becomes
// a *.png of the same name.

const { chromium } = require("playwright");
const fs = require("fs");
const path = require("path");

(async () => {
  const [input, output] = process.argv.slice(2);
  if (!input || !output) {
    console.error("usage: node tools/screenshots.js <html folder> <png folder>");
    process.exit(2);
  }
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 2400, height: 1600 }, deviceScaleFactor: 2 });
  for (const file of fs.readdirSync(input).filter((f) => f.endsWith(".html")).sort()) {
    await page.goto("file://" + path.resolve(input, file));
    await page.evaluate(() => document.fonts.ready);
    const target = (await page.$(".grid")) || (await page.$(".term"));
    const out = path.join(output, file.replace(/\.html$/, ".png"));
    await target.screenshot({ path: out });
    console.log("wrote", out);
  }
  await browser.close();
})();
