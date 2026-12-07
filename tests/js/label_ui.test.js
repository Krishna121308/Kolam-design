// Loads webapp/templates/label.html in jsdom and drives the canvas with real DOM events.
// Run:  cd /tmp && npm i jsdom && node <project>/tests/js/label_ui.test.js <project>
const fs = require("fs"), path = require("path");
const { JSDOM } = require(process.env.JSDOM_PATH || "jsdom");
const root = process.argv[2] || process.cwd();
const html = fs.readFileSync(path.join(root, "webapp/templates/label.html"), "utf8");
let failures = 0;
const check = (name, cond, extra = "") => { console.log((cond ? "PASS " : "FAIL ") + name + (extra ? "  " + extra : "")); if (!cond) failures++; };

const dom = new JSDOM(html, { runScripts: "dangerously", pretendToBeVisual: true,
  beforeParse(w) {
    w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, { get: () => () => {}, set: () => true });
    w.fetch = async () => ({ json: async () => ({ images: [] }) });
  } });
const w = dom.window, d = w.document;
const canvas = d.getElementById("labelCanvas");
canvas.getBoundingClientRect = () => ({ left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 });
w.eval("loadedImg = { width: 800, height: 600 }; currentImage = 'x.png'; initTileGrid(); redraw();");
const val = id => parseInt(d.getElementById(id).value);
const ev = (type, x, y, extra = {}) => new w.MouseEvent(type, { clientX: x, clientY: y, bubbles: true, button: 0, ...extra });

// 1. drag moves the grid
const ox0 = val("originX"), oy0 = val("originY");
canvas.dispatchEvent(ev("mousedown", 100, 100));
w.dispatchEvent(ev("mousemove", 130, 120));
w.dispatchEvent(ev("mousemove", 160, 140));
w.dispatchEvent(ev("mouseup", 160, 140));
check("drag moves origin X", val("originX") === ox0 + 60, `(${ox0} -> ${val("originX")})`);
check("drag moves origin Y", val("originY") === oy0 + 40, `(${oy0} -> ${val("originY")})`);

// 2. the click that ends a drag must not label a cell
const before = JSON.stringify(w.eval("tileGrid"));
canvas.dispatchEvent(ev("click", 160, 140));
check("click after a drag labels nothing", JSON.stringify(w.eval("tileGrid")) === before);

// 3. a plain click (no movement) still labels a cell, and does not move the grid
const ox1 = val("originX"), oy1 = val("originY");
w.eval("selectedTile = '/'");
const sp = val("spacing");
const cx = ox1 + sp / 2, cy = oy1 + sp / 2;                 // centre of cell (0,0)
canvas.dispatchEvent(ev("mousedown", cx, cy)); w.dispatchEvent(ev("mouseup", cx, cy));
canvas.dispatchEvent(ev("click", cx, cy));
check("plain click labels cell (0,0)", w.eval("tileGrid[0][0]") === "/");
check("plain click does not move grid", val("originX") === ox1 && val("originY") === oy1);

// 4. wheel resizes, arrow keys nudge
const sp0 = val("spacing");
canvas.dispatchEvent(new w.WheelEvent("wheel", { deltaY: -100, bubbles: true, cancelable: true }));
check("wheel up grows spacing", val("spacing") === sp0 + 3, `(${sp0} -> ${val("spacing")})`);
canvas.dispatchEvent(new w.WheelEvent("wheel", { deltaY: 100, shiftKey: true, bubbles: true, cancelable: true }));
check("shift+wheel down shrinks by 1", val("spacing") === sp0 + 2);
const ox2 = val("originX");
w.dispatchEvent(new w.KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true, cancelable: true }));
w.dispatchEvent(new w.KeyboardEvent("keydown", { key: "ArrowRight", shiftKey: true, bubbles: true, cancelable: true }));
check("arrow keys nudge (1 px, Shift = 10 px)", val("originX") === ox2 + 11);

// 5. typing in an input must not move the grid
const input = d.getElementById("originX"); input.focus();
const ox3 = val("originX");
w.dispatchEvent(new w.KeyboardEvent("keydown", { key: "ArrowLeft", bubbles: true, cancelable: true }));
check("arrow keys ignored while typing in a field", val("originX") === ox3);
input.blur();

// 6. diamond mode: click toggles a cell; drag does not move anything
w.eval(`sikku = { cells: [
  { i:0, j:0, quad:[[10,10],[110,10],[110,110],[10,110]], tile:'hug', confidence:0.4, orig:'hug' },
  { i:0, j:1, quad:[[110,10],[210,10],[210,110],[110,110]], tile:'+', confidence:0.05, orig:'+' } ],
  dots: [], dots_in_region: 2 }; redraw();`);
canvas.dispatchEvent(ev("click", 50, 50));
check("diamond: click toggles ring -> cross", w.eval("sikku.cells[0].tile") === "+");
canvas.dispatchEvent(ev("click", 50, 50));
check("diamond: second click toggles back", w.eval("sikku.cells[0].tile") === "hug");
canvas.dispatchEvent(ev("click", 160, 60));
check("diamond: second cell toggles independently", w.eval("sikku.cells[1].tile") === "hug" && w.eval("sikku.cells[0].tile") === "hug");
const oxD = val("originX");
canvas.dispatchEvent(ev("mousedown", 50, 50)); w.dispatchEvent(ev("mousemove", 150, 150)); w.dispatchEvent(ev("mouseup", 150, 150));
check("diamond: dragging does not move the square grid", val("originX") === oxD);
canvas.dispatchEvent(ev("click", 400, 400));
check("diamond: click outside every cell does nothing", w.eval("sikku.cells.filter(c=>c.tile!==c.orig).length") === 1);
console.log(failures ? `\n${failures} FAILED` : "\nall UI checks passed");
process.exit(failures ? 1 : 0);
