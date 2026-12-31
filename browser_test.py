"""Exercise browser predictions, form states and mobile layout."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
cases = json.loads((ROOT / "reference.json").read_text())
with sync_playwright() as driver:
    browser = driver.chromium.launch()
    page = browser.new_page(viewport={"width": 1360, "height": 1080})
    page.goto((ROOT / "index.html").as_uri())
    values = page.evaluate("rows => rows.map(predict)", cases)
    assert len(values) == 100
    deviation = max(abs(a-b["expected"]) for a,b in zip(values, cases))
    print("Maximum error", deviation)
    assert deviation < .01
    original = page.inner_text("#sales")
    assert original == "1,726,134.77"
    page.screenshot(path="docs/desktop.png", full_page=True)
    page.click("#newUser")
    assert page.is_disabled("#spend")
    page.select_option("#category", "5")
    page.select_option("#item", "new")
    page.fill("#volume", "20")
    page.click(".primary")
    assert page.inner_text("#sales") == "110,954.99"
    page.fill("#volume", "0")
    assert not page.locator("#form").evaluate("f => f.checkValidity()")
    page.click("#defaults")
    assert page.inner_text("#sales") == original and page.is_enabled("#spend")
    for i in range(1,21):
        page.select_option("#category",str(i))
        page.click(".primary")
        assert float(page.inner_text("#price").replace(",", "")) > 0
    page.click("#defaults")
    page.mouse.move(0,0)
    page.set_viewport_size({"width":375,"height":812})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.screenshot(path="docs/mobile.png", full_page=True)
    browser.close()
    print("Browser checks passed")
