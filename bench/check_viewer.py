"""Run locally with Playwright and Chromium on the bundled public example."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def run(page, path, screenshot):
    errors, requests = [], []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("request", lambda req: requests.append(req.url))
    page.goto(path.as_uri())
    report = json.loads(page.locator("#data").text_content())
    for width in (1200, 390, 320):
        page.set_viewport_size({"width": width, "height": 880})
        page.locator("#reset").click()
        for group in ("actions", "state"):
            page.locator("#" + group).click()
            top = page.locator("#top b").all_text_contents()
            tables = [a[group] for a in report["assets"].values()]
            assert top == [f"{100 * a['beyond'] / a['scalars']:.3f}%" for a in tables]
            assert page.evaluate("document.documentElement.scrollWidth") == width
            if width == 1200 and screenshot and group == "actions":
                page.screenshot(path=str(screenshot))
            for i in range(tables[0]["width"]):
                page.locator("#axis").select_option(str(i))
                traces = page.locator("#details .trace").all_text_contents()
                peaks = [a["axes"][i]["peak"] for a in tables]
                assert traces == [
                    f"Episode {p['episode_index']} · source frame {p['source_frame_index']}"
                    for p in peaks
                ]
            page.locator("#chart button").first.click()
            assert page.locator("#axis").input_value() == "0"
    file = page.locator("#file")
    file.set_input_files({"name": "bad.json", "mimeType": "application/json", "buffer": b"{}"})
    page.locator("#err").wait_for()
    assert not page.locator("#dashboard").is_visible()
    report["repo"] = "<img src='invalid' onerror='alert(1)'>"
    file.set_input_files(
        {
            "name": "new.json",
            "mimeType": "application/json",
            "buffer": json.dumps(report).encode(),
        }
    )
    page.locator("#dashboard").wait_for()
    assert report["repo"] in page.locator("#info").inner_text()
    assert not page.locator("img").count()
    assert not errors and requests == [path.as_uri()], (errors, requests)
    print(path.name, "passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path, nargs="?", default=ROOT / "docs" / "comparison.html")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with sync_playwright() as browser:
        chromium = browser.chromium.launch(executable_path=args.chromium)
        run(chromium.new_page(), args.page.resolve(), args.screenshot)
        chromium.close()
