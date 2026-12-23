"""Exercise live loopback servers with synthetic inputs: python tests/browser_journey.py PORT."""

import sys
from io import BytesIO

from playwright.sync_api import TimeoutError as BrowserTimeout
from playwright.sync_api import expect, sync_playwright
from reportlab.pdfgen.canvas import Canvas

TEXT = "Prepared meals and managed restaurant kitchens with a team of chefs."
JOB = "Use Python.\nUse Git for 3 years.\nUse Java."


def pdf():
    stream = BytesIO()
    page = Canvas(stream)
    page.drawString(50, 700, "Used Python for 2 years.")
    page.drawString(50, 675, "Used Git for 2 years.")
    page.drawString(50, 650, "Built SQL data pipelines.")
    page.save()
    return {
        "name": "example.pdf",
        "mimeType": "application/pdf",
        "buffer": stream.getvalue(),
    }


def journey(browser, port, trial):
    page = browser.new_page()
    page.set_default_timeout(10000)
    try:
        page.goto(f"http://127.0.0.1:{port}")
        tabs = page.get_by_role("tab")
        fields = page.locator("textarea")
        fields.first.fill(TEXT)
        page.locator("button", has_text="Predict My Role").click()
        expect(page.locator(".role-value")).to_be_visible(timeout=45000)
        tabs.nth(1).click()
        fields.nth(1).fill(TEXT)
        fields.nth(2).fill(JOB)
        review = page.locator('input[type="checkbox"]')
        review.press("Space")
        expect(review).to_be_checked()
        submit = page.locator("button", has_text="Check My Match")
        submit.click()
        score = page.locator(".score-value")
        expect(score).to_be_visible(timeout=45000)
        first = score.inner_text()
        expect(page.get_by_text("Requirement review", exact=True)).to_be_visible()
        expect(fields.nth(1)).to_have_value(TEXT)
        expect(fields.nth(2)).to_have_value(JOB)
        fields.nth(2).fill(JOB + "\nUse SQL.")
        fields.nth(2).press("Tab")
        page.locator('input[type="file"]').nth(1).set_input_files(pdf())
        expect(page.get_by_text("example.pdf", exact=True)).to_be_visible()
        expect(tabs.nth(1)).to_have_attribute("aria-selected", "true")
        submit.click()
        expect(score).not_to_have_text(first, timeout=35000)
        expect(review).to_be_checked()
        expect(page.get_by_text("Requirement review", exact=True)).to_be_visible()
        expect(page.get_by_text("Used Python for 2 years.", exact=True)).to_be_visible()
        expect(fields.nth(1)).to_have_value(TEXT)
        expect(fields.nth(2)).to_have_value(JOB + "\nUse SQL.")
        expect(tabs.nth(1)).to_have_attribute("aria-selected", "true")
        tabs.first.click()
        expect(fields.first).to_have_value(TEXT)
        tabs.nth(1).click()
        expect(score).to_be_visible()
        print(port, trial, first, score.inner_text(), flush=True)
    except (AssertionError, BrowserTimeout):
        print(
            "Selected:",
            ascii(
                tabs.evaluate_all(
                    "tabs => tabs.map(t => t.getAttribute('aria-selected'))"
                )
            ),
            "lengths:",
            fields.evaluate_all("fields => fields.map(t => t.value.length)"),
            "alerts:",
            ascii(page.get_by_role("alert").all_inner_texts()),
            flush=True,
        )
        raise
    finally:
        page.close()


if __name__ == "__main__":
    failures = 0
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel="chrome")
        for trial in range(5):
            try:
                journey(browser, int(sys.argv[1]), trial)
            except (AssertionError, BrowserTimeout) as exc:
                failures += 1
                print(trial, ascii(str(exc)[:400]), flush=True)
        browser.close()
    sys.exit(failures)
