---
name: webapp-testing
description: Test local web applications with Playwright: end-to-end browser tests, screenshots and debugging UI behaviour.
---
# Web app testing with Playwright

## Setup
Start the dev server, wait for the port, then launch chromium in headless mode.

## Selectors
Prefer role and text selectors over brittle CSS paths. Wait for network idle before asserting on dynamic content.

## Debugging
Capture screenshots and console logs on failure. Use trace viewer for flaky tests.

## Reliability
Avoid fixed sleeps. Use auto-waiting locators and assertions with retries.
