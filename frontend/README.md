# PRISM opening experience

Use Node 24 and npm in this directory. Run `npm ci` then `npm run dev`.
Open the local Vite URL. No workstation, audio permissions, fonts from a CDN or model assets are needed.

The SVG signals illustrate analytical dimensions. They do not represent audio stems or measured data.
The title uses an original bitmap alphabet. All other text uses system fonts.

## Local lab link

Create an untracked `.env.local` here with the following line and restart Vite.

```
VITE_LAB_URL=http://127.0.0.1:7883
```

In a separate PowerShell window from the repository root with the workstation environment activated, run
`$env:GRADIO_SERVER_PORT='7883'` and then `python app.py`. Follow the root README for workstation assets.
The default /studio link is reserved for future routing. Vite does not proxy Gradio.
Only set public URLs in VITE variables.

## Replay and QA

Open the root URL in a fresh tab with no opener, or run
`sessionStorage.removeItem('prism-intro'); history.replaceState(null,'','/'); location.reload()` in the browser console.
Reduced motion bypasses the intro and freezes the illustration. If storage is blocked a full reload may replay the intro.

Run `npm run lint`, `npm run build`, `npx playwright install chromium --only-shell` and `npm test`.
The browser test expects a default production build without a VITE_LAB_URL override.
It serves dist on loopback, intercepts the /studio navigation, and writes screenshots and a WebM to ignored qa-output/.
It does not test inference.
