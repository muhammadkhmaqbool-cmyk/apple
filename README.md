# ExaMast AI

A direct-open, local-first Gemini AI workspace. No user login or database is required.

## Run

Configure secrets in the host's secure environment (never in frontend code):

- `GEMINI_API_KEY` (required for AI)
- `GEMINI_MODEL` (optional; defaults to `gemini-3.5-flash-lite`)
- `HF_TOKEN` (required primary token for Krea 2 Turbo image generation through Hugging Face Inference Providers; needs Inference Providers permission)
- `HF_TOKENS` (optional comma-separated server-only token pool for rotation and authentication failover; tokens on one account still share that account's credits)
- `IMAGE_RATE_LIMIT` (optional; defaults to 20 generations per IP per window)
- `IMAGE_RATE_WINDOW_MS` (optional; defaults to 60000 milliseconds)
- `EXAMAST_CREATOR_PASSWORD` or `MAQBOOL_ONLY_PASSWORD` (optional creator access)
- `COOKIE_SECRET` (recommended in production)
- `PORT` (optional; defaults to 3000)

Then run:

```bash
npm start
```

Open `http://localhost:3000`. The UI loads even if Gemini is not configured and reports a friendly configuration state.

## Deploy to Vercel

The project includes `api/index.js` and `vercel.json`. The rewrite sends the root page, static assets, and `/api/*` requests through the serverless adapter. Add all required secrets in Vercel Project Settings → Environment Variables, then redeploy. Do not set `PORT` on Vercel.

## Architecture

The browser calls `POST /api/chat`; only the Node backend calls the conversational model. Responses stream to the browser as newline-delimited JSON. `POST /api/image/generate` performs server-only Krea 2 Turbo image generation and returns transient image bytes without storing them. Chats and personalization stay in browser local storage. Attachments are sent only with the active request and are not stored by the server.

## Security

The API key and creator passwords are read exclusively from server environment variables. Input/body limits, attachment validation, per-IP rate limiting, CSP/security headers, signed HttpOnly creator cookies, request timeouts, and sanitized UI rendering are included.
