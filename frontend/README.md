# Market Signal Lab

Next.js dashboard for the local FastAPI market-direction project. The dashboard covers model evaluation, ticker history, morning predictions, streaming replay, and pipeline status.

## Run locally

```sh
npm ci
npm run dev
```

Open http://localhost:3000. The API defaults to http://localhost:8000. Set `NEXT_PUBLIC_API_URL` in `.env.local` to override it.

To use the demo fixtures and simulated replay without a backend:

```sh
NEXT_PUBLIC_MOCK=1 npm run dev
```

The header displays **MOCK DATA** in this mode. Public environment variables are inlined by Next.js at build time for production builds.

## Verify

```sh
npm run lint
npm run build
```

The metrics API exposes student distillation scores and a confusion matrix. The dashboard displays teacher scores as unavailable and shows “Awaiting GPU run” when the distillation payload is null.
