// Send requests to Jev with the unmodified TypeSafe JavaScript SDK, and print what the SDK made of each answer.
// Used by tests/test_js_sdk.py: node ask.mjs < plan.json, with TYPESAFE_BASE_URL and TYPESAFE_API_KEY set.
// The plan: {"calls": [{"state": ..., "questions": {name: {"type": "choice", "instructions": ..., "labels": [...]}
// or {"type": "noul", "instructions": ...}}, "apiKey"?: ...}, ...], "models"?: true, "untilLocal"?: n}.
// With untilLocal, it stops after n answers the proxy gave locally.
import { APIError, choice, noul, TypeSafeClient } from "@typesafe-ai/sdk";

const plan = JSON.parse(await new Promise((resolve) => {
  let text = "";
  process.stdin.on("data", (chunk) => (text += chunk)).on("end", () => resolve(text));
}));

const clients = new Map();
const client = (apiKey) => {
  if (!clients.has(apiKey)) {
    // the base URL comes from TYPESAFE_BASE_URL, as it would in a service; no retries, so each error is Jev's or the proxy's
    clients.set(apiKey, new TypeSafeClient({ ...(apiKey ? { apiKey } : {}), retry: { maxRetries: 0 } }));
  }
  return clients.get(apiKey);
};

const question = (q) =>
  q.type === "choice" ? choice(q.instructions, Object.fromEntries(q.labels.map((l) => [l, null]))) : noul(q.instructions);

const headers = (h) => ({ source: h.get("x-jevstiller-source"), detail: h.get("x-jevstiller-detail") });

const results = [];
let local = 0;
for (const call of plan.calls) {
  const questions = Object.fromEntries(Object.entries(call.questions).map(([n, q]) => [n, question(q)]));
  try {
    const { data, response, requestId } = await client(call.apiKey)
      .systemOne({ state: call.state, questions })
      .withResponse();
    results.push({ ok: true, data, requestId, ...headers(response.headers) });
    if (response.headers.get("x-jevstiller-source") === "local") local += 1;
  } catch (err) {
    if (!(err instanceof APIError)) throw err;
    results.push({ ok: false, error: err.constructor.name, status: err.status, requestId: err.requestId,
                   retryAfterMs: err.retryAfterMs ?? null, ...headers(err.headers) });
  }
  if (plan.untilLocal && local >= plan.untilLocal) break;
}
const out = { results };
if (plan.models) out.models = await client(undefined).models.list();
process.stdout.write(JSON.stringify(out));
