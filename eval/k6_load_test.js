// k6 Production Load Test for Sentinel LLM Gateway
// Run: k6 run -e TARGET=http://127.0.0.1:8080 -e API_KEY=$SENTINEL_API_KEY eval/k6_load_test.js

import http from "k6/http";
import { check, sleep } from "k6";

export const options = {
  stages: [
    { duration: "15s", target: 10 },
    { duration: "30s", target: 30 },
    { duration: "15s", target: 0 },
  ],
  thresholds: {
    http_req_failed: ["rate<0.01"],
    http_req_duration: ["p(95)<500"],
  },
};

const TARGET = __ENV.TARGET || "http://127.0.0.1:8000";
const API_KEY = __ENV.API_KEY || "";

export default function () {
  const headers = { "Content-Type": "application/json" };
  if (API_KEY) {
    headers["Authorization"] = `Bearer ${API_KEY}`;
  }

  const payload = JSON.stringify({
    messages: [
      {
        role: "user",
        content: "Ringkas manfaat semantic caching dan redaksi PII untuk tim operasional.",
      },
    ],
    sentinel_options: { use_cache: true, redact_pii: true },
  });

  const res = http.post(`${TARGET}/v1/chat/completions`, payload, { headers });
  check(res, {
    "status is 200 or 429": (r) => r.status === 200 || r.status === 429,
    "has X-Request-ID": (r) => Boolean(r.headers["X-Request-Id"] || r.headers["X-Request-ID"]),
  });
  sleep(0.2);
}
