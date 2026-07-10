// openai-streaming-handler.ts
// Streaming OpenAI responses with retry, timeout, and structured error surfaces.
// Pattern I use in production: treat the LLM as an unreliable dependency.

import OpenAI from "openai";

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

const MAX_RETRIES = 3;
const TIMEOUT_MS = 30_000;

type StreamResult =
  | { ok: true; text: string }
  | { ok: false; error: string; retryable: boolean };

export async function streamCompletion(
  prompt: string,
  onToken: (token: string) => void
): Promise<StreamResult> {
  for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), TIMEOUT_MS);

    try {
      const stream = await openai.chat.completions.create(
        {
          model: "gpt-4o",
          messages: [{ role: "user", content: prompt }],
          stream: true,
        },
        { signal: controller.signal }
      );

      let fullText = "";
      for await (const chunk of stream) {
        const token = chunk.choices[0]?.delta?.content ?? "";
        if (token) {
          fullText += token;
          onToken(token); // push to client via SSE
        }
      }

      clearTimeout(timeout);
      return { ok: true, text: fullText };
    } catch (err: unknown) {
      clearTimeout(timeout);
      const e = err as { status?: number; name?: string; message?: string };

      // Rate limit or server error: back off exponentially and retry
      if (e.status === 429 || (e.status && e.status >= 500)) {
        if (attempt < MAX_RETRIES) {
          const backoff = 2 ** attempt * 500; // 1s, 2s, 4s
          await new Promise((r) => setTimeout(r, backoff));
          continue;
        }
        return { ok: false, error: "OpenAI unavailable after retries", retryable: true };
      }

      // Timeout: retry once with same backoff
      if (e.name === "AbortError") {
        if (attempt < MAX_RETRIES) continue;
        return { ok: false, error: "Stream timed out", retryable: true };
      }

      // Auth, bad request, content filter: do not retry, surface clearly
      return {
        ok: false,
        error: e.message ?? "Non-retryable OpenAI error",
        retryable: false,
      };
    }
  }

  return { ok: false, error: "Retries exhausted", retryable: true };
}
