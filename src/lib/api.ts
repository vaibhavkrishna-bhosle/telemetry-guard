export const API_DOWN =
  "The detection API isn't reachable. Start it from the project folder with: npm run api";

/** Call the Python API through the Next.js /api rewrite. */
export async function api<T>(path: string, body?: unknown): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error(API_DOWN);
  }
  const text = await res.text();
  let data: unknown = null;
  try {
    data = JSON.parse(text);
  } catch {
    // The rewrite answers with a plain-text 500 when the API is not running.
  }
  if (!res.ok) {
    const detail = (data as { detail?: unknown } | null)?.detail;
    if (detail === undefined && res.status >= 500) throw new Error(API_DOWN);
    throw new Error(
      typeof detail === "string" ? detail : `The API refused the request (HTTP ${res.status}).`,
    );
  }
  return data as T;
}
