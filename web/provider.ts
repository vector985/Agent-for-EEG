type ProviderCompletion = {
  choices?: { message?: { content?: unknown; tool_calls?: { id?: unknown; function?: { name?: unknown; arguments?: unknown } }[] } }[];
  usage?: Record<string, unknown>;
  model?: unknown;
};

function sanitizedCompletion(remote: ProviderCompletion, key: string) {
  const message = remote.choices?.[0]?.message;
  if (!message) throw new Error("Missing model message");
  const clean = (value: unknown) => typeof value === "string" ? (key ? value.replaceAll(key, "[已省略]") : value) : null;
  const toolCalls = message.tool_calls?.map((call) => ({
    id: clean(call.id), type: "function",
    function: { name: clean(call.function?.name), arguments: clean(call.function?.arguments) },
  }));
  const numeric = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : 0;
  const usage: Record<string, number | object> = {};
  for (const name of ["prompt_tokens", "completion_tokens", "prompt_cache_hit_tokens", "prompt_cache_miss_tokens"]) {
    usage[name] = numeric(remote.usage?.[name]);
  }
  const details = remote.usage?.prompt_tokens_details as { cached_tokens?: number } | undefined;
  usage.prompt_tokens_details = { cached_tokens: numeric(details?.cached_tokens) };
  return {
    choices: [{ message: { content: clean(message.content), tool_calls: toolCalls } }],
    model: clean(remote.model), usage,
  };
}

export function completionEndpoint(address: string) {
  let url: URL;
  try { url = new URL(address.trim()); }
  catch { throw new Error("请输入完整 API 地址，例如 https://api.example.com/v1。"); }
  const loopback = url.protocol === "http:" && ["localhost", "127.0.0.1"].includes(url.hostname);
  if ((!loopback && url.protocol !== "https:") || url.username || url.password || url.search || url.hash) {
    throw new Error("请输入 HTTPS 或本机 HTTP 地址，去掉查询参数和 URL 中的凭据。");
  }
  const base = url.pathname.replace(/\/+$/, "");
  url.pathname = base.endsWith("/chat/completions") ? base : `${base}/chat/completions`;
  return url;
}

async function providerFetch(url: URL, key: string, payload?: object) {
  if (key && url.protocol !== "https:") throw new Error("HTTPS required");
  const headers = new Headers();
  if (payload) headers.set("Content-Type", "application/json");
  if (key) headers.set("Authorization", `Bearer ${key}`);
  return fetch(url.href, {
    method: payload ? "POST" : "GET", mode: "cors", redirect: "error", credentials: "omit",
    referrerPolicy: "no-referrer", cache: "no-store", signal: AbortSignal.timeout(payload ? 35_000 : 15_000),
    headers, body: payload ? JSON.stringify(payload) : undefined,
  });
}

export async function requestCompletion(endpoint: string, key: string, payload: object) {
  let response: Response;
  try {
    response = await providerFetch(completionEndpoint(endpoint), key, payload);
  } catch { return { error: "connection" }; }
  if (!response.ok) return { error: "http_error", status: response.status };
  try { return { completion: sanitizedCompletion(await response.json(), key) }; }
  catch { return { error: "invalid_response" }; }
}

export async function requestModels(endpoint: string, key: string) {
  try {
    const url = completionEndpoint(endpoint);
    url.pathname = url.pathname.slice(0, -"/chat/completions".length) + "/models";
    const response = await providerFetch(url, key);
    if (!response.ok) return { error: "http_error", status: response.status };
    const body = await response.json();
    if (!Array.isArray(body?.data)) return { error: "invalid_response" };
    const models = [...new Set<string>(body.data
      .map((item: { id?: unknown } | null) => item?.id)
      .filter((id: unknown): id is string => typeof id === "string" && id.length > 0 &&
        id.length <= 200 && !/\s/.test(id) && (!key || !id.includes(key))))].sort();
    return { models };
  } catch { return { error: "connection" }; }
}

export function providerError(reply: { error?: string; status?: number }) {
  if (reply.status === 401 || reply.status === 403) return "鉴权失败，请核对 API Key 和访问权限。";
  if (reply.status === 404) return "接口或模型不存在，请核对 API 地址和模型 ID。";
  if (reply.status === 429) return "模型服务暂时限流，请稍后重试。";
  if (reply.status) return `模型服务返回 HTTP ${reply.status}。`;
  if (reply.error === "invalid_response") return "服务返回的格式与兼容接口不符。";
  return "连接失败。请检查网络，以及服务是否允许当前网页的跨域请求。";
}
