import assert from "node:assert/strict";
import test from "node:test";
import { completionEndpoint, requestCompletion, requestModels } from "../src/eeg_agent/web_assets/provider.js";

test("the key stays in the provider authorization header and out of relayed content", async (context) => {
  const key = "fake-browser-only-key";
  const endpoint = "https://model.example/chat/completions";
  const payload = { model: "fixture", messages: [{ role: "user", content: "Compute band power" }] };
  const fetchMock = context.mock.method(globalThis, "fetch", async (url, init) => {
    assert.equal(url, endpoint);
    assert.equal(init.headers.get("Authorization"), `Bearer ${key}`);
    assert.equal(init.redirect, "error");
    assert.equal(init.credentials, "omit");
    assert.deepEqual(JSON.parse(init.body), payload);
    return Response.json({
      secret: key,
      model: "fixture",
      choices: [{ message: {
        content: `Unexpected echo ${key}`,
        tool_calls: [{ id: "call-1", function: { name: "inspect_recording", arguments: JSON.stringify({ value: key }) } }],
      } }],
    });
  });
  const reply = await requestCompletion(endpoint, key, payload);
  assert.equal(fetchMock.mock.callCount(), 1);
  assert.equal(reply.completion.choices[0].message.tool_calls[0].function.name, "inspect_recording");
  assert.ok(!JSON.stringify(reply).includes(key));
});

test("HTTP errors are reduced to a status and HTTP endpoints receive no key", async (context) => {
  const secret = "fake-browser-only-key";
  const fetchMock = context.mock.method(globalThis, "fetch", async () => new Response(secret, { status: 401 }));
  assert.deepEqual(await requestCompletion("http://model.example", secret, {}), { error: "connection" });
  assert.deepEqual(await requestCompletion("http://127.0.0.1:11434/v1", secret, {}), { error: "connection" });
  assert.equal(fetchMock.mock.callCount(), 0);
  assert.deepEqual(await requestCompletion("https://model.example", secret, {}), { error: "http_error", status: 401 });
});

test("custom connections complete base URLs and support keyless loopback", async (context) => {
  const address = "http://127.0.0.1:11434/v1";
  assert.equal(completionEndpoint("https://models.example/v1/").href, "https://models.example/v1/chat/completions");
  assert.equal(completionEndpoint("https://models.example/v1/chat/completions/").href, "https://models.example/v1/chat/completions");
  assert.throws(() => completionEndpoint("https://user:secret@models.example/v1"));
  assert.throws(() => completionEndpoint("https://models.example/v1?api_key=secret"));
  context.mock.method(globalThis, "fetch", async (endpoint, options) => {
    assert.equal(endpoint, `${address}/chat/completions`);
    assert.equal(options.headers.has("Authorization"), false);
    return Response.json({ choices: [{ message: { content: "local response" } }] });
  });
  const reply = await requestCompletion(address, "", { model: "local-model" });
  assert.equal(reply.completion.choices[0].message.content, "local response");
});

test("model discovery uses the same API path and discards invalid IDs", async (context) => {
  const key = "test-key-12345";
  context.mock.method(globalThis, "fetch", async (url, init) => {
    assert.equal(url, "https://model.example/v1/models");
    assert.equal(init.method, "GET");
    assert.equal(init.redirect, "error");
    assert.equal(init.headers.get("Authorization"), `Bearer ${key}`);
    return Response.json({ data: [
      { id: "fixture/z" }, { id: "fixture/a" }, { id: "fixture/a" }, { id: key }, { id: "bad id" }, null,
    ] });
  });
  assert.deepEqual(await requestModels("https://model.example/v1/chat/completions", key), {
    models: ["fixture/a", "fixture/z"],
  });
});
