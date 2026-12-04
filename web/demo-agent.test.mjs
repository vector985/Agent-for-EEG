import assert from "node:assert/strict";
import test from "node:test";
import { runDemoAgent } from "../src/eeg_agent/web_assets/demo-agent.js";

test("live analysis resolves only built-in examples and returns their provenance", async () => {
  const events = [];
  const requests = [];
  const connection = { endpoint: "https://model.example/v1", key: "fake-only", model: "fixture" };
  const complete = async (endpoint, key, request) => {
    assert.equal(endpoint, connection.endpoint);
    assert.equal(key, connection.key);
    requests.push(structuredClone(request));
    return { completion: { choices: [{ message: requests.length === 1 ? {
      tool_calls: [
        { id: "bad", function: { name: "read_example", arguments: '{"example":"../private"}' } },
        { id: "good", function: { name: "read_example", arguments: '{"example":"spectrum"}' } },
      ],
    } : { content: "Cz 功率 450 µV²。" } }] } };
  };
  const result = await runDemoAgent(connection, "查看频谱", async (example) => {
    assert.equal(example, "spectrum");
    return {
      run: { recording_info: { sfreq: 256, duration: 8, channels: ["Cz"] } },
      result: { power: [{ channel: "Cz", power: 450, unit: "µV²" }], line: null },
    };
  }, (event) => events.push(event.event), complete);
  assert.deepEqual(result, { content: "Cz 功率 450 µV²。", examples: ["spectrum"] });
  assert.deepEqual(events, ["model_request", "error", "commit", "model_request"]);
  assert.equal(JSON.parse(requests[1].messages.at(-1).content).power[0].power, 450);
  assert.ok(!JSON.stringify(requests).includes(connection.key));
});

test("a model without an example lookup cannot produce an analysis result", async () => {
  await assert.rejects(runDemoAgent({}, "查看频谱", assert.fail, () => {}, async () => ({
    completion: { choices: [{ message: { content: "No tool calls" } }] },
  })), /没有调用示例工具/);
});
