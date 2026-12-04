import type { Visualization } from "./chart.js";
import { providerError, requestCompletion } from "./provider.js";

export type Example = "spectrum" | "erp" | "agent";
export type RunEvent = { event: string; tool?: string; elapsed_ms?: number; error?: { message: string } };
export type RecordingInfo = { sfreq: number | null; duration: number | null; channels: string[] | null };
export type DemoData = { run: { recording_info: RecordingInfo; events: RunEvent[] }; result: Visualization };

const examples = ["spectrum", "erp", "agent"] as const;
const tools = [{
  type: "function",
  function: {
    name: "read_example",
    description: "Read measured values from a public synthetic example: spectrum for Welch and band power, erp for event-locked averages, agent for the separate recorded recovery replay.",
    parameters: {
      type: "object",
      properties: { example: { type: "string", enum: examples } },
      required: ["example"],
      additionalProperties: false,
    },
  },
}];

function readExample(example: Example, data: DemoData) {
  const { line, power } = data.result;
  const meta = data.run.recording_info;
  if (example === "agent") return {
    source: "recorded_synthetic_recovery",
    events: data.run.events.filter(({ event }) => ["fault", "resume", "commit", "reuse"].includes(event))
      .map(({ event, tool }) => ({ event, tool })),
    power,
  };
  if (line?.kind === "erp") return {
    source: example, channel: line.channel, labels: line.labels,
    window_ms: [line.x[0], line.x.at(-1)], trials: line.trial_counts,
    peaks: line.series.map((series, index) => ({
      condition: line.labels[index], max_uv: Math.max(...series), min_uv: Math.min(...series),
    })),
  };
  return {
    source: example, sampling_hz: meta.sfreq, duration_seconds: meta.duration, channels: meta.channels, power,
    peaks: line?.series.map((series, index) => {
      const peak = series.indexOf(Math.max(...series));
      return { channel: line.labels[index], hz: line.x[peak], density_db: series[peak] };
    }),
  };
}

export async function runDemoAgent(
  connection: { endpoint: string; key: string; model: string; provider?: string },
  instruction: string,
  load: (example: Example) => Promise<DemoData>,
  record: (event: RunEvent) => void,
  complete: typeof requestCompletion = requestCompletion,
) {
  const messages: object[] = [
    { role: "system", content: "你是脑电分析工作台的合成示例助手。只能读取现有合成结果，不能接收用户文件、重新计算指标或作出临床判断。回答前调用 read_example，引用具体读到的数值与单位。超出示例范围时说明限制。用用户的语言简洁回答。" },
    { role: "user", content: instruction },
  ];
  const reads = new Set<Example>();
  const options = connection.provider && connection.provider !== "custom"
    ? { temperature: 0, max_tokens: 1800, thinking: { type: "disabled" } }
    : {};
  for (let turn = 0; turn < 4; turn++) {
    record({ event: "model_request" });
    const reply = await complete(connection.endpoint, connection.key, {
      model: connection.model, messages, tools, tool_choice: "auto", ...options,
    });
    if (!reply.completion) throw new Error(providerError(reply));
    const message = reply.completion.choices[0].message;
    const calls = message.tool_calls;
    if (!calls?.length) {
      if (!reads.size) throw new Error("模型没有调用示例工具，请检查模型的工具调用支持。");
      if (!message.content?.trim()) throw new Error("模型没有返回分析说明。");
      return { content: message.content, examples: Array.from(reads) };
    }
    if (calls.length > 3 || calls.some((call) => !call.id) ||
        new Set(calls.map((call) => call.id)).size !== calls.length) {
      throw new Error("模型返回了无效的工具调用。");
    }
    messages.push({ role: "assistant", content: message.content, tool_calls: calls });
    for (const call of calls) {
      const started = performance.now();
      let data: object;
      let example: Example | undefined;
      try {
        const args = JSON.parse(call.function.arguments || "{}");
        if (call.function.name === "read_example" && examples.includes(args?.example)) example = args.example;
      } catch { /* The model can repair invalid arguments on the next turn. */ }
      if (example) {
        data = readExample(example, await load(example));
        reads.add(example);
        record({ event: "commit", tool: `example_${example}`, elapsed_ms: performance.now() - started });
      } else {
        data = { error: "Use read_example with example set to spectrum, erp, or agent." };
        record({ event: "error", tool: "read_example" });
      }
      messages.push({ role: "tool", tool_call_id: call.id, content: JSON.stringify(data) });
    }
  }
  throw new Error("已达到本次示例的模型调用上限，请缩小问题范围后重试。");
}
