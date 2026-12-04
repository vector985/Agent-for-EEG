import { requestCompletion, requestModels } from "./provider.js";

const scope = self as unknown as Pick<Worker, "onmessage" | "postMessage">;
scope.onmessage = async (event: MessageEvent<{ endpoint: string; key: string; payload?: object }>) => {
  const { endpoint, key, payload } = event.data;
  scope.postMessage(payload ? await requestCompletion(endpoint, key, payload) : await requestModels(endpoint, key));
};
