import { executeChatPipeline, parseSessionHeader } from "./chat";
import { GatewayError, parseJsonBodyWithLength } from "./errors";
import { estimateInputTokens, type RateLimitSnapshot } from "./ratelimit";
import { TEXT_ENCODER, UTF8_DECODER } from "./utils";
import type {
  AuthContext,
  ChatCompletionRequest,
  ChatMessage,
  Env,
} from "./types";

const DEFAULT_MAX_REQUEST_BYTES = 65536;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parsePositiveIntEnv(
  raw: string | undefined,
  fallback: number,
): number {
  if (typeof raw !== "string") {
    return fallback;
  }
  const parsed = Number(raw);
  return Number.isFinite(parsed) && parsed > 0 ? Math.floor(parsed) : fallback;
}

function extractTextFromBlocks(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  const parts: string[] = [];
  for (const block of content) {
    if (isPlainObject(block) && block.type === "text" && typeof block.text === "string") {
      parts.push(block.text);
    }
  }
  return parts.join("\n");
}

export function mapAnthropicModelToGatewayRoute(rawModel: unknown): string {
  if (typeof rawModel !== "string" || rawModel.trim().length === 0) {
    return "auto:fastest";
  }
  const trimmed = rawModel.trim();
  if (trimmed.startsWith("auto:") || trimmed.includes(":")) {
    return trimmed;
  }
  const lower = trimmed.toLowerCase();
  if (lower.includes("haiku")) {
    return "auto:fastest";
  }
  if (lower.includes("sonnet") || lower.includes("opus")) {
    return "auto:smart";
  }
  return "auto:fastest";
}

function mapFinishReasonToAnthropicStop(reason: unknown): string {
  switch (reason) {
    case "tool_calls":
      return "tool_use";
    case "length":
      return "max_tokens";
    case "content_filter":
      return "refusal";
    default:
      return "end_turn";
  }
}

export function translateAnthropicRequestToChat(rawBody: unknown): ChatCompletionRequest {
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Anthropic Messages request body must be a JSON object.",
    );
  }
  if (!Array.isArray(rawBody.messages) || rawBody.messages.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'messages' must be a non-empty array.",
    );
  }

  let maxTokens = 1024;
  if (rawBody.max_tokens !== undefined) {
    if (
      typeof rawBody.max_tokens !== "number" ||
      !Number.isInteger(rawBody.max_tokens) ||
      rawBody.max_tokens <= 0 ||
      rawBody.max_tokens > 32768
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'max_tokens' must be a positive integer between 1 and 32768.",
      );
    }
    maxTokens = rawBody.max_tokens;
  }

  if (rawBody.stream !== undefined && typeof rawBody.stream !== "boolean") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'stream' must be a boolean.",
    );
  }

  if (
    rawBody.temperature !== undefined &&
    (typeof rawBody.temperature !== "number" ||
      !Number.isFinite(rawBody.temperature) ||
      rawBody.temperature < 0 ||
      rawBody.temperature > 1)
  ) {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'temperature' must be a finite number between 0 and 1.",
    );
  }

  const messages: ChatMessage[] = [];
  if (rawBody.system !== undefined && rawBody.system !== null) {
    const sysText = extractTextFromBlocks(rawBody.system);
    if (sysText.trim().length > 0) {
      messages.push({ role: "system", content: sysText });
    }
  }

  for (const item of rawBody.messages) {
    if (!isPlainObject(item) || (item.role !== "user" && item.role !== "assistant")) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Each message must have role 'user' or 'assistant'.",
      );
    }

    if (typeof item.content === "string") {
      messages.push({ role: item.role, content: item.content });
      continue;
    }

    if (!Array.isArray(item.content)) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Message 'content' must be a string or an array of content blocks.",
      );
    }

    const textParts: string[] = [];
    const toolCalls: Array<Record<string, unknown>> = [];
    for (const block of item.content) {
      if (!isPlainObject(block)) {
        continue;
      }
      if (block.type === "text" && typeof block.text === "string") {
        textParts.push(block.text);
      } else if (
        item.role === "assistant" &&
        block.type === "tool_use" &&
        typeof block.name === "string"
      ) {
        const callId =
          typeof block.id === "string" && block.id.length > 0
            ? block.id
            : `toolu_${crypto.randomUUID().slice(0, 12)}`;
        toolCalls.push({
          id: callId,
          type: "function",
          function: {
            name: block.name,
            arguments: JSON.stringify(block.input ?? {}),
          },
        });
      } else if (
        item.role === "user" &&
        block.type === "tool_result" &&
        typeof block.tool_use_id === "string"
      ) {
        const resultText =
          typeof block.content === "string"
            ? block.content
            : extractTextFromBlocks(block.content);
        messages.push({
          role: "tool",
          tool_call_id: block.tool_use_id,
          content: resultText,
        });
      }
    }

    if (item.role === "assistant" && toolCalls.length > 0) {
      messages.push({
        role: "assistant",
        content: textParts.length > 0 ? textParts.join("\n") : null,
        tool_calls: toolCalls,
      });
    } else if (textParts.length > 0) {
      messages.push({
        role: item.role,
        content: textParts.join("\n"),
      });
    }
  }

  if (messages.length === 0) {
    throw new GatewayError(
      400,
      "invalid_request",
      "At least one non-empty message is required.",
    );
  }

  const chatReq: ChatCompletionRequest = {
    model: mapAnthropicModelToGatewayRoute(rawBody.model),
    messages,
    max_tokens: maxTokens,
    stream: Boolean(rawBody.stream),
  };
  if (rawBody.temperature !== undefined) {
    chatReq.temperature = rawBody.temperature;
  }
  if (typeof rawBody.top_p === "number" && Number.isFinite(rawBody.top_p)) {
    chatReq.top_p = rawBody.top_p;
  }
  if (Array.isArray(rawBody.stop_sequences) && rawBody.stop_sequences.length > 0) {
    chatReq.stop = rawBody.stop_sequences.filter((s) => typeof s === "string");
  }
  if (rawBody.cache !== undefined) {
    chatReq.cache = rawBody.cache;
  }

  if (Array.isArray(rawBody.tools) && rawBody.tools.length > 0) {
    chatReq.tools = rawBody.tools
      .filter((t): t is Record<string, unknown> => isPlainObject(t) && typeof t.name === "string")
      .map((t) => ({
        type: "function",
        function: {
          name: t.name,
          description: typeof t.description === "string" ? t.description : undefined,
          parameters: isPlainObject(t.input_schema)
            ? t.input_schema
            : { type: "object", properties: {} },
        },
      }));
  }

  if (isPlainObject(rawBody.tool_choice)) {
    if (rawBody.tool_choice.type === "auto") {
      chatReq.tool_choice = "auto";
    } else if (rawBody.tool_choice.type === "any") {
      chatReq.tool_choice = "required";
    } else if (rawBody.tool_choice.type === "none") {
      chatReq.tool_choice = "none";
    } else if (
      rawBody.tool_choice.type === "tool" &&
      typeof rawBody.tool_choice.name === "string"
    ) {
      chatReq.tool_choice = {
        type: "function",
        function: { name: rawBody.tool_choice.name },
      };
    }
  }

  return chatReq;
}

function safeParseToolArgs(raw: unknown): Record<string, unknown> {
  if (typeof raw !== "string" || raw.trim().length === 0) {
    return {};
  }
  try {
    const parsed = JSON.parse(raw) as unknown;
    return isPlainObject(parsed) ? parsed : { raw };
  } catch {
    return { raw };
  }
}

function formatAnthropicJsonResponse(
  chatPayload: Record<string, unknown>,
  requestId: string,
): Record<string, unknown> {
  const choices = Array.isArray(chatPayload.choices) ? chatPayload.choices : [];
  const firstChoice = isPlainObject(choices[0]) ? choices[0] : {};
  const msg = isPlainObject(firstChoice.message) ? firstChoice.message : {};
  const usage = isPlainObject(chatPayload.usage) ? chatPayload.usage : {};

  const contentBlocks: Array<Record<string, unknown>> = [];
  if (typeof msg.content === "string" && msg.content.length > 0) {
    contentBlocks.push({ type: "text", text: msg.content });
  }
  if (Array.isArray(msg.tool_calls)) {
    for (const rawTc of msg.tool_calls) {
      if (!isPlainObject(rawTc) || !isPlainObject(rawTc.function)) {
        continue;
      }
      contentBlocks.push({
        type: "tool_use",
        id:
          typeof rawTc.id === "string" && rawTc.id.length > 0
            ? rawTc.id
            : `toolu_${crypto.randomUUID().slice(0, 12)}`,
        name: typeof rawTc.function.name === "string" ? rawTc.function.name : "tool",
        input: safeParseToolArgs(rawTc.function.arguments),
      });
    }
  }
  if (contentBlocks.length === 0) {
    contentBlocks.push({ type: "text", text: "" });
  }

  const inputTokens =
    typeof usage.prompt_tokens === "number" && Number.isFinite(usage.prompt_tokens)
      ? Math.max(0, Math.floor(usage.prompt_tokens))
      : 0;
  const outputTokens =
    typeof usage.completion_tokens === "number" &&
    Number.isFinite(usage.completion_tokens)
      ? Math.max(0, Math.floor(usage.completion_tokens))
      : 0;

  return {
    id: `msg_${requestId.replace(/-/g, "").slice(0, 20)}`,
    type: "message",
    role: "assistant",
    model:
      typeof chatPayload.model === "string" ? chatPayload.model : "gateway",
    content: contentBlocks,
    stop_reason: mapFinishReasonToAnthropicStop(firstChoice.finish_reason),
    stop_sequence: null,
    usage: {
      input_tokens: inputTokens,
      output_tokens: outputTokens,
    },
  };
}

function encodeAnthropicSse(event: string, data: unknown): Uint8Array {
  return TEXT_ENCODER.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function convertOpenAiSseToAnthropicStream(
  sourceBody: ReadableStream<Uint8Array>,
  requestId: string,
  fallbackModel: string,
): ReadableStream<Uint8Array> {
  const reader = sourceBody.getReader();
  const msgId = `msg_${requestId.replace(/-/g, "").slice(0, 20)}`;
  let buffer = "";
  let startedMessage = false;
  let nextBlockIndex = 0;
  let activeTextBlockIndex: number | null = null;
  const toolBlocks = new Map<number, { blockIndex: number; started: boolean }>();
  let finishReason: string | null = null;
  let inputTokens = 0;
  let outputTokens = 0;
  let finished = false;

  const closeActiveTextBlock = (controller: ReadableStreamDefaultController<Uint8Array>) => {
    if (activeTextBlockIndex !== null) {
      controller.enqueue(
        encodeAnthropicSse("content_block_stop", {
          type: "content_block_stop",
          index: activeTextBlockIndex,
        }),
      );
      activeTextBlockIndex = null;
    }
  };

  const ensureStarted = (
    controller: ReadableStreamDefaultController<Uint8Array>,
    modelName: string,
  ) => {
    if (startedMessage) {
      return;
    }
    startedMessage = true;
    controller.enqueue(
      encodeAnthropicSse("message_start", {
        type: "message_start",
        message: {
          id: msgId,
          type: "message",
          role: "assistant",
          model: modelName,
          content: [],
          stop_reason: null,
          stop_sequence: null,
          usage: { input_tokens: inputTokens, output_tokens: 0 },
        },
      }),
    );
  };

  const finishStream = (controller: ReadableStreamDefaultController<Uint8Array>) => {
    if (finished) {
      return;
    }
    finished = true;
    ensureStarted(controller, fallbackModel);
    closeActiveTextBlock(controller);
    for (const tb of toolBlocks.values()) {
      if (tb.started) {
        controller.enqueue(
          encodeAnthropicSse("content_block_stop", {
            type: "content_block_stop",
            index: tb.blockIndex,
          }),
        );
        tb.started = false;
      }
    }
    controller.enqueue(
      encodeAnthropicSse("message_delta", {
        type: "message_delta",
        delta: {
          stop_reason: mapFinishReasonToAnthropicStop(finishReason),
          stop_sequence: null,
        },
        usage: { output_tokens: outputTokens },
      }),
    );
    controller.enqueue(encodeAnthropicSse("message_stop", { type: "message_stop" }));
  };

  const processFrame = (
    frame: string,
    controller: ReadableStreamDefaultController<Uint8Array>,
  ) => {
    for (const rawLine of frame.split("\n")) {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) {
        continue;
      }
      const dataStr = line.slice(5).trim();
      if (!dataStr) {
        continue;
      }
      if (dataStr === "[DONE]") {
        finishStream(controller);
        return;
      }
      let parsed: unknown;
      try {
        parsed = JSON.parse(dataStr);
      } catch {
        continue;
      }
      if (!isPlainObject(parsed)) {
        continue;
      }
      if (isPlainObject(parsed.usage)) {
        if (typeof parsed.usage.prompt_tokens === "number") {
          inputTokens = Math.max(inputTokens, Math.floor(parsed.usage.prompt_tokens));
        }
        if (typeof parsed.usage.completion_tokens === "number") {
          outputTokens = Math.max(
            outputTokens,
            Math.floor(parsed.usage.completion_tokens),
          );
        }
      }
      const modelName =
        typeof parsed.model === "string" && parsed.model.length > 0
          ? parsed.model
          : fallbackModel;
      ensureStarted(controller, modelName);

      const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
      const first = isPlainObject(choices[0]) ? choices[0] : null;
      if (!first) {
        continue;
      }
      if (typeof first.finish_reason === "string") {
        finishReason = first.finish_reason;
      }
      const delta = isPlainObject(first.delta) ? first.delta : null;
      if (!delta) {
        continue;
      }
      if (typeof delta.content === "string" && delta.content.length > 0) {
        if (activeTextBlockIndex === null) {
          activeTextBlockIndex = nextBlockIndex++;
          controller.enqueue(
            encodeAnthropicSse("content_block_start", {
              type: "content_block_start",
              index: activeTextBlockIndex,
              content_block: { type: "text", text: "" },
            }),
          );
        }
        controller.enqueue(
          encodeAnthropicSse("content_block_delta", {
            type: "content_block_delta",
            index: activeTextBlockIndex,
            delta: { type: "text_delta", text: delta.content },
          }),
        );
      }
      if (Array.isArray(delta.tool_calls)) {
        closeActiveTextBlock(controller);
        for (const tcRaw of delta.tool_calls) {
          if (!isPlainObject(tcRaw)) {
            continue;
          }
          const tcIdx =
            typeof tcRaw.index === "number" && Number.isInteger(tcRaw.index)
              ? tcRaw.index
              : 0;
          let slot = toolBlocks.get(tcIdx);
          const fn = isPlainObject(tcRaw.function) ? tcRaw.function : {};
          if (!slot) {
            slot = { blockIndex: nextBlockIndex++, started: true };
            toolBlocks.set(tcIdx, slot);
            controller.enqueue(
              encodeAnthropicSse("content_block_start", {
                type: "content_block_start",
                index: slot.blockIndex,
                content_block: {
                  type: "tool_use",
                  id:
                    typeof tcRaw.id === "string"
                      ? tcRaw.id
                      : `toolu_${crypto.randomUUID().slice(0, 12)}`,
                  name: typeof fn.name === "string" ? fn.name : "tool",
                  input: {},
                },
              }),
            );
          }
          if (typeof fn.arguments === "string" && fn.arguments.length > 0) {
            controller.enqueue(
              encodeAnthropicSse("content_block_delta", {
                type: "content_block_delta",
                index: slot.blockIndex,
                delta: {
                  type: "input_json_delta",
                  partial_json: fn.arguments,
                },
              }),
            );
          }
        }
      }
    }
  };

  return new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }
          buffer += UTF8_DECODER.decode(value, { stream: true });
          const frames = buffer.split("\n\n");
          buffer = frames.pop() ?? "";
          for (const frame of frames) {
            processFrame(frame, controller);
          }
        }
        buffer += UTF8_DECODER.decode(new Uint8Array(), { stream: false });
        if (buffer.trim().length > 0) {
          processFrame(buffer, controller);
        }
        finishStream(controller);
        controller.close();
      } catch (err) {
        await reader.cancel().catch(() => {});
        controller.error(err);
      } finally {
        try {
          reader.releaseLock();
        } catch {
          // ignore
        }
      }
    },
    async cancel() {
      await reader.cancel().catch(() => {});
    },
  });
}

/**
 * Handles Anthropic-compatible `POST /v1/messages` by translating payloads into
 * the shared gateway chat pipeline (preserving 1-RTT rate limits, L0/L1/L2 cache,
 * Singleflight, Hedged Failover, Circuit Breakers, and Telemetry).
 */
export async function handleAnthropicMessages(
  req: Request,
  env: Env,
  ctx: ExecutionContext,
  auth: AuthContext,
  requestId: string,
  rateLimitSnapshot?: RateLimitSnapshot,
  preReadBodyPromise?: Promise<{ data: unknown; rawChars: number }>,
  rateLimitAlreadyConsumed = false,
): Promise<Response> {
  if (!auth.scopes.includes("chat")) {
    throw new GatewayError(
      403,
      "route_forbidden",
      "API key does not have required 'chat' scope.",
    );
  }
  parseSessionHeader(req);

  const maxBytes = parsePositiveIntEnv(
    env.MAX_REQUEST_BYTES,
    DEFAULT_MAX_REQUEST_BYTES,
  );
  const { data: rawBody, rawChars } = await (preReadBodyPromise ??
    parseJsonBodyWithLength<unknown>(req, maxBytes));
  const chatReq = translateAnthropicRequestToChat(rawBody);
  const estTokens =
    rawChars > 0 ? Math.max(1, Math.ceil(rawChars / 3.2)) : estimateInputTokens(chatReq);

  const chatRes = await executeChatPipeline(req, chatReq, env, ctx, auth, requestId, {
    estTokens,
    rateLimitSnapshot,
    rateLimitAlreadyConsumed,
  });

  const headers = new Headers(chatRes.headers);
  headers.set("X-GW-Protocol", "anthropic-messages");

  if (chatReq.stream) {
    if (!chatRes.body) {
      throw new GatewayError(502, "upstream_error", "Empty streaming response.");
    }
    headers.set("Content-Type", "text/event-stream; charset=utf-8");
    const fallbackModel = chatRes.headers.get("X-GW-Model-Used") ?? "gateway";
    return new Response(
      convertOpenAiSseToAnthropicStream(chatRes.body, requestId, fallbackModel),
      { status: chatRes.status, headers },
    );
  }

  const parsedChat = (await chatRes.json()) as Record<string, unknown>;
  headers.set("Content-Type", "application/json; charset=utf-8");
  return new Response(
    JSON.stringify(formatAnthropicJsonResponse(parsedChat, requestId)),
    { status: chatRes.status, headers },
  );
}
