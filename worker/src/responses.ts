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
const VALID_ROLES = new Set(["system", "developer", "user", "assistant", "tool"]);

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

function extractTextFromResponseContent(content: unknown): string {
  if (typeof content === "string") {
    return content;
  }
  if (!Array.isArray(content)) {
    return "";
  }
  const parts: string[] = [];
  for (const part of content) {
    if (
      isPlainObject(part) &&
      (part.type === "input_text" || part.type === "text" || part.type === "output_text") &&
      typeof part.text === "string"
    ) {
      parts.push(part.text);
    }
  }
  return parts.join("\n");
}

export function translateResponsesRequestToChat(rawBody: unknown): ChatCompletionRequest {
  if (!isPlainObject(rawBody)) {
    throw new GatewayError(
      400,
      "invalid_request",
      "OpenAI Responses request body must be a JSON object.",
    );
  }

  const messages: ChatMessage[] = [];
  if (typeof rawBody.instructions === "string" && rawBody.instructions.trim().length > 0) {
    messages.push({ role: "system", content: rawBody.instructions });
  }

  if (typeof rawBody.input === "string") {
    if (rawBody.input.trim().length === 0) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'input' must not be empty.",
      );
    }
    messages.push({ role: "user", content: rawBody.input });
  } else if (Array.isArray(rawBody.input) && rawBody.input.length > 0) {
    for (const item of rawBody.input) {
      if (typeof item === "string") {
        messages.push({ role: "user", content: item });
        continue;
      }
      if (!isPlainObject(item)) {
        throw new GatewayError(
          400,
          "invalid_request",
          "Each item in 'input' array must be an object or string.",
        );
      }
      if (item.type === "function_call_output" && typeof item.call_id === "string") {
        messages.push({
          role: "tool",
          tool_call_id: item.call_id,
          content:
            typeof item.output === "string"
              ? item.output
              : JSON.stringify(item.output ?? ""),
        });
        continue;
      }
      const rawRole = typeof item.role === "string" ? item.role : "user";
      if (!VALID_ROLES.has(rawRole)) {
        throw new GatewayError(
          400,
          "invalid_request",
          `Invalid role '${rawRole}' in Responses input.`,
        );
      }
      const role: ChatMessage["role"] =
        rawRole === "developer" ? "system" : (rawRole as ChatMessage["role"]);
      const text = extractTextFromResponseContent(item.content);
      messages.push({ role, content: text });
    }
  } else {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'input' must be a non-empty string or non-empty array.",
    );
  }

  if (rawBody.stream !== undefined && typeof rawBody.stream !== "boolean") {
    throw new GatewayError(
      400,
      "invalid_request",
      "Field 'stream' must be a boolean.",
    );
  }

  const chatReq: ChatCompletionRequest = {
    model:
      typeof rawBody.model === "string" && rawBody.model.trim().length > 0
        ? rawBody.model.trim()
        : "auto:fastest",
    messages,
    stream: Boolean(rawBody.stream),
  };

  if (rawBody.max_output_tokens !== undefined) {
    if (
      typeof rawBody.max_output_tokens !== "number" ||
      !Number.isInteger(rawBody.max_output_tokens) ||
      rawBody.max_output_tokens <= 0
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'max_output_tokens' must be a positive integer.",
      );
    }
    chatReq.max_tokens = rawBody.max_output_tokens;
  }

  if (rawBody.temperature !== undefined) {
    if (
      typeof rawBody.temperature !== "number" ||
      !Number.isFinite(rawBody.temperature) ||
      rawBody.temperature < 0 ||
      rawBody.temperature > 2
    ) {
      throw new GatewayError(
        400,
        "invalid_request",
        "Field 'temperature' must be a finite number between 0 and 2.",
      );
    }
    chatReq.temperature = rawBody.temperature;
  }

  if (typeof rawBody.top_p === "number" && Number.isFinite(rawBody.top_p)) {
    chatReq.top_p = rawBody.top_p;
  }

  if (rawBody.cache !== undefined) {
    chatReq.cache = rawBody.cache;
  }

  if (isPlainObject(rawBody.text) && isPlainObject(rawBody.text.format)) {
    const fmt = rawBody.text.format;
    if (fmt.type === "json_object") {
      chatReq.response_format = { type: "json_object" };
    } else if (fmt.type === "json_schema" && isPlainObject(fmt.schema)) {
      chatReq.response_format = {
        type: "json_schema",
        json_schema: {
          name: typeof fmt.name === "string" ? fmt.name : "response",
          schema: fmt.schema,
          strict: typeof fmt.strict === "boolean" ? fmt.strict : true,
        },
      };
    }
  }

  if (Array.isArray(rawBody.tools) && rawBody.tools.length > 0) {
    chatReq.tools = rawBody.tools
      .filter((t): t is Record<string, unknown> => isPlainObject(t))
      .map((t) => {
        if (isPlainObject(t.function)) {
          return t;
        }
        return {
          type: "function",
          function: {
            name: typeof t.name === "string" ? t.name : "tool",
            description:
              typeof t.description === "string" ? t.description : undefined,
            parameters: isPlainObject(t.parameters)
              ? t.parameters
              : { type: "object", properties: {} },
          },
        };
      });
  }

  if (rawBody.tool_choice !== undefined) {
    chatReq.tool_choice = rawBody.tool_choice;
  }

  return chatReq;
}

function formatOpenAiResponsePayload(
  chatPayload: Record<string, unknown>,
  requestId: string,
): Record<string, unknown> {
  const choices = Array.isArray(chatPayload.choices) ? chatPayload.choices : [];
  const firstChoice = isPlainObject(choices[0]) ? choices[0] : {};
  const msg = isPlainObject(firstChoice.message) ? firstChoice.message : {};
  const usage = isPlainObject(chatPayload.usage) ? chatPayload.usage : {};
  const hexId = requestId.replace(/-/g, "").slice(0, 20);
  const outputText = typeof msg.content === "string" ? msg.content : "";

  const output: Array<Record<string, unknown>> = [];
  if (outputText.length > 0 || !Array.isArray(msg.tool_calls) || msg.tool_calls.length === 0) {
    output.push({
      id: `msg_${hexId}`,
      type: "message",
      role: "assistant",
      status: "completed",
      content: [
        {
          type: "output_text",
          text: outputText,
          annotations: [],
        },
      ],
    });
  }

  if (Array.isArray(msg.tool_calls)) {
    for (const rawTc of msg.tool_calls) {
      if (!isPlainObject(rawTc) || !isPlainObject(rawTc.function)) {
        continue;
      }
      output.push({
        id: `fc_${crypto.randomUUID().slice(0, 12)}`,
        type: "function_call",
        status: "completed",
        call_id:
          typeof rawTc.id === "string"
            ? rawTc.id
            : `call_${crypto.randomUUID().slice(0, 8)}`,
        name: typeof rawTc.function.name === "string" ? rawTc.function.name : "tool",
        arguments:
          typeof rawTc.function.arguments === "string"
            ? rawTc.function.arguments
            : "{}",
      });
    }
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
    id: `resp_${hexId}`,
    object: "response",
    created_at:
      typeof chatPayload.created === "number"
        ? chatPayload.created
        : Math.floor(Date.now() / 1000),
    status: "completed",
    model:
      typeof chatPayload.model === "string" ? chatPayload.model : "gateway",
    output,
    output_text: outputText,
    usage: {
      input_tokens: inputTokens,
      output_tokens: outputTokens,
      total_tokens: inputTokens + outputTokens,
    },
  };
}

function encodeResponsesSse(event: string, data: unknown): Uint8Array {
  return TEXT_ENCODER.encode(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

function convertOpenAiSseToResponsesStream(
  sourceBody: ReadableStream<Uint8Array>,
  requestId: string,
  fallbackModel: string,
): ReadableStream<Uint8Array> {
  const reader = sourceBody.getReader();
  const hexId = requestId.replace(/-/g, "").slice(0, 20);
  const respId = `resp_${hexId}`;
  const itemId = `msg_${hexId}`;
  let buffer = "";
  let started = false;
  let itemAdded = false;
  let finished = false;
  const textParts: string[] = [];
  let modelName = fallbackModel;
  let inputTokens = 0;
  let outputTokens = 0;

  const ensureCreated = (controller: ReadableStreamDefaultController<Uint8Array>) => {
    if (!started) {
      started = true;
      controller.enqueue(
        encodeResponsesSse("response.created", {
          type: "response.created",
          response: {
            id: respId,
            object: "response",
            status: "in_progress",
            model: modelName,
            output: [],
          },
        }),
      );
    }
    if (!itemAdded) {
      itemAdded = true;
      controller.enqueue(
        encodeResponsesSse("response.output_item.added", {
          type: "response.output_item.added",
          output_index: 0,
          item: {
            id: itemId,
            type: "message",
            role: "assistant",
            status: "in_progress",
            content: [],
          },
        }),
      );
    }
  };

  const finishStream = (controller: ReadableStreamDefaultController<Uint8Array>) => {
    if (finished) {
      return;
    }
    finished = true;
    ensureCreated(controller);
    const fullText = textParts.join("");
    controller.enqueue(
      encodeResponsesSse("response.output_text.done", {
        type: "response.output_text.done",
        item_id: itemId,
        output_index: 0,
        content_index: 0,
        text: fullText,
      }),
    );
    controller.enqueue(
      encodeResponsesSse("response.completed", {
        type: "response.completed",
        response: {
          id: respId,
          object: "response",
          status: "completed",
          model: modelName,
          output: [
            {
              id: itemId,
              type: "message",
              role: "assistant",
              status: "completed",
              content: [{ type: "output_text", text: fullText, annotations: [] }],
            },
          ],
          output_text: fullText,
          usage: {
            input_tokens: inputTokens,
            output_tokens: outputTokens,
            total_tokens: inputTokens + outputTokens,
          },
        },
      }),
    );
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
      if (typeof parsed.model === "string" && parsed.model.length > 0) {
        modelName = parsed.model;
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
      ensureCreated(controller);

      const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
      const first = isPlainObject(choices[0]) ? choices[0] : null;
      const delta = first && isPlainObject(first.delta) ? first.delta : null;
      if (delta && typeof delta.content === "string" && delta.content.length > 0) {
        textParts.push(delta.content);
        controller.enqueue(
          encodeResponsesSse("response.output_text.delta", {
            type: "response.output_text.delta",
            item_id: itemId,
            output_index: 0,
            content_index: 0,
            delta: delta.content,
          }),
        );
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
 * Handles OpenAI-compatible `POST /v1/responses` by translating payloads into
 * the shared gateway chat pipeline (preserving 1-RTT rate limits, L0/L1/L2 cache,
 * Singleflight, Hedged Failover, Circuit Breakers, and Telemetry).
 */
export async function handleOpenAiResponses(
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
  const chatReq = translateResponsesRequestToChat(rawBody);
  const estTokens =
    rawChars > 0 ? Math.max(1, Math.ceil(rawChars / 3.2)) : estimateInputTokens(chatReq);

  const chatRes = await executeChatPipeline(req, chatReq, env, ctx, auth, requestId, {
    estTokens,
    rateLimitSnapshot,
    rateLimitAlreadyConsumed,
  });

  const headers = new Headers(chatRes.headers);
  headers.set("X-GW-Protocol", "openai-responses");

  if (chatReq.stream) {
    if (!chatRes.body) {
      throw new GatewayError(502, "upstream_error", "Empty streaming response.");
    }
    headers.set("Content-Type", "text/event-stream; charset=utf-8");
    const fallbackModel = chatRes.headers.get("X-GW-Model-Used") ?? "gateway";
    return new Response(
      convertOpenAiSseToResponsesStream(chatRes.body, requestId, fallbackModel),
      { status: chatRes.status, headers },
    );
  }

  const parsedChat = (await chatRes.json()) as Record<string, unknown>;
  headers.set("Content-Type", "application/json; charset=utf-8");
  return new Response(
    JSON.stringify(formatOpenAiResponsePayload(parsedChat, requestId)),
    { status: chatRes.status, headers },
  );
}
