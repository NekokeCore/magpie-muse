// magpie-muse — Magpie provider plugin for a local or private-network muse2api instance.
//
// Connect to an already-running muse2api on this machine or a private network
// (base_url + API key at sign-in). It does not download, start, or manage
// muse2api, and it never sees Muse cookies: those stay in muse2api's own
// data directory. The only secret this plugin handles is the muse2api API
// key, which Magpie keeps in its local auth store (plugin-auth.json, 0600).
//
// Unofficial. Personal, local use only. See README.md.

import { createHash, randomUUID } from "node:crypto";
import { Buffer } from "node:buffer";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";

const PROVIDER = "muse2api";
const DEFAULT_BASE = "http://127.0.0.1:18610/v1";
const LOCAL_HOSTNAMES = new Set(["localhost", "host.docker.internal"]);

const IMAGE_MODELS = new Set(["muse-image", "muse-image-2", "muse-image-2.0"]);
const VIDEO_MODELS = new Set(["muse-video", "muse-video-2", "muse-video-2.0"]);

// Model definitions shared by the config hook (before sign-in) and the
// provider.models hook (per account). Context/output limits are
// placeholders: muse.ai does not publish them, and muse2api reports
// usage as 0. tool_call is false on purpose: muse2api does not support
// structured tool calling, so agents must not plan tool loops on it.
const MODEL_DEFS = {
  "muse-spark": {
    name: "Muse Spark (本地 muse2api)",
    limit: { context: 128000, output: 8192 },
    tool_call: false,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text"] },
    tag: "本地网页通道",
  },
  "muse-image": {
    name: "Muse Image (本地 muse2api)",
    limit: { context: 32000, output: 8192 },
    tool_call: false,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text", "image"] },
    tag: "生图",
  },
  "muse-image-2.0": {
    name: "Muse Image 2.0 (本地 muse2api)",
    limit: { context: 32000, output: 8192 },
    tool_call: false,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text", "image"] },
    tag: "生图",
  },
  "muse-video": {
    name: "Muse Video (本地 muse2api)",
    limit: { context: 32000, output: 8192 },
    tool_call: false,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text", "video"] },
    tag: "生视频 4-30s",
  },
  "muse-video-2.0": {
    name: "Muse Video 2.0 (本地 muse2api)",
    limit: { context: 32000, output: 8192 },
    tool_call: false,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text", "video"] },
    tag: "生视频 4-30s",
  },
};

function isLocalIPv4(first, second) {
  return first === 127 || first === 10 ||
    (first === 172 && second >= 16 && second <= 31) ||
    (first === 192 && second === 168);
}

function isLocalHost(hostname) {
  if (LOCAL_HOSTNAMES.has(hostname) || hostname === "[::1]") return true;

  // URL canonicalizes IPv4 literals and compresses IPv4-mapped IPv6 literals.
  const ipv4 = /^(\d+)\.(\d+)\.\d+\.\d+$/.exec(hostname);
  if (ipv4) return isLocalIPv4(Number(ipv4[1]), Number(ipv4[2]));

  const mapped = /^\[::ffff:([\da-f]{1,4}):[\da-f]{1,4}\]$/.exec(hostname);
  if (mapped) {
    const prefix = Number.parseInt(mapped[1], 16);
    return isLocalIPv4(prefix >> 8, prefix & 0xff);
  }

  return /^\[f[cd][\da-f]{2}:/.test(hostname);
}

function normalizeBaseURL(value) {
  let raw = String(value ?? "").trim();
  if (!raw) raw = DEFAULT_BASE;
  if (!/^https?:\/\//i.test(raw)) raw = "http://" + raw;
  let url;
  try {
    url = new URL(raw);
  } catch {
    throw new Error(`地址看不懂：${raw}（示例 http://127.0.0.1:18610/v1）`);
  }
  if (!isLocalHost(url.hostname)) {
    throw new Error(
      "muse2api 地址只允许本机、内网 IP 或 host.docker.internal（例如 http://192.168.1.20:18610/v1）。",
    );
  }
  let path = url.pathname.replace(/\/+$/, "");
  if (!path.endsWith("/v1")) path += "/v1";
  return `${url.origin}${path}`;
}

function credentials(auth) {
  const baseURL = normalizeBaseURL(auth?.metadata?.baseURL || DEFAULT_BASE);
  const key = typeof auth?.key === "string" ? auth.key.trim() : "";
  return { baseURL, key };
}

function offlineMessage(baseURL) {
  return (
    `连不上 muse2api（${baseURL}）。请确认服务已启动，并且 Magpie 所在的主机或容器可以访问该地址。` +
    `如果地址或端口不同，请重新登录并填写实际地址。`
  );
}

function openAIError(status, message, type = "api_error") {
  return new Response(
    JSON.stringify({ error: { message, type, code: status } }),
    { status, headers: { "content-type": "application/json" } },
  );
}

async function fetchUpstream(url, init, baseURL) {
  try {
    return await fetch(url, init);
  } catch (err) {
    if (init?.signal?.aborted) throw err;
    return openAIError(502, offlineMessage(baseURL));
  }
}

function authHeaders(key, extra) {
  const headers = new Headers(extra);
  headers.delete("x-api-key");
  headers.delete("x-magpie-caller-agent");
  headers.delete("x-magpie-caller-name");
  headers.delete("x-magpie-caller-via");
  if (key) headers.set("authorization", `Bearer ${key}`);
  headers.set("x-magpie-muse-plugin", "0.1.0");
  return headers;
}

function jsonResponse(response, body) {
  const headers = new Headers(response.headers);
  for (const name of ["content-length", "content-encoding", "etag", "content-md5", "digest", "content-digest", "repr-digest"]) {
    headers.delete(name);
  }
  headers.set("content-type", "application/json");
  return new Response(JSON.stringify(body), {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function stripMediaLinks(object) {
  let changed = false;
  for (const fields of [object, object.result, object.video, object.content]) {
    if (!fields || typeof fields !== "object") continue;
    for (const name of ["url", "video_url", "result_url"]) {
      if (!Object.hasOwn(fields, name)) continue;
      delete fields[name];
      changed = true;
    }
  }
  if (typeof object.video === "string") {
    delete object.video;
    changed = true;
  }
  return changed;
}

function imageMime(base64) {
  const head = Buffer.from(base64.slice(0, 24), "base64");
  if (head.subarray(0, 8).equals(Buffer.from("89504e470d0a1a0a", "hex"))) return "image/png";
  if (head.subarray(0, 3).equals(Buffer.from("ffd8ff", "hex"))) return "image/jpeg";
  if (head.toString("ascii", 0, 3) === "GIF") return "image/gif";
  if (head.toString("ascii", 0, 4) === "RIFF" && head.toString("ascii", 8, 12) === "WEBP") return "image/webp";
  if (head.toString("ascii", 4, 8) === "ftyp" && head.toString("ascii", 8, 12) === "avif") return "image/avif";
  return undefined;
}

async function inlineImage(c, { url, b64_json: supplied, ...image }, signal) {
  let b64_json = supplied;
  let mimeType = image.mime_type || image.media_type;
  if (!b64_json) {
    const path = new URL(url, c.baseURL).pathname;
    const filename = /\/v1\/media\/([\w.-]+)$/.exec(path)?.[1];
    if (!filename || filename === "." || filename === "..") {
      throw new Error("muse2api 没有返回可读取的图片数据");
    }
    // Read the file from the configured private upstream, even if its URL names a public host.
    const response = await fetch(`${c.baseURL}/media/${encodeURIComponent(filename)}`, {
      headers: authHeaders(c.key), redirect: "error", signal,
    });
    mimeType = response.headers.get("content-type")?.split(";")[0];
    if (!response.ok || !mimeType?.startsWith("image/")) {
      await response.body?.cancel();
      throw new Error(`muse2api 图片读取失败（HTTP ${response.status}）`);
    }
    b64_json = Buffer.from(await response.arrayBuffer()).toString("base64");
  }
  mimeType = imageMime(b64_json) || mimeType;
  return { ...image, b64_json, ...(mimeType && { mime_type: mimeType }) };
}

async function imageResponse(c, response, signal) {
  if (!response.ok) return response;
  const body = await response.clone().json().catch(() => null);
  if (!Array.isArray(body?.data)) return response;
  try {
    body.data = await Promise.all(body.data.map((image) => inlineImage(c, image, signal)));
  } catch (err) {
    if (signal?.aborted) throw err;
    await response.body?.cancel();
    return openAIError(502, err.message);
  }
  stripMediaLinks(body);
  await response.body?.cancel();
  return jsonResponse(response, body);
}

// ---- chat -> image/video translation -------------------------------------
// Magpie sends every model chat completions. For the image/video models we
// translate the last user turn into muse2api's /images/generations or
// /videos task API and answer with a markdown link to the generated media.
// Direct /images/* and /videos* requests use the upstream media APIs.

function lastUserTurn(messages) {
  const list = Array.isArray(messages) ? messages : [];
  for (let i = list.length - 1; i >= 0; i--) {
    if (list[i]?.role !== "user") continue;
    const content = list[i].content;
    if (typeof content === "string") return { text: content.trim(), images: [] };
    if (Array.isArray(content)) {
      const texts = [];
      const images = [];
      for (const part of content) {
        if (part?.type === "text" && typeof part.text === "string") texts.push(part.text);
        if (part?.type === "image_url" && typeof part.image_url?.url === "string") {
          images.push({ url: part.image_url.url });
        }
      }
      return { text: texts.join("\n").trim(), images };
    }
    return { text: "", images: [] };
  }
  return { text: "", images: [] };
}

const ASPECT_RE = /\b(21:9|16:9|4:3|1:1|3:4|9:16)\b/;

function parseVideoHints(prompt) {
  const aspect = prompt.match(ASPECT_RE)?.[1];
  const dur = prompt.match(/(\d{1,2})\s*(?:秒|seconds?\b|s\b)/i);
  const duration = dur ? Math.min(30, Math.max(4, Number(dur[1]))) : undefined;
  return { aspect, duration };
}

function chatCompletionJSON(model, text) {
  return new Response(
    JSON.stringify({
      id: `chatcmpl-magpie-muse-${Date.now()}`,
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model,
      choices: [
        { index: 0, message: { role: "assistant", content: text }, finish_reason: "stop" },
      ],
      usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 },
    }),
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

// Streaming answer for a slow generation: role chunk first, SSE comment
// heartbeats while muse2api works, then the result as one content chunk.
function chatCompletionStream(model, produce, signal) {
  const encoder = new TextEncoder();
  const id = `chatcmpl-magpie-muse-${Date.now()}`;
  const chunk = (delta, finish = null) =>
    `data: ${JSON.stringify({
      id,
      object: "chat.completion.chunk",
      created: Math.floor(Date.now() / 1000),
      model,
      choices: [{ index: 0, delta, finish_reason: finish }],
    })}\n\n`;
  const stream = new ReadableStream({
    async start(controller) {
      const send = (s) => {
        try {
          controller.enqueue(encoder.encode(s));
        } catch {
          /* client went away */
        }
      };
      send(chunk({ role: "assistant", content: "" }));
      const heartbeat = setInterval(() => send(": magpie-muse waiting\n\n"), 15000);
      try {
        const text = await produce();
        send(chunk({ content: text }));
        send(chunk({}, "stop"));
      } catch (err) {
        if (!signal?.aborted) {
          send(chunk({ content: `生成失败：${err?.message || err}` }));
          send(chunk({}, "stop"));
        }
      } finally {
        clearInterval(heartbeat);
        send("data: [DONE]\n\n");
        try {
          controller.close();
        } catch {
          /* already closed */
        }
      }
    },
  });
  return new Response(stream, {
    status: 200,
    headers: { "content-type": "text/event-stream", "cache-control": "no-cache" },
  });
}

async function generateImage(c, body, signal) {
  const { text, images } = lastUserTurn(body.messages);
  if (!text) throw new Error("没有可用的生图提示词（最后一条用户消息为空）");
  const payload = { model: body.model, prompt: text, response_format: "b64_json" };
  const aspect = typeof body.size === "string" && ASPECT_RE.test(body.size)
    ? body.size
    : text.match(ASPECT_RE)?.[1];
  if (aspect) payload.size = aspect;
  if (images.length) payload.images = images;
  const res = await fetch(`${c.baseURL}/images/generations`, {
    method: "POST",
    headers: authHeaders(c.key, { "content-type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(data?.error?.message || `muse2api 生图接口返回 ${res.status}`);
  }
  if (!data?.data?.[0]) throw new Error("muse2api 没有返回图片");
  const image = await inlineImage(c, data.data[0], signal);
  if (!image.mime_type) throw new Error("muse2api 返回了无法识别的图片类型");
  return `![生成的图片](data:${image.mime_type};base64,${image.b64_json})`;
}

async function generateVideo(c, body, signal) {
  const { text, images } = lastUserTurn(body.messages);
  if (!text) throw new Error("没有可用的生视频提示词（最后一条用户消息为空）");
  const { aspect, duration } = parseVideoHints(text);
  const payload = { model: body.model, prompt: text };
  if (aspect) payload.aspect_ratio = aspect;
  if (duration) payload.duration = duration;
  if (images.length) payload.images = images;
  const created = await fetch(`${c.baseURL}/videos`, {
    method: "POST",
    headers: authHeaders(c.key, { "content-type": "application/json" }),
    body: JSON.stringify(payload),
    signal,
  });
  const task = await created.json().catch(() => null);
  if (!created.ok || !task?.id) {
    throw new Error(task?.error?.message || `muse2api 生视频接口返回 ${created.status}`);
  }
  const deadline = Date.now() + 11 * 60 * 1000;
  while (Date.now() < deadline) {
    if (signal?.aborted) throw new Error("请求已取消");
    await new Promise((r) => setTimeout(r, 4000));
    const res = await fetch(`${c.baseURL}/videos/${encodeURIComponent(task.id)}`, {
      headers: authHeaders(c.key),
      signal,
    });
    const state = await res.json().catch(() => null);
    if (!res.ok) throw new Error(state?.error?.message || `查询视频任务返回 ${res.status}`);
    if (state.status === "succeeded" || state.status === "completed") {
      const url = state.result?.url || state.url;
      if (!url) throw new Error("视频任务完成但没有返回地址");
      return `[生成的视频](${url})\n\n${url}`;
    }
    if (state.status === "failed" || state.status === "error") {
      throw new Error(state.error?.message || state.message || "视频生成失败");
    }
  }
  throw new Error("视频生成超时（11 分钟），可在 muse2api 管理台查看任务状态");
}

// The video status API may omit the model even though Magpie needs it for
// gateway-key authorization. Keep the creation-time model across restarts.
const unsavedVideoModels = new Map();

function videoModelFile(c, taskId) {
  const stateHome = process.env.XDG_STATE_HOME ||
    (process.platform === "win32" && process.env.LOCALAPPDATA) ||
    join(homedir(), ".local", "state");
  const directory = join(stateHome, "magpie-muse", "video-models");
  const name = createHash("sha256").update(JSON.stringify([c.baseURL, c.key, taskId])).digest("hex");
  return { directory, path: join(directory, name) };
}

async function rememberVideoModel(c, taskId, model) {
  const { directory, path } = videoModelFile(c, taskId);
  const temporary = `${path}.${randomUUID()}.tmp`;
  try {
    await mkdir(directory, { recursive: true, mode: 0o700 });
    await writeFile(temporary, model, { flag: "wx", mode: 0o600 });
    await rename(temporary, path);
    unsavedVideoModels.delete(path);
  } catch {
    // A storage failure must not turn an accepted video job into a failed POST.
    if (unsavedVideoModels.size >= 1024) {
      unsavedVideoModels.delete(unsavedVideoModels.keys().next().value);
    }
    unsavedVideoModels.set(path, model);
    await rm(temporary, { force: true }).catch(() => {});
  }
}

async function videoTaskResponse(c, response, modelRequested, isStatus = false) {
  if (!response.ok) return response;
  const task = await response.clone().json().catch(() => null);
  if (!task || typeof task !== "object" || Array.isArray(task)) return response;

  const upstreamModel = typeof task.model === "string" ? task.model.trim() : "";
  const taskId = task.id || task.task_id;
  let model = upstreamModel;
  if (typeof taskId === "string" && taskId) {
    if (isStatus && !model) {
      const { path } = videoModelFile(c, taskId);
      model = unsavedVideoModels.get(path) || await readFile(path, "utf8").catch(() => "");
    } else if (!isStatus && (model || modelRequested)) {
      model ||= modelRequested;
      await rememberVideoModel(c, taskId, model);
    }
  }
  // Canvas uses the authenticated /videos/{id}/content route when no direct link is present.
  let changed = stripMediaLinks(task);
  if (["succeeded", "success", "done"].includes(task.status)) {
    task.status = "completed";
    changed = true;
  }
  if (!upstreamModel && model) {
    task.model = model;
    changed = true;
  }
  if (!changed) return response;
  await response.body?.cancel();
  return jsonResponse(response, task);
}

function parseVideoRequest(payload) {
  const text = typeof payload === "string" ? payload :
    ArrayBuffer.isView(payload) || payload instanceof ArrayBuffer ? new TextDecoder().decode(payload) : "";
  try {
    const body = JSON.parse(text);
    return body && typeof body === "object" && !Array.isArray(body) ? body : null;
  } catch {
    return null;
  }
}

function normalizeVideoReferences(body) {
  if (!body) return body;
  const { input_reference, first_frame, last_frame, reference_images, ...upstream } = body;
  const first = input_reference || first_frame;
  const references = Array.isArray(reference_images) ? reference_images : [reference_images];
  if (!first && !last_frame && !references.some(Boolean)) return body;
  if (body.images != null && !Array.isArray(body.images)) return body;

  // Magpie sends OpenAI's frame and reference fields as data URLs. Muse takes
  // them as an ordered images array and forbids mixing it with legacy fields.
  const native = body.images?.length ? body.images : [body.reference_image || body.image_url || body.image];
  const images = [...new Set([first, ...native, ...references].filter(Boolean))];
  if (last_frame) images.push(last_frame);
  delete upstream.reference_image;
  delete upstream.image_url;
  delete upstream.image;
  return { ...upstream, images };
}

async function forward(c, input, init) {
  const url = new URL(typeof input === "string" ? input : input.url);
  const path = url.pathname.replace(/^.*\/v1(?=\/|$)/, "");
  const suffix = path + url.search;
  const method = (init?.method || "GET").toUpperCase();

  if (method === "POST" && suffix.startsWith("/chat/completions")) {
    let body = null;
    try {
      body = JSON.parse(typeof init.body === "string" ? init.body : "");
    } catch {
      body = null;
    }
    const model = typeof body?.model === "string" ? body.model : "";
    if (body && (IMAGE_MODELS.has(model) || VIDEO_MODELS.has(model))) {
      const produce = () =>
        IMAGE_MODELS.has(model)
          ? generateImage(c, body, init.signal)
          : generateVideo(c, body, init.signal);
      if (body.stream) return chatCompletionStream(model, produce, init.signal);
      try {
        return chatCompletionJSON(model, await produce());
      } catch (err) {
        if (init.signal?.aborted) throw err;
        const offline = /fetch failed|ECONNREFUSED|network/i.test(String(err?.message || err));
        return openAIError(offline ? 502 : 500, offline ? offlineMessage(c.baseURL) : String(err?.message || err));
      }
    }
  }

  const headers = authHeaders(c.key, init?.headers);
  const request = { ...init, headers };
  if (method === "POST" && /^\/videos(?:\/generations)?\/?$/.test(path)) {
    const body = parseVideoRequest(init.body);
    const normalized = normalizeVideoReferences(body);
    if (normalized !== body) {
      headers.delete("content-length");
      headers.set("content-type", "application/json");
      request.body = JSON.stringify(normalized);
    }
    const response = await fetchUpstream(`${c.baseURL}${suffix}`, request, c.baseURL);
    const model = typeof body?.model === "string" ? body.model.trim() : "";
    const requestedModel = VIDEO_MODELS.has(model) ? model :
      body && !Object.hasOwn(body, "model") ? "muse-video" : "";
    return videoTaskResponse(c, response, requestedModel);
  }
  const response = await fetchUpstream(`${c.baseURL}${suffix}`, request, c.baseURL);
  if (method === "GET" && /^\/videos\/(?:generations\/)?[^/]+\/?$/.test(path)) {
    return videoTaskResponse(c, response, "", true);
  }
  if ((method === "POST" && /^\/images\/(?:generations|edits)\/?$/.test(path)) ||
      (method === "GET" && /^\/images\/tasks\/[^/]+\/?$/.test(path))) {
    return imageResponse(c, response, init?.signal);
  }
  return response;
}

function toProviderModel(id, baseURL) {
  const def = MODEL_DEFS[id] || {
    name: id,
    limit: { context: 128000, output: 8192 },
    tool_call: false,
    attachment: true,
    modalities: { input: ["text", "image"], output: ["text"] },
  };
  const output = def.modalities?.output || ["text"];
  return {
    id,
    providerID: PROVIDER,
    name: def.name,
    api: { id, url: baseURL, npm: "@ai-sdk/openai-compatible" },
    limit: def.limit,
    capabilities: {
      temperature: true,
      reasoning: false,
      attachment: def.attachment !== false,
      toolcall: def.tool_call === true,
      input: {
        text: true,
        image: (def.modalities?.input || []).includes("image"),
      },
      output: {
        text: true,
        image: output.includes("image"),
        video: output.includes("video"),
      },
    },
    cost: { input: 0, output: 0, cache: { read: 0, write: 0 } },
    options: {},
    headers: {},
    variants: {},
    status: "active",
    ...(def.tag ? { tag: def.tag } : {}),
  };
}

async function probe(baseURL, key) {
  let res;
  try {
    res = await fetch(`${baseURL}/models`, {
      headers: authHeaders(key),
      signal: AbortSignal.timeout(5000),
    });
  } catch {
    return { ok: false, error: offlineMessage(baseURL) };
  }
  if (res.status === 401 || res.status === 403) {
    return {
      ok: false,
      error: "muse2api 拒绝了这个 API key：请确认填的是 muse2api 的 MUSE2API_KEY（管理台可查看/轮换）。",
    };
  }
  if (!res.ok) return { ok: false, error: `muse2api 返回 ${res.status}，请确认地址指向 muse2api 服务。` };
  const data = await res.json().catch(() => null);
  const ids = Array.isArray(data?.data) ? data.data.map((m) => m?.id).filter(Boolean) : [];
  if (!ids.some((id) => id.startsWith("muse-"))) {
    return { ok: false, error: "这个地址不像 muse2api（/v1/models 里没有 muse-* 模型），请检查端口。" };
  }
  return { ok: true, ids };
}

export const MagpieMusePlugin = async () => ({
  config: async (cfg) => {
    cfg.provider ??= {};
    cfg.provider[PROVIDER] ??= {
      name: "Muse (本地 muse2api)",
      npm: "@ai-sdk/openai-compatible",
      api: DEFAULT_BASE,
      models: Object.fromEntries(
        Object.entries(MODEL_DEFS).map(([id, def]) => [id, { ...def }]),
      ),
    };
  },

  auth: {
    provider: PROVIDER,
    maxConcurrency: 2,
    methods: [
      {
        type: "api",
        label: "连接 muse2api（地址 + API key）",
        placeholder: "muse2api 的 MUSE2API_KEY",
        prompts: [
          {
            type: "text",
            key: "baseURL",
            message: "muse2api 本机或内网地址（留空用默认）",
            placeholder: DEFAULT_BASE,
            validate: (value) => {
              try {
                normalizeBaseURL(value || DEFAULT_BASE);
              } catch (err) {
                return err.message;
              }
            },
          },
          {
            type: "password",
            key: "key",
            message: "muse2api API key（MUSE2API_KEY）",
            placeholder: "m2a_…",
            validate: (value) =>
              String(value ?? "").trim() ? undefined : "API key 不能为空",
          },
        ],
        async authorize(inputs) {
          let baseURL;
          try {
            baseURL = normalizeBaseURL(inputs?.baseURL || DEFAULT_BASE);
          } catch (err) {
            return { type: "failed", error: err.message };
          }
          const key =
            inputs && Object.hasOwn(inputs, "key") ? String(inputs.key ?? "").trim() : undefined;
          if (key !== undefined && !key) return { type: "failed", error: "API key 不能为空" };
          const result = await probe(baseURL, key || "");
          if (!result.ok) return { type: "failed", error: result.error };
          return {
            type: "success",
            ...(key === undefined ? {} : { key }),
            accountId: baseURL,
            metadata: { baseURL },
          };
        },
      },
    ],

    async loader(getAuth) {
      const auth = await getAuth();
      if (auth?.type !== "api") return {};
      const c = credentials(auth);
      return {
        apiKey: c.key,
        baseURL: c.baseURL,
        fetch: (input, init) => forward(c, input, init),
      };
    },

    async usage(getAuth) {
      const auth = await getAuth();
      if (auth?.type !== "api") {
        return { error: "还没有登录 muse2api", windows: [], signIn: "kept" };
      }
      const c = credentials(auth);
      const root = c.baseURL.replace(/\/v1$/, "");
      try {
        const res = await fetch(`${root}/readyz`, { signal: AbortSignal.timeout(5000) });
        if (!res.ok) throw new Error(String(res.status));
        const state = await res.json();
        const accounts = Number(state.accounts) || 0;
        if (accounts === 0) {
          return {
            error: "muse2api 已启动，但还没有导入 Muse 账号：先在 muse2api 管理台导号再用。",
            windows: [],
            signIn: "kept",
          };
        }
        return {
          plan: "本地 muse2api",
          windows: [{ name: "账号池", display: `${accounts} 个账号已启用` }],
          signIn: "kept",
        };
      } catch {
        return { error: offlineMessage(c.baseURL), windows: [], signIn: "kept" };
      }
    },
  },

  provider: {
    id: PROVIDER,
    async models(provider, { auth } = {}) {
      if (auth?.type !== "api") return provider.models;
      const c = credentials(auth);
      const result = await probe(c.baseURL, c.key);
      if (!result.ok) throw new Error(result.error);
      return Object.fromEntries(result.ids.map((id) => [id, toProviderModel(id, c.baseURL)]));
    },
  },
});

export default MagpieMusePlugin;

// For unit tests only; Magpie calls every exported *function* as a plugin,
// so helpers ride on an object, per the plugin guide.
export const _internal = {
  normalizeBaseURL,
  lastUserTurn,
  parseVideoHints,
  toProviderModel,
  probe,
  forward,
  MODEL_DEFS,
  PROVIDER,
  DEFAULT_BASE,
};
