import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { MagpieMusePlugin, _internal } from "../index.mjs";
import { mockPng, mockVideo, startMock } from "./mock-upstream.mjs";

let mock;
let hooks;
let auth;

before(async () => {
  mock = await startMock({ key: "mock-key" });
  hooks = await MagpieMusePlugin({});
  auth = { type: "api", key: "mock-key", metadata: { baseURL: mock.base } };
});
after(() => mock.server.close());

test("normalizeBaseURL: defaults, /v1 suffix, and local network addresses", () => {
  assert.equal(_internal.normalizeBaseURL(""), "http://127.0.0.1:18610/v1");
  assert.equal(_internal.normalizeBaseURL("127.0.0.1:18610"), "http://127.0.0.1:18610/v1");
  assert.equal(_internal.normalizeBaseURL("http://localhost:9999/v1/"), "http://localhost:9999/v1");
  const allowed = [
    "127.0.0.2", "10.20.30.40", "172.16.0.1", "172.31.255.254", "192.168.1.20",
    "[::1]", "[fc00::1]", "[fd12:3456::1]", "[::ffff:ac11:1]", "host.docker.internal",
  ];
  for (const host of allowed) {
    const base = `http://${host}:18610`;
    assert.equal(_internal.normalizeBaseURL(base), `${base}/v1`);
    assert.equal(hooks.auth.methods[0].prompts[0].validate(base), undefined);
  }
  assert.equal(
    _internal.normalizeBaseURL("https://[::ffff:192.168.1.20]:18610/v1/"),
    "https://[::ffff:c0a8:114]:18610/v1",
  );

  const rejected = [
    "172.15.255.254", "172.32.0.1", "192.169.1.20", "203.0.113.9", "192.168.example.com",
    "0.0.0.0", "[::]", "[2001:db8::1]", "[::ffff:cb00:7109]", "example.com",
  ];
  for (const host of rejected) {
    assert.throws(() => _internal.normalizeBaseURL(`http://${host}:18610`), /只允许本机、内网 IP/);
  }
});

test("config hook declares provider and models without tool calling", async () => {
  const cfg = {};
  await hooks.config(cfg);
  const provider = cfg.provider["muse2api"];
  assert.equal(provider.npm, "@ai-sdk/openai-compatible");
  assert.deepEqual(Object.keys(provider.models).sort(), [
    "muse-image",
    "muse-image-2.0",
    "muse-spark",
    "muse-video",
    "muse-video-2.0",
  ]);
  for (const model of Object.values(provider.models)) assert.equal(model.tool_call, false);
});

test("authorize: saves baseURL+key only after probing the service", async () => {
  const method = hooks.auth.methods[0];
  const ok = await method.authorize({ baseURL: mock.base, key: "mock-key" });
  assert.equal(ok.type, "success");
  assert.equal(ok.key, "mock-key");
  assert.equal(ok.metadata.baseURL, mock.base);

  const badKey = await method.authorize({ baseURL: mock.base, key: "wrong" });
  assert.equal(badKey.type, "failed");
  assert.match(badKey.error, /拒绝了这个 API key/);

  const offline = await method.authorize({ baseURL: "http://127.0.0.1:9/v1", key: "mock-key" });
  assert.equal(offline.type, "failed");
  assert.match(offline.error, /连不上 muse2api/);

  const remote = await method.authorize({ baseURL: "http://203.0.113.9:18610/v1", key: "x" });
  assert.equal(remote.type, "failed");
  assert.match(remote.error, /只允许本机、内网 IP/);
});

test("provider.models maps upstream ids with modalities", async () => {
  const models = await hooks.provider.models({ models: {} }, { auth });
  assert.equal(models["muse-spark"].capabilities.output.image, false);
  assert.equal(models["muse-image"].capabilities.output.image, true);
  assert.equal(models["muse-video"].capabilities.output.video, true);
  assert.equal(models["muse-spark"].capabilities.toolcall, false);
});

test("provider.models throws a clear offline error", async () => {
  const dead = { type: "api", key: "k", metadata: { baseURL: "http://127.0.0.1:9/v1" } };
  await assert.rejects(() => hooks.provider.models({ models: {} }, { auth: dead }), /连不上 muse2api/);
});

test("loader fetch: streaming chat passes through", async () => {
  const loader = await hooks.auth.loader(async () => auth);
  assert.equal(loader.baseURL, mock.base);
  const res = await loader.fetch(`${mock.base}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: "muse-spark",
      stream: true,
      messages: [{ role: "user", content: "hi" }],
    }),
  });
  assert.equal(res.status, 200);
  const text = await res.text();
  assert.match(text, /你好/);
  assert.match(text, /\[DONE\]/);
});

test("loader fetch: image model translates to /images/generations (stream)", async () => {
  const loader = await hooks.auth.loader(async () => auth);
  const res = await loader.fetch(`${mock.base}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: "muse-image",
      stream: true,
      messages: [{ role: "user", content: "画一只柴犬 16:9" }],
    }),
  });
  const text = await res.text();
  assert.ok(text.includes(`data:image/png;base64,${mockPng}`));
  assert.doesNotMatch(text, /\/v1\/media\//);
  assert.match(text, /\[DONE\]/);
});

test("loader fetch: video model creates and polls a task (non-stream)", async () => {
  const loader = await hooks.auth.loader(async () => auth);
  const res = await loader.fetch(`${mock.base}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: "muse-video",
      stream: false,
      messages: [{ role: "user", content: "枫叶飘落 10秒 16:9" }],
    }),
  });
  const data = await res.json();
  assert.match(data.choices[0].message.content, /vid_mock\.mp4/);
});

test("video references reach muse2api and status restores the model after reload", async (t) => {
  const stateHome = await mkdtemp(join(tmpdir(), "magpie-muse-test-"));
  const previousStateHome = process.env.XDG_STATE_HOME;
  process.env.XDG_STATE_HOME = stateHome;
  t.after(async () => {
    if (previousStateHome === undefined) delete process.env.XDG_STATE_HOME;
    else process.env.XDG_STATE_HOME = previousStateHome;
    await rm(stateHome, { recursive: true, force: true });
  });

  const loader = await hooks.auth.loader(async () => auth);
  const first = "data:image/png;base64,Zmlyc3Q=";
  const subject = "data:image/png;base64,c3ViamVjdA==";
  const existing = "data:image/png;base64,ZXhpc3Rpbmc=";
  const last = "data:image/png;base64,bGFzdA==";
  const scenarios = [
    { model: "muse-video", path: "videos", references: { input_reference: first }, images: [first] },
    {
      model: "muse-video-2.0",
      path: "videos/generations",
      references: { first_frame: first, images: [existing], reference_images: [existing, subject], last_frame: last },
      images: [first, existing, subject, last],
    },
  ];
  const jobs = await Promise.all(scenarios.map(async ({ model, path, references, images }) => {
    const body = Buffer.from(JSON.stringify({ model, prompt: "test video", seconds: 6, ...references }));
    const response = await loader.fetch(`${mock.base}/${path}`, {
      method: "POST",
      headers: { "content-type": "application/json", "content-length": String(body.length) },
      body,
    });
    const job = await response.json();
    assert.equal(response.status, 200);
    assert.equal(job.model, model);
    assert.deepEqual(mock.videoRequests.get(job.id), { model, prompt: "test video", seconds: 6, images });
    return job;
  }));

  const { MagpieMusePlugin: reloadedPlugin } = await import("../index.mjs?video-task-model-reload");
  const reloadedHooks = await reloadedPlugin({});
  const poller = await reloadedHooks.auth.loader(async () => auth);
  for (const job of jobs) {
    const response = await poller.fetch(`${mock.base}/videos/${job.id}`);
    const status = await response.json();
    assert.equal(status.id, job.id);
    assert.equal(status.model, job.model);
    assert.equal(status.status, "completed");
    assert.equal(status.progress, 100);
    assert.equal(status.result.kind, "video");
    assert.doesNotMatch(JSON.stringify(status), /\/v1\/media\//);

    const content = await poller.fetch(`${mock.base}/videos/${job.id}/content`);
    assert.equal(content.status, 200);
    assert.equal(content.headers.get("content-type"), "video/mp4");
    assert.deepEqual(Buffer.from(await content.arrayBuffer()), mockVideo);
  }
  const legacy = await poller.fetch(`${mock.base}/videos/task_mock_legacy?model=muse-video`);
  assert.equal((await legacy.json()).model, undefined);
  const upstream = await poller.fetch(`${mock.base}/videos/task_mock_with_model`);
  assert.equal((await upstream.json()).model, "muse-video-2.0");
});

test("image generation, multipart editing and task results return inline image bytes", async () => {
  const loader = await hooks.auth.loader(async () => auth);
  const edit = new FormData();
  edit.set("model", "muse-image");
  edit.set("prompt", "test image edit");
  edit.set("image", new Blob([Buffer.from(mockPng, "base64")], { type: "image/png" }), "reference.png");
  const replies = await Promise.all([
    loader.fetch(`${mock.base}/images/generations`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "muse-image", prompt: "test image", response_format: "b64_json" }),
    }),
    loader.fetch(`${mock.base}/images/edits`, { method: "POST", body: edit }),
    loader.fetch(`${mock.base}/images/tasks/task_image_mock`),
  ]);
  for (const response of replies) {
    assert.equal(response.status, 200);
    const data = await response.json();
    assert.equal(data.data[0].b64_json, mockPng);
    assert.equal(data.data[0].mime_type, "image/png");
    assert.doesNotMatch(JSON.stringify(data), /\/v1\/media\//);
  }
});

test("loader fetch: offline upstream gives a clear 502, not a hang", async () => {
  const dead = { type: "api", key: "k", metadata: { baseURL: "http://127.0.0.1:9/v1" } };
  const loader = await hooks.auth.loader(async () => dead);
  const res = await loader.fetch("http://127.0.0.1:9/v1/chat/completions", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: "muse-spark", messages: [{ role: "user", content: "hi" }] }),
  });
  assert.equal(res.status, 502);
  const data = await res.json();
  assert.match(data.error.message, /连不上 muse2api/);
});

test("usage reports the local account pool, and offline clearly", async () => {
  const ok = await hooks.auth.usage(async () => auth);
  assert.equal(ok.plan, "本地 muse2api");
  assert.match(ok.windows[0].display, /1 个账号/);
  const dead = { type: "api", key: "k", metadata: { baseURL: "http://127.0.0.1:9/v1" } };
  const off = await hooks.auth.usage(async () => dead);
  assert.match(off.error, /连不上 muse2api/);
});

test("lastUserTurn and parseVideoHints", () => {
  const turn = _internal.lastUserTurn([
    { role: "user", content: "first" },
    { role: "assistant", content: "ok" },
    {
      role: "user",
      content: [
        { type: "text", text: "改成夜景" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
      ],
    },
  ]);
  assert.equal(turn.text, "改成夜景");
  assert.equal(turn.images.length, 1);
  assert.deepEqual(_internal.parseVideoHints("海边 20秒 9:16"), { aspect: "9:16", duration: 20 });
  assert.equal(_internal.parseVideoHints("99秒").duration, 30);
});
